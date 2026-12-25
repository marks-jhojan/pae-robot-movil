#!/usr/bin/env python3
"""Pruebas del control de frescura del nodo de navegación (hallazgo R3-1).

Ejecuta el callback ORIGINAL NavegacionIA.cb_scan en memoria, con modelos simulados (regresión que siempre propone
v = 0,2 m/s y SVM que siempre dice "libre") y un lector de /clock simulado, para comprobar que solo se publica
movimiento cuando la referencia de /clock es reciente (reloj monotónico) y coherente con las marcas de los datos.
Incluye:
  1. Casos dirigidos, entre ellos el contraejemplo de la auditoría (referencia 90 s, datos 100 s).
  2. Lector que se detiene ENTRE el inicio del ciclo y la publicación.
  3. Falla reloj_congelado del lector real (RelojSim.cb con ventana congelada).
  4. Barrido aleatorio de 5 000 combinaciones: todo comando con movimiento cumple los criterios.
  5. Revisión estática (AST): la única llamada que puede publicar un comando distinto de cero está en cb_scan,
     después de la segunda comprobación de frescura y de su "return".
Requiere el entorno de ROS 2 (rclpy, sensor_msgs). No necesita Gazebo.
Uso: python3 herramientas/pruebas_frescura.py [--salida evidencias/validacion_frescura.json]
"""
import argparse
import ast
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "nodos"))
import nodo_navegacion_ia as N  # noqa: E402
from rosgraph_msgs.msg import Clock  # noqa: E402
from sensor_msgs.msg import LaserScan  # noqa: E402

T_DATOS = 100.0   # marca de tiempo simulado del barrido y de la odometría


class RegFalsa:
    def predict(self, x):
        return np.array([[0.2, 0.0]])


class SvmFalso:
    def predict(self, x):
        return np.array(["libre"])


class LectorFalso:
    """Sustituye a RelojSim: devuelve lecturas fijas o una secuencia (una por llamada)."""
    def __init__(self, *lecturas):
        self.lecturas, self.i = list(lecturas), 0

    def lectura(self):
        r = self.lecturas[min(self.i, len(self.lecturas) - 1)]
        self.i += 1
        return r


def nodo_en_memoria(lector):
    n = N.NavegacionIA.__new__(N.NavegacionIA)       # sin __init__: no crea suscripciones ni hilos
    n.falla, n.t_falla, n.t_meta_wall, n.bloqueo_hecho = None, None, None, False
    n.reg, n.svm, n.reloj = RegFalsa(), SvmFalso(), lector
    n.pose, n.meta = (0.0, 0.0, 0.0, T_DATOS), (5.0, 0.0)
    n.lado_evasion, n.t_ultimo_riesgo, n.ultimo_cmd_wall = None, -1e9, None
    n.publicados, n.filas = [], []
    n.comando = lambda v, w: n.publicados.append((float(v), float(w)))
    n.registrar = lambda fila, extra=None: n.filas.append((dict(fila), extra))
    return n


def barrido(t=T_DATOS):
    s = LaserScan()
    s.header.stamp.sec, s.header.stamp.nanosec = int(t), int(round((t - int(t)) * 1e9))
    s.angle_min, s.angle_increment, s.range_max = -math.pi, 2 * math.pi / 360, 3.5
    s.ranges = [3.0] * 360
    return s


def ciclo(lector, t_scan=T_DATOS, t_odom=T_DATOS):
    n = nodo_en_memoria(lector)
    n.pose = (0.0, 0.0, 0.0, t_odom)
    n.cb_scan(barrido(t_scan))
    assert len(n.publicados) == 1 and len(n.filas) == 1, "cada ciclo debe publicar exactamente un comando"
    (v, w), (fila, extra) = n.publicados[0], n.filas[0]
    return v, w, fila["estado"], fila, extra


def casos_dirigidos():
    ok = lambda r: (r, 0.001)            # referencia recibida hace 1 ms (lector vivo)
    casos = [
        ("auditoria: referencia 90 s, datos 100 s", LectorFalso(ok(90.0)), False, "RELOJ_INCOHERENTE"),
        ("control sano: datos de 20 ms", LectorFalso(ok(T_DATOS + 0.020)), True, "SEGUIR_REGRESION"),
        ("asincronía normal: edad -4 ms (mínimo de v6)", LectorFalso(ok(T_DATOS - 0.004)), True, "SEGUIR_REGRESION"),
        ("límite: edad -20 ms (admitida)", LectorFalso(ok(T_DATOS - 0.020)), True, "SEGUIR_REGRESION"),
        ("edad -21 ms", LectorFalso(ok(T_DATOS - 0.021)), False, "RELOJ_INCOHERENTE"),
        ("lector detenido: referencia de hace 150 ms", LectorFalso((T_DATOS + 0.02, 0.150)), False, "RELOJ_VENCIDO"),
        ("lector detenido: referencia de hace 101 ms", LectorFalso((T_DATOS + 0.02, 0.101)), False, "RELOJ_VENCIDO"),
        ("lector vivo: referencia de hace 99 ms", LectorFalso((T_DATOS + 0.02, 0.099)), True, "SEGUIR_REGRESION"),
        ("edad de la referencia NaN", LectorFalso((T_DATOS + 0.02, float("nan"))), False, "RELOJ_VENCIDO"),
        ("sin /clock todavía", LectorFalso((None, None)), False, "SIN_RELOJ"),
        ("barrido de 300 ms", LectorFalso(ok(T_DATOS + 0.300)), False, "DATOS_VENCIDOS"),
        ("se detiene entre el inicio y la publicación", LectorFalso(ok(T_DATOS + 0.02), (T_DATOS + 0.02, 0.5)),
         False, "RELOJ_VENCIDO_AL_PUBLICAR"),
        ("se vuelve incoherente antes de publicar", LectorFalso(ok(T_DATOS + 0.02), ok(T_DATOS - 5.0)),
         False, "RELOJ_INCOHERENTE_AL_PUBLICAR"),
    ]
    res = []
    for nombre, lector, mov_esperado, estado_esperado in casos:
        v, w, estado, fila, extra = ciclo(lector)
        mov = v > 0 or abs(w) > 0
        res.append({"caso": nombre, "v": v, "w": w, "estado": estado, "edad_scan_ms": fila.get("edad_scan_ms"),
                    "edad_reloj_ms": fila.get("edad_reloj_ms"), "comando_descartado": (extra or {}).get("comando_descartado"),
                    "ok": mov == mov_esperado and estado == estado_esperado})
    return res


def falla_reloj_congelado():
    """Lector REAL (RelojSim.cb/lectura) con la ventana de la falla inyectada: la simulación y /clock continúan."""
    r = N.RelojSim.__new__(N.RelojSim)
    r.ref, r.ventana_congelada = None, None
    m = Clock()

    def recibir(t):
        m.clock.sec, m.clock.nanosec = int(t), int(round((t - int(t)) * 1e9))
        r.cb(m)

    t_sim, filas = 50.0, []
    ini = time.monotonic() + 0.05
    r.ventana_congelada = (ini, ini + 0.30)              # congelado 0,30 s (en el nodo real, 3 s)
    fin = ini + 0.60
    while time.monotonic() < fin:
        t_sim += 0.001
        recibir(t_sim)                                   # /clock sigue llegando
        ahora, edad = r.lectura()
        motivo, e_scan, _ = N.evaluar_frescura(ahora, edad, t_sim - 0.02, t_sim - 0.01)   # datos recientes
        filas.append((time.monotonic() - ini, motivo, edad))
        time.sleep(0.001)
    dentro = [f for f in filas if 0 <= f[0] < 0.30]
    tras_umbral = [f for f in dentro if f[0] > N.RELOJ_MAX_S + 0.01]
    despues = [f for f in filas if f[0] >= 0.32]
    return {"muestras": len(filas),
            "aceptadas_antes": sum(f[1] is None for f in filas if f[0] < 0),
            "aceptadas_en_ventana_tras_0_1_s": sum(f[1] is None for f in tras_umbral),
            "rechazadas_en_ventana_tras_0_1_s": sum(f[1] == "RELOJ_VENCIDO" for f in tras_umbral),
            "aceptadas_tras_recuperar": sum(f[1] is None for f in despues), "muestras_tras_recuperar": len(despues),
            "ok": (len(tras_umbral) > 0 and all(f[1] == "RELOJ_VENCIDO" for f in tras_umbral)
                   and len(despues) > 0 and all(f[1] is None for f in despues))}


def barrido_aleatorio(n=5000, semilla=7):
    rng = np.random.default_rng(semilla)
    malos, movimientos, estados = [], 0, {}
    for _ in range(n):
        cerca = rng.random() < 0.6          # 60 %: alrededor de los umbrales; 40 %: referencias arbitrarias
        ahora = T_DATOS + (rng.uniform(-0.04, 0.3) if cerca else rng.uniform(-12.0, 1.0))
        edad1 = rng.uniform(0, 0.15) if cerca else rng.uniform(0, 1.0)
        if rng.random() < 0.8:              # segunda lectura: el lector avanza un poco o se detiene
            ahora2, edad2 = ahora + rng.uniform(0, 0.01), edad1 + rng.uniform(0, 0.05)
        else:
            ahora2, edad2 = T_DATOS + rng.uniform(-12.0, 1.0), rng.uniform(0, 1.0)
        t_odom = T_DATOS + rng.uniform(-0.08, 0.03)
        v, w, estado, fila, _ = ciclo(LectorFalso((ahora, edad1), (ahora2, edad2)), T_DATOS, t_odom)
        estados[estado] = estados.get(estado, 0) + 1
        if v > 0 or abs(w) > 0:
            movimientos += 1
            # el comando publicado debe cumplir los criterios en la lectura hecha justo antes de publicar
            e_scan, e_odom = (ahora2 - T_DATOS) * 1e3, (ahora2 - t_odom) * 1e3
            if not (edad2 <= N.RELOJ_MAX_S and N.EDAD_MIN_MS <= e_scan <= N.EDAD_MAX_SCAN_MS
                    and N.EDAD_MIN_MS <= e_odom <= N.EDAD_MAX_ODOM_MS and edad1 <= N.RELOJ_MAX_S):
                malos.append({"ahora": ahora, "ahora2": ahora2, "edad1": edad1, "edad2": edad2, "t_odom": t_odom})
    return {"combinaciones": n, "con_movimiento": movimientos, "estados": estados, "violaciones": malos[:5],
            "n_violaciones": len(malos), "ok": not malos and movimientos > 0}


def es_cero(nodo):
    return isinstance(nodo, ast.Constant) and nodo.value == 0


def rutas_de_publicacion():
    """Lista todas las llamadas que publican Twist y comprueba que solo una puede llevar movimiento."""
    fuente = Path(N.__file__).read_text(encoding="utf-8")
    arbol = ast.parse(fuente)
    sitios = []
    for fn in [f for f in ast.walk(arbol) if isinstance(f, ast.FunctionDef)]:
        for c in ast.walk(fn):
            if isinstance(c, ast.Call) and isinstance(c.func, ast.Attribute):
                nombre = ast.unparse(c.func)
                if nombre in ("self.comando", "self.pub.publish"):
                    cero = (nombre == "self.comando" and len(c.args) == 2 and all(es_cero(a) for a in c.args)) or \
                           (nombre == "self.pub.publish" and ast.unparse(c.args[0]) == "Twist()")
                    sitios.append({"funcion": fn.name, "linea": c.lineno, "llamada": ast.unparse(c), "siempre_cero": cero})
    # comando() publica lo que recibe: se excluye su propio pub.publish(cmd), que es el mecanismo, no una ruta
    rutas = [s for s in sitios if not (s["funcion"] == "comando" and s["llamada"] == "self.pub.publish(cmd)")]
    con_mov = [s for s in rutas if not s["siempre_cero"]]
    lineas_cb = fuente.splitlines()
    ok = False
    if len(con_mov) == 1 and con_mov[0]["funcion"] == "cb_scan":
        lin = con_mov[0]["linea"]
        frescuras = [i + 1 for i, t in enumerate(lineas_cb) if "self.frescura(" in t and "def " not in t]
        previas = [l for l in frescuras if l < lin]
        segunda = max(previas) if len(previas) >= 2 else None
        tramo = "\n".join(lineas_cb[segunda - 1: lin - 1]) if segunda else ""
        ok = segunda is not None and "if motivo is not None:" in tramo and "return" in tramo
    # parar_por publica comando(0.0, 0.0): se comprueba que todas las rutas restantes son cero literal
    return {"llamadas": rutas, "rutas_con_movimiento": con_mov, "ok": ok}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--salida", default=str(RAIZ / "evidencias" / "validacion_frescura.json"))
    a = ap.parse_args()
    r = {"constantes": {"RELOJ_MAX_S": N.RELOJ_MAX_S, "EDAD_MIN_MS": N.EDAD_MIN_MS, "EDAD_MAX_SCAN_MS": N.EDAD_MAX_SCAN_MS,
                        "EDAD_MAX_ODOM_MS": N.EDAD_MAX_ODOM_MS, "CICLO_MAX_S": N.CICLO_MAX_S},
         "casos_dirigidos": casos_dirigidos(), "falla_reloj_congelado": falla_reloj_congelado(),
         "barrido_aleatorio": barrido_aleatorio(), "rutas_de_publicacion": rutas_de_publicacion()}
    r["todos_ok"] = (all(c["ok"] for c in r["casos_dirigidos"]) and r["falla_reloj_congelado"]["ok"]
                     and r["barrido_aleatorio"]["ok"] and r["rutas_de_publicacion"]["ok"])
    for c in r["casos_dirigidos"]:
        print("OK  " if c["ok"] else "FALLA", f"{c['caso']:<48} v={c['v']:.2f} {c['estado']}")
    print("reloj_congelado:", {k: v for k, v in r["falla_reloj_congelado"].items()})
    print("barrido:", {k: v for k, v in r["barrido_aleatorio"].items() if k != "violaciones"})
    print("rutas:", [(s["funcion"], s["linea"], s["llamada"], s["siempre_cero"]) for s in r["rutas_de_publicacion"]["llamadas"]],
          "ok", r["rutas_de_publicacion"]["ok"])
    Path(a.salida).parent.mkdir(parents=True, exist_ok=True)
    Path(a.salida).write_text(json.dumps(r, indent=1, ensure_ascii=False, default=float), encoding="utf-8")
    print("TODOS_OK" if r["todos_ok"] else "HAY_FALLAS", "->", a.salida)
    sys.exit(0 if r["todos_ok"] else 1)


if __name__ == "__main__":
    main()
