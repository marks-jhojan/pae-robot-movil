#!/usr/bin/env python3
"""Pruebas de comun.separacion_contorno (analítica) y contraste con la versión muestreada a 1 mm.
Valor negativo = penetración de la unión chasis + ruedas (traslación mínima que deja de solapar ese objeto).
Incluye los contraejemplos de contención de la auditoría (ronda 3) y una verificación independiente de la
penetración de la unión (factibilidad del vector y minimalidad muestreada).
Uso: python3 herramientas/pruebas_geometria.py [carpeta_experimentos_para_contraste]
  -> evidencias/validacion_geometria.json (o la ruta de la variable PAE_SALIDA_GEOMETRIA)"""
import glob
import json
import math
import os
import sys
from pathlib import Path

import numpy as np

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "nodos"))
import comun as C  # noqa: E402

casos = []
def caso(nombre, obtenido, esperado, tol=1e-9):
    ok = abs(obtenido - esperado) <= tol
    casos.append({"caso": nombre, "obtenido_m": round(obtenido, 9), "esperado_m": esperado, "ok": ok})
    print(("OK   " if ok else "FALLA"), nombre, round(obtenido, 6), "esperado", esperado)

# Cilindro obs_c0 (r = 0.15). Robot en el origen mirando +x: frente del chasis en x = 0.07
caso("separacion frente cilindro", C.separacion_contorno(0, 0, 0, {"obs_c0": (0.30, 0.0)})[0], 0.08)
caso("contacto frente cilindro", C.separacion_contorno(0, 0, 0, {"obs_c0": (0.22, 0.0)})[0], 0.0)
caso("solape 2 cm frente cilindro", C.separacion_contorno(0, 0, 0, {"obs_c0": (0.20, 0.0)})[0], -0.02)
# Lateral: rueda izquierda en y = 0.10 (x ∈ [-0.035, 0.035]); el chasis llega a y = 0.08
caso("separacion rueda izq cilindro", C.separacion_contorno(0, 0, 0, {"obs_c0": (0.0, 0.30)})[0], 0.05)
caso("robot girado 90°: rueda der frente a +x", C.separacion_contorno(0, 0, math.pi / 2, {"obs_c0": (0.30, 0.0)})[0], 0.05)
# Esquina trasera (-0.15, 0.08): cilindro en la diagonal
cx, cy = -0.15 - 0.1 / math.sqrt(2) - 0.15 / math.sqrt(2), 0.08 + 0.1 / math.sqrt(2) + 0.15 / math.sqrt(2)
caso("separacion esquina trasera cilindro", C.separacion_contorno(0, 0, 0, {"obs_c0": (cx, cy)})[0], 0.10, 1e-9)
# Caja obs_b0 (lado 0.30, alineada a los ejes)
caso("separacion frente caja", C.separacion_contorno(0, 0, 0, {"obs_b0": (0.07 + 0.05 + 0.15, 0.0)})[0], 0.05)
caso("contacto frente caja", C.separacion_contorno(0, 0, 0, {"obs_b0": (0.07 + 0.15, 0.0)})[0], 0.0)
caso("solape 3 cm frente caja", C.separacion_contorno(0, 0, 0, {"obs_b0": (0.07 + 0.15 - 0.03, 0.0)})[0], -0.03)
caso("caja con robot girado 45°", C.separacion_contorno(0, 0, math.pi / 4, {"obs_b0": (1.0, 0.0)})[0],
     1.0 - 0.15 - max(0.07 * math.cos(math.pi / 4) + 0.08 * math.sin(math.pi / 4), 0.035 * math.cos(math.pi / 4) + 0.10 * math.sin(math.pi / 4)), 1e-9)
# Paredes (cara interior en ±2.95)
caso("separacion pared este", C.separacion_contorno(2.80, 0, 0, {})[0], 0.08)
caso("solape pared este", C.separacion_contorno(2.90, 0, 0, {})[0], -0.02)

# --- Contención (auditoría ronda 3): la penetración es la traslación MÍNIMA que separa, no la longitud del solape
cuad = lambda h: np.array([[-h, -h], [h, -h], [h, h], [-h, h]])
caso("contencion: cuadrado 0,2 m dentro de cuadrado 1 m", C._sep_poligonos(cuad(0.1), cuad(0.5)), -0.60)
caso("contencion: cuadrado 1 m alrededor de cuadrado 0,2 m", C._sep_poligonos(cuad(0.5), cuad(0.1)), -0.60)
caso("contencion: robot en el origen dentro de la caja obs_b0", C.separacion_contorno(0, 0, 0, {"obs_b0": (0, 0)})[0], -0.22)
# Robot dentro del cilindro obs_c2 (r = 0,20): sale hacia -x cuando el frente del chasis (x = 0,07) queda a 0,20 m
caso("contencion: robot dentro del cilindro obs_c2", C.separacion_contorno(0, 0, 0, {"obs_c2": (0, 0)})[0], -0.27)


# --- Verificación independiente de la penetración de la UNIÓN (chasis + ruedas)
# Para cada solape: (1) factible: el robot trasladado por el vector devuelto ya no solapa ese objeto;
# (2) mínima: ninguna traslación de norma |v| - 0,5 mm (720 direcciones, y a |v|/2) lo libera.
# El solape se comprueba componente a componente, sin usar el cálculo de la unión.
def solapa(x, y, yaw, nombre, pos):
    tipo, d = [(t, dd) for n, t, dd in C.OBSTACULOS if n == nombre][0]
    polis = C._poligonos(x, y, yaw)
    if tipo == "cil":
        return min(C._sep_poligono_circulo(p, np.array(pos), d) for p in polis) < -1e-10
    h = d / 2
    caja = np.array([[pos[0] - h, pos[1] - h], [pos[0] + h, pos[1] - h], [pos[0] + h, pos[1] + h], [pos[0] - h, pos[1] + h]])
    return min(C._sep_poligonos(p, caja) for p in polis) < -1e-10


def verificar_union(x, y, yaw, nombre, pos):
    sep, _, v = C.separacion_contorno(x, y, yaw, {nombre: pos}, con_vector=True)
    if sep >= 0:
        return None
    n = float(np.hypot(*v))
    factible = not solapa(x + v[0], y + v[1], yaw, nombre, pos)
    angs = np.linspace(0, 2 * np.pi, 720, endpoint=False)
    minima = all(solapa(x + rr * math.cos(a), y + rr * math.sin(a), yaw, nombre, pos)
                 for rr in (max(n - 5e-4, 0), 0.5 * n) for a in angs)
    return {"x": round(x, 4), "y": round(y, 4), "yaw": round(yaw, 4), "objeto": nombre, "pos": [round(p, 4) for p in pos],
            "penetracion_m": round(n, 6), "factible": factible, "minima_muestreada": minima}


rng = np.random.default_rng(11)
union = []
for nombre in ("obs_b0", "obs_b1", "obs_c2", "obs_c3"):
    while sum(u["objeto"] == nombre for u in union) < 10:
        r = verificar_union(float(rng.uniform(-0.25, 0.25)), float(rng.uniform(-0.25, 0.25)), float(rng.uniform(-math.pi, math.pi)), nombre, (0.0, 0.0))
        if r is not None:
            union.append(r)
for nombre, pos in (("obs_b0", (0.0, 0.0)), ("obs_c2", (0.0, 0.0))):
    union.append(verificar_union(0.0, 0.0, 0.0, nombre, pos))
union_ok = all(u["factible"] and u["minima_muestreada"] for u in union)
print("UNION", len(union), "casos con solape; factibles y mínimos:", union_ok,
      "penetración [m] min/max", min(u["penetracion_m"] for u in union), max(u["penetracion_m"] for u in union))

# Contraste con la versión muestreada (paso 1 mm) sobre los registros de una campaña
contraste = None
if len(sys.argv) > 1:
    import pandas as pd
    difs = []
    for fr in sorted(glob.glob(str(Path(sys.argv[1]) / "e*_resumen.json"))):
        r = json.load(open(fr)); ev = {e["evento"]: e for e in r["eventos"]}
        v = pd.read_csv(fr[:-13] + "_verdad.csv")
        obs = dict(ev["inicio"]["obstaculos"]); ap = ev.get("aparece_obstaculo")
        for t, x, y, yaw in v[["t_sim", "x", "y", "yaw"]].values[::5]:
            o = dict(obs)
            if ap and t >= ap["t_sim"]:
                o["obs_b0"] = tuple(ap["pos"])
            difs.append(C.separacion_contorno(x, y, yaw, o)[0] - C.separacion_contorno_muestreada(x, y, yaw, o))
    difs = np.array(difs)
    contraste = {"muestras": int(len(difs)), "dif_max_mm": float(np.abs(difs).max() * 1e3),
                 "dif_media_mm": float(difs.mean() * 1e3), "nota": "diferencia = analítica - muestreada (paso 1 mm), sobre 1 de cada 5 muestras de verdad"}
    print("CONTRASTE", contraste, "min(dif)*1e3 =", round(float(difs.min() * 1e3), 4))
salida = Path(os.environ.get("PAE_SALIDA_GEOMETRIA", RAIZ / "evidencias" / "validacion_geometria.json"))
todos = all(c["ok"] for c in casos) and union_ok
salida.write_text(json.dumps({"significado_negativo": "penetración de la unión chasis + ruedas: norma de la traslación mínima "
                              "del robot que deja de solapar ese objeto (cada objeto por separado)",
                              "casos": casos, "union_chasis_ruedas": {"casos": union, "todos_ok": union_ok},
                              "todos_ok": todos, "contraste_muestreada": contraste}, indent=1), encoding="utf-8")
print("TODOS_OK" if todos else "HAY_FALLAS", "->", salida)
