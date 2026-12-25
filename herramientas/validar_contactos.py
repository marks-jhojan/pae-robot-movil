#!/usr/bin/env python3
"""Validación controlada de los sensores de contacto (/contacto/{chasis,rueda_izq,rueda_der}).

Requiere Gazebo en marcha (vm/validar_contactos.sh lo lanza). Aplica el MISMO filtro que el arnés de experimentos
(se ignora ground_plane) y comprueba que cada sensor reporta el objeto externo esperado y solo ese:
  1. control_sin_contacto : cilindro obs_c3 (r = 0.12) a 15 mm de la rueda izquierda -> ningún contacto externo.
  2. rueda_izq            : el cilindro se acerca hasta solapar 5 mm la rueda izquierda (queda a 15 mm del chasis)
                            -> contacto en rueda_izq con obs_c3; ninguno en chasis ni rueda_der.
  3. rueda_der            : lo mismo del lado derecho -> contacto solo en rueda_der.
  4. chasis_pared         : el robot avanza contra la pared este -> contacto en chasis con pared_e.
Salida: evidencias/validacion_contactos.json
"""
import json
import math
import sys
import threading
import time
from pathlib import Path

import rclpy
from gazebo_msgs.msg import ContactsState
from geometry_msgs.msg import Twist
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "nodos"))
import comun as C  # noqa: E402
from escena_ros import Escena  # noqa: E402

SENSORES = ["chasis", "rueda_izq", "rueda_der"]


class Prueba(Node):
    def __init__(self):
        super().__init__("validar_contactos")
        self.pub = self.create_publisher(Twist, "/cmd_vel", 10)
        self.reg = {s: [] for s in SENSORES}
        self.crudo = {s: 0 for s in SENSORES}
        for s in SENSORES:
            self.create_subscription(ContactsState, f"/contacto/{s}", self.cb(s), 50)

    def cb(self, sensor):
        def f(m):
            for st in m.states:
                self.crudo[sensor] += 1
                otro = st.collision2_name if st.collision1_name.startswith("robot") else st.collision1_name
                if "ground_plane" not in otro:              # mismo filtro que nodos/experimentos.py
                    self.reg[sensor].append(otro.split("::")[0])
        return f


def main():
    rclpy.init()
    n = Prueba()
    ex = SingleThreadedExecutor(); ex.add_node(n)
    def girar():
        try:
            ex.spin()
        except Exception:
            pass
    hilo = threading.Thread(target=girar, daemon=True)
    hilo.start()
    esc = Escena(n, ejecutor=ex)
    r = C.OBSTACULOS[[o[0] for o in C.OBSTACULOS].index("obs_c3")][2]   # 0.12 m

    def preparar(rx, ry, ryaw):
        n.pub.publish(Twist())
        esc.aplicar((rx, ry, ryaw), {})
        time.sleep(1.5)

    def medir(nombre, accion, seg):
        for s in SENSORES:
            n.reg[s].clear()
        accion()
        t0 = time.monotonic()
        while time.monotonic() - t0 < seg:
            time.sleep(0.05)
        res = {s: sorted(set(n.reg[s])) for s in SENSORES}
        cnt = {s: len(n.reg[s]) for s in SENSORES}
        print(nombre, res, cnt, flush=True)
        return {"externos": res, "mensajes_externos": cnt}

    resultados = {}
    # 1-2: lado izquierdo (rueda en y = +0.10, chasis en y = +0.08)
    preparar(0.0, 0.0, 0.0)
    resultados["control_sin_contacto"] = medir("control", lambda: esc.mover("obs_c3", 0.0, 0.10 + 0.015 + r, z=0.25), 1.5)
    def acercar(signo):
        for k in range(11):                        # de 15 mm de holgura a 5 mm de solape, en pasos de 2 mm
            esc.mover("obs_c3", 0.0, signo * (0.10 + 0.015 - 0.002 * k + r), z=0.25)
            time.sleep(0.1)
    resultados["rueda_izq"] = medir("rueda_izq", lambda: acercar(+1), 1.5)
    esc.mover("obs_c3", 16, 10, z=0.25)
    # 3: lado derecho
    preparar(0.0, 0.0, 0.0)
    resultados["rueda_der"] = medir("rueda_der", lambda: acercar(-1), 1.5)
    esc.mover("obs_c3", 16, 10, z=0.25)
    # 4: chasis contra la pared este
    preparar(2.55, 1.0, 0.0)
    def avanzar():
        t0 = time.monotonic()
        while time.monotonic() - t0 < 3.0:
            m = Twist(); m.linear.x = 0.2; n.pub.publish(m); time.sleep(0.05)
        n.pub.publish(Twist())
    resultados["chasis_pared"] = medir("chasis_pared", avanzar, 0.5)
    n.pub.publish(Twist())
    esperado = {
        "control_sin_contacto": {"chasis": [], "rueda_izq": [], "rueda_der": []},
        "rueda_izq": {"chasis": [], "rueda_izq": ["obs_c3"], "rueda_der": []},
        "rueda_der": {"chasis": [], "rueda_izq": [], "rueda_der": ["obs_c3"]},
        "chasis_pared": {"chasis": ["pared_e"], "rueda_izq": [], "rueda_der": []},
    }
    for k in resultados:
        resultados[k]["esperado"] = esperado[k]
        resultados[k]["ok"] = resultados[k]["externos"] == esperado[k]
    resultados["mensajes_totales_incluido_suelo"] = n.crudo
    resultados["todos_ok"] = all(resultados[k]["ok"] for k in esperado)
    (RAIZ / "evidencias").mkdir(exist_ok=True)
    (RAIZ / "evidencias" / "validacion_contactos.json").write_text(json.dumps(resultados, indent=1), encoding="utf-8")
    print("TODOS_OK" if resultados["todos_ok"] else "HAY_FALLAS", flush=True)
    rclpy.shutdown()          # detiene el spin del hilo antes de destruir el nodo
    hilo.join(timeout=2.0)


if __name__ == "__main__":
    main()
