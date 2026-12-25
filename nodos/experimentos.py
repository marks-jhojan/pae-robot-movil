#!/usr/bin/env python3
"""Arnés de experimentos en Gazebo: prepara el escenario, envía la meta a nodo_navegacion_ia y registra la
verdad del simulador a 50 Hz (tiempo simulado y real): pose y velocidad medidas (/odom), clase real,
distancia centro-superficie, SEPARACIÓN REAL DEL CONTORNO del robot (comun.separacion_contorno) y CONTACTOS
FÍSICOS reportados por los sensores de contacto de Gazebo (/contacto/{chasis,rueda_izq,rueda_der}; se ignora
ground_plane).

Escenarios
  1 sin_obstaculo      : de (-2, 0) a (2, 0) sin obstáculos.
  2 obstaculo_frontal  : cilindro r = 0.20 m en el centro de la ruta.
  3 obstaculo_aparece  : al pasar x > -0.6 m aparece una caja de 0.30 m con su centro 0.55 m delante del robot.
                         Se registran los instantes inmediatamente antes y después de la llamada al servicio.
  4 cambio_trayectoria : a los 7 s la meta cambia de (2, -1.5) a (0.5, 2.2); cilindro junto a la nueva ruta.
  5 falla              : ruta libre de (-2, 0) a (2, 0) con una falla a los 6 s (reloj real) de enviada la meta:
                         excepcion | bloqueo | sin_scan (inyectadas en el nodo con --inyectar-falla) o
                         pausa_fisica (el arnés pausa Gazebo 3 s con /pause_physics: se detienen /clock y /scan) o
                         caida_nodo (el arnés mata el proceso del nodo de IA con SIGKILL; PID en la variable NODO_PID) o
                         bloqueo_obstaculo (bloqueo de 3 s en el nodo y, 1 s después de iniciado, aparece una caja 0.55 m
                         delante del robot: al recuperarse no debe salir un comando calculado con datos previos) o
                         reloj_congelado (el lector de /clock del nodo deja de actualizarse 3 s mientras la simulación y
                         los mensajes continúan: el nodo debe publicar cero hasta recuperar una referencia válida).
Parada completa: |v_odom| < 0.01 m/s Y |w_odom| < 0.01 rad/s durante 10 muestras seguidas (0.2 s a 50 Hz).
Resultado: meta | colision (contacto físico) | detenido (E5: parada completa tras la falla) | timeout.
Uso: python3 experimentos.py --escenario 3 --rep 0 --salida evidencias/campana_v7/experimentos [--falla excepcion]
"""
import argparse
import csv
import json
import math
import os
import signal
import time
from pathlib import Path

import numpy as np
import rclpy
from gazebo_msgs.msg import ContactsState
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.parameter import Parameter
from std_msgs.msg import String
from std_srvs.srv import Empty

import comun as C
from escena_ros import Escena

ESCENARIOS = {
    1: dict(nombre="sin_obstaculo", inicio=(-2.0, 0.0, 0.0), meta=(2.0, 0.0), obs={}),
    2: dict(nombre="obstaculo_frontal", inicio=(-2.0, 0.0, 0.0), meta=(2.0, 0.0), obs={"obs_c2": (0.0, 0.0)}),
    3: dict(nombre="obstaculo_aparece", inicio=(-2.0, 0.0, 0.0), meta=(2.0, 0.0), obs={}),
    4: dict(nombre="cambio_trayectoria", inicio=(-2.0, -1.5, 0.0), meta=(2.0, -1.5), obs={"obs_c0": (0.0, 0.6)},
            meta2=(0.5, 2.2), t_cambio=7.0),
    5: dict(nombre="falla", inicio=(-2.0, 0.0, 0.0), meta=(2.0, 0.0), obs={}, t_falla=6.0),
}
SENSORES = ["chasis", "rueda_izq", "rueda_der"]


def nombre_corrida(escenario, rep, falla=None):
    n = ESCENARIOS[escenario]["nombre"] + (f"_{falla}" if escenario == 5 and falla else "")
    return f"e{escenario}_{n}_r{rep}"


class Monitor(Node):
    def __init__(self):
        super().__init__("monitor_experimento", parameter_overrides=[Parameter("use_sim_time", value=True)])
        self.pub_meta = self.create_publisher(PoseStamped, "/meta", 10)
        self.create_subscription(Odometry, "/odom", self.cb_odom, 50)
        self.create_subscription(String, "/navegacion/estado", self.cb_estado, 20)
        for s in SENSORES:
            self.create_subscription(ContactsState, f"/contacto/{s}", self.cb_contacto(s), 50)
        self.pause = self.create_client(Empty, "/pause_physics")
        self.unpause = self.create_client(Empty, "/unpause_physics")
        self.pose, self.vel, self.estado, self.contactos = None, (0.0, 0.0), None, []

    def cb_odom(self, m):
        q = m.pose.pose.orientation
        self.pose = (m.pose.pose.position.x, m.pose.pose.position.y,
                     math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z)))
        self.vel = (m.twist.twist.linear.x, m.twist.twist.angular.z)

    def cb_estado(self, m):
        self.estado = json.loads(m.data)

    def cb_contacto(self, sensor):
        def f(m):
            for st in m.states:
                otro = st.collision2_name if st.collision1_name.startswith("robot") else st.collision1_name
                if "ground_plane" not in otro:
                    self.contactos.append((self.t(), time.time(), sensor, otro.split("::")[0]))
        return f

    def t(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def enviar_meta(self, gx, gy):
        p = PoseStamped()
        p.header.frame_id = "odom"
        p.header.stamp = self.get_clock().now().to_msg()
        p.pose.position.x, p.pose.position.y = float(gx), float(gy)
        p.pose.orientation.w = 1.0
        for _ in range(3):
            self.pub_meta.publish(p)

    def llamar(self, cli):
        fut = cli.call_async(Empty.Request())
        t0 = time.monotonic()
        while not fut.done() and time.monotonic() - t0 < 5.0:
            time.sleep(0.005)  # el arnés no hace spin durante la pausa: la respuesta llega por el hilo del executor
        return fut.done()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--escenario", type=int, required=True)
    ap.add_argument("--rep", type=int, default=0)
    ap.add_argument("--salida", default="evidencias/campana_v7/experimentos")
    ap.add_argument("--falla", choices=["excepcion", "bloqueo", "sin_scan", "pausa_fisica", "caida_nodo", "bloqueo_obstaculo", "reloj_congelado"], default=None)
    ap.add_argument("--t-max", type=float, default=None)
    a = ap.parse_args()
    E = ESCENARIOS[a.escenario]
    t_max = a.t_max or ((45.0 if a.falla == "bloqueo_obstaculo" else 30.0) if a.escenario == 5 else 60.0)
    rng = np.random.default_rng(100 * a.escenario + a.rep)
    jit = lambda: float(rng.uniform(-0.08, 0.08))  # pequeña variación entre repeticiones
    inicio = (E["inicio"][0] + jit(), E["inicio"][1] + jit(), E["inicio"][2] + jit())
    obs = {k: (v[0] + jit(), v[1] + jit()) for k, v in E["obs"].items()}
    meta = E["meta"]
    base = Path(a.salida) / nombre_corrida(a.escenario, a.rep, a.falla)
    base.parent.mkdir(parents=True, exist_ok=True)

    rclpy.init()
    n = Monitor()
    from rclpy.executors import SingleThreadedExecutor
    import threading
    ex = SingleThreadedExecutor(); ex.add_node(n)
    threading.Thread(target=ex.spin, daemon=True).start()   # callbacks en segundo plano; el bucle solo muestrea
    esc = Escena(n, ejecutor=ex)
    esc.aplicar(inicio, obs)
    t_esp = time.monotonic()
    while n.pose is None or n.t() == 0.0:
        time.sleep(0.05)
    t1 = n.t()
    while n.t() - t1 < 1.0:
        time.sleep(0.02)
    # Esperar a que nodo_navegacion_ia esté suscrito a /meta (descubrimiento DDS); si no, la meta se pierde
    while n.pub_meta.get_subscription_count() == 0:
        time.sleep(0.1)
        if time.monotonic() - t_esp > 20.0:
            raise SystemExit("nodo_navegacion_ia no está suscrito a /meta")
    n.contactos.clear()
    t0, w0 = n.t(), time.time()
    n.enviar_meta(*meta)
    t_ult_meta, w_ult_meta = t0, time.monotonic()
    eventos = [{"evento": "inicio", "t_sim": t0, "t_wall": w0, "meta": meta, "inicio": inicio, "obstaculos": dict(obs),
                "falla": a.falla}]
    filas, resultado, aparecio, cambio, fallo_hecho = [], "timeout", False, False, False
    obstaculo_en_bloqueo = False
    quietas = 0          # muestras seguidas con parada completa (|v| < 0.01 y |w| < 0.01)
    sig = time.monotonic()
    while rclpy.ok():
        sig += 0.02
        time.sleep(max(0.0, sig - time.monotonic()))     # muestreo a 50 Hz de reloj real
        t, tw = n.t(), time.time()
        x, y, yaw = n.pose
        if time.monotonic() - w_ult_meta >= 1.0:          # republicar la meta vigente (robustez ante pérdidas)
            n.enviar_meta(*meta); w_ult_meta = time.monotonic()
        if a.escenario == 3 and not aparecio and x > -0.6:
            ox, oy = x + 0.55 * math.cos(yaw), y + 0.55 * math.sin(yaw)
            ta_sim, ta_wall = n.t(), time.time()
            esc.mover("obs_b0", ox, oy, z=0.25)
            obs["obs_b0"] = (ox, oy)
            aparecio = True
            eventos.append({"evento": "aparece_obstaculo", "t_sim_antes": ta_sim, "t_sim": n.t(), "t_wall_antes": ta_wall,
                            "t_wall": time.time(), "pos": (ox, oy), "robot": (x, y, yaw)})
        if a.escenario == 4 and not cambio and t - t0 >= E["t_cambio"]:
            meta = E["meta2"]
            n.enviar_meta(*meta); w_ult_meta = time.monotonic()
            cambio = True
            eventos.append({"evento": "cambio_meta", "t_sim": n.t(), "t_wall": time.time(), "meta": meta, "robot": (x, y, yaw)})
        if a.escenario == 5 and not fallo_hecho and tw - w0 >= E["t_falla"]:
            fallo_hecho = True
            ev = {"evento": "falla", "tipo": a.falla, "t_sim": t, "t_wall": tw, "robot": (x, y, yaw), "v_odom": n.vel[0]}
            if a.falla == "pausa_fisica":
                ok = n.llamar(n.pause)
                time.sleep(3.0)
                ev.update({"pausa_ok": ok, "t_wall_reanuda": time.time(), "unpause_ok": n.llamar(n.unpause)})
            elif a.falla == "caida_nodo":
                os.kill(int(os.environ["NODO_PID"]), signal.SIGKILL)
                ev["pid_terminado"] = int(os.environ["NODO_PID"])
            elif a.falla == "reloj_congelado":
                ev["t_wall_fin_congelado"] = tw + 3.0   # referencia aproximada (la ventana la fija el nodo)
            eventos.append(ev)
        if a.falla == "bloqueo_obstaculo" and fallo_hecho and not obstaculo_en_bloqueo and tw - w0 >= E["t_falla"] + 1.0:
            ox, oy = x + 0.55 * math.cos(yaw), y + 0.55 * math.sin(yaw)
            ta_sim, ta_wall = n.t(), time.time()
            esc.mover("obs_b0", ox, oy, z=0.25)
            obs["obs_b0"] = (ox, oy)
            obstaculo_en_bloqueo = True
            eventos.append({"evento": "aparece_obstaculo", "t_sim_antes": ta_sim, "t_sim": n.t(), "t_wall_antes": ta_wall,
                            "t_wall": time.time(), "pos": (ox, oy), "robot": (x, y, yaw), "durante_bloqueo": True})
        quietas = quietas + 1 if (abs(n.vel[0]) < 0.01 and abs(n.vel[1]) < 0.01) else 0
        o_act = dict(obs)
        pts = C.puntos_cercanos(x, y, yaw, o_act)
        dmin = min(p[0] for p in pts)
        sep, cerca = C.separacion_contorno(x, y, yaw, o_act)
        filas.append([round(t, 4), round(tw, 4), round(x, 4), round(y, 4), round(yaw, 4), round(n.vel[0], 4), round(n.vel[1], 4),
                      C.etiqueta_real(pts), round(dmin, 4), round(sep, 4), cerca, len(n.contactos), (n.estado or {}).get("estado", "")])
        if n.contactos:
            resultado = "colision"
            break
        if math.hypot(meta[0] - x, meta[1] - y) < C.TOL_META + 0.02 and (not E.get("meta2") or cambio):
            resultado = "meta"
            break
        if a.escenario == 5 and fallo_hecho and a.falla in ("excepcion", "sin_scan", "caida_nodo") and tw - w0 > E["t_falla"] + 4.0:
            resultado = "detenido" if quietas >= 10 else "sigue_moviendose"
            break
        if t - t0 > t_max:
            break
    tf, wf = n.t(), time.time()
    eventos.append({"evento": "fin", "t_sim": tf, "t_wall": wf, "resultado": resultado})
    xy = np.array([[f[2], f[3]] for f in filas])
    resumen = {"escenario": a.escenario, "nombre": nombre_corrida(a.escenario, a.rep, a.falla).rsplit("_r", 1)[0][3:],
               "rep": a.rep, "falla": a.falla, "resultado": resultado,
               "duracion_s": round(tf - t0, 3), "duracion_wall_s": round(wf - w0, 3),
               "rtf": round((tf - t0) / (wf - w0), 4) if wf > w0 else None,
               "longitud_m": round(float(np.sum(np.linalg.norm(np.diff(xy, axis=0), axis=1))), 3),
               "dist_centro_superficie_min_m": round(min(f[8] for f in filas), 4),
               "separacion_contorno_min_m": round(min(f[9] for f in filas), 4),
               "contactos_fisicos": len(n.contactos), "contactos_objetos": sorted({c[3] for c in n.contactos}),
               "eventos": eventos}
    with open(f"{base}_verdad.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["t_sim", "t_wall", "x", "y", "yaw", "v_odom", "w_odom", "clase_real", "dist_centro_superficie",
                    "separacion_contorno", "objeto_cercano", "contactos_acum", "estado_nodo"])
        w.writerows(filas)
    Path(f"{base}_resumen.json").write_text(json.dumps(resumen, indent=1), encoding="utf-8")
    print("RESULTADO", json.dumps({k: v for k, v in resumen.items() if k != "eventos"}), flush=True)
    for i, (nombre, _, _) in enumerate(C.OBSTACULOS):
        esc.mover(nombre, 10 + 2 * i, 10, z=0.25)
    ex.shutdown()
    n.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
