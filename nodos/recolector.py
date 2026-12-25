#!/usr/bin/env python3
"""Nodo recolector: ejecuta episodios con el controlador experto y registra el dataset.

Por cada mensaje /scan (10 Hz, tiempo simulado) guarda una fila con: características X,
comando del experto (v, w) = objetivo de la regresión, y la etiqueta de obstáculo obtenida
de la geometría real de Gazebo = objetivo del SVM.
Para cubrir estados fuera de la trayectoria nominal se ejecutan, de forma ocasional,
perturbaciones breves del giro; la etiqueta registrada siempre es la del experto limpio.

Modos:
- experto: el robot ejecuta el comando del experto (con perturbaciones ocasionales).
- aleatorio: el robot ejecuta una marcha aleatoria por tramos (más estados cerca de obstáculos);
  se registran igualmente el comando que daría el experto y la clase real. El episodio se corta
  si la distancia real baja de 0,16 m para no registrar contactos.

Uso: python3 recolector.py --semilla 1 --episodios 10 --salida datos/crudo/ep_s1.csv --max-wall 95 [--modo aleatorio]
"""
import argparse
import csv
import math
import time
from pathlib import Path

import numpy as np
import rclpy
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.parameter import Parameter
from sensor_msgs.msg import LaserScan

import comun as C
from escena_ros import Escena

CAMPOS = (["episodio", "t_sim", "x", "y", "yaw", "gx", "gy", "e_rumbo"] + C.COLS_REG
          + ["v", "w", "v_ejec", "w_ejec", "clase", "d_min_real", "perturbado", "modo"])


class Recolector(Node):
    def __init__(self):
        super().__init__("recolector", parameter_overrides=[Parameter("use_sim_time", value=True)])
        self.pub = self.create_publisher(Twist, "/cmd_vel", 10)
        self.create_subscription(Odometry, "/odom", self.cb_odom, 20)
        self.create_subscription(LaserScan, "/scan", self.cb_scan, 10)
        self.pose = None
        self.scan = None

    def cb_odom(self, m):
        q = m.pose.pose.orientation
        yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
        self.pose = (m.pose.pose.position.x, m.pose.pose.position.y, yaw)

    def cb_scan(self, m):
        self.scan = m

    def t(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def parar(self):
        self.pub.publish(Twist())


def esperar_sim(nodo, seg):
    t0 = nodo.t()
    while rclpy.ok() and nodo.t() - t0 < seg:
        rclpy.spin_once(nodo, timeout_sec=0.05)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--semilla", type=int, required=True)
    ap.add_argument("--episodios", type=int, default=10)
    ap.add_argument("--salida", required=True)
    ap.add_argument("--max-wall", type=float, default=95.0, help="límite de tiempo real [s]")
    ap.add_argument("--t-max", type=float, default=80.0, help="duración máxima del episodio [s sim]")
    ap.add_argument("--modo", choices=["experto", "aleatorio"], default="experto")
    a = ap.parse_args()

    rng = np.random.default_rng(a.semilla)
    rclpy.init()
    n = Recolector()
    esc = Escena(n)
    salida = Path(a.salida)
    salida.parent.mkdir(parents=True, exist_ok=True)
    resumen = []
    t_wall0 = time.monotonic()
    with open(salida, "w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        wr.writerow(CAMPOS)
        for k in range(a.episodios):
            if time.monotonic() - t_wall0 > a.max_wall - 12:
                break
            ep = a.semilla * 1000 + k
            inicio, meta, obs = C.generar_escena(rng)
            n.parar()
            esc.aplicar(inicio, obs)
            esperar_sim(n, 1.0)
            n.scan = None
            t0, ultimo_scan, fin = n.t(), None, "timeout"
            ref_pos, ref_t = (inicio[0], inicio[1]), t0
            pert_hasta, pert_w, filas = -1.0, 0.0, []
            tramo_hasta, tramo = -1.0, (0.0, 0.0)
            while rclpy.ok():
                rclpy.spin_once(n, timeout_sec=0.05)
                if time.monotonic() - t_wall0 > a.max_wall:
                    fin = "corte_wall"
                    break
                s = n.scan
                if s is None or n.pose is None or s is ultimo_scan:
                    continue
                ultimo_scan = s
                ts = s.header.stamp.sec + s.header.stamp.nanosec * 1e-9 - t0
                x, y, yaw = n.pose
                r = C.limpiar_scan(s.ranges, s.range_max)
                ang = C.angulos_scan(len(r), s.angle_min, s.angle_increment)
                d, e, fm = C.caracteristicas_meta(x, y, yaw, *meta)
                sec = C.sectores(r, ang)
                v, w = C.experto(r, ang, d, e)
                pts = C.puntos_cercanos(x, y, yaw, obs)
                clase = C.etiqueta_real(pts)
                dmin = min(p[0] for p in pts)
                # Perturbación ocasional (exploración de estados)
                if ts > pert_hasta and rng.random() < 0.02 and d > 0.5:
                    pert_hasta, pert_w = ts + rng.uniform(0.5, 1.5), rng.uniform(-1.2, 1.2)
                pert = ts <= pert_hasta
                ve, we = (v, float(np.clip(w + pert_w, -C.W_MAX, C.W_MAX))) if pert else (v, w)
                if a.modo == "aleatorio":
                    if ts > tramo_hasta:
                        tramo_hasta = ts + rng.uniform(0.8, 2.0)
                        tramo = (rng.uniform(0.05, C.V_MAX), rng.uniform(-1.2, 1.2))
                    ve, we, pert = tramo[0], tramo[1], True
                cmd = Twist()
                cmd.linear.x, cmd.angular.z = ve, we
                n.pub.publish(cmd)
                filas.append([ep, round(ts, 3), x, y, yaw, *meta, e, *fm, *sec, v, w, ve, we, clase, dmin, int(pert), a.modo])
                if d < C.TOL_META:
                    fin = "meta"
                    break
                if a.modo == "aleatorio" and dmin < 0.16:
                    fin = "proximidad"
                    break
                if dmin < C.RADIO_ROBOT - 0.01:
                    fin = "colision"
                    break
                if ts - ref_t > 15.0:
                    if math.hypot(x - ref_pos[0], y - ref_pos[1]) < 0.10:
                        fin = "atascado"
                        break
                    ref_pos, ref_t = (x, y), ts
                if ts > a.t_max:
                    break
            n.parar()
            if fin != "corte_wall":
                wr.writerows(filas)
                f.flush()
                resumen.append((ep, fin, len(filas), round(filas[-1][1], 1) if filas else 0))
                print(f"EPISODIO {ep} fin={fin} filas={len(filas)} t_sim={resumen[-1][3]}", flush=True)
            else:
                break
    n.parar()
    print("RESUMEN", resumen, flush=True)
    n.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
    main()
