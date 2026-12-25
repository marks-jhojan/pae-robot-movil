#!/usr/bin/env python3
"""Guardián de comandos (proceso independiente del nodo de IA).

Reenvía /cmd_vel_ia -> /cmd_vel. Si /cmd_vel_ia deja de llegar durante 0.5 s de reloj real (nodo de IA caído,
bloqueado o desconectado), publica v = w = 0 en /cmd_vel a 20 Hz hasta que vuelvan los comandos. Es necesario
porque el plugin gazebo_ros_diff_drive mantiene indefinidamente el último comando recibido.
El vigilante es un hilo con reloj monotónico: no depende de /clock ni de nuevos mensajes.
Uso: python3 guardian_cmd_vel.py [--registro guardian.csv]
"""
import argparse
import csv
import threading
import time

import rclpy
from geometry_msgs.msg import Twist
from rclpy.node import Node

LIMITE_S = 0.5


class Guardian(Node):
    def __init__(self, registro):
        super().__init__("guardian_cmd_vel")
        self.pub = self.create_publisher(Twist, "/cmd_vel", 10)
        self.create_subscription(Twist, "/cmd_vel_ia", self.cb, 10)
        self.ultimo, self.en_parada, self.activo = None, False, True
        self.lock = threading.Lock()
        self.f = open(registro, "w", newline="", encoding="utf-8") if registro else None
        self.w = csv.writer(self.f) if self.f else None
        if self.w:
            self.w.writerow(["t_wall", "evento", "sin_comando_s"])
        threading.Thread(target=self.vigilar, daemon=True).start()

    def evento(self, nombre, retraso=""):
        if self.w:
            with self.lock:
                self.w.writerow([round(time.time(), 4), nombre, retraso]); self.f.flush()

    def cb(self, m):
        self.pub.publish(m)
        self.ultimo = time.monotonic()
        if self.en_parada:
            self.en_parada = False
            self.evento("REANUDA")

    def vigilar(self):
        while self.activo:
            time.sleep(0.05)
            if self.ultimo is None:
                continue
            retraso = time.monotonic() - self.ultimo
            if retraso > LIMITE_S:
                try:
                    self.pub.publish(Twist())
                except Exception:
                    return
                if not self.en_parada:
                    self.en_parada = True
                    self.evento("PARADA_GUARDIAN", round(retraso, 3))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--registro", default=None)
    a, _ = ap.parse_known_args()
    rclpy.init()
    g = Guardian(a.registro)
    try:
        rclpy.spin(g)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    except Exception:
        if rclpy.ok():
            raise
    finally:
        g.activo = False
        try:
            g.pub.publish(Twist())
        except Exception:
            pass
        if g.f:
            g.f.close()


if __name__ == "__main__":
    main()
