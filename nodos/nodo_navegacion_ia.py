#!/usr/bin/env python3
"""Nodo de navegación con IA: integra la regresión (v, w) y el SVM de obstáculos, con capa de seguridad.

Orden de cada ciclo (/scan, 10 Hz):
  0. Frescura (evaluar_frescura): edad del barrido y de la odometría respecto al tiempo simulado ACTUAL, leído de
     /clock por un lector en un hilo propio (el reloj de ROS del nodo se actualiza en el mismo ejecutor y quedaría
     congelado si el ciclo se bloquea). El ciclo no calcula movimiento y publica v = w = 0 si:
       - no hay referencia de /clock (SIN_RELOJ);
       - el lector no recibe /clock desde hace más de RELOJ_MAX_S = 0,1 s de reloj MONOTÓNICO (RELOJ_VENCIDO); /clock
         llega a ~1000 Hz, así que la referencia de un lector detenido no se usa más de 0,1 s;
       - alguna edad es menor que EDAD_MIN_MS = -20 ms (RELOJ_INCOHERENTE): la referencia es anterior a los datos.
         En 31 360 edades registradas en la campaña v6 el mínimo fue -4 ms (asincronía entre el lector y las marcas
         de los sensores); -20 ms deja un margen de 5x y rechaza referencias antiguas (p. ej., -10 000 ms);
       - el barrido tiene más de 250 ms o la odometría más de 60 ms (DATOS_VENCIDOS). Así se descartan también los
         mensajes que quedaron en cola durante un bloqueo.
  1. Lectura del LIDAR y distancias de seguridad (sin ML).
  2. Inferencia protegida: SVR -> (v_reg, w_reg) y SVM -> clase. Una excepción produce FALLO_INFERENCIA y v = w = 0
     (el plugin diferencial mantiene el último comando si no se publica otro).
  3. Regla de decisión según la clase:
       libre             -> (v_reg, w_reg)
       obstaculo_frontal -> v <= 0.06 m/s, w = s * max(|w_reg|, 0.8); el lado s se fija al iniciar el riesgo
                            (signo de w_reg si |w_reg| > 0.2; si no, el lado más despejado) y se mantiene con
                            histéresis hasta 1 s sin riesgo (evita oscilar ante obstáculos simétricos).
       obstaculo_izq/der -> v <= 0.15 m/s y no girar hacia el lado del obstáculo; con el frente libre (> 0.35 m)
                            v >= 0.05 m/s para rebasarlo en paralelo (evita quedarse detenido a su lado).
  4. Seguridad sobre el LIDAR (prioridad máxima, no usa ML):
       frontal: mínimo en +-30° < 0.25 m -> v = 0, solo giro hacia el lado de evasión.
       lateral: mínimo entre 30° y 100° < D_SEG_LADO (0.20 m) -> v <= 0.08 m/s (>= 0.05 m/s si el frente está libre
                a más de 0.35 m) y giro alejándose (0.4 rad/s) si el comando giraba hacia el obstáculo.
       meta a < 0.15 m -> v = w = 0; saturación a los límites del robot.
  5. Segunda comprobación de frescura INMEDIATAMENTE ANTES DE PUBLICAR, con los mismos criterios más la duración del
     ciclo en reloj real (CICLO_VENCIDO si supera 0,2 s). Si falla, se publica v = w = 0 (estado <motivo>_AL_PUBLICAR)
     en lugar del comando calculado. Es la única ruta del nodo que publica un comando distinto de cero.
  6. Publica el comando en /cmd_vel_ia (guardian_cmd_vel lo reenvía a /cmd_vel) y /navegacion/estado; registra en CSV
     el ciclo con las edades del barrido y de la odometría al inicio y al publicar.
Watchdog: hilo de Python independiente del ejecutor de ROS, con reloj monotónico (real): si el ciclo principal no
publica un comando durante 0.5 s (pérdida de /scan, /clock detenido, inferencia bloqueada o ejecutor detenido),
publica v = w = 0 a 20 Hz mientras dure la condición. No depende de /clock ni de que el ejecutor atienda callbacks.
Si el PROCESO muere, este hilo muere con él: por eso el comando pasa por guardian_cmd_vel.py (proceso aparte), que
publica v = w = 0 en /cmd_vel si /cmd_vel_ia deja de llegar 0.5 s (el plugin diferencial no tiene tiempo límite).
Latencia: perf_counter desde la entrada al callback de /scan hasta después de publicar el comando.

Inyección de fallos (solo para pruebas):  --inyectar-falla {excepcion,bloqueo,sin_scan,reloj_congelado} --t-falla S
  (S segundos de reloj real después de recibir la primera meta). reloj_congelado: el lector de /clock deja de
  actualizar su referencia durante 3 s mientras la simulación y los mensajes continúan.
Uso: python3 nodo_navegacion_ia.py --modelos modelos --registro run.csv
"""
import argparse
import csv
import json
import math
import threading
import time
from pathlib import Path

import joblib
import numpy as np
import rclpy
from geometry_msgs.msg import PoseStamped, Twist
from nav_msgs.msg import Odometry
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.qos import qos_profile_sensor_data
from rosgraph_msgs.msg import Clock
from sensor_msgs.msg import LaserScan
from std_msgs.msg import String

import comun as C

D_SEG_FRENTE, D_SEG_LADO = 0.25, 0.20
D_FRENTE_LIBRE, V_REBASE = 0.35, 0.05   # avance mínimo en paralelo junto a un obstáculo lateral
WATCHDOG_S = 0.5
T_LIBERAR_LADO = 1.0
EDAD_MAX_SCAN_MS = 250.0   # barrido a 10 Hz: permite perder un barrido más la latencia
EDAD_MAX_ODOM_MS = 60.0    # odometría a 50 Hz: tres periodos
CICLO_MAX_S = 0.2        # un ciclo que tarda más (reloj real) se considera vencido
RELOJ_MAX_S = 0.10       # el lector de /clock (~1000 Hz) se considera detenido si no recibe nada en 0,1 s (monotónico)
EDAD_MIN_MS = -20.0      # edad mínima admitida (asincronía lector/marcas; mínimo observado en v6: -4 ms)
T_RELOJ_CONGELADO = 3.0  # duración de la falla inyectada reloj_congelado (s, reloj real)
CAMPOS = ["t_sim", "t_wall", "stamp_scan", "x", "y", "yaw", "gx", "gy", "d_meta", "clase_svm", "v_reg", "w_reg",
          "v_cmd", "w_cmd", "estado", "d_frente", "d_lado", "lat_ms", "lat_reg_ms", "lat_svm_ms",
          "edad_scan_ms", "edad_odom_ms", "edad_scan_pub_ms", "edad_odom_pub_ms", "edad_reloj_ms", "edad_reloj_pub_ms"]


def evaluar_frescura(ahora, edad_reloj_s, st_scan, st_odom):
    """Criterio único de frescura (inicio del ciclo y antes de publicar).
    ahora: tiempo simulado de la última /clock recibida (None si aún no hay); edad_reloj_s: segundos de reloj
    monotónico desde que se recibió. Devuelve (motivo o None si los datos son utilizables, edad_scan_ms, edad_odom_ms)."""
    if ahora is None or edad_reloj_s is None:
        return "SIN_RELOJ", float("inf"), float("inf")
    e_scan, e_odom = (ahora - st_scan) * 1e3, (ahora - st_odom) * 1e3
    if not (edad_reloj_s <= RELOJ_MAX_S):          # también rechaza NaN
        return "RELOJ_VENCIDO", e_scan, e_odom
    if not (e_scan >= EDAD_MIN_MS and e_odom >= EDAD_MIN_MS):
        return "RELOJ_INCOHERENTE", e_scan, e_odom
    if not (e_scan <= EDAD_MAX_SCAN_MS and e_odom <= EDAD_MAX_ODOM_MS):
        return "DATOS_VENCIDOS", e_scan, e_odom
    return None, e_scan, e_odom


def stamp_s(st):
    return st.sec + st.nanosec * 1e-9


class RelojSim(Node):
    """Lee /clock en su propio ejecutor (hilo aparte): da el tiempo simulado actual aunque el nodo principal esté
    bloqueado dentro de un callback."""
    def __init__(self):
        super().__init__("reloj_frescura")
        self.ref = None              # (tiempo simulado de la última /clock, time.monotonic() al recibirla)
        self.ventana_congelada = None  # (ini, fin) en reloj monotónico: falla inyectada reloj_congelado
        self.create_subscription(Clock, "/clock", self.cb, qos_profile_sensor_data)
        self.ex = SingleThreadedExecutor()
        self.ex.add_node(self)
        threading.Thread(target=self.girar, daemon=True).start()

    def cb(self, m):
        v = self.ventana_congelada
        if v is not None and v[0] <= time.monotonic() < v[1]:
            return                     # falla inyectada: el lector deja de actualizar su referencia
        self.ref = (stamp_s(m.clock), time.monotonic())   # una sola asignación: lectura consistente desde otro hilo

    def lectura(self):
        """(tiempo simulado de referencia, edad de esa referencia en reloj monotónico [s])."""
        r = self.ref
        return (None, None) if r is None else (r[0], time.monotonic() - r[1])

    def girar(self):
        try:
            self.ex.spin()
        except Exception:
            pass


class NavegacionIA(Node):
    def __init__(self, dir_modelos, registro, falla=None, t_falla=None, topico_cmd="/cmd_vel_ia"):
        super().__init__("nodo_navegacion_ia", parameter_overrides=[Parameter("use_sim_time", value=True)])
        reg = joblib.load(Path(dir_modelos) / "regresion_vw.joblib")
        svm = joblib.load(Path(dir_modelos) / "svm_obstaculos.joblib")
        assert reg["entradas"] == C.COLS_REG and svm["entradas"] == C.COLS_SVM, "entradas del modelo no coinciden"
        self.reg, self.svm = reg["modelo"], svm["modelo"]
        self.get_logger().info(f"Modelos: regresión={reg['nombre']}, SVM={svm['modelo'].named_steps['svm']}")
        self.falla, self.t_falla, self.t_meta_wall, self.bloqueo_hecho = falla, t_falla, None, False
        self.reloj = RelojSim()
        self.pub = self.create_publisher(Twist, topico_cmd, 10)
        self.pub_estado = self.create_publisher(String, "/navegacion/estado", 10)
        self.create_subscription(LaserScan, "/scan", self.cb_scan, 10)
        self.create_subscription(Odometry, "/odom", self.cb_odom, 20)
        self.create_subscription(PoseStamped, "/meta", self.cb_meta, 10)
        self.pose, self.meta = None, None    # pose = (x, y, yaw, stamp_odom)
        self.ultimo_cmd_wall = None          # último comando publicado por el ciclo principal
        self.lado_evasion, self.t_ultimo_riesgo = None, -1e9
        self.lock = threading.Lock()
        self.f = open(registro, "w", newline="", encoding="utf-8")
        self.csv = csv.DictWriter(self.f, fieldnames=CAMPOS)
        self.csv.writeheader()
        z = np.zeros((1, len(C.COLS_REG)))   # calentamiento: la primera predicción de sklearn es más lenta
        self.reg.predict(z); self.svm.predict(z[:, 3:])
        self.activo = True
        threading.Thread(target=self.bucle_watchdog, daemon=True).start()

    # ------------------------------------------------------------------ utilidades
    def t_sim(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def falla_activa(self):
        return (self.falla is not None and self.t_meta_wall is not None
                and time.monotonic() - self.t_meta_wall >= self.t_falla)

    def frescura(self, stamp_scan, stamp_odom):
        ahora, edad_reloj = self.reloj.lectura()
        motivo, e_scan, e_odom = evaluar_frescura(ahora, edad_reloj, stamp_scan, stamp_odom)
        e_reloj = float("inf") if edad_reloj is None else edad_reloj * 1e3
        return motivo, e_scan, e_odom, e_reloj

    def comando(self, v, w):
        cmd = Twist()
        cmd.linear.x, cmd.angular.z = float(v), float(w)
        self.pub.publish(cmd)

    def registrar(self, fila, extra=None):
        fila.setdefault("t_sim", round(self.t_sim(), 4))
        fila.setdefault("t_wall", round(time.time(), 4))
        with self.lock:
            self.csv.writerow(fila)
            self.f.flush()
            info = {"estado": fila["estado"], "v": float(fila["v_cmd"]), "w": float(fila["w_cmd"])}
            info.update(extra or {})
            self.pub_estado.publish(String(data=json.dumps(info)))

    # ------------------------------------------------------------------ callbacks
    def cb_odom(self, m):
        q = m.pose.pose.orientation
        self.pose = (m.pose.pose.position.x, m.pose.pose.position.y,
                     math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z)), stamp_s(m.header.stamp))

    def cb_meta(self, m):
        self.meta = (m.pose.position.x, m.pose.position.y)
        if self.t_meta_wall is None:
            self.t_meta_wall = time.monotonic()
            if self.falla == "reloj_congelado":
                ini = self.t_meta_wall + self.t_falla
                self.reloj.ventana_congelada = (ini, ini + T_RELOJ_CONGELADO)
        self.get_logger().info(f"Meta: {self.meta}")

    def bucle_watchdog(self):
        while self.activo:
            time.sleep(0.05)
            if self.ultimo_cmd_wall is None:
                continue
            retraso = time.monotonic() - self.ultimo_cmd_wall
            if retraso > WATCHDOG_S:
                try:
                    self.comando(0.0, 0.0)
                    self.registrar({"v_cmd": 0.0, "w_cmd": 0.0, "estado": "WATCHDOG_PARADA"}, {"sin_comando_s": round(retraso, 3)})
                except Exception:
                    pass   # contexto cerrándose

    def parar_por(self, estado, base, extra=None):
        self.comando(0.0, 0.0)
        self.ultimo_cmd_wall = time.monotonic()
        base.update({"v_cmd": 0.0, "w_cmd": 0.0, "estado": estado})
        self.registrar(base, extra)

    def cb_scan(self, s):
        t0, w0 = time.perf_counter(), time.monotonic()
        if self.falla_activa() and self.falla == "sin_scan":
            return                                   # simula que /scan dejó de llegar
        if self.pose is None or self.meta is None:
            return
        # 0) frescura al inicio
        x, y, yaw, st_odom = self.pose
        st_scan = stamp_s(s.header.stamp)
        motivo, e_scan, e_odom, e_reloj = self.frescura(st_scan, st_odom)
        base = {"stamp_scan": round(st_scan, 4), "x": round(x, 4), "y": round(y, 4), "yaw": round(yaw, 4),
                "gx": self.meta[0], "gy": self.meta[1], "edad_scan_ms": round(e_scan, 1), "edad_odom_ms": round(e_odom, 1),
                "edad_reloj_ms": round(e_reloj, 1)}
        if motivo is not None:
            self.parar_por(motivo, base)
            return
        # 1) LIDAR y seguridad (sin ML)
        r = C.limpiar_scan(s.ranges, s.range_max)
        ang = C.angulos_scan(len(r), s.angle_min, s.angle_increment)
        d, e, fm = C.caracteristicas_meta(x, y, yaw, *self.meta)
        sec = C.sectores(r, ang)
        d_frente = float(r[np.abs(ang) <= math.radians(30)].min())
        lat = (np.abs(ang) > math.radians(30)) & (np.abs(ang) <= math.radians(100))
        i_lat = int(np.argmin(np.where(lat, r, np.inf)))
        d_lado, lado_cerca = float(r[i_lat]), math.copysign(1.0, float(ang[i_lat]))
        izq_libre = float(np.mean(sec[[1, 2, 3]]))    # s030, s060, s090
        der_libre = float(np.mean(sec[[11, 10, 9]]))  # s330, s300, s270
        base.update({"d_meta": round(d, 4), "d_frente": round(d_frente, 3), "d_lado": round(d_lado, 3)})
        # 2) inferencia protegida
        t1 = t2 = t3 = time.perf_counter()
        try:
            if self.falla_activa() and self.falla == "excepcion":
                raise RuntimeError("falla inyectada en la inferencia")
            if self.falla_activa() and self.falla == "bloqueo" and not self.bloqueo_hecho:
                self.bloqueo_hecho = True
                time.sleep(3.0)                          # simula una inferencia bloqueada 3 s
            xr = np.array([fm + list(sec)])
            t1 = time.perf_counter()
            v_reg, w_reg = self.reg.predict(xr)[0]
            t2 = time.perf_counter()
            clase = str(self.svm.predict(xr[:, 3:])[0])
            t3 = time.perf_counter()
        except Exception as exc:
            base["lat_ms"] = round((time.perf_counter() - t0) * 1e3, 3)
            self.parar_por("FALLO_INFERENCIA", base, {"error": str(exc)})
            return
        v_reg = float(np.clip(v_reg, 0.0, C.V_MAX))
        w_reg = float(np.clip(w_reg, -C.W_MAX, C.W_MAX))
        # 3) decisión
        riesgo = clase == "obstaculo_frontal" or d_frente < D_SEG_FRENTE
        if riesgo:
            if self.lado_evasion is None:
                self.lado_evasion = (math.copysign(1.0, w_reg) if abs(w_reg) > 0.2
                                     else (1.0 if izq_libre >= der_libre else -1.0))
            self.t_ultimo_riesgo = st_scan
        elif st_scan - self.t_ultimo_riesgo > T_LIBERAR_LADO:
            self.lado_evasion = None
        v, w, estado = v_reg, w_reg, "SEGUIR_REGRESION"
        if clase == "obstaculo_frontal":
            v, w, estado = min(v_reg, 0.06), self.lado_evasion * max(abs(w_reg), 0.8), "SVM_FRONTAL_EVADIR"
        elif clase in ("obstaculo_izq", "obstaculo_der"):
            v = min(v_reg, 0.15)
            if d_frente > D_FRENTE_LIBRE:
                v = max(v, V_REBASE)
            if clase == "obstaculo_izq":
                w, estado = min(w_reg, 0.1), "SVM_IZQ_LIMITAR"
            else:
                w, estado = max(w_reg, -0.1), "SVM_DER_LIMITAR"
        # 4) seguridad
        if d_frente < D_SEG_FRENTE:
            v, estado = 0.0, "SEGURIDAD_PARADA"
            if abs(w) < 0.5 or math.copysign(1.0, w) != self.lado_evasion:
                w = 0.8 * self.lado_evasion
        elif d_lado < D_SEG_LADO:
            v, estado = min(v, 0.08), "SEGURIDAD_LATERAL"
            if d_frente > D_FRENTE_LIBRE:
                v = max(v, V_REBASE)
            if w == 0.0 or math.copysign(1.0, w) == lado_cerca:
                w = -0.4 * lado_cerca
        if d < C.TOL_META:
            v, w, estado = 0.0, 0.0, "META_ALCANZADA"
        v, w = float(np.clip(v, 0.0, C.V_MAX)), float(np.clip(w, -C.W_MAX, C.W_MAX))
        base.update({"clase_svm": clase, "v_reg": round(v_reg, 4), "w_reg": round(w_reg, 4),
                     "lat_reg_ms": round((t2 - t1) * 1e3, 3), "lat_svm_ms": round((t3 - t2) * 1e3, 3)})
        # 5) frescura inmediatamente antes de publicar (los datos pueden haber envejecido durante el ciclo)
        motivo, e_scan2, e_odom2, e_reloj2 = self.frescura(st_scan, st_odom)   # edad de los MISMOS datos del cálculo
        base.update({"edad_scan_pub_ms": round(e_scan2, 1), "edad_odom_pub_ms": round(e_odom2, 1),
                     "edad_reloj_pub_ms": round(e_reloj2, 1)})
        if motivo is None and time.monotonic() - w0 > CICLO_MAX_S:
            motivo = "CICLO_VENCIDO"
        if motivo is not None:
            base["lat_ms"] = round((time.perf_counter() - t0) * 1e3, 3)
            self.parar_por(motivo + "_AL_PUBLICAR", base, {"comando_descartado": [round(v, 3), round(w, 3)]})
            return
        # 6) publicar y registrar (la latencia se mide hasta después de publicar el comando)
        self.comando(v, w)
        self.ultimo_cmd_wall = time.monotonic()
        base.update({"v_cmd": round(v, 4), "w_cmd": round(w, 4), "estado": estado,
                     "lat_ms": round((time.perf_counter() - t0) * 1e3, 3)})
        self.registrar(base, {"clase": clase, "lat_ms": base["lat_ms"]})

    def cerrar(self):
        self.activo = False
        try:
            self.pub.publish(Twist())  # dejar el robot detenido (si el contexto sigue activo)
        except Exception:
            pass
        finally:
            self.f.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--modelos", default=str(Path(__file__).resolve().parents[1] / "modelos"))
    ap.add_argument("--registro", default="registro_navegacion.csv")
    ap.add_argument("--inyectar-falla", choices=["excepcion", "bloqueo", "sin_scan", "reloj_congelado"], default=None)
    ap.add_argument("--t-falla", type=float, default=6.0)
    ap.add_argument("--topico-cmd", default="/cmd_vel_ia", help="tópico de salida (por defecto pasa por el guardián)")
    a, _ = ap.parse_known_args()
    Path(a.registro).parent.mkdir(parents=True, exist_ok=True)
    rclpy.init()
    n = NavegacionIA(a.modelos, a.registro, a.inyectar_falla, a.t_falla, a.topico_cmd)
    try:
        rclpy.spin(n)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    except Exception:  # en Humble, Ctrl+C puede invalidar el contexto durante spin (RCLError)
        if rclpy.ok():
            raise
    finally:
        n.cerrar()
        n.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
