#!/usr/bin/env python3
"""Analiza una campaña de experimentos (por defecto evidencias/campana_v7/experimentos) y genera tablas y figuras.

Definiciones de tiempo (todas en ms)
- Latencia de cómputo (reloj real): perf_counter desde la entrada del /scan al callback hasta después de publicar
  /cmd_vel (características + SVR + SVM + decisión + seguridad).
- Tiempo hasta el comando (tiempo simulado, /clock a 1000 Hz): desde el evento hasta el primer ciclo del nodo cuyo
  comando publicado corresponde a la acción esperada. Incluye la espera al siguiente barrido del LIDAR (10 Hz).
- Reacción física medida (tiempo simulado): desde el evento hasta la primera muestra de la verdad del simulador
  (50 Hz) en la que la velocidad MEDIDA del robot (/odom) muestra la reacción.
  E1: arranque (v_odom > 0,05 m/s). E3: v_odom cae 0,05 m/s por debajo de su valor en el evento o |w_odom| > 0,3.
  E4: w_odom > 0,3 rad/s hacia la nueva meta.
- E2 no es una latencia: "anticipación" = instante de la primera acción evasiva menos el instante en que la
  verdad del simulador marca obstaculo_frontal (umbral geométrico de 0,55 m). Negativo = reaccionó antes del umbral.
  Si en una corrida la verdad nunca marca obstaculo_frontal, no existe el instante de referencia y la anticipación
  queda vacía (no aplicable; no es un fallo de navegación). El resumen informa el número de valores válidos (*_n).
- E3: el evento se fecha antes y después de la llamada a /gazebo/set_entity_state; se informan ambos (cotas).
- E5 (reloj real): desde la falla hasta (a) el primer comando v = w = 0 publicado por el nodo (watchdog, FALLO_INFERENCIA
  o una parada por frescura) o por guardian_cmd_vel (proceso aparte); (b) la DETENCIÓN DE LA TRASLACIÓN (|v_odom| < 0,01 m/s);
  (c) la PARADA COMPLETA: |v_odom| < 0,01 m/s y |w_odom| < 0,01 rad/s durante 10 muestras seguidas (0,2 s a 50 Hz);
  se informa el inicio de esa ventana. Con la física pausada el robot está congelado y no hay /odom: solo (a).
- Frescura: para cada corrida, edades máxima y mínima del barrido y de la odometría, y edad máxima de la referencia
  de /clock (reloj monotónico), al publicar, entre los comandos con movimiento (v > 0 o w != 0). Umbrales del nodo:
  barrido 250 ms, odometría 60 ms, edad mínima -20 ms, referencia de /clock 100 ms.
- reloj_congelado: ciclos con movimiento entre la primera y la última parada RELOJ_* (deben ser 0), duración de esa
  parada y edades del primer comando con movimiento posterior.
Emparejamiento nodo-verdad para evaluar el SVM en lazo cerrado: muestra de verdad MÁS CERCANA en tiempo simulado.
Ventana de medición: solo se analizan las filas del nodo y del guardián con t_wall <= evento "fin" del arnés; lo
registrado durante el cierre de los procesos (p. ej., un publish retenido mientras se apagan los nodos) queda fuera.
Uso: python3 analisis/analizar_experimentos.py [--entrada CARPETA_EXPERIMENTOS] [--salida CARPETA]
  Todo lo que genera (CSV, JSON y figuras/) se escribe bajo --salida; por defecto, la carpeta padre de --entrada.
  Para auditar sin tocar la entrega: --entrada /tmp/x/experimentos --salida /tmp/x/analisis
"""
import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, precision_score, recall_score

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "nodos"))
import comun as C  # noqa: E402

_ap = argparse.ArgumentParser()
_ap.add_argument("--entrada", default=str(RAIZ / "evidencias" / "campana_v7" / "experimentos"))
_ap.add_argument("--salida", default=None)
_a = _ap.parse_args()
EXP = Path(_a.entrada)
SAL = Path(_a.salida) if _a.salida else EXP.parent
FIG = SAL / "figuras"
SAL.mkdir(parents=True, exist_ok=True); FIG.mkdir(parents=True, exist_ok=True)
N_QUIETO = 10                 # muestras seguidas (50 Hz) para declarar parada completa
V_QUIETO, W_QUIETO = 0.01, 0.01
EVASION = {"SVM_FRONTAL_EVADIR", "SEGURIDAD_PARADA"}
PREFIJOS_FRESCURA = ("SIN_RELOJ", "RELOJ_", "DATOS_VENCIDOS", "CICLO_VENCIDO")


def es_parada(estado):
    """Filas en que el nodo publicó v = w = 0 por protección (no son ciclos de decisión)."""
    e = estado.astype(str)
    return e.isin(["WATCHDOG_PARADA", "FALLO_INFERENCIA"]) | e.str.startswith(PREFIJOS_FRESCURA)


def con_movimiento(nodo):
    return nodo[(nodo.v_cmd.astype(float) > 0) | (nodo.w_cmd.astype(float).abs() > 0)]


def cargar():
    out = []
    for fr in sorted(EXP.glob("e*_resumen.json")):
        base = str(fr)[: -len("_resumen.json")]
        res = json.loads(fr.read_text())
        fin_wall = [e for e in res["eventos"] if e["evento"] == "fin"][0]["t_wall"]
        nodo = pd.read_csv(base + "_nodo.csv")
        res["_filas_fuera_de_ventana"] = int((nodo.t_wall > fin_wall).sum())
        nodo = nodo[nodo.t_wall <= fin_wall].reset_index(drop=True)
        verdad = pd.read_csv(base + "_verdad.csv")
        if Path(base + "_guardian.csv").exists():
            g = pd.read_csv(base + "_guardian.csv")
            res["_guardian"] = g[g.t_wall <= fin_wall].reset_index(drop=True)
        out.append((res, nodo, verdad))
    return out


def mas_cercano(t_ref, t_q):
    i = np.searchsorted(t_ref, t_q).clip(1, len(t_ref) - 1)
    return np.where(np.abs(t_ref[i - 1] - t_q) <= np.abs(t_ref[i] - t_q), i - 1, i)


def primero(df, mask, col="t_sim"):
    f = df[mask]
    return f[col].iloc[0] if len(f) else np.nan


def tiempos(res, nodo, verdad):
    ev = {e["evento"]: e for e in res["eventos"]}
    e = res["escenario"]
    ciclo = nodo[~es_parada(nodo.estado)]
    r = {}
    if e == 1:
        t0 = ev["inicio"]["t_sim"]
        r["cmd_ms"] = (primero(ciclo, ciclo.v_cmd > 0.05) - t0) * 1e3
        r["fisico_ms"] = (primero(verdad, verdad.v_odom > 0.05) - t0) * 1e3
    elif e == 2:
        t_umbral = primero(verdad, verdad.clase_real == "obstaculo_frontal")
        t_evasion = primero(ciclo, ciclo.estado.isin(EVASION))
        r["anticipacion_ms"] = (t_evasion - t_umbral) * 1e3
        r["e2_hay_referencia"] = bool(np.isfinite(t_umbral))      # la verdad llegó a marcar obstaculo_frontal
        r["e2_hay_evasion"] = bool(np.isfinite(t_evasion))
    elif e == 3:
        a = ev["aparece_obstaculo"]
        t_cmd = primero(ciclo, (ciclo.t_sim >= a["t_sim_antes"]) & ciclo.estado.isin(EVASION))
        v_ev = float(np.interp(a["t_sim_antes"], verdad.t_sim, verdad.v_odom))
        post = verdad[verdad.t_sim >= a["t_sim_antes"]]
        t_fis = primero(post, (post.v_odom < v_ev - 0.05) | (post.w_odom.abs() > 0.3))
        r.update({"cmd_ms": (t_cmd - a["t_sim"]) * 1e3, "cmd_ms_desde_antes": (t_cmd - a["t_sim_antes"]) * 1e3,
                  "fisico_ms": (t_fis - a["t_sim"]) * 1e3, "fisico_ms_desde_antes": (t_fis - a["t_sim_antes"]) * 1e3,
                  "duracion_servicio_ms": (a["t_sim"] - a["t_sim_antes"]) * 1e3})
    elif e == 4:
        c = ev["cambio_meta"]
        t_cmd = primero(ciclo, (ciclo.t_sim >= c["t_sim"]) & np.isclose(ciclo.gx.astype(float), c["meta"][0]) & (ciclo.w_cmd > 0.3))
        post = verdad[verdad.t_sim >= c["t_sim"]]
        r.update({"cmd_ms": (t_cmd - c["t_sim"]) * 1e3, "fisico_ms": (primero(post, post.w_odom > 0.3) - c["t_sim"]) * 1e3})
    else:
        f = ev["falla"]
        cero = nodo[(nodo.t_wall >= f["t_wall"]) & (nodo.v_cmd == 0) & (nodo.w_cmd == 0)]
        cand = [(cero.t_wall.iloc[0], cero.estado.iloc[0])] if len(cero) else []
        g = res.get("_guardian")
        if g is not None:
            gp = g[(g.t_wall >= f["t_wall"]) & (g.evento == "PARADA_GUARDIAN")]
            if len(gp):
                cand.append((gp.t_wall.iloc[0], "PARADA_GUARDIAN"))
        t0c, quien = min(cand) if cand else (np.nan, "")
        post = verdad[verdad.t_wall >= f["t_wall"]].reset_index(drop=True)
        tras = post[post.v_odom.abs() < V_QUIETO]
        q = ((post.v_odom.abs() < V_QUIETO) & (post.w_odom.abs() < W_QUIETO)).astype(int).values
        ini = next((i for i in range(len(q) - N_QUIETO + 1) if q[i:i + N_QUIETO].all()), None)
        congelada = res["falla"] == "pausa_fisica"
        r.update({"falla_cmd_cero_ms": (t0c - f["t_wall"]) * 1e3, "falla_primero_en_parar": quien,
                  "falla_traslacion_detenida_ms": np.nan if congelada or not len(tras) else (tras.t_wall.iloc[0] - f["t_wall"]) * 1e3,
                  "falla_parada_completa_ms": np.nan if congelada or ini is None else (post.t_wall.iloc[ini] - f["t_wall"]) * 1e3,
                  "v_odom_en_falla": f["v_odom"]})
        if res["falla"] == "bloqueo_obstaculo" and "aparece_obstaculo" in ev:
            a = ev["aparece_obstaculo"]
            mov = nodo[(nodo.t_sim >= a["t_sim"]) & ((nodo.v_cmd > 0) | (nodo.w_cmd.abs() > 0))]
            r.update({"bloqueo_primer_mov_estado": mov.estado.iloc[0] if len(mov) else "",
                      "bloqueo_primer_mov_edad_scan_ms": mov.edad_scan_pub_ms.iloc[0] if len(mov) else np.nan,
                      "bloqueo_cmd_descartados": int(nodo.estado.astype(str).str.startswith("DATOS_VENCIDOS").sum())})
        if res["falla"] == "reloj_congelado":
            rel = nodo[nodo.estado.astype(str).str.startswith("RELOJ_")]
            if len(rel):
                t_a, t_b = rel.t_wall.iloc[0], rel.t_wall.iloc[-1]
                dentro = con_movimiento(nodo[(nodo.t_wall >= t_a) & (nodo.t_wall <= t_b)])
                desp = con_movimiento(nodo[nodo.t_wall > t_b])
                r.update({"reloj_ciclos_rechazados": len(rel), "reloj_parada_s": t_b - t_a,
                          "reloj_inicio_tras_falla_ms": (t_a - f["t_wall"]) * 1e3,
                          "reloj_mov_durante_parada": len(dentro),
                          "reloj_primer_mov_estado": desp.estado.iloc[0] if len(desp) else "",
                          "reloj_primer_mov_edad_reloj_ms": desp.edad_reloj_pub_ms.iloc[0] if len(desp) else np.nan,
                          "reloj_primer_mov_edad_scan_ms": desp.edad_scan_pub_ms.iloc[0] if len(desp) else np.nan})
    return r


def main():
    corridas = cargar()
    filas, real, pred = [], [], []
    for res, nodo, verdad in corridas:
        ciclo = nodo[~es_parada(nodo.estado)]
        fila = {"escenario": res["escenario"], "nombre": res["nombre"], "rep": res["rep"], "falla": res.get("falla"),
                "resultado": res["resultado"], "contactos_fisicos": res["contactos_fisicos"], "duracion_s": res["duracion_s"],
                "rtf": res["rtf"], "longitud_m": res["longitud_m"], "separacion_contorno_min_m": res["separacion_contorno_min_m"],
                "dist_centro_superficie_min_m": res["dist_centro_superficie_min_m"],
                "lat_media_ms": ciclo.lat_ms.astype(float).mean(), "lat_p95_ms": ciclo.lat_ms.astype(float).quantile(0.95),
                "lat_max_ms": ciclo.lat_ms.astype(float).max(), "ciclos": len(ciclo),
                "ciclos_watchdog": int((nodo.estado == "WATCHDOG_PARADA").sum()),
                "filas_nodo_tras_fin": res["_filas_fuera_de_ventana"]}
        mov = con_movimiento(nodo)
        col = lambda c, fn: getattr(mov[c].astype(float), fn)() if c in mov else np.nan
        est = nodo.estado.astype(str)
        fila.update({"edad_scan_pub_max_ms_mov": col("edad_scan_pub_ms", "max"), "edad_odom_pub_max_ms_mov": col("edad_odom_pub_ms", "max"),
                     "edad_scan_pub_min_ms_mov": col("edad_scan_pub_ms", "min"), "edad_odom_pub_min_ms_mov": col("edad_odom_pub_ms", "min"),
                     "edad_reloj_pub_max_ms_mov": col("edad_reloj_pub_ms", "max"),
                     "ciclos_datos_vencidos": int(est.str.startswith(("DATOS_VENCIDOS", "CICLO_VENCIDO")).sum()),
                     "ciclos_reloj_rechazado": int(est.str.startswith(("SIN_RELOJ", "RELOJ_")).sum())})
        fila.update(tiempos(res, nodo, verdad))
        filas.append(fila)
        if res["escenario"] <= 4:   # SVM en lazo cerrado (sin las pruebas de fallas)
            c = ciclo[ciclo.clase_svm.notna() & (ciclo.clase_svm != "")]
            idx = mas_cercano(verdad.t_sim.values, c.t_sim.values.astype(float))
            real += list(verdad.clase_real.values[idx]); pred += list(c.clase_svm.values)
    df = pd.DataFrame(filas)
    df.to_csv(SAL / "resultados_experimentos_por_corrida.csv", index=False)
    nav = df[df.escenario <= 4]
    agg = nav.groupby(["escenario", "nombre"]).agg(**solo_existentes(nav, dict(
        corridas=("rep", "count"), exitos=("resultado", lambda s: int((s == "meta").sum())),
        contactos_fisicos=("contactos_fisicos", "sum"), duracion_media_s=("duracion_s", "mean"), duracion_sd_s=("duracion_s", "std"),
        rtf_min=("rtf", "min"), rtf_medio=("rtf", "mean"),
        separacion_contorno_min_m=("separacion_contorno_min_m", "min"), separacion_contorno_media_m=("separacion_contorno_min_m", "mean"),
        dist_centro_superficie_min_m=("dist_centro_superficie_min_m", "min"),
        cmd_media_ms=("cmd_ms", "mean"), cmd_sd_ms=("cmd_ms", "std"), cmd_min_ms=("cmd_ms", "min"), cmd_max_ms=("cmd_ms", "max"),
        cmd_desde_antes_max_ms=("cmd_ms_desde_antes", "max"),
        fisico_media_ms=("fisico_ms", "mean"), fisico_sd_ms=("fisico_ms", "std"), fisico_min_ms=("fisico_ms", "min"),
        fisico_max_ms=("fisico_ms", "max"), fisico_desde_antes_max_ms=("fisico_ms_desde_antes", "max"),
        cmd_n=("cmd_ms", "count"), fisico_n=("fisico_ms", "count"),
        anticipacion_media_ms=("anticipacion_ms", "mean"), anticipacion_sd_ms=("anticipacion_ms", "std"),
        anticipacion_n=("anticipacion_ms", "count"), anticipacion_min_ms=("anticipacion_ms", "min"),
        anticipacion_max_ms=("anticipacion_ms", "max"),
        lat_media_ms=("lat_media_ms", "mean"), lat_p95_ms=("lat_p95_ms", "mean"), lat_max_ms=("lat_max_ms", "max"),
        edad_scan_max_ms_mov=("edad_scan_pub_max_ms_mov", "max"), edad_odom_max_ms_mov=("edad_odom_pub_max_ms_mov", "max"),
        edad_scan_min_ms_mov=("edad_scan_pub_min_ms_mov", "min"), edad_odom_min_ms_mov=("edad_odom_pub_min_ms_mov", "min"),
        edad_reloj_max_ms_mov=("edad_reloj_pub_max_ms_mov", "max"), ciclos_reloj_rechazado=("ciclos_reloj_rechazado", "sum"),
        ciclos_datos_vencidos=("ciclos_datos_vencidos", "sum")))).reset_index()
    agg.to_csv(SAL / "resultados_experimentos_resumen.csv", index=False)
    f5 = df[df.escenario == 5]
    fallas = f5.groupby("falla").agg(**solo_existentes(f5, dict(
        corridas=("rep", "count"), resultados=("resultado", lambda s: dict(s.value_counts())),
        cmd_cero_media_ms=("falla_cmd_cero_ms", "mean"), cmd_cero_max_ms=("falla_cmd_cero_ms", "max"),
        traslacion_detenida_media_ms=("falla_traslacion_detenida_ms", "mean"), traslacion_detenida_max_ms=("falla_traslacion_detenida_ms", "max"),
        parada_completa_media_ms=("falla_parada_completa_ms", "mean"), parada_completa_max_ms=("falla_parada_completa_ms", "max"),
        parada_completa_n=("falla_parada_completa_ms", "count"),
        edad_max_ms_mov=("edad_scan_pub_max_ms_mov", "max"), edad_odom_max_ms_mov=("edad_odom_pub_max_ms_mov", "max"),
        edad_reloj_max_ms_mov=("edad_reloj_pub_max_ms_mov", "max"),
        ciclos_datos_vencidos=("ciclos_datos_vencidos", "sum"), ciclos_reloj_rechazado=("ciclos_reloj_rechazado", "sum"),
        primero_en_parar=("falla_primero_en_parar", lambda s: dict(s.value_counts())),
        v_en_falla_media=("v_odom_en_falla", "mean"), rtf_min=("rtf", "min"),
        contactos=("contactos_fisicos", "sum")))).reset_index()
    fallas.to_csv(SAL / "resultados_fallas.csv", index=False)
    pd.set_option("display.width", 300)
    print(agg.round(3).T.to_string())
    print(fallas.round(1).to_string(index=False))
    if not real:  # subconjunto sin corridas E1–E4 (p. ej., solo fallas)
        print("Sin corridas E1–E4: no se calculan el SVM en lazo cerrado ni las figuras de navegación")
        figuras(corridas, None)
        return
    cm = confusion_matrix(real, pred, labels=C.CLASES)
    lat = pd.concat([n[~es_parada(n.estado)].lat_ms.astype(float)
                     for r, n, _ in corridas if r["escenario"] <= 4])
    lazo = {"ciclos": len(real), "emparejamiento": "muestra de verdad más cercana en tiempo simulado (verdad a 50 Hz)",
            "accuracy": accuracy_score(real, pred),
            "precision_por_clase": dict(zip(C.CLASES, precision_score(real, pred, labels=C.CLASES, average=None, zero_division=0).round(4).tolist())),
            "recall_por_clase": dict(zip(C.CLASES, recall_score(real, pred, labels=C.CLASES, average=None, zero_division=0).round(4).tolist())),
            "precision_macro": precision_score(real, pred, labels=C.CLASES, average="macro", zero_division=0),
            "matriz_confusion_filas_real": cm.tolist(), "etiquetas": C.CLASES,
            "latencia_global_ms": {"n": int(len(lat)), "media": lat.mean(), "p50": lat.quantile(.5), "p95": lat.quantile(.95), "max": lat.max()}}
    (SAL / "resultados_lazo_cerrado.json").write_text(json.dumps(lazo, indent=1, default=float), encoding="utf-8")
    print(json.dumps({k: v for k, v in lazo.items() if k != "matriz_confusion_filas_real"}, indent=1, default=float))
    print("matriz", cm.tolist())
    figuras(corridas, lat)


def solo_existentes(df, espec):
    """Agregaciones cuyas columnas existen (un subconjunto de corridas puede no tener E2, E3 o fallas)."""
    return {k: v for k, v in espec.items() if v[0] in df.columns}


def primera_rep(corridas, cond):
    """Repetición 0 si existe; si no (subconjunto de verificación), la repetición más baja disponible."""
    c = sorted((x for x in corridas if cond(x[0])), key=lambda x: x[0]["rep"])
    return c[0] if c else None


def figuras(corridas, lat):
    if lat is not None:
        figuras_navegacion(corridas, lat)
    figura_fallas(corridas)


def figuras_navegacion(corridas, lat):
    fig, axs = plt.subplots(2, 2, figsize=(11, 10))
    col = plt.cm.tab10(np.arange(10))   # rep 0–4 de la campaña; rep ≥ 5 solo en verificaciones
    for res, nodo, verdad in corridas:
        if res["escenario"] > 4:
            continue
        ax = axs.flat[res["escenario"] - 1]
        ax.plot(verdad.x, verdad.y, color=col[res["rep"] % 10], lw=1.2, label=f"rep {res['rep']}")
        ev = {e["evento"]: e for e in res["eventos"]}
        ini = ev["inicio"]
        obs = {**ini["obstaculos"], **({"obs_b0": ev["aparece_obstaculo"]["pos"]} if "aparece_obstaculo" in ev else {})}
        for nombre, (ox, oy) in obs.items():
            tipo, d = [(t, dd) for nn, t, dd in C.OBSTACULOS if nn == nombre][0]
            ax.add_patch(plt.Circle((ox, oy), d, color="r", alpha=0.15) if tipo == "cil"
                         else plt.Rectangle((ox - d / 2, oy - d / 2), d, d, color="r", alpha=0.15))
        ax.plot(*ini["meta"], "g*", ms=14)
        if "cambio_meta" in ev:
            ax.plot(*ev["cambio_meta"]["meta"], "m*", ms=14); ax.plot(*ev["cambio_meta"]["robot"][:2], "kx")
        ax.set_title(f"E{res['escenario']}: {res['nombre']}"); ax.set_aspect("equal"); ax.grid(alpha=0.3)
        ax.set_xlim(-3, 3); ax.set_ylim(-3, 3); ax.set_xlabel("x [m]"); ax.set_ylabel("y [m]")
    for ax in axs.flat:
        h, l = ax.get_legend_handles_labels(); ax.legend(h[:5], l[:5], fontsize=8, loc="lower right")
    fig.suptitle("Trayectorias medidas en Gazebo (5 repeticiones por escenario; rojo = obstáculos, ★ = meta)")
    fig.tight_layout(); fig.savefig(FIG / "exp_trayectorias.png", dpi=150); plt.close(fig)
    fig, ax = plt.subplots(figsize=(7, 3.8))
    ax.hist(lat, bins=60); ax.axvline(lat.quantile(.95), color="r", ls="--", label=f"p95 = {lat.quantile(.95):.2f} ms")
    ax.set_xlabel("latencia de cómputo por ciclo [ms] (/scan -> /cmd_vel)"); ax.set_ylabel("ciclos"); ax.legend(); ax.grid(alpha=0.3)
    ax.set_title(f"Latencia del nodo de navegación ({len(lat)} ciclos, E1–E4)")
    fig.tight_layout(); fig.savefig(FIG / "exp_latencia.png", dpi=150); plt.close(fig)
    e3 = primera_rep(corridas, lambda r: r["escenario"] == 3)
    if e3 is None:
        return
    res, nodo, verdad = e3
    nodo = nodo[~es_parada(nodo.estado)]
    ev = {e["evento"]: e for e in res["eventos"]}
    t0 = ev["inicio"]["t_sim"]; ta = ev["aparece_obstaculo"]["t_sim"] - t0
    fig, ax = plt.subplots(3, 1, figsize=(10, 7.5), sharex=True)
    t = nodo.t_sim - t0
    ax[0].plot(t, nodo.v_reg, label="v regresión"); ax[0].plot(t, nodo.v_cmd, label="v comandada")
    ax[0].plot(verdad.t_sim - t0, verdad.v_odom, label="v medida (/odom)", alpha=0.7); ax[0].set_ylabel("v [m/s]")
    ax[1].plot(t, nodo.w_reg, label="ω regresión"); ax[1].plot(t, nodo.w_cmd, label="ω comandada")
    ax[1].plot(verdad.t_sim - t0, verdad.w_odom, label="ω medida", alpha=0.7); ax[1].set_ylabel("ω [rad/s]")
    ax[2].plot(t, nodo.d_frente, label="LIDAR mín. frontal ±30°")
    ax[2].plot(verdad.t_sim - t0, verdad.separacion_contorno, label="separación real del contorno")
    ax[2].set_ylabel("distancia [m]"); ax[2].set_ylim(0, 1.2); ax[2].set_xlabel("tiempo simulado [s]")
    for a in ax:
        a.axvline(ta, color="r", ls="--", label="aparece obstáculo"); a.grid(alpha=0.3); a.legend(fontsize=7, loc="upper right")
    fig.suptitle(f"E3 rep {res['rep']}: regresión, comando aplicado, velocidad medida y separación real")
    fig.tight_layout(); fig.savefig(FIG / "exp_e3_series.png", dpi=150); plt.close(fig)


def figura_fallas(corridas):
    tipos = list(dict.fromkeys(c[0]["falla"] for c in corridas if c[0]["escenario"] == 5))
    f5 = [primera_rep(corridas, lambda r, t=t: r["escenario"] == 5 and r["falla"] == t) for t in tipos]
    if f5:
        fig, axs = plt.subplots(len(f5), 1, figsize=(10, 2.2 * len(f5)), sharex=True)
        for ax, (res, nodo, verdad) in zip(np.atleast_1d(axs), f5):
            fe = [e for e in res["eventos"] if e["evento"] == "falla"][0]
            ax.step(nodo.t_wall - fe["t_wall"], nodo.v_cmd, where="post", label="v comandada")
            ax.plot(verdad.t_wall - fe["t_wall"], verdad.v_odom, label="v medida (/odom)", alpha=0.8)
            ax.plot(verdad.t_wall - fe["t_wall"], verdad.w_odom, label="ω medida [rad/s]", alpha=0.8, ls=":")
            ax.axvline(0, color="r", ls="--", label="falla")
            if "t_wall_reanuda" in fe:
                ax.axvspan(0, fe["t_wall_reanuda"] - fe["t_wall"], color="grey", alpha=0.2, label="física pausada")
            if "t_wall_fin_congelado" in fe:
                ax.axvspan(0, fe["t_wall_fin_congelado"] - fe["t_wall"], color="orange", alpha=0.2, label="lector de /clock congelado")
            ax.set_xlim(-2, 6); ax.set_ylabel("v [m/s] / ω [rad/s]"); ax.set_title(f"falla: {res['falla']}", fontsize=9); ax.grid(alpha=0.3)
            ax.legend(fontsize=7, loc="upper right")
        np.atleast_1d(axs)[-1].set_xlabel("tiempo real desde la falla [s]")
        reps = sorted({r["rep"] for r, _, _ in f5})
        fig.suptitle(f"E5: respuesta del nodo ante fallas inyectadas (rep {', '.join(map(str, reps))})")
        fig.tight_layout(); fig.savefig(FIG / "exp_fallas.png", dpi=150); plt.close(fig)


if __name__ == "__main__":
    main()
