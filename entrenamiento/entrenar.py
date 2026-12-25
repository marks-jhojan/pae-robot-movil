#!/usr/bin/env python3
"""Entrenamiento y evaluación de los modelos del PAE.

Etapas (cada una cabe en un trabajo corto de la VM):
  python3 entrenamiento/entrenar.py preparar   -> datos/dataset.csv, datos/particion.csv
  python3 entrenamiento/entrenar.py regresion_cv NOMBRE  -> modelos/cv_regresion/NOMBRE.json (un candidato)
  python3 entrenamiento/entrenar.py regresion  -> elige por CV, ajusta, evalúa en Test; regresion_vw.joblib, métricas, figuras
  python3 entrenamiento/entrenar.py svm        -> modelos/svm_obstaculos.joblib, metricas_svm.json, figuras
  python3 entrenamiento/entrenar.py evaluar_final [--validar-con-test-desarrollo]
      -> evalúa UNA VEZ los modelos congelados en datos/test_final/ (episodios con semillas 41-46, recolectados
         después de congelar los modelos y nunca usados para decidir nada) -> modelos/metricas_test_final.json
  python3 entrenamiento/entrenar.py incertidumbre
      -> intervalos de confianza del 95 % por bootstrap de EPISODIOS (no de filas: las filas consecutivas de un
         episodio no son independientes) para el Test de desarrollo, el Test final y su diferencia. No se toma
         ninguna decisión con ello -> modelos/incertidumbre_bootstrap.json

Control de fuga de datos
- La partición Train/Test es POR EPISODIO (StratifiedGroupKFold): filas consecutivas de un mismo
  recorrido, casi idénticas, nunca quedan repartidas entre entrenamiento y prueba.
- La validación cruzada para elegir modelo/hiperparámetros se hace solo con episodios de Train
  (GroupKFold). El escalado va dentro del Pipeline, así se ajusta solo con los pliegues de entrenamiento.
- AVISO: el Test de desarrollo (51 episodios de particion.csv) se consultó más de una vez durante el
  desarrollo (una primera versión del SVR y una versión descartada del SVM se evaluaron en él antes de las
  versiones finales). Por eso sus métricas son de DESARROLLO. La evaluación final independiente es
  evaluar_final, sobre episodios nuevos reservados antes de evaluar.
"""
import json
import sys
import time
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import (classification_report, confusion_matrix, mean_absolute_error,
                             mean_squared_error, precision_score, r2_score, recall_score, f1_score)
from sklearn.model_selection import GridSearchCV, GroupKFold, StratifiedGroupKFold, cross_validate
from sklearn.multioutput import MultiOutputRegressor
from sklearn.pipeline import make_pipeline, Pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.svm import SVC, SVR

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "nodos"))
import comun as C  # noqa: E402

SEMILLA = 42
DATOS, MODELOS, FIG = RAIZ / "datos", RAIZ / "modelos", RAIZ / "evidencias" / "figuras"
for d in (MODELOS, FIG):
    d.mkdir(parents=True, exist_ok=True)
SALIDAS = ["v", "w"]


def cargar():
    d = pd.read_csv(DATOS / "dataset.csv")
    p = pd.read_csv(DATOS / "particion.csv")
    d = d.merge(p, on="episodio")
    return d[d.conjunto == "train"].reset_index(drop=True), d[d.conjunto == "test"].reset_index(drop=True)


def guardar_json(obj, nombre):
    (MODELOS / nombre).write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")


# ------------------------------------------------------------------ preparar
def preparar():
    archivos = sorted((DATOS / "crudo").glob("ep_s*.csv"))
    desde_crudo = bool(archivos)
    if desde_crudo:
        d = pd.concat([pd.read_csv(f) for f in archivos], ignore_index=True)
    else:  # paquete de entrega: los CSV crudos por semilla se concatenaron sin cambios en dataset.csv
        d = pd.read_csv(DATOS / "dataset.csv")
        archivos = [DATOS / "dataset.csv"]
    n0 = len(d)
    d = d.dropna(subset=C.COLS_REG + SALIDAS + ["clase"])
    if desde_crudo:
        d.to_csv(DATOS / "dataset.csv", index=False)
    elif len(d) != n0:
        raise SystemExit("dataset.csv contiene filas incompletas; no se modifica")
    # En el paquete de entrega dataset.csv no se reescribe: releerlo y volver a escribirlo cambia el último dígito de
    # algunos flotantes y alteraría su SHA-256.
    ep = d.groupby("episodio").agg(clase=("clase", lambda s: s.value_counts().index[-1]), modo=("modo", "first"))
    # Estratifica por (modo, clase menos frecuente del episodio) para que Test tenga ambos modos y clases raras
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEMILLA)
    y_strat = (d["modo"] + "_" + d["clase"]).values
    _, idx_test = next(sgkf.split(d, y_strat, groups=d["episodio"]))
    ep_test = set(d.loc[idx_test, "episodio"])
    part = pd.DataFrame({"episodio": ep.index, "conjunto": ["test" if e in ep_test else "train" for e in ep.index]})
    part.to_csv(DATOS / "particion.csv", index=False)
    dd = d.merge(part, on="episodio")
    resumen = {
        "archivos_crudos": [f.name for f in archivos], "filas_crudas": n0, "filas_validas": len(d),
        "episodios": int(d.episodio.nunique()),
        "episodios_por_modo": d.groupby("modo").episodio.nunique().to_dict(),
        "frecuencia_muestreo_hz": 10,
        "train": {"episodios": int((part.conjunto == "train").sum()), "filas": int((dd.conjunto == "train").sum())},
        "test": {"episodios": int((part.conjunto == "test").sum()), "filas": int((dd.conjunto == "test").sum())},
        "clases_train": dd[dd.conjunto == "train"].clase.value_counts().to_dict(),
        "clases_test": dd[dd.conjunto == "test"].clase.value_counts().to_dict(),
        "estadisticas": d[["d_meta", "v", "w", "d_min_real"] + C.NOMBRES_SECTORES].describe().round(4).to_dict(),
    }
    if desde_crudo:
        guardar_json(resumen, "resumen_dataset.json")
    else:  # se comprueba contra el resumen guardado en lugar de sobrescribirlo
        previo = json.loads((MODELOS / "resumen_dataset.json").read_text(encoding="utf-8"))
        nuevo = json.loads(json.dumps(resumen, default=float))
        claves = [k for k in nuevo if k not in ("archivos_crudos", "filas_crudas")]
        dif = [k for k in claves if nuevo[k] != previo.get(k)]
        print("RESUMEN_DATASET", "COINCIDE" if not dif else f"DIFIERE en {dif}")
    print(json.dumps({k: v for k, v in resumen.items() if k != "estadisticas"}, indent=1, ensure_ascii=False))


# ------------------------------------------------------------------ regresión
def metricas_reg(y, yp):
    return {s: {"MSE": float(mean_squared_error(y[:, i], yp[:, i])),
                "RMSE": float(np.sqrt(mean_squared_error(y[:, i], yp[:, i]))),
                "MAE": float(mean_absolute_error(y[:, i], yp[:, i])),
                "R2": float(r2_score(y[:, i], yp[:, i]))} for i, s in enumerate(SALIDAS)}


def candidatos_regresion():
    return {
        "media (referencia)": (DummyRegressor(), False),
        "lineal": (make_pipeline(StandardScaler(), LinearRegression()), False),
        "polinomial_g2_ridge": (make_pipeline(StandardScaler(), PolynomialFeatures(2), StandardScaler(), Ridge(alpha=1.0)), False),
        "polinomial_g3_ridge": (make_pipeline(StandardScaler(), PolynomialFeatures(3), StandardScaler(), Ridge(alpha=10.0)), False),
        "svr_rbf_C3": (make_pipeline(StandardScaler(), MultiOutputRegressor(SVR(kernel="rbf", C=3.0, epsilon=0.01, gamma="scale"))), True),
        "svr_rbf_C10": (make_pipeline(StandardScaler(), MultiOutputRegressor(SVR(kernel="rbf", C=10.0, epsilon=0.01, gamma="scale"))), True),
    }


N_SUB = 8000  # SVR es O(n²): se entrena con una submuestra de cada pliegue de entrenamiento
DIR_CV = MODELOS / "cv_regresion"


def regresion_cv(nombre):
    """Validación cruzada GroupKFold(5) por episodio, solo con Train, para un candidato."""
    tr, _ = cargar()
    X, Y, g = tr[C.COLS_REG].values, tr[SALIDAS].values, tr.episodio.values
    mod, usa_sub = candidatos_regresion()[nombre]
    t0 = time.perf_counter()
    pred = np.zeros_like(Y)
    for a, b in GroupKFold(n_splits=5).split(X, Y, g):
        if usa_sub:
            a = np.random.default_rng(SEMILLA).choice(a, size=min(N_SUB, len(a)), replace=False)
        pred[b] = mod.fit(X[a], Y[a]).predict(X[b])
    m = metricas_reg(Y, pred)
    r = {"MSE_v": m["v"]["MSE"], "MSE_w": m["w"]["MSE"], "R2_v": m["v"]["R2"], "R2_w": m["w"]["R2"],
         "R2_medio": (m["v"]["R2"] + m["w"]["R2"]) / 2, "filas_ajuste_por_pliegue": (N_SUB if usa_sub else "todas"),
         "seg": round(time.perf_counter() - t0, 1)}
    DIR_CV.mkdir(exist_ok=True)
    (DIR_CV / f"{nombre}.json").write_text(json.dumps(r, indent=1), encoding="utf-8")
    print(f"CV {nombre:22s} MSE_v={r['MSE_v']:.5f} MSE_w={r['MSE_w']:.4f} R2={r['R2_medio']:.3f} ({r['seg']} s)", flush=True)


def regresion():
    tr, te = cargar()
    Xtr, Ytr, gtr = tr[C.COLS_REG].values, tr[SALIDAS].values, tr.episodio.values
    Xte, Yte = te[C.COLS_REG].values, te[SALIDAS].values
    rng = np.random.default_rng(SEMILLA)
    rng = np.random.default_rng(SEMILLA)
    candidatos = candidatos_regresion()
    cv = {k: json.loads((DIR_CV / f"{k}.json").read_text()) for k in candidatos if (DIR_CV / f"{k}.json").exists()}
    faltan = [k for k in candidatos if k not in cv]
    if faltan:
        raise SystemExit(f"Faltan CV de: {faltan}. Ejecute: entrenar.py regresion_cv NOMBRE")
    elegido = max((k for k in cv if k != "media (referencia)"), key=lambda k: cv[k]["R2_medio"])
    mod, usa_sub = candidatos[elegido]
    sub = rng.choice(len(tr), size=min(N_SUB, len(tr)), replace=False)
    mod.fit(*((Xtr[sub], Ytr[sub]) if usa_sub else (Xtr, Ytr)))
    t0 = time.perf_counter()
    for _ in range(200):
        mod.predict(Xte[:1])
    lat_ms = (time.perf_counter() - t0) / 200 * 1e3
    Ype = mod.predict(Xte)
    Ype[:, 0] = np.clip(Ype[:, 0], 0, C.V_MAX)
    Ype[:, 1] = np.clip(Ype[:, 1], -C.W_MAX, C.W_MAX)
    m_test = metricas_reg(Yte, Ype)
    base = metricas_reg(Yte, np.tile(Ytr.mean(0), (len(Yte), 1)))
    # Ejemplos representativos real -> predicho (una fila libre y una con obstáculo frontal)
    ej = {}
    for c in ["libre", "obstaculo_frontal", "obstaculo_izq"]:
        idx = te.index[te.clase == c]
        if len(idx):
            i = int(rng.choice(idx))
            ej[c] = {"episodio": int(te.episodio[i]), "t_sim": float(te.t_sim[i]),
                     "v_real": float(Yte[i, 0]), "v_pred": float(Ype[i, 0]), "w_real": float(Yte[i, 1]), "w_pred": float(Ype[i, 1])}
    joblib.dump({"modelo": mod, "entradas": C.COLS_REG, "salidas": SALIDAS, "nombre": elegido,
                 "limites": {"v": [0, C.V_MAX], "w": [-C.W_MAX, C.W_MAX]}}, MODELOS / "regresion_vw.joblib")
    guardar_json({"modelo_elegido": elegido, "criterio": "max R2 medio en CV GroupKFold(5) por episodio sobre Train",
                  "cv_train": cv, "test": m_test, "test_referencia_media": base, "ejemplos_test": ej,
                  "latencia_prediccion_ms": lat_ms, "filas_train": len(tr), "filas_test": len(te)}, "metricas_regresion.json")
    print("ELEGIDO", elegido, json.dumps(m_test, indent=1), "latencia_ms", round(lat_ms, 3))
    figuras_regresion(te, Yte, Ype, cv, elegido)


def figuras_regresion(te, Y, Yp, cv, elegido):
    fig, ax = plt.subplots(1, 2, figsize=(10, 4.2))
    for i, (s, u) in enumerate([("v", "m/s"), ("w", "rad/s")]):
        ax[i].scatter(Y[:, i], Yp[:, i], s=3, alpha=0.25)
        lo, hi = Y[:, i].min(), Y[:, i].max()
        ax[i].plot([lo, hi], [lo, hi], "k--", lw=1, label="ideal")
        ax[i].set_xlabel(f"{s} real (experto) [{u}]"); ax[i].set_ylabel(f"{s} predicho [{u}]")
        ax[i].set_title(f"{s}: MSE={mean_squared_error(Y[:, i], Yp[:, i]):.4g}, R²={r2_score(Y[:, i], Yp[:, i]):.3f}")
        ax[i].legend(); ax[i].grid(alpha=0.3)
    fig.suptitle(f"Regresión ({elegido}) - conjunto de prueba ({len(Y)} muestras, episodios no vistos)")
    fig.tight_layout(); fig.savefig(FIG / "reg_real_vs_predicho.png", dpi=150); plt.close(fig)
    ep = te[te.modo == "experto"].groupby("episodio").size().idxmax()
    m = (te.episodio == ep).values
    fig, ax = plt.subplots(2, 1, figsize=(10, 5.5), sharex=True)
    for i, (s, u) in enumerate([("v", "m/s"), ("w", "rad/s")]):
        ax[i].plot(te.t_sim[m], Y[m, i], label="real (experto)"); ax[i].plot(te.t_sim[m], Yp[m, i], label="predicho", alpha=0.8)
        ax[i].set_ylabel(f"{s} [{u}]"); ax[i].grid(alpha=0.3); ax[i].legend(loc="upper right")
    ax[1].set_xlabel("tiempo simulado [s]"); fig.suptitle(f"Serie temporal del episodio de prueba {ep}")
    fig.tight_layout(); fig.savefig(FIG / "reg_serie_temporal_test.png", dpi=150); plt.close(fig)
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    for i, (s, u) in enumerate([("v", "m/s"), ("w", "rad/s")]):
        ax[i].hist(Yp[:, i] - Y[:, i], bins=80); ax[i].set_xlabel(f"residuo {s} (pred - real) [{u}]"); ax[i].set_ylabel("frecuencia"); ax[i].grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(FIG / "reg_residuos.png", dpi=150); plt.close(fig)
    nombres = [k for k in cv if k != "media (referencia)"]
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    for i, s in enumerate(["MSE_v", "MSE_w"]):
        ax[i].bar(range(len(nombres)), [cv[k][s] for k in nombres]); ax[i].axhline(cv["media (referencia)"][s], color="r", ls="--", label="predecir la media")
        ax[i].set_xticks(range(len(nombres))); ax[i].set_xticklabels(nombres, rotation=20, ha="right"); ax[i].set_ylabel(s + " (CV)"); ax[i].legend(); ax[i].grid(alpha=0.3, axis="y")
    fig.suptitle("Comparación de modelos de regresión - validación cruzada por episodio (Train)")
    fig.tight_layout(); fig.savefig(FIG / "reg_comparacion_cv.png", dpi=150); plt.close(fig)


# ------------------------------------------------------------------ SVM
def regla_umbral(df):
    """Referencia sin aprendizaje: aplica el criterio de etiquetado directamente sobre los sectores del LIDAR."""
    fr = df[["s330", "s000", "s030"]].min(axis=1)
    iz = df[["s060", "s090"]].min(axis=1)
    de = df[["s270", "s300"]].min(axis=1)
    out = np.where(fr < C.D_FRONTAL, "obstaculo_frontal",
                   np.where((iz < C.D_LATERAL) & (iz <= de), "obstaculo_izq",
                            np.where(de < C.D_LATERAL, "obstaculo_der", "libre")))
    return out


N_SUB_SVM = 12000


def svm():
    tr, te = cargar()
    # Submuestra ESTRATIFICADA de Train que conserva la proporción natural de clases (SVC es O(n²)).
    # Con una submuestra balanceada el modelo asume priors iguales y en Test (85 % libre) genera muchas
    # falsas alarmas (precision baja). class_weight se decide en la rejilla con la distribución real.
    sub = tr.groupby("clase", group_keys=False).apply(lambda g: g.sample(frac=N_SUB_SVM / len(tr), random_state=SEMILLA))
    X, y, g = sub[C.COLS_SVM].values, sub.clase.values, sub.episodio.values
    pipe = Pipeline([("escalado", StandardScaler()), ("svm", SVC())])
    rejilla = [{"svm__kernel": ["linear"], "svm__C": [1], "svm__class_weight": [None, "balanced"]},
               {"svm__kernel": ["rbf"], "svm__C": [3, 10, 30], "svm__gamma": [0.03, 0.1],
                "svm__class_weight": [None, "balanced"]}]
    t0 = time.perf_counter()
    gs = GridSearchCV(pipe, rejilla, cv=GroupKFold(n_splits=5), scoring="f1_macro", n_jobs=-1, return_train_score=True)
    gs.fit(X, y, groups=g)
    print(f"GridSearch {time.perf_counter() - t0:.1f} s  mejor={gs.best_params_}  f1_macro_cv={gs.best_score_:.4f}", flush=True)
    mod = gs.best_estimator_
    Xte, yte = te[C.COLS_SVM].values, te.clase.values
    yp = mod.predict(Xte)
    t0 = time.perf_counter()
    for _ in range(200):
        mod.predict(Xte[:1])
    lat_ms = (time.perf_counter() - t0) / 200 * 1e3
    cm = confusion_matrix(yte, yp, labels=C.CLASES)
    yr = regla_umbral(te)
    res = {
        "mejores_hiperparametros": {k: (v if isinstance(v, (int, float, str)) or v is None else str(v)) for k, v in gs.best_params_.items()},
        "f1_macro_cv": gs.best_score_, "n_vectores_soporte": int(mod.named_steps["svm"].n_support_.sum()),
        "filas_entrenamiento_submuestra": len(sub), "clases_entrenamiento": sub.clase.value_counts().to_dict(),
        "test": {"filas": len(te), "accuracy": float((yp == yte).mean()),
                 "precision_macro": float(precision_score(yte, yp, average="macro", labels=C.CLASES, zero_division=0)),
                 "recall_macro": float(recall_score(yte, yp, average="macro", labels=C.CLASES, zero_division=0)),
                 "f1_macro": float(f1_score(yte, yp, average="macro", labels=C.CLASES, zero_division=0)),
                 "por_clase": classification_report(yte, yp, labels=C.CLASES, output_dict=True, zero_division=0),
                 "matriz_confusion": {"etiquetas": C.CLASES, "filas_real_columnas_pred": cm.tolist()}},
        "referencia_regla_umbral_test": {"accuracy": float((yr == yte).mean()),
                                         "precision_macro": float(precision_score(yte, yr, average="macro", labels=C.CLASES, zero_division=0)),
                                         "recall_macro": float(recall_score(yte, yr, average="macro", labels=C.CLASES, zero_division=0)),
                                         "f1_macro": float(f1_score(yte, yr, average="macro", labels=C.CLASES, zero_division=0)),
                                         "por_clase": classification_report(yte, yr, labels=C.CLASES, output_dict=True, zero_division=0)},
        "latencia_prediccion_ms": lat_ms,
        "cv_resultados": pd.DataFrame(gs.cv_results_)[["params", "mean_test_score", "std_test_score", "mean_train_score"]].astype({"params": str}).to_dict("records"),
    }
    joblib.dump({"modelo": mod, "entradas": C.COLS_SVM, "clases": C.CLASES}, MODELOS / "svm_obstaculos.joblib")
    guardar_json(res, "metricas_svm.json")
    print(classification_report(yte, yp, labels=C.CLASES, digits=3, zero_division=0))
    print("matriz (filas real, cols pred)", C.CLASES, "\n", cm)
    print("regla umbral f1_macro", round(res["referencia_regla_umbral_test"]["f1_macro"], 4), "latencia_ms", round(lat_ms, 3))
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
    for k, (M, t, fmt) in enumerate([(cm, "conteos", "d"), (cm / cm.sum(1, keepdims=True), "normalizada por fila (recall)", ".2f")]):
        ax[k].imshow(M, cmap="Blues")
        for i in range(len(C.CLASES)):
            for j in range(len(C.CLASES)):
                ax[k].text(j, i, format(M[i, j], fmt), ha="center", va="center", color="white" if M[i, j] > M.max() / 2 else "black", fontsize=9)
        ax[k].set_xticks(range(4)); ax[k].set_yticks(range(4))
        ax[k].set_xticklabels([c.replace("obstaculo_", "obs_") for c in C.CLASES], rotation=20)
        ax[k].set_yticklabels([c.replace("obstaculo_", "obs_") for c in C.CLASES])
        ax[k].set_xlabel("predicho"); ax[k].set_ylabel("real"); ax[k].set_title(t)
    fig.suptitle(f"SVM {gs.best_params_} - Test ({len(te)} muestras)")
    fig.tight_layout(); fig.savefig(FIG / "svm_matriz_confusion.png", dpi=150); plt.close(fig)
    cvr = pd.DataFrame(gs.cv_results_)
    rbf = cvr[(cvr.param_svm__kernel == "rbf") & (cvr.param_svm__class_weight.astype(str) == str(gs.best_params_["svm__class_weight"]))].copy()
    rbf["g"] = rbf.param_svm__gamma.astype(str)
    piv = rbf.pivot_table(index="param_svm__C", columns="g", values="mean_test_score")
    fig, ax = plt.subplots(figsize=(6, 4))
    im = ax.imshow(piv.values, cmap="viridis")
    ax.set_xticks(range(piv.shape[1])); ax.set_xticklabels(piv.columns); ax.set_yticks(range(piv.shape[0])); ax.set_yticklabels(piv.index)
    for i in range(piv.shape[0]):
        for j in range(piv.shape[1]):
            ax.text(j, i, f"{piv.values[i, j]:.3f}", ha="center", va="center", color="w")
    ax.set_xlabel("gamma"); ax.set_ylabel("C"); ax.set_title(f"F1 macro (CV por episodio) - RBF, class_weight={gs.best_params_['svm__class_weight']}"); fig.colorbar(im)
    fig.tight_layout(); fig.savefig(FIG / "svm_rejilla_C_gamma.png", dpi=150); plt.close(fig)


def metricas_modelos(df):
    """Métricas de los modelos congelados (regresión y SVM) sobre un DataFrame del mismo formato que el dataset."""
    reg = joblib.load(MODELOS / "regresion_vw.joblib")
    sv = joblib.load(MODELOS / "svm_obstaculos.joblib")
    Y = df[SALIDAS].values
    Yp = reg["modelo"].predict(df[C.COLS_REG].values)
    Yp[:, 0] = np.clip(Yp[:, 0], 0, C.V_MAX)
    Yp[:, 1] = np.clip(Yp[:, 1], -C.W_MAX, C.W_MAX)
    y, yp = df.clase.values, sv["modelo"].predict(df[C.COLS_SVM].values)
    yr = regla_umbral(df)
    return {
        "filas": len(df), "episodios": int(df.episodio.nunique()),
        "episodios_por_modo": df.groupby("modo").episodio.nunique().to_dict(),
        "clases": df.clase.value_counts().to_dict(),
        "regresion": metricas_reg(Y, Yp),
        "regresion_referencia_media_train": metricas_reg(Y, np.tile(cargar()[0][SALIDAS].values.mean(0), (len(Y), 1))),
        "svm": {"accuracy": float((yp == y).mean()),
                "precision_macro": float(precision_score(y, yp, average="macro", labels=C.CLASES, zero_division=0)),
                "recall_macro": float(recall_score(y, yp, average="macro", labels=C.CLASES, zero_division=0)),
                "f1_macro": float(f1_score(y, yp, average="macro", labels=C.CLASES, zero_division=0)),
                "por_clase": classification_report(y, yp, labels=C.CLASES, output_dict=True, zero_division=0),
                "matriz_confusion": {"etiquetas": C.CLASES, "filas_real_columnas_pred": confusion_matrix(y, yp, labels=C.CLASES).tolist()}},
        "regla_umbral": {"f1_macro": float(f1_score(y, yr, average="macro", labels=C.CLASES, zero_division=0)),
                         "precision_macro": float(precision_score(y, yr, average="macro", labels=C.CLASES, zero_division=0))},
    }


def evaluar_final(validar=False):
    import hashlib
    if validar:  # comprobación del código con el Test de desarrollo (debe reproducir metricas_*.json)
        _, te = cargar()
        m = metricas_modelos(te)
        print("VALIDACION (test desarrollo): MSE v=%.5f w=%.4f | SVM precision_macro=%.4f acc=%.4f" % (
            m["regresion"]["v"]["MSE"], m["regresion"]["w"]["MSE"], m["svm"]["precision_macro"], m["svm"]["accuracy"]))
        return
    salida = MODELOS / "metricas_test_final.json"
    if salida.exists():
        raise SystemExit("El Test final ya fue evaluado (modelos/metricas_test_final.json). No se repite.")
    archivos = sorted((DATOS / "test_final").glob("ep_s*.csv"))
    df = pd.concat([pd.read_csv(f) for f in archivos], ignore_index=True)
    ep_dev = set(pd.read_csv(DATOS / "particion.csv").episodio)
    assert not (set(df.episodio) & ep_dev), "episodios del Test final repetidos en el dataset de desarrollo"
    huellas = {f: hashlib.sha256((MODELOS / f).read_bytes()).hexdigest() for f in ["regresion_vw.joblib", "svm_obstaculos.joblib"]}
    m = metricas_modelos(df)
    m.update({"archivos": [f.name for f in archivos], "sha256_modelos_evaluados": huellas,
              "nota": "Episodios nuevos (semillas 41-46) recolectados el 31/10/2026 tras congelar los modelos; evaluación única."})
    guardar_json(m, salida.name)
    cm = np.array(m["svm"]["matriz_confusion"]["filas_real_columnas_pred"])
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
    for k, (M, t, fmt) in enumerate([(cm, "conteos", "d"), (cm / cm.sum(1, keepdims=True), "normalizada por fila (recall)", ".2f")]):
        ax[k].imshow(M, cmap="Greens")
        for i in range(4):
            for j in range(4):
                ax[k].text(j, i, format(M[i, j], fmt), ha="center", va="center", color="white" if M[i, j] > M.max() / 2 else "black", fontsize=9)
        et = [c.replace("obstaculo_", "obs_") for c in C.CLASES]
        ax[k].set_xticks(range(4)); ax[k].set_yticks(range(4)); ax[k].set_xticklabels(et, rotation=20); ax[k].set_yticklabels(et)
        ax[k].set_xlabel("predicho"); ax[k].set_ylabel("real"); ax[k].set_title(t)
    fig.suptitle(f"SVM - Test final independiente ({m['filas']} muestras, {m['episodios']} episodios nuevos)")
    fig.tight_layout(); fig.savefig(FIG / "svm_matriz_confusion_test_final.png", dpi=150); plt.close(fig)
    print(json.dumps({k: m[k] for k in ["filas", "episodios", "episodios_por_modo", "clases", "regresion", "regla_umbral"]}, indent=1))
    print(json.dumps({k: v for k, v in m["svm"].items() if k != "por_clase"}, indent=1))
    print({c: {q: round(m["svm"]["por_clase"][c][q], 3) for q in ["precision", "recall"]} for c in C.CLASES})


def _macro(cm):
    """accuracy y métricas macro a partir de una matriz de confusión 4x4 (filas real, columnas predicho)."""
    tp = np.diag(cm).astype(float)
    pred, real = cm.sum(0).astype(float), cm.sum(1).astype(float)
    prec = np.divide(tp, pred, out=np.zeros_like(tp), where=pred > 0)
    rec = np.divide(tp, real, out=np.zeros_like(tp), where=real > 0)
    f1 = np.divide(2 * prec * rec, prec + rec, out=np.zeros_like(tp), where=(prec + rec) > 0)
    return float(tp.sum() / cm.sum()), float(prec.mean()), float(rec.mean()), float(f1.mean())


def incertidumbre(B=2000):
    reg = joblib.load(MODELOS / "regresion_vw.joblib")["modelo"]
    sv = joblib.load(MODELOS / "svm_obstaculos.joblib")["modelo"]
    _, dev = cargar()
    fin = pd.concat([pd.read_csv(f) for f in sorted((DATOS / "test_final").glob("ep_s*.csv"))], ignore_index=True)
    rng = np.random.default_rng(SEMILLA)
    idx = {c: i for i, c in enumerate(C.CLASES)}

    def por_episodio(df):
        """Suficientes estadísticos por episodio: n, suma de errores² de v y w, matriz de confusión."""
        Yp = reg.predict(df[C.COLS_REG].values)
        pv, pw = np.clip(Yp[:, 0], 0, C.V_MAX), np.clip(Yp[:, 1], -C.W_MAX, C.W_MAX)
        pc = sv.predict(df[C.COLS_SVM].values)
        ep = df.episodio.values
        ids = np.unique(ep)
        n = np.zeros(len(ids)); sv_ = np.zeros(len(ids)); sw = np.zeros(len(ids)); cm = np.zeros((len(ids), 4, 4))
        pos = {e: k for k, e in enumerate(ids)}
        for e, yv, yw, a, b, yc, qc in zip(ep, df.v.values, df.w.values, pv, pw, df.clase.values, pc):
            k = pos[e]; n[k] += 1; sv_[k] += (yv - a) ** 2; sw[k] += (yw - b) ** 2; cm[k, idx[yc], idx[qc]] += 1
        return n, sv_, sw, cm

    def metricas(n, sv_, sw, cm):
        acc, p, r, f = _macro(cm)
        return {"MSE_v": sv_ / n, "MSE_w": sw / n, "accuracy": acc, "precision_macro": p, "recall_macro": r, "f1_macro": f}

    conjuntos = {"desarrollo": por_episodio(dev), "final": por_episodio(fin)}
    res = {"B": B, "unidad_de_remuestreo": "episodio", "semilla": SEMILLA,
           "episodios": {k: int(len(v[0])) for k, v in conjuntos.items()}}
    muestras = {}
    for k, (n, sv_, sw, cm) in conjuntos.items():
        punto = metricas(n.sum(), sv_.sum(), sw.sum(), cm.sum(0))
        filas = []
        for _ in range(B):
            sel = rng.integers(0, len(n), len(n))
            filas.append(metricas(n[sel].sum(), sv_[sel].sum(), sw[sel].sum(), cm[sel].sum(0)))
        muestras[k] = pd.DataFrame(filas)
        res[k] = {m: {"valor": float(punto[m]), "ic95": [float(muestras[k][m].quantile(0.025)), float(muestras[k][m].quantile(0.975))]}
                  for m in punto}
    dd = muestras["final"] - muestras["desarrollo"]
    res["diferencia_final_menos_desarrollo"] = {m: {"valor": res["final"][m]["valor"] - res["desarrollo"][m]["valor"],
                                                    "ic95": [float(dd[m].quantile(0.025)), float(dd[m].quantile(0.975))]} for m in dd}
    res["nota"] = ("Los dos conjuntos no son idénticos en distribución (el Test final tiene más filas de exploración y "
                   "más obstáculos), por lo que la diferencia no mide por sí sola el sesgo de haber reutilizado el Test "
                   "de desarrollo; solo describe la variabilidad entre conjuntos de episodios. No se tomó ninguna decisión "
                   "con estos resultados.")
    guardar_json(res, "incertidumbre_bootstrap.json")
    for k in ["desarrollo", "final", "diferencia_final_menos_desarrollo"]:
        print(k, {m: (round(v["valor"], 5), [round(x, 5) for x in v["ic95"]]) for m, v in res[k].items()})


if __name__ == "__main__":
    if sys.argv[1] == "regresion_cv":
        regresion_cv(sys.argv[2])
    else:
        if sys.argv[1] == "incertidumbre":
            incertidumbre()
        elif sys.argv[1] == "evaluar_final":
            evaluar_final(validar="--validar-con-test-desarrollo" in sys.argv)
        else:
            {"preparar": preparar, "regresion": regresion, "svm": svm}[sys.argv[1]]()
