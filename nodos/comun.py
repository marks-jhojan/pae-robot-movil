"""Funciones compartidas: características del LIDAR, geometría real de la escena,
etiquetado de obstáculos (verdad del simulador) y controlador experto.

Convenciones
- Marco del robot: x hacia delante, y a la izquierda; ángulos en rad, positivos a la izquierda.
- LaserScan de 360 muestras en [-pi, pi). Lecturas inf/nan se sustituyen por range_max.
"""
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "simulacion"))
from generar_modelos import OBSTACULOS  # noqa: E402  (misma geometría que el mundo)

ARENA = 2.95                 # cara interior de las paredes [m]
V_MAX, W_MAX = 0.26, 1.6     # límites del robot [m/s], [rad/s]
RADIO_ROBOT = 0.12           # radio equivalente para detectar colisión [m]
TOL_META = 0.15              # meta alcanzada [m]

N_SECTORES = 12              # sectores de 30°, centrados en 0°, 30°, ..., 330°
NOMBRES_SECTORES = [f"s{int(i * 360 / N_SECTORES):03d}" for i in range(N_SECTORES)]
COLS_META = ["d_meta", "sin_e", "cos_e"]
COLS_REG = COLS_META + NOMBRES_SECTORES          # entradas de la regresión
COLS_SVM = list(NOMBRES_SECTORES)                # entradas del SVM (solo sensor)
CLASES = ["libre", "obstaculo_frontal", "obstaculo_izq", "obstaculo_der"]

# Criterio de etiquetado (verdad del simulador, NO el LIDAR)
CONO_FRONTAL = math.radians(30)
LATERAL_MAX = math.radians(100)
D_FRONTAL, D_LATERAL = 0.55, 0.35


def envolver(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def limpiar_scan(ranges, range_max):
    r = np.asarray(ranges, dtype=float)
    r[~np.isfinite(r)] = range_max
    return np.clip(r, 0.0, range_max)


def angulos_scan(n, angle_min, inc):
    return envolver_arr(angle_min + inc * np.arange(n))


def envolver_arr(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def sectores(r, ang):
    """Distancia mínima por sector de 30° (12 valores, s000 = frente)."""
    ancho = 2 * math.pi / N_SECTORES
    out = np.empty(N_SECTORES)
    for i in range(N_SECTORES):
        c = i * ancho
        m = np.abs(envolver_arr(ang - c)) <= ancho / 2
        out[i] = r[m].min()
    return out


def caracteristicas_meta(x, y, yaw, gx, gy):
    d = math.hypot(gx - x, gy - y)
    e = envolver(math.atan2(gy - y, gx - x) - yaw)
    return d, e, [d, math.sin(e), math.cos(e)]


# ---------------- Geometría real (verdad del simulador) ----------------
def puntos_cercanos(x, y, yaw, poses_obs):
    """Lista (distancia a superficie, rumbo relativo) de paredes y obstáculos.
    poses_obs: dict nombre -> (ox, oy) de obstáculos dentro de la arena."""
    pts = []
    for nombre, tipo, d in OBSTACULOS:
        if nombre not in poses_obs:
            continue
        ox, oy = poses_obs[nombre]
        if tipo == "cil":
            dist = math.hypot(ox - x, oy - y) - d
            px, py = ox, oy
        else:  # caja alineada a los ejes, lado d
            h = d / 2
            px = min(max(x, ox - h), ox + h)
            py = min(max(y, oy - h), oy + h)
            dist = math.hypot(px - x, py - y)
        pts.append((dist, envolver(math.atan2(py - y, px - x) - yaw)))
    for px, py, dist in ((ARENA, y, ARENA - x), (-ARENA, y, ARENA + x),
                         (x, ARENA, ARENA - y), (x, -ARENA, ARENA + y)):
        pts.append((dist, envolver(math.atan2(py - y, px - x) - yaw)))
    return pts


def etiqueta_real(pts):
    """Clase del entorno inmediato según la geometría real (prioridad: frontal)."""
    if any(abs(b) <= CONO_FRONTAL and d < D_FRONTAL for d, b in pts):
        return "obstaculo_frontal"
    izq = min((d for d, b in pts if CONO_FRONTAL < b <= LATERAL_MAX and d < D_LATERAL), default=None)
    der = min((d for d, b in pts if -LATERAL_MAX <= b < -CONO_FRONTAL and d < D_LATERAL), default=None)
    if izq is not None and (der is None or izq <= der):
        return "obstaculo_izq"
    if der is not None:
        return "obstaculo_der"
    return "libre"


# ---------------- Controlador experto (genera las etiquetas v, w) ----------------
CANDIDATOS = np.radians(np.arange(-90, 91, 5))
VENTANA = math.radians(25)
D_REPULSION = 0.40      # distancia lateral a partir de la cual se repele [m]


def experto(r, ang, d_meta, e):
    """Ir a la meta con evasión reactiva tipo VFH simplificado sobre el LIDAR,
    más repulsión lateral. Devuelve (v, w). Es no lineal (argmin, saturaciones, términos
    de repulsión por umbral): por eso la regresión no es trivial."""
    holgura = np.array([r[np.abs(envolver_arr(ang - c)) <= VENTANA].min() for c in CANDIDATOS])
    costo = np.abs(CANDIDATOS - e) + 2.0 * np.clip(1.0 - holgura, 0, None)
    validos = holgura >= 0.45
    if validos.any():
        th = CANDIDATOS[np.argmin(np.where(validos, costo, np.inf))]
    else:  # encerrado: girar en sitio hacia el lado más despejado
        th = math.copysign(math.pi / 2, holgura[CANDIDATOS > 0].mean() - holgura[CANDIDATOS < 0].mean())
    if abs(e) > math.radians(100) and validos.any():  # meta detrás: girar hacia ella
        th = math.copysign(math.pi / 2, e)
    # Repulsión lateral: obstáculos entre 30° y 120° a cada lado empujan hacia el lado contrario
    lado = (np.abs(ang) >= math.radians(30)) & (np.abs(ang) <= math.radians(120)) & (r < D_REPULSION)
    w_rep = -1.5 * float(np.sum(np.sign(ang[lado]) * (D_REPULSION - r[lado]) / D_REPULSION)) / 10.0
    w = float(np.clip(2.0 * th + w_rep, -W_MAX, W_MAX))
    frente = r[np.abs(ang) <= math.radians(25)].min()
    lateral = r[(np.abs(ang) > math.radians(25)) & (np.abs(ang) <= math.radians(110))].min()
    v = (V_MAX * min(1.0, d_meta / 0.6) * max(0.0, math.cos(th)) ** 2
         * float(np.clip((frente - 0.22) / 0.5, 0, 1)) * float(np.clip((lateral - 0.12) / 0.2, 0.25, 1)))
    if d_meta < TOL_META:
        v, w = 0.0, 0.0
    return float(v), w


# ---------------- Generación de escenas aleatorias ----------------
def generar_escena(rng, n_min=3, n_max=6, en_ruta=(1, 2)):
    """Devuelve (inicio(x,y,yaw), meta(x,y), {obstáculo: (x,y)}) sin solapes.
    Coloca en_ruta obstáculos cerca del segmento inicio-meta para forzar evasiones."""
    lim = ARENA - 0.45
    while True:
        sx, sy = rng.uniform(-lim, lim, 2)
        gx, gy = rng.uniform(-lim, lim, 2)
        if math.hypot(gx - sx, gy - sy) >= 2.5:
            break
    yaw = rng.uniform(-math.pi, math.pi)
    n = int(rng.integers(n_min, n_max + 1))
    elegidos = rng.permutation(len(OBSTACULOS))[:n]
    poses, k_ruta = {}, int(rng.integers(en_ruta[0], en_ruta[1] + 1))
    for j, idx in enumerate(elegidos):
        nombre, _, d = OBSTACULOS[idx]
        for _ in range(200):
            if j < k_ruta:
                f = rng.uniform(0.3, 0.7)
                lat = rng.uniform(-0.3, 0.3)
                ux, uy = (gx - sx), (gy - sy)
                L = math.hypot(ux, uy)
                ox = sx + f * ux - lat * uy / L
                oy = sy + f * uy + lat * ux / L
            else:
                ox, oy = rng.uniform(-lim, lim, 2)
            ok = (abs(ox) < lim and abs(oy) < lim and math.hypot(ox - sx, oy - sy) > 0.6
                  and math.hypot(ox - gx, oy - gy) > 0.6
                  and all(math.hypot(ox - px, oy - py) > 0.75 for px, py in poses.values()))
            if ok:
                poses[nombre] = (float(ox), float(oy))
                break
    return (float(sx), float(sy), float(yaw)), (float(gx), float(gy)), poses


# ---------------- Separación del contorno (geometría del URDF) ----------------
# Huella en planta del robot en su marco (x adelante, y izquierda), igual a robot_diferencial.urdf, como unión de
# tres rectángulos convexos: chasis x ∈ [-0.15, 0.07], y ∈ [-0.08, 0.08]; ruedas x ∈ [-0.035, 0.035], |y| ∈ [0.08, 0.10].
# La rueda loca (r = 0.017 en x = -0.12) y el LIDAR (r = 0.03 en el origen) quedan dentro del chasis.
# Obstáculos y paredes miden 0.5 m de alto: toda la altura del robot puede tocarlos.
HUELLA = [((-0.15, 0.07), (-0.08, 0.08)), ((-0.035, 0.035), (0.08, 0.10)), ((-0.035, 0.035), (-0.10, -0.08))]


def _poligonos(x, y, yaw):
    c, s = math.cos(yaw), math.sin(yaw)
    out = []
    for (x0, x1), (y0, y1) in HUELLA:
        v = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]])
        out.append(np.c_[x + c * v[:, 0] - s * v[:, 1], y + s * v[:, 0] + c * v[:, 1]])
    return out


def _dist_punto_segmento(p, a, b):
    ab = b - a
    t = np.clip(np.dot(p - a, ab) / np.dot(ab, ab), 0.0, 1.0)
    return float(np.hypot(*(p - (a + t * ab))))


def _dentro(p, poli):
    """Punto dentro de un polígono convexo (vértices en orden antihorario)."""
    for i in range(len(poli)):
        a, b = poli[i], poli[(i + 1) % len(poli)]
        if (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0]) < 0:
            return False
    return True


def _dist_borde(p, poli):
    return min(_dist_punto_segmento(p, poli[i], poli[(i + 1) % len(poli)]) for i in range(len(poli)))


def _sep_poligono_circulo(poli, c, r):
    """Un polígono convexo y un círculo: distancia libre o, si se solapan, menos la traslación mínima que los separa
    (centro dentro: distancia del centro al borde + r; centro fuera: r - distancia)."""
    d = _dist_borde(c, poli)
    return -(r + d) if _dentro(c, poli) else d - r


def _sep_poligonos(A, B):
    """Dos polígonos convexos: distancia mínima si no se tocan; si se solapan, menos la traslación mínima que los
    separa (teorema del eje separador). En cada eje, la traslación necesaria es min(máxA - mínB, máxB - mínA), que
    también es correcta cuando una proyección contiene a la otra (la longitud del solape no lo es)."""
    ejes = []
    for P_ in (A, B):
        for i in range(len(P_)):
            e = P_[(i + 1) % len(P_)] - P_[i]
            ejes.append(np.array([-e[1], e[0]]) / np.hypot(*e))
    solape = np.inf
    for n in ejes:
        pa, pb = A @ n, B @ n
        o = min(pa.max() - pb.min(), pb.max() - pa.min())
        if o <= 0:
            solape = None
            break
        solape = min(solape, o)
    if solape is not None:
        return -float(solape)
    d = min(min(_dist_borde(p, B) for p in A), min(_dist_borde(p, A) for p in B))
    return float(d)


# --------------------------------------------------------------- penetración de la UNIÓN chasis + ruedas
# El robot es la unión de tres rectángulos A_i. Trasladado t, el componente i solapa al obstáculo O si y solo si t está
# en el interior de M_i = O ⊕ (−A_i) (suma de Minkowski). La traslación mínima que separa TODO el robot es el punto
# de menor norma fuera del interior de la unión de los M_i. Ese punto está en el borde de la unión: o es el punto más
# cercano al origen de un tramo del borde de algún M_i (segmento o arco), o es una intersección de bordes de dos M_i.
# Se generan todos esos candidatos y se elige el de menor norma que no esté dentro de ningún M_i.

def _envolvente(p):
    """Envolvente convexa (antihoraria) de un conjunto de puntos 2D."""
    p = sorted(set(map(tuple, np.round(p, 12))))
    if len(p) <= 2:
        return np.array(p)
    cruz = lambda o, a, b: (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
    inf, sup = [], []
    for q in p:
        while len(inf) >= 2 and cruz(inf[-2], inf[-1], q) <= 0:
            inf.pop()
        inf.append(q)
    for q in reversed(p):
        while len(sup) >= 2 and cruz(sup[-2], sup[-1], q) <= 0:
            sup.pop()
        sup.append(q)
    return np.array(inf[:-1] + sup[:-1])


def _dist_con_signo(p, poli):
    """Distancia con signo de un punto a un polígono convexo (negativa dentro)."""
    d = _dist_borde(p, poli)
    return -d if _dentro(p, poli) else d


def _proy_segmento(a, b):
    ab = b - a
    t = np.clip(np.dot(-a, ab) / np.dot(ab, ab), 0.0, 1.0)
    return a + t * ab


def _cortes_rectas(a1, b1, a2, b2):
    d1, d2 = b1 - a1, b2 - a2
    den = d1[0] * d2[1] - d1[1] * d2[0]
    if abs(den) < 1e-15:
        return []
    t = ((a2[0] - a1[0]) * d2[1] - (a2[1] - a1[1]) * d2[0]) / den
    return [a1 + t * d1]


def _cortes_recta_circulo(a, b, c, r):
    d = b - a
    f = a - c
    A, B, Cc = d @ d, 2 * f @ d, f @ f - r * r
    disc = B * B - 4 * A * Cc
    if disc < 0:
        return []
    s = math.sqrt(disc)
    return [a + ((-B - s) / (2 * A)) * d, a + ((-B + s) / (2 * A)) * d]


def _cortes_circulos(c1, r1, c2, r2):
    d = float(np.hypot(*(c2 - c1)))
    if d < 1e-15 or d > r1 + r2 or d < abs(r1 - r2):
        return []
    a = (r1 * r1 - r2 * r2 + d * d) / (2 * d)
    h = math.sqrt(max(r1 * r1 - a * a, 0.0))
    m = c1 + a * (c2 - c1) / d
    perp = np.array([-(c2 - c1)[1], (c2 - c1)[0]]) / d
    return [m + h * perp, m - h * perp]


def _regiones(polis, obstaculo):
    """M_i para cada componente. Devuelve (signed_distance(t), segmentos, círculos) de cada M_i."""
    regs = []
    for A in polis:
        if obstaculo[0] == "poligono":
            M = _envolvente(np.array([o - a for o in obstaculo[1] for a in A]))
            segs = [(M[i], M[(i + 1) % len(M)]) for i in range(len(M))]
            regs.append((lambda t, M=M: _dist_con_signo(t, M), segs, []))
        else:                                     # círculo: M_i = (c − A_i) ⊕ disco(r)
            c, r = obstaculo[1], obstaculo[2]
            P = np.array([c - a for a in A])
            P = _envolvente(P)
            segs, circ = [], []
            for i in range(len(P)):
                a, b = P[i], P[(i + 1) % len(P)]
                e = b - a
                n = np.array([e[1], -e[0]]) / np.hypot(*e)      # normal exterior (polígono antihorario)
                segs.append((a + r * n, b + r * n))
                circ.append((P[i], r))
            regs.append((lambda t, P=P, r=r: _dist_con_signo(t, P) - r, segs, circ))
    return regs


def _penetracion_union(polis, obstaculo, eps=1e-9):
    """Traslación mínima (norma y vector) que deja la unión de polígonos 'polis' sin solape con el obstáculo.
    obstaculo = ("poligono", vértices) o ("circulo", centro, r). Devuelve (0, 0) si no hay solape."""
    regs = _regiones(polis, obstaculo)
    dentro = lambda t: min(sd(t) for sd, _, _ in regs) < -eps
    if not dentro(np.zeros(2)):
        return 0.0, np.zeros(2)
    cand = []
    for _, segs, circ in regs:
        for a, b in segs:
            cand += [a, b, _proy_segmento(a, b)]
        for c, r in circ:
            nc = float(np.hypot(*c))
            cand.append(c - r * c / nc if nc > 1e-15 else c + np.array([r, 0.0]))
    for i in range(len(regs)):
        for j in range(i + 1, len(regs)):
            for a1, b1 in regs[i][1]:
                for a2, b2 in regs[j][1]:
                    cand += _cortes_rectas(a1, b1, a2, b2)
                for c2, r2 in regs[j][2]:
                    cand += _cortes_recta_circulo(a1, b1, c2, r2)
            for c1, r1 in regs[i][2]:
                for a2, b2 in regs[j][1]:
                    cand += _cortes_recta_circulo(a2, b2, c1, r1)
                for c2, r2 in regs[j][2]:
                    cand += _cortes_circulos(c1, r1, c2, r2)
    mejor, vec = np.inf, None
    for t in cand:
        n = float(np.hypot(*t))
        if n < mejor and not dentro(t):
            mejor, vec = n, np.asarray(t, float)
    return mejor, vec


def separacion_contorno(x, y, yaw, poses_obs, con_vector=False):
    """Separación analítica [m] entre el contorno del robot (unión de chasis y ruedas, en planta) y cada obstáculo o
    pared; devuelve la menor y el objeto: (separación, objeto) o, con con_vector, (separación, objeto, vector).
    - Positiva: distancia mínima entre el contorno y el objeto (exacta: mínimo sobre los tres rectángulos).
    - 0: contacto.
    - Negativa: hay solape; su valor absoluto es la PROFUNDIDAD DE PENETRACIÓN de la unión, es decir, la norma de la
      traslación mínima del robot completo que deja de solapar ESE objeto (se calcula con sumas de Minkowski y es
      exacta para polígonos y círculos). Cada objeto se trata por separado: no es la traslación que libera a la vez
      de varios objetos. Cada pared es un semiplano; su penetración es la del vértice más interior."""
    polis = _poligonos(x, y, yaw)
    mejor, quien, vec = np.inf, "", None
    for nombre, tipo, d in OBSTACULOS:
        if nombre not in poses_obs:
            continue
        ox, oy = poses_obs[nombre]
        if tipo == "cil":
            sep = min(_sep_poligono_circulo(pl, np.array([ox, oy]), d) for pl in polis)
            obst = ("circulo", np.array([ox, oy]), d)
        else:
            h = d / 2
            caja = np.array([[ox - h, oy - h], [ox + h, oy - h], [ox + h, oy + h], [ox - h, oy + h]])
            sep = min(_sep_poligonos(pl, caja) for pl in polis)
            obst = ("poligono", caja)
        v = None
        if sep < 0:                       # solape de algún componente: penetración de la unión
            pen, v = _penetracion_union(polis, obst)
            sep = -pen
        if sep < mejor:
            mejor, quien, vec = sep, nombre, v
    vert = np.vstack(polis)
    paredes = {"pared_e": (ARENA - vert[:, 0], (-1, 0)), "pared_o": (ARENA + vert[:, 0], (1, 0)),
               "pared_n": (ARENA - vert[:, 1], (0, -1)), "pared_s": (ARENA + vert[:, 1], (0, 1))}
    for nombre, (m, normal) in paredes.items():
        s = float(np.min(m))
        if s < mejor:
            mejor, quien = s, "pared"
            vec = -s * np.array(normal, float) if s < 0 else None
    return (float(mejor), quien, vec) if con_vector else (float(mejor), quien)


def separacion_contorno_muestreada(x, y, yaw, poses_obs, paso=0.001):
    """Versión anterior (aproximación: contorno muestreado cada 1 mm). Se conserva para contrastar."""
    def rect(x0, x1, y0, y1):
        xs = np.arange(x0, x1 + 1e-9, paso); ys = np.arange(y0, y1 + 1e-9, paso)
        return np.vstack([np.c_[xs, np.full_like(xs, y0)], np.c_[xs, np.full_like(xs, y1)],
                          np.c_[np.full_like(ys, x0), ys], np.c_[np.full_like(ys, x1), ys]])
    pts = np.vstack([rect(a0, a1, b0, b1) for (a0, a1), (b0, b1) in HUELLA])
    c, s = math.cos(yaw), math.sin(yaw)
    px, py = x + c * pts[:, 0] - s * pts[:, 1], y + s * pts[:, 0] + c * pts[:, 1]
    mejor = np.inf
    for nombre, tipo, d in OBSTACULOS:
        if nombre not in poses_obs:
            continue
        ox, oy = poses_obs[nombre]
        if tipo == "cil":
            mejor = min(mejor, float(np.min(np.hypot(px - ox, py - oy)) - d))
        else:
            h = d / 2
            mejor = min(mejor, float(np.min(np.hypot(np.maximum(np.abs(px - ox) - h, 0), np.maximum(np.abs(py - oy) - h, 0)))))
    return min(mejor, float(min(np.min(ARENA - px), np.min(ARENA + px), np.min(ARENA - py), np.min(ARENA + py))))


