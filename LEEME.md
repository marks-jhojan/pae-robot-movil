# PAE — Regresión y SVM para el control de un robot móvil diferencial (ROS 2 + Gazebo)

**Inteligencia Artificial (RIA-704) · Bloque 1 · Universidad Católica de Cuenca**
Estudiantes: Jhojan Vicente Jiménez Armijos · Cristian Emmanuel Lara Chacón — Paralelo 7A

Un robot diferencial simulado en Gazebo con LIDAR 2D navega hacia una meta:
- **SVR-RBF (regresión)** estima `v` y `ω`.
- **SVM-RBF (clasificación)** reconoce la situación de obstáculo (`libre`, `obstaculo_frontal`, `obstaculo_izq`,
  `obstaculo_der`).
- `nodo_navegacion_ia` decide con reglas y una capa de seguridad sobre el LIDAR y publica en `/cmd_vel_ia`. Nunca calcula
  un comando con datos vencidos ni con un reloj inválido. Al inicio del ciclo y justo antes de publicar comprueba:
  - que la referencia de `/clock` se haya recibido hace ≤ 0,1 s de reloj monotónico;
  - que las edades estén entre −20 ms y 250 ms (barrido) o 60 ms (odometría), respecto al tiempo simulado actual.
- `guardian_cmd_vel`, un **proceso aparte**, reenvía a `/cmd_vel` y detiene el robot si los comandos dejan de llegar.

## Entorno verificado

| Elemento | Versión / valor |
|---|---|
| Sistema | Ubuntu 22.04.5 LTS (VM VMware) |
| ROS 2 | Humble |
| Simulador | Gazebo Classic 11.10.2 + `gazebo_ros_pkgs` (`diff_drive`, `ray_sensor`, `bumper`, `state`) |
| Python | 3.10.12, venv con `--system-site-packages` (para `rclpy`) |
| Bibliotecas | `requirements.txt` (scikit-learn 1.5.2, numpy 1.26.4, scipy 1.13.1, pandas 2.3.3, matplotlib 3.9.2) |

No se usa `colcon` ni `xacro`. Los nodos son scripts `rclpy` y el lanzamiento usa `ros2 launch <archivo>`.

## Estructura

```
simulacion/   generar_modelos.py (URDF con LIDAR y sensores de contacto; mundos), robot_diferencial.urdf,
              arena.world (tiempo real), arena_rapida.world (hasta 4x), sim.launch.py, gazebo_params.yaml (/clock 1000 Hz)
nodos/        comun.py (características, etiquetado real, separación analítica del contorno, experto, escenas)
              nodo_navegacion_ia.py (decisión + seguridad + watchdog)  guardian_cmd_vel.py (proceso guardián)
              recolector.py (dataset)  experimentos.py (arnés E1–E5)  escena_ros.py
entrenamiento/entrenar.py   preparar | regresion_cv NOMBRE | regresion | svm | evaluar_final
analisis/     analizar_experimentos.py
herramientas/ captura_gazebo.py (video de gzclient), validar_contactos.py (prueba de sensores de contacto),
              pruebas_geometria.py (pruebas de separacion_contorno, incluida la penetración de la unión),
              pruebas_frescura.py (callback del nodo en memoria: reloj y frescura; no requiere Gazebo)
vm/           entorno.sh, experimento.sh, recolectar.sh, demo_video.sh, validar_contactos.sh,
              sync.sh (solo para el entorno de los autores)
datos/        dataset.csv (48 795 filas, 253 episodios), particion.csv, test_final/ (84 episodios nuevos)
modelos/      regresion_vw.joblib, svm_obstaculos.joblib, metricas_*.json, incertidumbre_bootstrap.json, cv_regresion/
evidencias/   campana_v7/ (VIGENTE: experimentos/ con 41 corridas, resultados_*.csv/json, figuras/, codigo_sha256.txt)
              campana_v6/ (histórica, sin validar el lector de /clock), campana_v5/ (histórica, sin control de frescura),
              figuras/ (modelos), video/, validacion_contactos.json, validacion_geometria.json, validacion_frescura.json
informe/      informe en Word y PDF
```

## Ejecución

```bash
cd <carpeta del proyecto>
python3 -m venv --system-site-packages .venv && .venv/bin/pip install -r requirements.txt
source vm/entorno.sh                      # ROS 2 Humble + Gazebo + venv; PAE = esta carpeta; ROS_DOMAIN_ID=42

# Demostración manual (4 terminales con vm/entorno.sh cargado)
ros2 launch simulacion/sim.launch.py mundo:=arena gui:=true
python3 nodos/guardian_cmd_vel.py
python3 nodos/nodo_navegacion_ia.py --modelos modelos --registro /tmp/nav.csv
ros2 topic pub --once /meta geometry_msgs/msg/PoseStamped "{header: {frame_id: odom}, pose: {position: {x: 2.0, y: 0.0}}}"

# Experimentos (Gazebo + guardián + nodo + arnés). Para auditar SIN escribir en la entrega:
export EXP_OUT=/tmp/aud/experimentos PAE_SIN_COPIA=1
bash vm/experimento.sh 3 "0 1 2 3 4" 0 arena                       # E1..E4
FALLA=reloj_congelado bash vm/experimento.sh 5 "0 1 2" 0 arena     # excepcion|bloqueo|sin_scan|pausa_fisica|caida_nodo|bloqueo_obstaculo|reloj_congelado
python3 analisis/analizar_experimentos.py --entrada /tmp/aud/experimentos --salida /tmp/aud/analisis   # CSV, JSON y figuras
# Reanalizar la campaña entregada sin sobrescribirla:
python3 analisis/analizar_experimentos.py --entrada evidencias/campana_v7/experimentos --salida /tmp/aud/reanalisis_v7
# Validaciones: sensores de contacto (requiere Gazebo; escribe evidencias/validacion_contactos.json) y geometría
PAE_SIN_COPIA=1 bash vm/validar_contactos.sh
PAE_SALIDA_GEOMETRIA=/tmp/aud/geometria.json python3 herramientas/pruebas_geometria.py evidencias/campana_v7/experimentos
python3 herramientas/pruebas_frescura.py --salida /tmp/aud/frescura.json   # requiere ROS 2 (rclpy), no Gazebo

# Entrenamiento y evaluación
python3 entrenamiento/entrenar.py preparar
for m in "media (referencia)" lineal polinomial_g2_ridge polinomial_g3_ridge svr_rbf_C3 svr_rbf_C10; do
  python3 entrenamiento/entrenar.py regresion_cv "$m"; done
python3 entrenamiento/entrenar.py regresion && python3 entrenamiento/entrenar.py svm
python3 entrenamiento/entrenar.py evaluar_final --validar-con-test-desarrollo   # solo comprueba el código
python3 entrenamiento/entrenar.py incertidumbre    # IC95 por remuestreo de episodios (escribe modelos/incertidumbre_bootstrap.json)
# (evaluar_final sin opción se niega a repetir si modelos/metricas_test_final.json ya existe)
```

**Efectos de los scripts (para auditar sin escribir en la entrega, trabajar sobre una copia temporal completa):**
- `vm/experimento.sh` **sobrescribe** las corridas con el mismo nombre en `EXP_OUT`; por defecto es
  `evidencias/campana_v7/experimentos`.
- `analisis/analizar_experimentos.py` escribe todo (CSV, JSON, `figuras/`) en `--salida`; por defecto, la carpeta padre de
  `--entrada`.
- `herramientas/validar_contactos.py`, `pruebas_geometria.py` y `pruebas_frescura.py` escriben por defecto en
  `evidencias/validacion_*.json` (las dos últimas admiten otra ruta: `PAE_SALIDA_GEOMETRIA` y `--salida`);
  `entrenar.py` escribe en `datos/` y `modelos/`.
- `vm/experimento.sh` y `vm/recolectar.sh` copian sus resultados a `/mnt/hgfs/IA/...` solo si esa carpeta existe y
  `PAE_SIN_COPIA` está vacío.
- `vm/sync.sh` tiene rutas fijas del entorno de los autores y usa `rsync --delete` sobre la copia de ejecución.

## Resultados (medidos)

| Componente | Resultado |
|---|---|
| Regresión SVR-RBF (C = 3), **Test final independiente** (84 episodios nuevos, evaluado una vez) | MSE v = 0,00136 (m/s)², R² 0,874 · MSE ω = 0,194 (rad/s)², R² 0,843 |
| SVM RBF (C = 10, γ = 0,03), Test final | accuracy 0,895 · **precision macro 0,792** · recall macro 0,705 · F1 0,743 (regla sin ML: F1 0,648) |
| Test de desarrollo (51 episodios, **consultado más de una vez**) | regresión MSE 0,00146 / 0,167 · SVM precision macro 0,781 |
| Incertidumbre (IC95, episodios) | Test final: MSE v [0,00108; 0,00168] · precision macro [0,755; 0,829] |
| Navegación, campaña v7 (20 corridas, RTF 0,983–0,988) | 20/20 metas · **0 contactos físicos** · separación real mínima observada 50 mm |
| E2, obstáculo frontal | anticipación −494 ± 127 ms (n = 5 mediciones válidas de 5 corridas) |
| E3, obstáculo que aparece | comando 62 ± 22 ms · reacción medida 103 ± 25 ms (máx. 136 ms) |
| Fallas (21 corridas, 7 tipos) | comando cero ≤ 518 ms · parada completa (|v|,|ω| < 0,01 durante 0,2 s) ≤ 619 ms · tras un bloqueo, el primer movimiento usa un barrido de 2–4 ms y evade la caja aparecida durante el bloqueo · con el lector de `/clock` congelado 3 s: 29–30 ciclos rechazados y 0 comandos con movimiento durante la parada |
| Frescura | en comandos con movimiento: barrido ≤ 9 ms, odometría ≤ 29 ms, edad mínima −7 ms, referencia de `/clock` ≤ 11,2 ms |
| Latencia de cómputo | media 3,13 ms · p95 4,02 ms · máx. 9,4 ms (4 997 ciclos) |

Las cifras de la sección 6 y de la conclusión 3 del informe se generan desde `evidencias/campana_v7/resultados_*`, con
redondeo uniforme (mitades hacia arriba).

## Decisiones y trazabilidad

- **Etiquetas.**
  - `v` y `ω` vienen de un controlador experto reactivo (*behavior cloning*).
  - La clase del SVM se calcula con la **geometría real** de Gazebo; el SVM aprende a inferirla desde el LIDAR ruidoso.
- **Datos.**
  - Partición Train/Test por episodio; CV con `GroupKFold` solo en Train; escalado dentro de `Pipeline`.
- **Declaración sobre el Test de desarrollo.** Se consultó más de una vez:
  - una primera versión del SVR se evaluó en él antes de corregir la comparación de candidatos;
  - el SVM con clases balanceadas (precision 0,564) se evaluó en él y se reemplazó por la versión con la proporción
    natural.
  - Por eso se recolectó un **Test final independiente** (semillas 41–46) después de congelar los modelos.
    `evaluar_final` registra las huellas SHA-256 de los modelos evaluados y se niega a repetir la evaluación.
- **Auditoría externa, ronda 3 (01/11/2026) y correcciones:**
  - reloj: la referencia del lector de `/clock` se rechaza si tiene más de 0,1 s de reloj monotónico (RELOJ_VENCIDO) o si
    alguna edad es menor que −20 ms (RELOJ_INCOHERENTE). Pruebas: `herramientas/pruebas_frescura.py` →
    `evidencias/validacion_frescura.json`, más la falla `reloj_congelado` en Gazebo;
  - geometría: penetración de la unión chasis + ruedas como traslación mínima (sumas de Minkowski) y SAT correcto ante
    contención. Pruebas: contraejemplos y 42 solapes verificados → `evidencias/validacion_geometria.json`;
  - E2: el resumen informa el número de valores válidos (`*_n`) y el motivo cuando una medición no aplica;
  - cifras del informe generadas desde los CSV con redondeo uniforme; rutas de la campaña vigente;
  - nueva campaña v7 con el código final. Las campañas v5 y v6 se conservan como históricas.
- **Auditoría externa, ronda 2 (31/10/2026) y correcciones:**
  - 01: los datos vencidos tras un bloqueo se descartan; se mide la edad con un reloj de `/clock` en un hilo propio;
    nueva prueba `bloqueo_obstaculo`;
  - 02: el análisis escribe todo en `--salida`;
  - 03: la parada completa exige v y ω bajos durante 0,2 s;
  - 04: separación analítica con 12 pruebas unitarias; frente a la versión muestreada, diferencia ≤ 0,0016 mm;
  - 05: IC95 por remuestreo de episodios, sin inferir la magnitud del sesgo;
  - 06: el informe ya no propone como mejora el margen de 0,20 m, que ya está aplicado;
  - 07: prueba de contacto controlada para cada rueda y para el chasis.
  - La campaña v5 se conserva en `evidencias/campana_v5/`.
- **Auditoría externa, ronda 1 (31/10/2026) y correcciones:**
  - declaración del Test y Test final independiente;
  - separación real del contorno y sensores de contacto validados (antes: distancia desde el centro y círculo de 0,11 m);
  - emparejamiento por la muestra más cercana;
  - la seguridad se evalúa antes de inferir; los errores de inferencia se capturan;
  - watchdog en un hilo con reloj real; guardián en otro proceso; pruebas con fallas inyectadas;
  - tiempos separados en comando y reacción física; el evento de E3 se acota antes y después del servicio; RTF por corrida;
  - umbral lateral 0,15 → 0,20 m, con avance mínimo para rebasar el obstáculo;
  - scripts con rutas relativas y efectos documentados.
- **Cambios registrados.**
  - `datos/descartado/`: semilla 1, experto sin repulsión; no se usa.
  - `modelos/configuracion_svm_balanceada_descartada.json`: el SVM descartado.
  - `evidencias/_previas_depuracion/` (no se entrega): campañas v0–v4 y videos anteriores, con el motivo de cada
    reemplazo, y `campana_v6a_odom250` (primera v6 con edad de odometría ≤ 250 ms, reemplazada al bajar el umbral a
    60 ms), y `campana_v7_prueba_rtf055` (primer intento de la v7 con el equipo anfitrión cargado). Las evidencias
    vigentes son de la campaña v7, hecha con los archivos de esta entrega (huellas del código en
    `evidencias/campana_v7/codigo_sha256.txt`).
- **Mundo e instrumentación.** Los datos de entrenamiento se recolectaron con obstáculos `<static>` y sin sensores de
  contacto. Después los obstáculos pasaron a cinemáticos, con la misma geometría, y se añadieron los sensores (solo
  miden, no alteran la dinámica).
- **Reproducibilidad.**
  - Semillas fijas: escenas con `default_rng(semilla)`; partición y modelos con `random_state=42`.
  - Gazebo no es determinista bit a bit: repetir las simulaciones da resultados equivalentes, no idénticos.

## Verificación del paquete (01/11/2026, después de la auditoría de la ronda 3)

Desde una copia limpia del ZIP en `/tmp`, con un venv nuevo:
- `MANIFIESTO_SHA256.json`: 573 archivos sin discrepancias, antes y después de regenerar, evaluar y ejecutar las pruebas.
- URDF y mundos regenerados idénticos; `particion.csv` idéntica; `RESUMEN_DATASET COINCIDE`.
- `evaluar_final --validar-con-test-desarrollo` reproduce MSE 0,00146 / 0,1672 y precision 0,7809; `evaluar_final` se
  niega a repetir.
- Pruebas con salida en `/tmp`, ambas `TODOS_OK`:
  - `pruebas_geometria.py`: 16 casos, más 42 solapes de la unión verificados;
  - `pruebas_frescura.py`: 13 casos dirigidos, lector congelado, 5 000 combinaciones aleatorias (152 con movimiento,
    0 violaciones) y revisión de las rutas de publicación.
- Con `PAE_SIN_COPIA=1 EXP_OUT=/tmp/...`:
  - `reloj_congelado` rep 7: meta, 0 contactos, 28 ciclos rechazados, 0 movimientos durante la parada;
  - `bloqueo_obstaculo` rep 7: meta, 0 contactos, 69,8 mm, 12 ciclos vencidos descartados; primer movimiento
    `SVM_FRONTAL_EVADIR` con un barrido de 2 ms.
- Análisis con `--entrada`/`--salida` en `/tmp`. El reanálisis de `campana_v7` reproduce byte a byte los 4 CSV/JSON y
  las 4 figuras.
- Huellas SHA-256 de los 574 archivos de la copia, antes de los experimentos y después del análisis: 0 nuevos,
  0 borrados, 0 modificados.
