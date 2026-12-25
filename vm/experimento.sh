#!/bin/bash
# Uso: bash vm/experimento.sh ESCENARIO "REPS" [INSTANCIA] [MUNDO]
# Variables opcionales:
#   FALLA=excepcion|bloqueo|sin_scan|pausa_fisica|caida_nodo|bloqueo_obstaculo|reloj_congelado   (solo escenario 5)
#   EXP_OUT=carpeta de salida (por defecto evidencias/campana_v7/experimentos; SE SOBRESCRIBEN corridas con el mismo nombre)
#   PAE_SIN_COPIA=1  no copiar resultados a la carpeta compartida de VMware (/mnt/hgfs/IA/...)
# Lanza Gazebo (tiempo real por defecto) y, por cada repetición: guardian_cmd_vel + nodo_navegacion_ia + arnés.
ESC=$1; REPS=$2; IDX=${3:-0}; MUNDO=${4:-arena}
source "$(cd "$(dirname "$0")" && pwd)/entorno.sh"
export ROS_DOMAIN_ID=$((60 + IDX)); export GAZEBO_MASTER_URI=http://127.0.0.1:$((11380 + IDX))
cd $PAE; OUT=${EXP_OUT:-evidencias/campana_v7/experimentos}; mkdir -p $OUT
ros2 launch simulacion/sim.launch.py mundo:=$MUNDO > /tmp/exp_sim_$IDX.log 2>&1 &
LP=$!; sleep 12
NODO_FALLA=""; case "$FALLA" in excepcion|bloqueo|sin_scan|reloj_congelado) NODO_FALLA="--inyectar-falla $FALLA --t-falla 6";; bloqueo_obstaculo) NODO_FALLA="--inyectar-falla bloqueo --t-falla 6";; esac
for R in $REPS; do
  N=$(python3 -c "import sys;sys.path.insert(0,'nodos');import experimentos as e;print(e.nombre_corrida($ESC,$R,'${FALLA}' or None))")
  python3 nodos/guardian_cmd_vel.py --registro $OUT/${N}_guardian.csv > /tmp/guardian_$IDX.log 2>&1 &
  GP=$!
  python3 nodos/nodo_navegacion_ia.py --modelos modelos --registro $OUT/${N}_nodo.csv $NODO_FALLA > /tmp/nodo_$IDX.log 2>&1 &
  NP=$!; sleep 3
  NODO_PID=$NP python3 nodos/experimentos.py --escenario $ESC --rep $R --salida $OUT ${FALLA:+--falla $FALLA}
  kill -INT $NP 2>/dev/null; sleep 1; kill -9 $NP 2>/dev/null; kill -INT $GP; sleep 0.5; kill -9 $GP 2>/dev/null; true
done
kill -INT $LP; sleep 3
# Copia a la carpeta compartida de VMware, solo si existe (entorno de los autores)
if [ -d /mnt/hgfs/IA/PAE_Robot_Movil ] && [ -z "$PAE_SIN_COPIA" ]; then mkdir -p /mnt/hgfs/IA/PAE_Robot_Movil/$OUT; cp $OUT/e${ESC}_* /mnt/hgfs/IA/PAE_Robot_Movil/$OUT/; fi
