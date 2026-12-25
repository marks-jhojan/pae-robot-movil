#!/bin/bash
# Uso: bash vm/recolectar.sh SEMILLA [EPISODIOS] [MAX_WALL] [INSTANCIA]
# Variables opcionales: MODO=aleatorio, TMAX=30, DATOS_DIR=datos/test_final (por defecto datos/crudo)
# Cada instancia usa su propio ROS_DOMAIN_ID y puerto de Gazebo -> se pueden ejecutar en paralelo.
SEM=$1; EPS=${2:-14}; MW=${3:-95}; IDX=${4:-0}
source "$(cd "$(dirname "$0")" && pwd)/entorno.sh"
export ROS_DOMAIN_ID=$((50 + IDX)); export GAZEBO_MASTER_URI=http://127.0.0.1:$((11370 + IDX))
cd $PAE
ros2 launch simulacion/sim.launch.py mundo:=arena_rapida > /tmp/sim_$SEM.log 2>&1 &
LP=$!
sleep 12
python3 nodos/recolector.py --semilla $SEM --episodios $EPS --salida ${DATOS_DIR:-datos/crudo}/ep_s$SEM.csv --max-wall $MW ${MODO:+--modo $MODO} ${TMAX:+--t-max $TMAX}
kill -INT $LP; sleep 3
# Copia a la carpeta compartida de VMware, solo si existe (entorno de los autores)
if [ -d /mnt/hgfs/IA/PAE_Robot_Movil ] && [ -z "$PAE_SIN_COPIA" ]; then mkdir -p /mnt/hgfs/IA/PAE_Robot_Movil/${DATOS_DIR:-datos/crudo}; cp ${DATOS_DIR:-datos/crudo}/ep_s$SEM.csv /mnt/hgfs/IA/PAE_Robot_Movil/${DATOS_DIR:-datos/crudo}/; fi
