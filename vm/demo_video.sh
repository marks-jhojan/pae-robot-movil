#!/bin/bash
# Uso: bash vm/demo_video.sh ESCENARIO DURACION_S
# Corrida demostrativa con interfaz gráfica (gzclient) y grabación de su ventana. Requiere sesión gráfica.
ESC=$1; DUR=${2:-32}
D="$(cd "$(dirname "$0")/.." && pwd)"; cd "$D"
export DISPLAY=${DISPLAY:-:0}; export XAUTHORITY=${XAUTHORITY:-$(ls /run/user/$(id -u)/.mutter-Xwaylandauth.* 2>/dev/null | head -1)}
source "$D/vm/entorno.sh"; export ROS_DOMAIN_ID=70 GAZEBO_MASTER_URI=http://127.0.0.1:11390
OUT=evidencias/video; mkdir -p $OUT/corridas
ros2 launch simulacion/sim.launch.py mundo:=arena gui:=true > /tmp/vid_sim.log 2>&1 & LP=$!
sleep 16
N=e${ESC}_demo
python3 nodos/guardian_cmd_vel.py --registro $OUT/corridas/${N}_guardian.csv > /tmp/vid_guardian.log 2>&1 & GP=$!
python3 nodos/nodo_navegacion_ia.py --modelos modelos --registro $OUT/corridas/${N}_nodo.csv > /tmp/vid_nodo.log 2>&1 & NP=$!
sleep 3
python3 herramientas/captura_gazebo.py --salida $OUT --duracion $DUR --fps 10 --nombre video_E$ESC --capturas 1,8,14,20 > /tmp/cap.log 2>&1 & CP=$!
sleep 1
python3 nodos/experimentos.py --escenario $ESC --rep 9 --salida $OUT/corridas
wait $CP; cat /tmp/cap.log
kill -INT $NP; sleep 1; kill -INT $GP; kill -INT $LP; sleep 3; pkill -f gzclient; pkill -f gzserver; true
for f in $OUT/captura_t*.png; do mv "$f" "$OUT/E${ESC}_$(basename $f)"; done
# Copia a la carpeta compartida de VMware, solo si existe (entorno de los autores)
if [ -d /mnt/hgfs/IA/PAE_Robot_Movil ] && [ -z "$PAE_SIN_COPIA" ]; then mkdir -p /mnt/hgfs/IA/PAE_Robot_Movil/$OUT; cp -r $OUT/. /mnt/hgfs/IA/PAE_Robot_Movil/$OUT/; fi
