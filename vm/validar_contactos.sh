#!/bin/bash
# Uso: bash vm/validar_contactos.sh   -> evidencias/validacion_contactos.json (y copia a la carpeta compartida si existe)
source "$(cd "$(dirname "$0")" && pwd)/entorno.sh"
export ROS_DOMAIN_ID=72 GAZEBO_MASTER_URI=http://127.0.0.1:11392
cd $PAE
ros2 launch simulacion/sim.launch.py mundo:=arena > /tmp/vc_sim.log 2>&1 & LP=$!
sleep 13
python3 herramientas/validar_contactos.py
kill -INT $LP; sleep 3
if [ -d /mnt/hgfs/IA/PAE_Robot_Movil ] && [ -z "$PAE_SIN_COPIA" ]; then cp evidencias/validacion_contactos.json /mnt/hgfs/IA/PAE_Robot_Movil/evidencias/; fi
