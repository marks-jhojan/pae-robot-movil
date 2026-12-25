#!/bin/bash
# HERRAMIENTA DEL ENTORNO DE LOS AUTORES (no necesaria para ejecutar el proyecto).
# Copia el código desde la carpeta compartida de VMware (ruta fija /mnt/hgfs/IA/PAE_Robot_Movil) a la copia de
# ejecución ~/ia/pae_robot_movil. Usa rsync --delete: borra en la COPIA DE EJECUCIÓN los archivos de código que ya no
# existen en el origen (excluye .venv, datos, modelos, evidencias e informe, que no se tocan). Nunca escribe en el origen.
# Copia el código de la carpeta compartida al disco local de la VM (sin datos pesados ni venv)
SRC=/mnt/hgfs/IA/PAE_Robot_Movil; DST=$HOME/ia/pae_robot_movil
mkdir -p $DST
rsync -a --delete --exclude .venv --exclude datos --exclude modelos --exclude evidencias --exclude informe --exclude __pycache__ $SRC/ $DST/ 2>/dev/null || cp -r $SRC/. $DST/
mkdir -p $DST/datos $DST/modelos $DST/evidencias
