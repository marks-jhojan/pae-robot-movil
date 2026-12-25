# Cargar en cada terminal/trabajo:  source <carpeta_del_proyecto>/vm/entorno.sh
source /opt/ros/humble/setup.bash
source /usr/share/gazebo/setup.sh
export ROS_DOMAIN_ID=42
export GAZEBO_MASTER_URI=http://127.0.0.1:11366
export PAE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source $PAE/.venv/bin/activate
export PYTHONPATH=$PAE/nodos:$PYTHONPATH
