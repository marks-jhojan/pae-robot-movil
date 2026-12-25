"""Utilidades ROS 2 para reubicar entidades en Gazebo (servicio /gazebo/set_entity_state)."""
import math

import rclpy
from gazebo_msgs.msg import EntityState
from gazebo_msgs.srv import SetEntityState
from geometry_msgs.msg import Twist

from comun import OBSTACULOS


class Escena:
    def __init__(self, nodo, ejecutor=None):
        """Si el nodo ya gira en un ejecutor (hilo aparte), se pasa 'ejecutor' y se espera la respuesta sin spin."""
        self.nodo, self.ejecutor = nodo, ejecutor
        self.cli = nodo.create_client(SetEntityState, "/gazebo/set_entity_state")
        if not self.cli.wait_for_service(timeout_sec=20.0):
            raise RuntimeError("Servicio /gazebo/set_entity_state no disponible")

    def mover(self, nombre, x, y, yaw=0.0, z=0.0):
        st = EntityState()
        st.name = nombre
        st.pose.position.x, st.pose.position.y, st.pose.position.z = float(x), float(y), float(z)
        st.pose.orientation.z, st.pose.orientation.w = math.sin(yaw / 2), math.cos(yaw / 2)
        st.twist = Twist()
        st.reference_frame = "world"
        fut = self.cli.call_async(SetEntityState.Request(state=st))
        if self.ejecutor is None:
            rclpy.spin_until_future_complete(self.nodo, fut, timeout_sec=5.0)
        else:
            import time
            t0 = time.monotonic()
            while not fut.done() and time.monotonic() - t0 < 5.0:
                time.sleep(0.002)
        return fut.result() is not None and fut.result().success

    def aplicar(self, inicio, poses_obs):
        for i, (nombre, _, _) in enumerate(OBSTACULOS):  # estacionar todos fuera de la arena
            if nombre in poses_obs:
                self.mover(nombre, *poses_obs[nombre], z=0.25)
            else:
                self.mover(nombre, 10 + 2 * i, 10, z=0.25)
        return self.mover("robot", inicio[0], inicio[1], inicio[2], z=0.01)
