#!/usr/bin/env python3
"""Genera el URDF del robot diferencial con LIDAR y los mundos de Gazebo Classic 11.

No se usa xacro (no está instalado en la VM): las inercias se calculan aquí a partir
de geometría y masa, de modo que el URDF es reproducible y verificable.
Uso: python3 generar_modelos.py   (escribe robot_diferencial.urdf, arena.world, arena_rapida.world)
"""
from pathlib import Path

AQUI = Path(__file__).resolve().parent

# ---------------- Parámetros físicos del robot (SI) ----------------
R_RUEDA = 0.035          # radio de rueda [m]
ANCHO_RUEDA = 0.02
SEPARACION = 0.18        # distancia entre ruedas [m]
CHASIS = (0.22, 0.16, 0.06)  # largo, ancho, alto [m]
X_CHASIS = -0.04         # CoM detrás del eje -> estable con una rueda loca trasera
Z_CHASIS = R_RUEDA + 0.03
R_LOCA = 0.017
LIDAR = dict(muestras=360, rango_min=0.12, rango_max=3.5, ruido=0.01, hz=10)


def caja(m, x, y, z):
    return dict(ixx=m*(y*y+z*z)/12, iyy=m*(x*x+z*z)/12, izz=m*(x*x+y*y)/12)


def cilindro(m, r, h):  # eje z
    return dict(ixx=m*(3*r*r+h*h)/12, iyy=m*(3*r*r+h*h)/12, izz=m*r*r/2)


def esfera(m, r):
    i = 2*m*r*r/5
    return dict(ixx=i, iyy=i, izz=i)


def inercial(m, I, xyz="0 0 0", rpy="0 0 0"):
    return (f'<inertial><origin xyz="{xyz}" rpy="{rpy}"/><mass value="{m}"/>'
            f'<inertia ixx="{I["ixx"]:.6e}" ixy="0" ixz="0" iyy="{I["iyy"]:.6e}" iyz="0" izz="{I["izz"]:.6e}"/></inertial>')


def rueda(lado, y):
    return f'''
  <link name="rueda_{lado}">
    <visual><origin rpy="1.5708 0 0"/><geometry><cylinder radius="{R_RUEDA}" length="{ANCHO_RUEDA}"/></geometry><material name="negro"/></visual>
    <collision><origin rpy="1.5708 0 0"/><geometry><cylinder radius="{R_RUEDA}" length="{ANCHO_RUEDA}"/></geometry></collision>
    {inercial(0.1, cilindro(0.1, R_RUEDA, ANCHO_RUEDA), rpy="1.5708 0 0")}
  </link>
  <joint name="junta_rueda_{lado}" type="continuous">
    <parent link="base_link"/><child link="rueda_{lado}"/>
    <origin xyz="0 {y} {R_RUEDA}"/><axis xyz="0 1 0"/>
  </joint>
  <gazebo reference="rueda_{lado}"><mu1>1.0</mu1><mu2>1.0</mu2><kp>1e6</kp><kd>100</kd><material>Gazebo/Black</material></gazebo>'''


def contacto(nombre, referencia, colision):
    """Sensor de contacto de Gazebo (gazebo_ros_bumper) -> /contacto/<nombre> (gazebo_msgs/ContactsState).
    Solo instrumenta: no altera la dinámica. Las colisiones del chasis quedan fusionadas en base_footprint."""
    return f'''
  <gazebo reference="{referencia}">
    <sensor name="contacto_{nombre}" type="contact">
      <always_on>true</always_on><update_rate>100</update_rate>
      <contact><collision>{colision}</collision></contact>
      <plugin name="bumper_{nombre}" filename="libgazebo_ros_bumper.so">
        <ros><namespace>/contacto</namespace><remapping>bumper_states:={nombre}</remapping></ros>
        <frame_name>{referencia}</frame_name>
      </plugin>
    </sensor>
  </gazebo>'''


def urdf():
    L, W, H = CHASIS
    return f'''<?xml version="1.0"?>
<!-- Generado por generar_modelos.py: robot móvil diferencial con LIDAR 2D -->
<robot name="robot_diferencial">
  <material name="azul"><color rgba="0.1 0.3 0.8 1"/></material>
  <material name="negro"><color rgba="0.05 0.05 0.05 1"/></material>
  <material name="gris"><color rgba="0.6 0.6 0.6 1"/></material>
  <link name="base_footprint"/>
  <link name="base_link">
    <visual><origin xyz="{X_CHASIS} 0 {Z_CHASIS}"/><geometry><box size="{L} {W} {H}"/></geometry><material name="azul"/></visual>
    <collision><origin xyz="{X_CHASIS} 0 {Z_CHASIS}"/><geometry><box size="{L} {W} {H}"/></geometry></collision>
    {inercial(1.0, caja(1.0, L, W, H), xyz=f"{X_CHASIS} 0 {Z_CHASIS}")}
  </link>
  <joint name="junta_base" type="fixed"><parent link="base_footprint"/><child link="base_link"/></joint>
  <gazebo reference="base_link"><material>Gazebo/Blue</material></gazebo>
{rueda("izq", SEPARACION/2)}
{rueda("der", -SEPARACION/2)}
  <link name="rueda_loca">
    <visual><geometry><sphere radius="{R_LOCA}"/></geometry><material name="gris"/></visual>
    <collision><geometry><sphere radius="{R_LOCA}"/></geometry></collision>
    {inercial(0.05, esfera(0.05, R_LOCA))}
  </link>
  <joint name="junta_loca" type="fixed"><parent link="base_link"/><child link="rueda_loca"/><origin xyz="-0.12 0 {R_LOCA}"/></joint>
  <gazebo reference="rueda_loca"><mu1>0.0</mu1><mu2>0.0</mu2><material>Gazebo/Grey</material></gazebo>
  <link name="lidar_link">
    <visual><geometry><cylinder radius="0.03" length="0.03"/></geometry><material name="negro"/></visual>
    <collision><geometry><cylinder radius="0.03" length="0.03"/></geometry></collision>
    {inercial(0.1, cilindro(0.1, 0.03, 0.03))}
  </link>
  <joint name="junta_lidar" type="fixed"><parent link="base_link"/><child link="lidar_link"/><origin xyz="0 0 {Z_CHASIS + H/2 + 0.015}"/></joint>
  <gazebo reference="lidar_link">
    <material>Gazebo/DarkGrey</material>
    <sensor name="lidar" type="ray">
      <always_on>true</always_on><visualize>true</visualize><update_rate>{LIDAR["hz"]}</update_rate>
      <ray>
        <scan><horizontal><samples>{LIDAR["muestras"]}</samples><resolution>1</resolution><min_angle>-3.14159</min_angle><max_angle>3.14159</max_angle></horizontal></scan>
        <range><min>{LIDAR["rango_min"]}</min><max>{LIDAR["rango_max"]}</max><resolution>0.01</resolution></range>
        <noise><type>gaussian</type><mean>0.0</mean><stddev>{LIDAR["ruido"]}</stddev></noise>
      </ray>
      <plugin name="lidar_ros" filename="libgazebo_ros_ray_sensor.so">
        <ros><remapping>~/out:=scan</remapping></ros>
        <output_type>sensor_msgs/LaserScan</output_type><frame_name>lidar_link</frame_name>
      </plugin>
    </sensor>
  </gazebo>
{contacto("chasis", "base_link", "base_footprint_fixed_joint_lump__base_link_collision")}
{contacto("rueda_izq", "rueda_izq", "rueda_izq_collision")}
{contacto("rueda_der", "rueda_der", "rueda_der_collision")}
  <gazebo>
    <plugin name="diff_drive" filename="libgazebo_ros_diff_drive.so">
      <update_rate>50</update_rate>
      <left_joint>junta_rueda_izq</left_joint><right_joint>junta_rueda_der</right_joint>
      <wheel_separation>{SEPARACION}</wheel_separation><wheel_diameter>{2*R_RUEDA}</wheel_diameter>
      <max_wheel_torque>2.0</max_wheel_torque><max_wheel_acceleration>4.0</max_wheel_acceleration>
      <command_topic>cmd_vel</command_topic>
      <publish_odom>true</publish_odom><publish_odom_tf>true</publish_odom_tf><publish_wheel_tf>false</publish_wheel_tf>
      <odometry_topic>odom</odometry_topic><odometry_frame>odom</odometry_frame><robot_base_frame>base_footprint</robot_base_frame>
      <odometry_source>1</odometry_source>
    </plugin>
  </gazebo>
</robot>
'''


def pared(nombre, x, y, sx, sy):
    return f'''
    <model name="{nombre}"><static>true</static><pose>{x} {y} 0.25 0 0 0</pose>
      <link name="l"><collision name="c"><geometry><box><size>{sx} {sy} 0.5</size></box></geometry></collision>
      <visual name="v"><geometry><box><size>{sx} {sy} 0.5</size></box></geometry><material><script><uri>file://media/materials/scripts/gazebo.material</uri><name>Gazebo/Wood</name></script></material></visual></link></model>'''


# Obstáculos: se "estacionan" fuera de la arena y el gestor de episodios los reubica con
# /gazebo/set_entity_state. Geometría compartida con nodos/comun.py.
# Son eslabones CINEMÁTICOS (no los mueve la física ni el robot, sin gravedad). Con <static>true</static>
# la colisión se reubicaba pero gzclient no actualizaba su visual; la geometría es idéntica.
OBSTACULOS = [("obs_c0", "cil", 0.15), ("obs_c1", "cil", 0.15), ("obs_c2", "cil", 0.20),
              ("obs_c3", "cil", 0.12), ("obs_b0", "caja", 0.30), ("obs_b1", "caja", 0.40)]


def obstaculo(i, nombre, tipo, d):
    geo = (f"<cylinder><radius>{d}</radius><length>0.5</length></cylinder>" if tipo == "cil"
           else f"<box><size>{d} {d} 0.5</size></box>")
    return f'''
    <model name="{nombre}"><static>false</static><pose>{10 + 2*i} 10 0.25 0 0 0</pose>
      <link name="l"><kinematic>true</kinematic><gravity>false</gravity><collision name="c"><geometry>{geo}</geometry></collision>
      <visual name="v"><geometry>{geo}</geometry><material><script><uri>file://media/materials/scripts/gazebo.material</uri><name>Gazebo/Red</name></script></material></visual></link></model>'''


def mundo(rate):
    A = 3.0  # semiancho de la arena [m] -> arena 6 x 6 m
    paredes = (pared("pared_n", 0, A, 2*A+0.1, 0.1) + pared("pared_s", 0, -A, 2*A+0.1, 0.1)
               + pared("pared_e", A, 0, 0.1, 2*A+0.1) + pared("pared_o", -A, 0, 0.1, 2*A+0.1))
    return f'''<?xml version="1.0"?>
<sdf version="1.6">
  <world name="arena">
    <physics type="ode"><max_step_size>0.001</max_step_size><real_time_factor>1</real_time_factor><real_time_update_rate>{rate}</real_time_update_rate></physics>
    <plugin name="estado" filename="libgazebo_ros_state.so"><ros><namespace>/gazebo</namespace></ros><update_rate>20</update_rate></plugin>
    <include><uri>model://sun</uri></include>
    <include><uri>model://ground_plane</uri></include>
    <gui><camera name="user_camera"><pose>0 -5.0 5.4 0 0.9 1.5708</pose></camera></gui>{paredes}{"".join(obstaculo(i, *o) for i, o in enumerate(OBSTACULOS))}
  </world>
</sdf>
'''


if __name__ == "__main__":
    (AQUI / "robot_diferencial.urdf").write_text(urdf(), encoding="utf-8")
    (AQUI / "arena.world").write_text(mundo(1000), encoding="utf-8")        # tiempo real (experimentos/demo)
    (AQUI / "arena_rapida.world").write_text(mundo(4000), encoding="utf-8")  # hasta 4x (recolección de datos)
    print("URDF y mundos generados en", AQUI)
