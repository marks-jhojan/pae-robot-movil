"""Lanza Gazebo Classic 11 con la arena y el robot diferencial con LIDAR.

Uso: ros2 launch simulacion/sim.launch.py mundo:=arena gui:=false x:=-2.0 y:=0.0 yaw:=0.0
Tópicos resultantes: /scan (LaserScan, 10 Hz), /odom (Odometry, 50 Hz), /cmd_vel (Twist), /clock.
"""
import os
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node

AQUI = os.path.dirname(os.path.abspath(__file__))


def generate_launch_description():
    urdf = os.path.join(AQUI, "robot_diferencial.urdf")
    with open(urdf, encoding="utf-8") as f:
        descripcion = f.read()
    mundo = PathJoinSubstitution([AQUI, [LaunchConfiguration("mundo"), ".world"]])
    return LaunchDescription([
        DeclareLaunchArgument("mundo", default_value="arena"),
        DeclareLaunchArgument("gui", default_value="false"),
        DeclareLaunchArgument("x", default_value="-2.0"),
        DeclareLaunchArgument("y", default_value="0.0"),
        DeclareLaunchArgument("yaw", default_value="0.0"),
        # gazebo_params.yaml: /clock a 1000 Hz (por defecto 10 Hz) -> tiempos de respuesta con resolución de 1 ms.
        # (no se usa "-p": gzserver lo interpreta como su opción --play)
        ExecuteProcess(cmd=["gzserver", "-s", "libgazebo_ros_init.so", "-s", "libgazebo_ros_factory.so", mundo,
                            "--ros-args", "--params-file", os.path.join(AQUI, "gazebo_params.yaml")],
                       output="screen"),
        ExecuteProcess(cmd=["gzclient"], output="screen", condition=IfCondition(LaunchConfiguration("gui"))),
        Node(package="robot_state_publisher", executable="robot_state_publisher", output="screen",
             parameters=[{"robot_description": descripcion, "use_sim_time": True}]),
        Node(package="gazebo_ros", executable="spawn_entity.py", output="screen",
             arguments=["-entity", "robot", "-file", urdf, "-x", LaunchConfiguration("x"),
                        "-y", LaunchConfiguration("y"), "-z", "0.01", "-Y", LaunchConfiguration("yaw")]),
    ])
