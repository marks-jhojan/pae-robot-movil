# Navegación de un robot móvil con aprendizaje automático

Robot diferencial con LIDAR simulado en Gazebo y ROS 2 Humble. Un SVR estima las velocidades y un SVM reconoce el tipo de obstáculo; una capa de seguridad con proceso guardián detiene el robot ante fallas.

- **Navegación:** 20 de 20 metas y ningún contacto en simulación (campaña v7).
- **SVR:** R² de 0,874 en v y 0,843 en ω sobre el Test final.
- **SVM:** accuracy 0,895 y F1 0,743 sobre el Test final.

Instalación, estructura y resultados completos en [LEEME.md](LEEME.md). Todo es simulación, sin robot físico. El informe que menciona ese archivo no se incluye, aunque aparece en `MANIFIESTO_SHA256.json`. `datos/datos_crudo.zip` guarda los datos sin procesar.

**Autores:** Jhojan Vicente Jiménez Armijos y Cristian Emmanuel Lara Chacón.

## English summary

Differential robot with LIDAR in Gazebo (ROS 2 Humble). An SVR predicts velocities, an SVM classifies obstacles, and a watchdog process stops the robot on faults. In simulation it reached 20 of 20 goals without contact. No physical robot was used.
