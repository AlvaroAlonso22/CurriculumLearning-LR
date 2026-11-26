"""curriculum_rl — ¿Hace falta pasarse el tutorial? Curriculum learning en laberintos.

Módulos
-------
envs/         mapas (``Layout``), dinámica exacta, entorno Gymnasium, generador, encoders
tasks         niveles (``Task``) y su construcción desde YAML
difficulty    dificultad de exploración exacta y ajuste de la fórmula de dificultad
agents/       Q-learning y SARSA tabulares (interfaz común para añadir DQN)
curricula/    estrategias de secuenciación
evaluation    evaluación voraz exacta y Monte Carlo
training      bucle con presupuesto de pasos y evaluación periódica
metrics       jumpstart, time-to-threshold, asintótico, AUC (débil y fuerte), IC 95 %
experiment    estrategias × semillas en paralelo desde un YAML
plotting      figuras
"""

from .tasks import Task, build_tasks

__version__ = "0.1.0"
__all__ = ["Task", "build_tasks"]
