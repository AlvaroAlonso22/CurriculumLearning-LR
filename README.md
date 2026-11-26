# ¿Hace falta pasarse el tutorial? Curriculum learning en laberintos

Proyecto final de Aprendizaje por Refuerzo (Máster en IA Aplicada, UC3M, 2026-27).

**Pregunta:** ¿cuándo y cuánto ayuda un curriculum (fácil → difícil) frente a entrenar
directamente en el laberinto difícil, **contando los pasos de los niveles intermedios**?

## Puesta en marcha

```bash
conda env create -f environment.yml      # o: pip install -r requirements.txt && pip install -e .
conda activate curriculum-rl
python -m pytest -q                      # 30 tests, ~3 s
python experiments/run_experiment.py configs/smoke.yaml          # prueba de punta a punta, segundos
```

## Flujo de trabajo

```bash
# 1. Diseñar niveles: ver mapas y dificultad sin entrenar
python experiments/inspect_tasks.py configs/reverse_curriculum.yaml

# 2. Ejecutar estrategias × semillas (en paralelo) → results/<name>/*.csv
python experiments/run_experiment.py configs/reverse_curriculum.yaml --jobs 8

# 3. Figuras → results/<name>/figures/
#    (con --typst se copian también a memoria_typst/figuras/, si tienes la memoria en local)
python experiments/make_figures.py reverse_curriculum

# Estudio de la fórmula de dificultad
python experiments/difficulty_study.py --n 600
```

Un experimento nuevo = un YAML nuevo en `configs/` (niveles, objetivo, encoder, agente,
estrategias). No hace falta tocar código para cambiar niveles, hiperparámetros o estrategias.

## Estructura

```
curriculum_rl/
  envs/layout.py       mapas (S F H G y paredes W), distancias BFS a la meta
  envs/dynamics.py     modelo de transición y cálculos EXACTOS (éxito de una política,
                       del paseo aleatorio y del óptimo) por cadena de Markov
  envs/maze_lake.py    entorno Gymnasium: slip continuo, varias salidas, max_steps
  envs/generator.py    mapas aleatorios resolubles (tamaño, agujeros, distancia)
  envs/encoders.py     representaciones del estado: position, goal_relative,
                       local_view (tabulares) y egocentric (vector, para DQN)
  tasks.py             niveles desde YAML (map / generate / from + start_distance)
  difficulty.py        dificultad de exploración y ajuste de la fórmula
  agents/              Q-learning y SARSA tabulares (interfaz común para DQN)
  curricula/           direct, static, anti, adaptive, teacher_student, random, progression
  evaluation.py        evaluación voraz exacta (y Monte Carlo para validar)
  training.py          bucle con presupuesto de pasos y evaluación periódica
  metrics.py           jumpstart, time-to-threshold, asintótico, AUC; débil y fuerte; IC 95 %
  experiment.py        estrategias × semillas en paralelo, guarda CSV
  plotting.py          figuras
configs/               experimentos (YAML)
experiments/           scripts de línea de comandos
tests/                 python -m pytest -q
results/               salidas (no se versionan; se regeneran)
```

## Decisiones de diseño (y respuesta a los comentarios del profesor)

**Representación escalable del estado.** El entorno devuelve siempre el índice de casilla y
un *encoder* decide qué ve el agente. `position` sirve cuando los niveles comparten mapa (el
*reverse curriculum*: misma tabla Q, salida cada vez más lejos). Para transferir entre mapas de
distinto tamaño están `goal_relative` (desplazamiento a la meta) y `local_view` (vecindario +
dirección a la meta), que significan lo mismo en un 5×5 que en un 12×12, a costa de poder ser
no markovianos (*aliasing*). `egocentric` es la versión vectorial de dimensión fija para DQN.
Ver `configs/size_transfer.yaml`: en una prueba con 3 semillas, `goal_relative` transfiere
bien de 5×5 a 11×11 (directo 0 % de éxito, estático 100 %), mientras que `local_view` recortado
solo aprende en 1 de 3 semillas.

**Fórmula de dificultad.** Con recompensa dispersa, Q-learning con la tabla a cero es un paseo
aleatorio hasta que ve la primera recompensa. Por tanto el número esperado de episodios hasta
el primer éxito es `1 / p_rand`, con `p_rand` la probabilidad de que la política uniforme
llegue a la meta dentro de `max_steps`. Definimos

    D_exp = log10(1 / p_rand)      (órdenes de magnitud de episodios al azar)

y la calculamos **exactamente** (sin simular). Integra todos los mandos (tamaño, agujeros,
distancia, slip, horizonte). Se acompaña de `p_optimal`, el éxito de la política óptima: el
techo del nivel. `difficulty_study.py` ajusta además una fórmula lineal legible sobre los
mandos (R² ≈ 0.85 en un primer estudio con 400 mapas):

    D_exp ≈ -1.45 - 0.60·lado + 13.0·densidad_agujeros + 0.09·slip + 0.52·distancia_salida

**Evaluación exacta.** Como el MDP es conocido, la probabilidad de éxito de la política voraz se
calcula exactamente con la cadena de Markov que induce. Las curvas no tienen ruido de
evaluación y evaluar no gasta pasos de interacción. Se evalúan todos los niveles, lo que
permite estudiar el olvido.

**Transferencia débil y fuerte.** Se registran `total_steps` (todos los niveles; eje de la
transferencia fuerte, la comparación justa) y `target_steps` (solo el objetivo; eje de la
débil). Todas las estrategias tienen el mismo presupuesto. Las semillas son comunes entre
estrategias, así que las comparaciones son pareadas.

**Umbral relativo.** Con resbalamiento, ni el óptimo llega siempre (p. ej. 0.78). Por defecto
`threshold: 0.8` significa el 80 % del éxito óptimo (`threshold_relative: true`).

## Primer resultado (configs/reverse_curriculum.yaml, 10 semillas, 200k pasos)

| Estrategia | AUC fuerte | Éxito final | Pasos hasta umbral (fuerte) |
|---|---|---|---|
| Directo | 0.00 | 0.00 | no lo alcanza |
| Estático | 0.53 | 0.61 | 13.6k |
| Adaptativo | 0.41 | 0.60 | 61k |
| Teacher-Student | 0.38 | 0.63 | 75k |
| Anti-curriculum | 0.00 | 0.00 | no lo alcanza |
| Aleatorio | 0.54 | 0.62 | 19k |
| Progresión | 0.39 | 0.62 | 70k |

En este nivel (D_exp ≈ 5, unos 10⁵ episodios al azar) el directo no encuentra nunca la meta. Es
un punto de partida, no la conclusión: faltan los barridos de dificultad (H4) y la
sensibilidad a los hiperparámetros.

## Para añadir cosas

- **Estrategia nueva:** subclase de `Curriculum` en `curricula/strategies.py` (métodos
  `select` y `update`) y añadirla a `CURRICULA`.
- **Agente nuevo (DQN):** implementar la interfaz `Agent` de `agents/base.py` (`act`,
  `observe`, `greedy_probs`) y usar `encoder: {type: egocentric}`. El bucle, la evaluación
  exacta y las métricas sirven tal cual.
- **Policy reuse (Fernández et al., 2010):** un agente que envuelva a otro y, con
  probabilidad ψ, siga la política del nivel anterior. Usa `on_task_switch` para guardarla.
