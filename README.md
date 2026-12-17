# ¿Hace falta pasarse el tutorial?

Proyecto de Aprendizaje por Refuerzo (Máster en IA Aplicada, UC3M, curso 2026/27), de Susana Suárez Mendoza, Álvaro Alonso Haya y Gabriel Gómez García.

Entrenamos un agente de Q-learning con tabla en mapas de Frozen Lake cada vez más difíciles y miramos si compensa frente a entrenarlo solo en el difícil, contando también los pasos que gasta en los fáciles.

Qué queremos saber, quién hace qué y las fechas están en `PLAN.md`.

## Cómo está

El código común está hecho y probado. E0, E1 y E2 están hechos y `config.py` está relleno con lo que ha salido. Solo los ajustes de las estrategias (partidas por nivel, umbral para subir y los de Teacher-Student) están puestos a ojo, y E5 ha visto que las partidas por nivel y el umbral para subir no cambian el resultado. E3, E4, E5 y E6 están hechos.

## Instalar y abrir

Lo hemos probado con Python 3.14.

```
pip install -r requirements.txt
jupyter lab
```

Los cuadernos están en `cuadernos/` y se ejecutan desde ahí, porque importan los `.py` de la carpeta de arriba. Los entrenamientos van en paralelo y usan todos los núcleos del ordenador menos dos.

## Los cuadernos

| Cuaderno | Qué hace | Cómo está |
| --- | --- | --- |
| `E0_previo` | Comprueba el entorno y saca la fórmula de dificultad | hecho |
| `E1_ajuste` | Elige el alfa y el epsilon sin curriculum | hecho |
| `E2_representaciones` | Compara las cuatro formas de ver el estado | hecho |
| `E3_principal` | Las tres estrategias de curriculum y los cinco controles | hecho |
| `E4_barrido` | Sin curriculum contra curriculum estático con jefes finales cada vez más difíciles | hecho |
| `E5_sensibilidad` | Mueve los ajustes de uno en uno | hecho |
| `E6_orden` | Los agujeros antes que el resbalón y al revés | hecho |
| `E7_componentes` | Extra: cambia una sola dificultad cada vez, sin curriculum | hecho |

El orden es E0, E1 y E2, y con lo que sale de cada uno se rellena `config.py`. E3, E4, E5 y E6 usan esos valores, y da igual en qué orden se lancen. No hay que lanzarlos antes de que `config.py` esté relleno, porque los resultados no valdrían.

Si los csv de E0, E1 o E2 ya están en `resultados/`, el cuaderno los carga y no vuelve a entrenar. Para repetirlo hay que borrarlos, por ejemplo si cambia algo de `config.py`.

E3, E4, E5 y E6 tienen los imports y una celda con lo que hay que mirar, que se borra cuando el cuaderno esté hecho. Para ver cómo se lanza algo, se guarda y se dibuja, sirve de ejemplo E2.

## Palabras que salen todo el rato

- **Jefe final**: el mapa difícil, el último nivel. Es donde se mide siempre.
- **Características del mapa**: lo que se elige al fabricarlo, que es el lado, los agujeros (en proporción de casillas), la distancia de la salida a la meta y el `success_rate` (la probabilidad de ir a donde quiere, con 1 no resbala).
- **Forma de entrenar**: cómo se reparten los pasos entre los niveles. Hay ocho, las de abajo.
- **Máximo posible**: lo que ganaría la mejor política en ese mapa. Con resbalón no llega a 1.
- **Umbral**: el 80 % del máximo. Al llegar ahí decimos que lo ha aprendido.
- **Eje fuerte y eje débil**: en el fuerte se cuentan todos los pasos y en el débil solo los jugados en el jefe final.
- **`D_exp`**: el logaritmo de cuántas partidas al azar hacen falta para pisar la meta una vez.

## Las ocho formas de entrenar

Todas tienen los mismos pasos. En el código se llaman así (`FORMAS`, en `estrategias.py`):

| En el código | Qué hace |
| --- | --- |
| `sin_curriculum` | todo en el jefe final, es contra lo que comparamos |
| `sin_curriculum_optimista` | igual, pero la tabla empieza con valores altos |
| `estatico` | las mismas partidas en cada nivel y lo que quede en el jefe final |
| `adaptativo` | sube de nivel cuando ya lo hace bien, mirándolo sin explorar |
| `teacher_student` | elige el nivel en el que más rápido mejora o empeora |
| `estatico_sin_transferencia` | el estático borrando la tabla en cada cambio de nivel |
| `estatico_inverso` | del jefe final al fácil y vuelta al jefe final |
| `al_azar` | cada partida en un nivel cualquiera |

## Los .py

- `config.py`: todos los valores (presupuesto, semillas, niveles, ajustes del agente). Los números no se ponen a mano en los cuadernos.
- `mapas.py`: genera los mapas, saca los mapas de todos los niveles a partir del del jefe final (`mapas_de`), los niveles que llevan a un jefe final y la dificultad con la fórmula.
- `entorno.py`: el FrozenLake de Gymnasium, su modelo y lo que se calcula con él sin jugar (probabilidad exacta de ganar, máximo posible y `D_exp`).
- `representaciones.py`: las cuatro formas de pasar de una casilla a una fila de la tabla Q.
- `agente.py`: Q-learning.
- `estrategias.py`: en qué nivel se juega cada partida.
- `entrenar.py`: `entrenar` hace un entrenamiento y `lanzar` hace una lista de ellos en paralelo.
- `metricas.py`: las cuatro métricas, los intervalos del 95 %, y guardar y leer los csv.
- `graficas.py`: el estilo de las figuras, con un color para cada forma de entrenar.

Los resultados se guardan en `resultados/` y las figuras en `figuras/`, en pdf para la memoria y en png para las diapositivas. Los dos van a git.
