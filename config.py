"""Todos los numeros del proyecto, para no ir poniendolos a mano en cada cuaderno."""
from pathlib import Path

RAIZ = Path(__file__).parent
RESULTADOS = RAIZ / 'resultados'
FIGURAS = RAIZ / 'figuras'
RESULTADOS.mkdir(exist_ok=True)
FIGURAS.mkdir(exist_ok=True)

# el presupuesto, los niveles, los jefes y la formula salen de E0, el alfa y el epsilon de E1 y la
# representacion de E2. Los de las estrategias estan puestos a ojo, y E5 mira si cambian algo

# ---- entrenamiento ----
PRESUPUESTO = 1_000_000    # pasos en total, los mismos para todos, que si no no es justo (E0)
EVALUAR_CADA = 500         # cada cuantos pasos se mide en el jefe final (E0)
UMBRAL = 0.8               # decimos que lo ha aprendido cuando gana el 80 % de lo maximo posible
ULTIMAS = 20               # evaluaciones que se promedian en el rendimiento final

# ---- agente ----
ALFA = 0.1                 # (E1)
EPSILON = 0.1              # no baja nunca: si bajara, el curriculum llegaria al jefe final explorando ya poco (E1)
GAMMA = 0.99
VALOR_OPTIMISTA = 1.0      # lo mas alto que puede valer una casilla, porque llegar a la meta da 1

# ---- representacion ----
REPRESENTACION = 'meta'           # (E2)
LADO_MAX = 12                     # el mapa mas grande que hay, de aqui sale lo grande que es la tabla

# ---- estrategias ----
PARTIDAS_POR_NIVEL = 300   # las que juega en cada nivel el estatico (y sus dos controles)
MIRAR_CADA = 10            # cada cuantas partidas mira el adaptativo si ya puede subir
UMBRAL_SUBIR = 0.8         # y sube si gana este trozo de lo maximo de su nivel
BLOQUE_TS = 20             # partidas seguidas en el nivel que elige Teacher-Student
VENTANA_TS = 10            # con cuantos bloques calcula si un nivel sube o baja
EPSILON_TS = 0.1           # de vez en cuando elige un nivel cualquiera, por no encerrarse en uno

# ---- semillas ----
SEMILLAS = list(range(30))
SEMILLAS_E1 = list(range(1000, 1005))   # solo para elegir alfa y epsilon, luego no se vuelven a usar
SEMILLA_E0 = 10_000                     # la del primer mapa de E0, los demas van seguidos
SALTO_MAPAS = 100_000                   # si los niveles no salen del mapa del jefe, se prueba otro con la semilla uno de estos mas alla

# ---- niveles, del mas facil al jefe final (E0) ----
# el jefe final es el 5 de E4: sin curriculum lo aprende unas 6 de cada 10 veces (6 de 10 en E0 y 19 de 30 en E3)
NIVELES = [
    {'lado': 4, 'agujeros': 0.0, 'distancia': 6, 'success_rate': 1.0},
    {'lado': 9, 'agujeros': 0.0, 'distancia': 16, 'success_rate': 1.0},
    {'lado': 9, 'agujeros': 0.2, 'distancia': 16, 'success_rate': 1.0},
    {'lado': 9, 'agujeros': 0.2, 'distancia': 16, 'success_rate': 0.8},
]

# ---- jefes finales de E4, de facil a dificil (E0) ----
JEFES_E4 = [
    {'lado': 5, 'agujeros': 0.0, 'distancia': 8, 'success_rate': 1.0},
    {'lado': 6, 'agujeros': 0.1, 'distancia': 10, 'success_rate': 0.9},
    {'lado': 8, 'agujeros': 0.1, 'distancia': 14, 'success_rate': 0.8},
    {'lado': 9, 'agujeros': 0.15, 'distancia': 16, 'success_rate': 0.8},
    {'lado': 9, 'agujeros': 0.2, 'distancia': 16, 'success_rate': 0.8},
    {'lado': 10, 'agujeros': 0.2, 'distancia': 18, 'success_rate': 0.8},
    {'lado': 12, 'agujeros': 0.2, 'distancia': 22, 'success_rate': 0.8},
]

# ---- E0: mapas con los que se ajusta la formula ----
MAPAS_E0 = 300             # para ajustarla
MAPAS_NUEVOS_E0 = 100      # para comprobarla
PRESUPUESTO_E0 = 200_000
EVALUAR_E0 = 100           # mas a menudo, que los mapas faciles se aprenden en nada

# ---- E1: valores que se prueban y mapas en los que se llega sin curriculum ----
ALFAS_E1 = [0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 0.8]
EPSILONES_E1 = [0.05, 0.1, 0.2, 0.3, 0.5]
NIVELES_E1 = [
    {'lado': 7, 'agujeros': 0.1, 'distancia': 12, 'success_rate': 1.0},
    {'lado': 7, 'agujeros': 0.1, 'distancia': 12, 'success_rate': 0.8},
    {'lado': 8, 'agujeros': 0.1, 'distancia': 14, 'success_rate': 0.8},
]

# ---- E2: de pequeno a grande, con agujeros y sin resbalon ----
NIVELES_E2 = [
    {'lado': 5, 'agujeros': 0.15, 'distancia': 8, 'success_rate': 1.0},
    {'lado': 8, 'agujeros': 0.15, 'distancia': 14, 'success_rate': 1.0},
    {'lado': 11, 'agujeros': 0.15, 'distancia': 20, 'success_rate': 1.0},
]

# ---- E5: valores de cada ajuste, los demas se quedan como estan ----
VALORES_E5 = {
    'alfa': [0.1, 0.2, 0.3, 0.5, 0.8],
    'epsilon': [0.05, 0.1, 0.2, 0.3],
    'gamma': [0.9, 0.95, 0.99, 0.999],
    'partidas_por_nivel': [50, 100, 300, 1000],
    'umbral_subir': [0.5, 0.65, 0.8, 0.95],
}

# ---- E7: una dificultad cada vez, las otras tres se quedan como en el base ----
BASE_E7 = {'lado': 9, 'agujeros': 0.1, 'distancia': 8, 'success_rate': 1.0}
VALORES_E7 = {
    'lado': [5, 6, 7, 8, 9, 10, 12],
    'agujeros': [0.0, 0.05, 0.1, 0.15, 0.2, 0.25],
    'success_rate': [1.0, 0.9, 0.8, 2 / 3, 0.5, 1 / 3],
    'distancia': [4, 6, 8, 10, 12, 14, 16],
}
EVALUAR_E7 = 100           # como en E0, que hay mapas que se aprenden en unos cientos de pasos
LIMITE_E7 = 243            # el de un 9x9 para todos, que si no al crecer el mapa tambien se alargan las partidas

# ---- formula de dificultad (E0) ----
# constante, lado, agujeros, resbalon y distancia, para el log10 de los pasos sin curriculum
FORMULA = [1.2859, 0.0612, 4.5697, 2.036, 0.1145]

# lo que se puede cambiar en un entrenamiento suelto
AJUSTES = {
    'presupuesto': PRESUPUESTO,
    'evaluar_cada': EVALUAR_CADA,
    'alfa': ALFA,
    'epsilon': EPSILON,
    'gamma': GAMMA,
    'representacion': REPRESENTACION,
    'partidas_por_nivel': PARTIDAS_POR_NIVEL,
    'umbral_subir': UMBRAL_SUBIR,
}
