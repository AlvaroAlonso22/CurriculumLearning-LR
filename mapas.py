"""Para hacer mapas de Frozen Lake como queramos (lado, agujeros, distancia y resbalon), y la formula que dice lo dificiles que son."""
from collections import deque

import numpy as np

import config


def distancias_a_la_meta(hielo):
    """Pasos del camino mas corto de cada casilla a la meta sin pisar agujeros (-1 si no hay)."""
    lado = len(hielo)
    dist = np.full((lado, lado), -1)
    dist[-1, -1] = 0   # se empieza en la meta y se va hacia atras, asi sale para todas las casillas a la vez
    cola = deque([(lado - 1, lado - 1)])
    while cola:
        f, c = cola.popleft()
        for df, dc in [(1, 0), (-1, 0), (0, 1), (0, -1)]:
            nf, nc = f + df, c + dc
            if 0 <= nf < lado and 0 <= nc < lado and hielo[nf, nc] and dist[nf, nc] < 0:
                dist[nf, nc] = dist[f, c] + 1
                cola.append((nf, nc))
    return dist


def generar_mapa(lado, agujeros, distancia, semilla):
    """Mapa con la meta abajo a la derecha y la salida a la distancia pedida."""
    rng = np.random.default_rng(semilla)
    n_agujeros = round(agujeros * lado**2)
    for _ in range(20_000):   # se sortea hasta que sale uno que vale
        hielo = np.ones(lado**2, dtype=bool)
        hielo[rng.choice(lado**2 - 1, n_agujeros, replace=False)] = False   # con el -1 nunca cae en la meta
        hielo = hielo.reshape(lado, lado)
        salidas = np.argwhere(distancias_a_la_meta(hielo) == distancia)
        if len(salidas) == 0:   # o no hay camino o ninguno es asi de largo, pues otro
            continue
        f, c = rng.choice(salidas)
        letras = np.where(hielo, 'F', 'H')
        letras[f, c] = 'S'
        letras[-1, -1] = 'G'
        return [''.join(fila) for fila in letras]
    raise ValueError(f'no sale ningun mapa de lado {lado} con agujeros {agujeros} y distancia {distancia}')


def mapa_de(nivel, semilla):
    """Mapa de un nivel (un diccionario con lado, agujeros, distancia y success_rate) con una semilla."""
    return generar_mapa(nivel['lado'], nivel['agujeros'], nivel['distancia'], semilla)


def trozo_del_jefe(jefe, nivel, rng):
    """El mapa de un nivel sacado del mapa del jefe final: su esquina de la meta, con sus agujeros o sin ninguno.

    Devuelve None si ese trozo no vale (no tiene los agujeros del nivel o ninguna casilla a la distancia pedida)."""
    lado = nivel['lado']
    corte = len(jefe) - lado   # lo que sobra arriba y a la izquierda
    hielo = np.array([[letra != 'H' for letra in fila[corte:]] for fila in jefe[corte:]])
    if nivel['agujeros'] == 0:
        hielo[:] = True   # el mismo mapa sin agujeros
    elif (~hielo).sum() != round(nivel['agujeros'] * lado**2):
        return None
    distancias = distancias_a_la_meta(hielo)
    # la salida, la del jefe si cae dentro del trozo y a la distancia pedida, y si no otra que si lo este
    f, c = next((f, c) for f, fila in enumerate(jefe) for c, letra in enumerate(fila) if letra == 'S')
    f, c = f - corte, c - corte
    if not (0 <= f < lado and 0 <= c < lado and distancias[f, c] == nivel['distancia']):
        salidas = np.argwhere(distancias == nivel['distancia'])
        if len(salidas) == 0:
            return None
        f, c = rng.choice(salidas)
    letras = np.where(hielo, 'F', 'H')
    letras[f, c] = 'S'
    letras[-1, -1] = 'G'
    return [''.join(fila) for fila in letras]


def mapas_de(niveles, semilla):
    """Los mapas de todos los niveles, sacados del mapa del jefe final (el ultimo nivel).

    El jefe sale igual que con mapa_de, asi que con un nivel solo el mapa es el mismo de siempre. Si algun
    trozo no vale se sortea otro jefe, cada vez con la semilla un SALTO_MAPAS mas alla."""
    for intento in range(1000):
        semilla_jefe = semilla + intento * config.SALTO_MAPAS
        jefe = mapa_de(niveles[-1], semilla_jefe)
        rng = np.random.default_rng([semilla_jefe, 1])   # para las salidas, aparte para no cambiar el jefe
        mapas = [trozo_del_jefe(jefe, n, rng) for n in niveles]
        if all(m is not None for m in mapas):
            return mapas
    raise ValueError(f'no sale ningun jefe con el que valgan todos los niveles, semilla {semilla}')


def caracteristicas(nivel):
    """Lado, agujeros, resbalon y distancia en el orden de la formula, con un 1 delante para la constante."""
    return [1, nivel['lado'], nivel['agujeros'], 1 - nivel['success_rate'], nivel['distancia']]


def dificultad(nivel, formula=None):
    """log10 de los pasos que se espera que tarde el agente sin curriculum."""
    if formula is None:   # si no se le da ninguna, la que haya salido en E0
        formula = config.FORMULA
    return float(np.dot(caracteristicas(nivel), formula))


def niveles_hasta(jefe):
    """Los niveles que llevan a un jefe final, cada uno con una dificultad mas que el anterior."""
    lado = jefe['lado']
    pequeno = max(3, lado // 2)
    facil = {'lado': pequeno, 'agujeros': 0.0, 'distancia': 2 * (pequeno - 1), 'success_rate': 1.0}
    grande = {'lado': lado, 'agujeros': 0.0, 'distancia': min(jefe['distancia'], 2 * (lado - 1)), 'success_rate': 1.0}
    con_agujeros = {**jefe, 'success_rate': 1.0}
    niveles = [facil, grande, con_agujeros, jefe]
    # si el jefe no tiene agujeros o no resbala salen dos niveles iguales, y jugar el mismo dos veces no pinta nada
    return [n for i, n in enumerate(niveles) if n not in niveles[i + 1:]]
