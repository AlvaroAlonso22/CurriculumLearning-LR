"""Para hacer mapas de Frozen Lake con los mandos que queramos, y la formula que dice lo dificiles que son."""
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
    for _ in range(20_000):
        hielo = np.ones(lado**2, dtype=bool)
        hielo[rng.choice(lado**2 - 1, n_agujeros, replace=False)] = False   # el -1 deja fuera la meta
        hielo = hielo.reshape(lado, lado)
        salidas = np.argwhere(distancias_a_la_meta(hielo) == distancia)
        if len(salidas) == 0:   # no hay camino o ninguno es asi de largo, asi que se sortea otra vez
            continue
        f, c = rng.choice(salidas)
        letras = np.where(hielo, 'F', 'H')
        letras[f, c] = 'S'
        letras[-1, -1] = 'G'
        return [''.join(fila) for fila in letras]
    raise ValueError(f'no sale ningun mapa de lado {lado} con agujeros {agujeros} y distancia {distancia}')


def mapa_de(nivel, semilla):
    """Mapa de un nivel (un diccionario con los mandos) con una semilla."""
    return generar_mapa(nivel['lado'], nivel['agujeros'], nivel['distancia'], semilla)


def mandos(nivel):
    """Los cuatro mandos en el orden de la formula, con un 1 delante para la constante."""
    return [1, nivel['lado'], nivel['agujeros'], 1 - nivel['success_rate'], nivel['distancia']]


def dificultad(nivel, formula=None):
    """log10 de los pasos que se espera que tarde el agente sin curriculum."""
    if formula is None:
        formula = config.FORMULA
    return float(np.dot(mandos(nivel), formula))


def niveles_hasta(jefe):
    """Los niveles que llevan a un jefe final, cada uno con un mando mas que el anterior."""
    lado = jefe['lado']
    pequeno = max(3, lado // 2)
    facil = {'lado': pequeno, 'agujeros': 0.0, 'distancia': 2 * (pequeno - 1), 'success_rate': 1.0}
    grande = {'lado': lado, 'agujeros': 0.0, 'distancia': min(jefe['distancia'], 2 * (lado - 1)), 'success_rate': 1.0}
    con_agujeros = {**jefe, 'success_rate': 1.0}
    niveles = [facil, grande, con_agujeros, jefe]
    # si el jefe no tiene agujeros o no resbala salen dos niveles iguales, y jugar el mismo dos veces no pinta nada
    return [n for i, n in enumerate(niveles) if n not in niveles[i + 1:]]
