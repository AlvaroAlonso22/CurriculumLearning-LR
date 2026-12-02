"""Las cuatro formas de ver el estado. Todas cogen una casilla y dicen que fila de la tabla Q le toca."""
from config import LADO_MAX

HIELO, AGUJERO, BORDE = 0, 1, 2


def lo_de_al_lado(mapa, f, c):
    """Un numero de 0 a 80 con lo que hay arriba, abajo, a la izquierda y a la derecha."""
    lado = len(mapa)
    codigo = 0
    for df, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
        nf, nc = f + df, c + dc
        if not (0 <= nf < lado and 0 <= nc < lado):
            hay = BORDE
        elif mapa[nf][nc] == 'H':
            hay = AGUJERO
        else:
            hay = HIELO
        codigo = codigo * 3 + hay   # es como escribir un numero de cuatro cifras en base 3
    return codigo


def casilla(mapa, f, c):
    """El numero de casilla, como Gymnasium."""
    return f * len(mapa) + c


def meta(mapa, f, c):
    """Cuantas casillas faltan hasta la meta hacia abajo y hacia la derecha."""
    lado = len(mapa)
    return (lado - 1 - f) * LADO_MAX + (lado - 1 - c)


def meta_vecinos(mapa, f, c):
    """Lo que falta hasta la meta y lo que hay en las cuatro casillas de al lado."""
    return meta(mapa, f, c) * 81 + lo_de_al_lado(mapa, f, c)


def vecinos(mapa, f, c):
    """Lo que hay al lado y si la meta queda hacia abajo y hacia la derecha, sin distancias."""
    lado = len(mapa)
    hacia = 2 * (f < lado - 1) + (c < lado - 1)   # 0, 1, 2 o 3, segun si falta bajar, ir a la derecha o las dos
    return hacia * 81 + lo_de_al_lado(mapa, f, c)


# cada una con su funcion y con cuantas filas necesita la tabla
REPRESENTACIONES = {
    'casilla': (casilla, LADO_MAX**2),
    'meta': (meta, LADO_MAX**2),
    'meta_vecinos': (meta_vecinos, LADO_MAX**2 * 81),
    'vecinos': (vecinos, 4 * 81),
}


def filas_de(mapa, nombre):
    """La fila de la tabla Q de cada casilla del mapa, en el orden de Gymnasium."""
    ver = REPRESENTACIONES[nombre][0]
    return [ver(mapa, f, c) for f in range(len(mapa)) for c in range(len(mapa))]


def n_filas(nombre):
    return REPRESENTACIONES[nombre][1]
