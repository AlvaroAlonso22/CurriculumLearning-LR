"""Las cuatro metricas (en el eje fuerte y en el debil), los intervalos del 95 % y los csv."""
import csv

import numpy as np

import config

PASO, PASOS_JEFE, NIVEL, PROB = 0, 1, 2, 3   # que es cada columna de la curva

# la t de Student del 95 % segun cuantas repeticiones hay, sacada de la tabla de toda la vida
T95 = {2: 12.706, 3: 4.303, 4: 3.182, 5: 2.776, 10: 2.262, 20: 2.093, 30: 2.045}


def intervalo(valores):
    """Media de las repeticiones y lo que se le suma y se le resta para el intervalo del 95 %."""
    valores = np.asarray(valores, dtype=float)
    n = len(valores)
    if n < 2:
        return valores.mean(axis=0), np.nan
    t = T95[max(k for k in T95 if k <= n)]   # si ese n no esta, el de abajo, que es algo mas ancho
    return valores.mean(axis=0), t * valores.std(axis=0, ddof=1) / np.sqrt(n)


def tiempo_hasta_umbral(resultado, eje=PASO):
    """Primer paso del eje en el que gana el 80 % del maximo, o None si no llega."""
    curva = resultado['curva']
    for fila in curva:
        if fila[PROB] >= config.UMBRAL * resultado['maximo']:
            return int(fila[eje])
    return None


def recompensa_total(resultado, eje=PASO):
    """Area bajo la curva dividida por los pasos del eje (1 seria ganar siempre desde el principio)."""
    x = resultado['curva'][:, eje]
    if x[-1] == 0:   # no ha llegado a jugar en el jefe final
        return None
    return float(np.trapezoid(resultado['curva'][:, PROB], x) / x[-1])


def rendimiento_final(resultado):
    """Media de las ultimas evaluaciones."""
    return float(resultado['curva'][-config.ULTIMAS:, PROB].mean())


def prob_en(resultado, paso):
    """Lo que ganaba en el jefe final la ultima vez que se midio antes de ese paso."""
    curva = resultado['curva']
    return float(curva[np.searchsorted(curva[:, PASO], paso, side='right') - 1, PROB])


def metricas(resultado, sin_curriculum=None):
    """Las metricas de un entrenamiento. Para el jumpstart fuerte hace falta el sin curriculum de su semilla."""
    jumpstart = resultado['jumpstart']
    llegada = resultado['llegada']
    fuerte = None
    if sin_curriculum is not None and llegada is not None:
        fuerte = jumpstart - prob_en(sin_curriculum, llegada)   # se le quita lo que ya ganaba el otro con esos pasos
    return {
        'forma': resultado['forma'],
        'semilla': resultado['semilla'],
        'maximo': resultado['maximo'],
        'd_exp': resultado['d_exp'],
        'llegada': llegada,
        'tiempo_fuerte': tiempo_hasta_umbral(resultado, PASO),
        'tiempo_debil': tiempo_hasta_umbral(resultado, PASOS_JEFE),
        'jumpstart_fuerte': fuerte,
        'jumpstart_debil': jumpstart,
        'final': rendimiento_final(resultado),
        'total_fuerte': recompensa_total(resultado, PASO),
        'total_debil': recompensa_total(resultado, PASOS_JEFE),
    }


def tabla_metricas(resultados, **extra):
    """Las metricas de los entrenamientos de un mismo jefe final con los mismos ajustes."""
    sin_curriculum = {r['semilla']: r for r in resultados if r['forma'] == 'sin_curriculum'}
    return [{**extra, **metricas(r, sin_curriculum.get(r['semilla']))} for r in resultados]


def filtrar(filas, **filtro):
    return [f for f in filas if all(f[k] == v for k, v in filtro.items())]


def valores(filas, columna, **filtro):
    """Los valores de una columna sin los huecos."""
    return [f[columna] for f in filtrar(filas, **filtro) if f[columna] is not None]


def resumen_tiempo(filas, columna='tiempo_fuerte', **filtro):
    """Cuantas repeticiones llegan al umbral, cuantas hay y la mediana de las que llegan."""
    llegan = valores(filas, columna, **filtro)
    mediana = None
    if llegan:
        mediana = float(np.median(llegan))
    return len(llegan), len(filtrar(filas, **filtro)), mediana


def gana(valores_a, valores_b):
    """Si a esta por encima de b sin que se toquen sus intervalos del 95 %."""
    media_a, ancho_a = intervalo(valores_a)
    media_b, ancho_b = intervalo(valores_b)
    return bool(media_a - ancho_a > media_b + ancho_b)


def ahorro(filas, curriculum='estatico', **filtro):
    """Pasos que ahorra el curriculum, semilla a semilla, y en cuantas semillas llega solo uno de los dos."""
    sin = {f['semilla']: f['tiempo_fuerte'] for f in filtrar(filas, forma='sin_curriculum', **filtro)}
    con = {f['semilla']: f['tiempo_fuerte'] for f in filtrar(filas, forma=curriculum, **filtro)}
    return {
        'pasos': [sin[s] - con[s] for s in sin if sin[s] is not None and con[s] is not None],
        'solo_curriculum': sum(sin[s] is None and con[s] is not None for s in sin),
        'solo_sin_curriculum': sum(sin[s] is not None and con[s] is None for s in sin),
    }


def curva_media(resultados, forma, bloque=10):
    """Los pasos, la media y el intervalo del 95 % de la probabilidad de ganar.

    Cada punto junta unas cuantas evaluaciones seguidas, que de una a otra pega muchos saltos y si no no se ve nada.
    """
    curvas = [r['curva'] for r in resultados if r['forma'] == forma]
    n = (len(curvas[0]) - 1) // bloque * bloque   # la primera es de antes de entrenar, asi que va sola

    def por_bloques(v):
        return np.append(v[0], v[1:n + 1].reshape(-1, bloque).mean(axis=1))

    media, ancho = intervalo([por_bloques(c[:, PROB]) for c in curvas])
    return por_bloques(curvas[0][:, PASO]), media, ancho


def guardar_csv(filas, nombre):
    """Guarda una lista de diccionarios en resultados/."""
    ruta = config.RESULTADOS / nombre
    with open(ruta, 'w', newline='', encoding='utf-8') as f:
        escritor = csv.DictWriter(f, fieldnames=list(filas[0]))
        escritor.writeheader()
        escritor.writerows(filas)
    print(f'Guardado {nombre}: {len(filas)} filas')


def imprimir(filas, decimales=3):
    """Una lista de diccionarios como tabla de texto."""
    def texto(v):
        if v is None:
            return '-'
        return f'{v:.{decimales}f}' if isinstance(v, float) else str(v)
    celdas = [list(filas[0])] + [[texto(v) for v in f.values()] for f in filas]
    anchos = [max(len(fila[k]) for fila in celdas) for k in range(len(celdas[0]))]
    for fila in celdas:
        print('  '.join(v.ljust(a) for v, a in zip(fila, anchos)))


def a_numero(texto):
    """El numero que haya en una celda del CSV, None si esta vacia o el texto tal cual."""
    if texto == '':
        return None
    for tipo in (int, float):
        try:
            return tipo(texto)
        except ValueError:
            pass
    return texto


def leer_csv(nombre):
    """Lee un CSV de resultados/ como lista de diccionarios."""
    with open(config.RESULTADOS / nombre, newline='', encoding='utf-8') as f:
        return [{k: a_numero(v) for k, v in fila.items()} for fila in csv.DictReader(f)]
