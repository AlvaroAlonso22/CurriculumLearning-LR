"""El bucle que entrena, y lanzar muchos entrenamientos a la vez."""
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

import config
from agente import QLearning
from entorno import crear_entorno, d_exp, limite_pasos, maximo_posible, prob_ganar, sacar_modelo, salida
from estrategias import crear_estrategia
from mapas import mapa_de, mapas_de
from representaciones import filas_de, n_filas


class Nivel:
    """Un nivel ya listo para jugar, con su mapa, su entorno y lo que hace falta para medir en el."""

    def __init__(self, nivel, representacion, semilla_mapa, semilla, mapa=None, limite=None):
        self.mapa = mapa if mapa is not None else mapa_de(nivel, semilla_mapa)
        self.limite = limite if limite is not None else limite_pasos(self.mapa)
        self.env = crear_entorno(self.mapa, nivel['success_rate'], self.limite)
        self.env.reset(seed=semilla)
        self.filas = filas_de(self.mapa, representacion)
        self.modelo = sacar_modelo(self.env)
        self.inicio = salida(self.mapa)
        self.maximo = maximo_posible(self.modelo, self.inicio, self.limite)

    def medir(self, agente):
        """Probabilidad exacta de ganar sin explorar."""
        return prob_ganar(self.modelo, agente.politica(self.filas), self.inicio, self.limite)


def entrenar(niveles, forma, semilla, semilla_mapa=None, guardar_tabla=False, limite=None, **cambios):
    """Entrena una vez. Los niveles van del mas facil al jefe final, y lo que se pase de mas sustituye a lo de
    config.AJUSTES solo en este entrenamiento.

    Con limite todas las partidas se cortan en esos pasos, y si no cada mapa tiene el suyo (limite_pasos)."""
    ajustes = {**config.AJUSTES, **cambios}
    representacion = ajustes['representacion']
    if semilla_mapa is None:
        semilla_mapa = semilla
    # todos los niveles salen del mapa del jefe final, y son los mismos en todas las formas de entrenar
    mapas = mapas_de(niveles, semilla_mapa)
    montados = [Nivel(n, representacion, semilla_mapa, semilla + i, mapa=m, limite=limite)
                for i, (n, m) in enumerate(zip(niveles, mapas))]
    jefe = len(montados) - 1
    final = montados[jefe]

    valor_inicial = config.VALOR_OPTIMISTA if forma == 'sin_curriculum_optimista' else 0.0
    agente = QLearning(n_filas(representacion), ajustes['alfa'], ajustes['epsilon'], ajustes['gamma'],
                       semilla, valor_inicial)
    # con otra semilla, que si no la estrategia y el agente sacan los mismos numeros al azar
    estrategia = crear_estrategia(forma, len(montados), semilla + 10_000, ajustes)

    def medir(i):   # que trozo de lo maximo de ese nivel gana ahora mismo
        return montados[i].medir(agente) / montados[i].maximo

    paso = 0
    pasos_jefe = 0
    anterior = None        # el nivel de la partida de antes
    llegada = None         # en que paso juega por primera vez en el jefe final
    jumpstart = None       # y lo que ya ganaba en ese momento
    tabla_llegada = None
    curva = []

    while paso < ajustes['presupuesto']:
        i = estrategia.siguiente()
        if forma == 'estatico_sin_transferencia' and anterior is not None and i != anterior:
            agente.borrar()   # al cambiar de nivel se olvida de todo
        anterior = i
        if paso == 0:
            curva.append((0, 0, i, final.medir(agente)))
        if i == jefe and llegada is None:   # es la primera vez que va a jugar en el jefe final, se apunta lo que sabe
            llegada = paso
            jumpstart = final.medir(agente)
            if guardar_tabla:
                tabla_llegada = [q[:] for q in agente.tabla]

        nivel = montados[i]
        casilla, _ = nivel.env.reset()
        acabada = False
        ganada = False
        while not acabada and paso < ajustes['presupuesto']:
            fila = nivel.filas[casilla]
            accion = agente.elegir(fila)
            casilla, recompensa, terminada, cortada, _ = nivel.env.step(accion)
            agente.aprender(fila, accion, recompensa, nivel.filas[casilla], terminada)
            paso += 1
            if i == jefe:
                pasos_jefe += 1
            acabada = terminada or cortada
            ganada = recompensa > 0
            if paso % ajustes['evaluar_cada'] == 0:
                curva.append((paso, pasos_jefe, i, final.medir(agente)))
        if acabada:   # si se acaba el presupuesto a media partida, esa no cuenta
            estrategia.fin_partida(i, ganada, medir)

    return {
        'forma': forma,
        'semilla': semilla,
        'curva': np.array(curva),   # paso, pasos en el jefe final, nivel y probabilidad de ganar
        'maximo': final.maximo,
        'd_exp': d_exp(final.modelo, final.inicio, final.limite),
        'llegada': llegada,
        'jumpstart': jumpstart,
        'mapa': final.mapa,
        'filas': final.filas,
        'tabla': agente.tabla if guardar_tabla else None,
        'tabla_llegada': tabla_llegada,
    }


def entrenar_uno(trabajo):   # suelta y no dentro de lanzar, que en Windows los procesos tienen que poder importarla
    return entrenar(**trabajo)


def lanzar(trabajos):
    """Entrena una lista de trabajos en paralelo y devuelve los resultados en el mismo orden."""
    procesos = max(1, os.cpu_count() - 2)   # se dejan dos libres para poder seguir usando el ordenador
    inicio = time.time()
    with ProcessPoolExecutor(procesos) as grupo:
        futuros = [grupo.submit(entrenar_uno, t) for t in trabajos]
        for hechos, _ in enumerate(as_completed(futuros), 1):
            if hechos % max(1, len(trabajos) // 10) == 0 or hechos == len(trabajos):
                print(f'\r{hechos} de {len(trabajos)} entrenamientos, {time.time() - inicio:.0f} s', end='')
    print()
    return [f.result() for f in futuros]
