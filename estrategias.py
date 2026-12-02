"""Cada estrategia decide en que nivel se juega la partida siguiente. El ultimo nivel es siempre el jefe final."""
import random

import numpy as np

import config


class PorTurnos:
    """Las mismas partidas en cada nivel de la lista, y al llegar al ultimo se queda ahi."""

    def __init__(self, orden, partidas):
        self.orden = orden
        self.partidas = partidas
        self.jugadas = 0

    def siguiente(self):
        turno = self.jugadas // self.partidas
        return self.orden[min(turno, len(self.orden) - 1)]

    def fin_partida(self, nivel, ganada, medir):
        self.jugadas += 1


class Adaptativo:
    """Sube cuando ya lo hace bien en su nivel, mirandolo sin explorar."""

    def __init__(self, n_niveles, umbral):
        self.jefe = n_niveles - 1
        self.umbral = umbral
        self.nivel = 0
        self.jugadas = 0

    def siguiente(self):
        return self.nivel

    def fin_partida(self, nivel, ganada, medir):
        self.jugadas += 1
        if nivel < self.jefe and self.jugadas % config.MIRAR_CADA == 0 and medir(nivel) >= self.umbral:
            self.nivel += 1


class TeacherStudent:
    """Elige el nivel que mas rapido cambia, tanto si va a mejor como si va a peor (es que se le esta olvidando)."""

    def __init__(self, n_niveles, semilla):
        self.azar = random.Random(semilla)
        self.puntos = [[] for _ in range(n_niveles)]   # por nivel, (bloque, parte de partidas ganadas)
        self.nivel = self.azar.randrange(n_niveles)
        self.bloque = 0
        self.jugadas = 0
        self.ganadas = 0

    def siguiente(self):
        return self.nivel

    def fin_partida(self, nivel, ganada, medir):
        self.jugadas += 1
        self.ganadas += ganada
        if self.jugadas == config.BLOQUE_TS:
            self.puntos[nivel].append((self.bloque, self.ganadas / self.jugadas))
            self.bloque += 1
            self.jugadas = 0
            self.ganadas = 0
            self.nivel = self.elegir()

    def elegir(self):
        if self.azar.random() < config.EPSILON_TS:
            return self.azar.randrange(len(self.puntos))
        pendientes = [self.pendiente(p[-config.VENTANA_TS:]) for p in self.puntos]
        mejor = max(pendientes)
        return self.azar.choice([i for i, p in enumerate(pendientes) if p == mejor])

    def pendiente(self, puntos):
        if len(puntos) < 2:
            return 0.0
        x, y = zip(*puntos)
        if max(y) == min(y):   # polyfit deja restos de 1e-17 en vez de un 0, y entonces no empatarian
            return 0.0
        return abs(np.polyfit(x, y, 1)[0])


class AlAzar:
    """Cada partida en un nivel al azar, jefe final incluido."""

    def __init__(self, n_niveles, semilla):
        self.n_niveles = n_niveles
        self.azar = random.Random(semilla)

    def siguiente(self):
        return self.azar.randrange(self.n_niveles)

    def fin_partida(self, nivel, ganada, medir):
        pass


FORMAS = ['sin_curriculum', 'sin_curriculum_optimista', 'estatico', 'adaptativo', 'teacher_student',
          'estatico_sin_transferencia', 'estatico_inverso', 'al_azar']


def crear_estrategia(forma, n_niveles, semilla, ajustes):
    """La estrategia de cada forma de entrenar."""
    niveles = list(range(n_niveles))
    jefe = niveles[-1]
    partidas = ajustes['partidas_por_nivel']
    if forma in ('sin_curriculum', 'sin_curriculum_optimista'):
        return PorTurnos([jefe], partidas)   # todo en el jefe final
    if forma in ('estatico', 'estatico_sin_transferencia'):
        return PorTurnos(niveles, partidas)
    if forma == 'estatico_inverso':
        return PorTurnos(niveles[::-1] + [jefe], partidas)   # del jefe al facil y vuelta al jefe
    if forma == 'adaptativo':
        return Adaptativo(n_niveles, ajustes['umbral_subir'])
    if forma == 'teacher_student':
        return TeacherStudent(n_niveles, semilla)
    if forma == 'al_azar':
        return AlAzar(n_niveles, semilla)
    raise ValueError(f'no existe la forma de entrenar {forma}')
