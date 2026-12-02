"""Q-learning con tabla, el de clase."""
import random

import numpy as np


class QLearning:

    def __init__(self, n_filas, alfa, epsilon, gamma, semilla, valor_inicial=0.0):
        self.n_filas = n_filas
        self.alfa = alfa
        self.epsilon = epsilon
        self.gamma = gamma
        self.valor_inicial = valor_inicial
        self.azar = random.Random(semilla)
        self.borrar()

    def borrar(self):
        # con listas de toda la vida, que numpy para leer 4 numeros sueltos va bastante mas lento
        self.tabla = [[self.valor_inicial] * 4 for _ in range(self.n_filas)]

    def elegir(self, fila):
        """Epsilon-greedy. Si hay empate se elige al azar, que con la tabla a ceros siempre hay empate."""
        if self.azar.random() < self.epsilon:
            return self.azar.randrange(4)
        q = self.tabla[fila]
        mejor = max(q)
        if q.count(mejor) == 1:
            return q.index(mejor)
        return self.azar.choice([a for a in range(4) if q[a] == mejor])

    def aprender(self, fila, accion, recompensa, fila_sig, terminada):
        objetivo = recompensa
        if not terminada:   # si la ha cortado el limite de pasos no ha perdido, asi que sigue contando lo que viene
            objetivo += self.gamma * max(self.tabla[fila_sig])
        q = self.tabla[fila]
        q[accion] += self.alfa * (objetivo - q[accion])

    def politica(self, filas):
        """Probabilidad de cada accion en cada casilla sin explorar, con los empates a partes iguales."""
        q = np.array([self.tabla[f] for f in filas])
        mejores = q == q.max(axis=1, keepdims=True)
        return mejores / mejores.sum(axis=1, keepdims=True)
