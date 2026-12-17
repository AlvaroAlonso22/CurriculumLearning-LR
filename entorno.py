"""El FrozenLake de Gymnasium y todo lo que se puede calcular con su modelo sin jugar ni una partida."""
import gymnasium as gym
import numpy as np


def limite_pasos(mapa):
    """Cuando se corta la partida. En un 8x8 son 192, casi los 200 que trae Gymnasium."""
    return 3 * len(mapa)**2


def crear_entorno(mapa, success_rate, limite=None):
    """FrozenLake con un mapa propio y el limite de pasos que le toca, o el que se le de."""
    if limite is None:
        limite = limite_pasos(mapa)
    return gym.make('FrozenLake-v1', desc=mapa, is_slippery=True, success_rate=success_rate,
                    max_episode_steps=limite, disable_env_checker=True)


def salida(mapa):
    """El numero de la casilla de salida."""
    return ''.join(mapa).index('S')


def sacar_modelo(env):
    """Probabilidad de pasar de s a s2 con cada accion, en un array [s, a, s2]."""
    P = env.unwrapped.P
    modelo = np.zeros((len(P), 4, len(P)))
    for s in P:
        for a in P[s]:
            for prob, s2, _, _ in P[s][a]:
                modelo[s, a, s2] += prob   # += porque en una esquina dos direcciones acaban en la misma casilla
    return modelo


def prob_ganar(modelo, politica, inicio, limite):
    """Probabilidad exacta de llegar a la meta en como mucho limite pasos."""
    # de cada casilla a cada casilla, juntando las cuatro acciones segun lo que las elige
    transicion = np.einsum('sa,sat->st', politica, modelo)
    dist = np.zeros(len(modelo))   # con que probabilidad esta en cada casilla
    dist[inicio] = 1
    for _ in range(limite):
        dist = dist @ transicion
    return float(dist[-1])   # la meta es la ultima casilla y de ahi ya no se mueve, o sea que es lo que gana


def maximo_posible(modelo, inicio, limite):
    """Lo que ganaria la mejor politica, por programacion dinamica hacia atras."""
    # se empieza por el final: con 0 pasos solo gana el que ya esta en la meta, y se va sumando un paso cada vez
    valor = np.zeros(len(modelo))
    valor[-1] = 1
    for _ in range(limite):
        valor = (modelo @ valor).max(axis=1)
    return float(valor[inicio])


def d_exp(modelo, inicio, limite):
    """log10 de las partidas al azar que hacen falta para pisar la meta una vez."""
    al_azar = np.full((len(modelo), 4), 0.25)
    return float(-np.log10(prob_ganar(modelo, al_azar, inicio, limite)))
