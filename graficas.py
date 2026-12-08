"""El estilo de las figuras, para que todas salgan iguales, y los dibujos que se repiten."""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.container import ErrorbarContainer
from matplotlib.ticker import FuncFormatter

import config

# ejes y rejilla finos y en gris, y una letra que viene con matplotlib y se parece a la Times de la memoria
plt.rcParams.update({
    'font.family': 'STIXGeneral',
    'mathtext.fontset': 'stix',
    'font.size': 9,
    'axes.titlesize': 9,
    'axes.spines.top': False,
    'axes.spines.right': False,
    'axes.edgecolor': '#9a9a9a',
    'axes.grid': True,
    'axes.axisbelow': True,
    'grid.color': '#e6e6e6',
    'grid.linewidth': 0.6,
    'lines.linewidth': 1.5,
    'axes.labelcolor': '#333333',
    'xtick.color': '#555555',
    'ytick.color': '#555555',
    'legend.frameon': False,
    'savefig.bbox': 'tight',
    'savefig.dpi': 300,
})

COLUMNA = 3.3   # ancho en pulgadas de una columna de la memoria
PAGINA = 7.0    # ancho de las dos columnas

# cada forma de entrenar con su color, su linea y su nombre, siempre los mismos. Los colores son los de
# Okabe-Ito, que se distinguen con daltonismo, y los controles llevan otra linea por si se imprime en gris
FORMAS = {
    'sin_curriculum': ('#000000', '-', 'sin curriculum'),
    'sin_curriculum_optimista': ('#888888', '--', 'sin curriculum, optimista'),
    'estatico': ('#0072B2', '-', 'curriculum estático'),
    'adaptativo': ('#009E73', '-', 'curriculum adaptativo'),
    'teacher_student': ('#D55E00', '-', 'Teacher-Student'),
    'estatico_sin_transferencia': ('#CC79A7', '--', 'estático sin transferencia'),
    'estatico_inverso': ('#E69F00', ':', 'estático en orden inverso'),
    'al_azar': ('#56B4E9', '-.', 'niveles al azar'),
}

# los puntos de siempre, con borde blanco y la barra de error en gris
PUNTOS = {'marker': 'o', 'markersize': 6, 'markeredgecolor': 'white', 'markeredgewidth': 1.2, 'capsize': 3,
          'ecolor': '#555555', 'elinewidth': 1}

HIELO, AGUJERO = '#DCE6EC', '#4A5560'


def color(forma):
    return FORMAS[forma][0]


def nombre(forma):
    return FORMAS[forma][2]


def coma(valor, decimales=2):
    """Un numero con coma decimal."""
    return f'{valor:.{decimales}f}'.replace('.', ',')


def eje_con_coma(eje):
    eje.set_major_formatter(FuncFormatter(lambda v, _: f'{v:.6g}'.replace('.', ',')))


def guardar(fig, nombre_figura):
    """Guarda la figura en pdf para la memoria y en png para las diapositivas."""
    for extension in ('pdf', 'png'):
        fig.savefig(config.FIGURAS / f'{nombre_figura}.{extension}')
    print(f'Guardada {nombre_figura}')


def sin_barras(manejadores):
    """Para la leyenda, de cada errorbar solo la linea con su punto, sin dibujar la barra de error."""
    return [m[0] if isinstance(m, ErrorbarContainer) else m for m in manejadores]


def dibujar_curva(ax, forma, x, media, ancho):
    """La media de las semillas y su banda del 95 %."""
    c, linea, texto = FORMAS[forma]
    ax.plot(x, media, linea, color=c, label=texto)
    ax.fill_between(x, media - ancho, media + ancho, color=c, alpha=0.15, lw=0)


def dibujar_mapa(ax, mapa):
    """El mapa con los agujeros, la salida (S) y la meta (G)."""
    lado = len(mapa)
    agujeros = np.array([[letra == 'H' for letra in fila] for fila in mapa])
    ax.imshow(agujeros, cmap=LinearSegmentedColormap.from_list('mapa', [HIELO, AGUJERO]), vmin=0, vmax=1)
    for f in range(lado):
        for c in range(lado):
            if mapa[f][c] in 'SG':
                ax.text(c, f, mapa[f][c], ha='center', va='center', weight='bold', fontsize=8)
    ax.set_xticks(np.arange(-0.5, lado), [])
    ax.set_yticks(np.arange(-0.5, lado), [])
    ax.grid(color='white', lw=0.8)
    ax.set_axisbelow(False)   # la rejilla por encima, para que se vean las casillas
    ax.tick_params(length=0)
    ax.spines[:].set_visible(False)


def dibujar_valores(ax, mapa, filas, tabla):
    """Cada casilla con lo que cree el agente que vale y una flecha con la accion que elegiria."""
    lado = len(mapa)
    q = np.array([tabla[f] for f in filas])
    # los agujeros y la meta no se pintan, que su fila de la tabla puede venir de otro nivel
    fuera = np.array([letra in 'HG' for letra in ''.join(mapa)])
    sin_aprender = fuera | (q.max(axis=1) == q.min(axis=1))
    valor = np.ma.masked_array(q.max(axis=1).reshape(lado, lado), sin_aprender.reshape(lado, lado))
    dibujar_mapa(ax, mapa)
    # los valores caen muy deprisa al alejarse de la meta, con la raiz se distinguen mejor. La escala no llega al
    # azul mas oscuro, para que se vean encima las flechas negras
    ax.imshow(np.sqrt(np.clip(valor, 0, 1)), cmap='Blues', vmin=-0.3, vmax=1.5)
    hacia = [(-1, 0), (0, 1), (1, 0), (0, -1)]   # izquierda, abajo, derecha y arriba, en x e y
    for s, acciones in enumerate(q):
        f, c = divmod(s, lado)
        if sin_aprender[s] or mapa[f][c] == 'S':   # en la salida va la letra
            continue
        dx, dy = hacia[acciones.argmax()]
        ax.annotate('', (c + 0.38 * dx, f + 0.38 * dy), (c - 0.38 * dx, f - 0.38 * dy),
                    arrowprops={'arrowstyle': '->', 'lw': 1, 'color': 'black', 'mutation_scale': 7,
                                'shrinkA': 0, 'shrinkB': 0})
    f, c = divmod(''.join(mapa).index('S'), lado)
    ax.text(c, f, 'S', ha='center', va='center', weight='bold', fontsize=8, zorder=5,
            bbox={'boxstyle': 'circle,pad=0.1', 'fc': 'white', 'ec': 'none'})
