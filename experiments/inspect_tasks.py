"""Muestra los niveles de un experimento y su dificultad, sin entrenar nada.

    python experiments/inspect_tasks.py configs/reverse_curriculum.yaml

Útil para diseñar niveles: el objetivo debe tener una dificultad de exploración alta (el
entrenamiento directo casi nunca ve la meta) y p_optimal razonable (el nivel es resoluble).
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.stdout.reconfigure(encoding="utf-8")  # consola de Windows (cp1252)

import pandas as pd  # noqa: E402

from curriculum_rl.difficulty import difficulty_table  # noqa: E402
from curriculum_rl.experiment import load_config, tasks_of  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("config")
    p.add_argument("--plot", help="guardar figura de los niveles en este fichero (png/pdf)")
    args = p.parse_args()

    cfg = load_config(args.config)
    tasks = tasks_of(cfg)
    for t in tasks.values():
        print(f"--- {t.name} (slip={t.slip}, max_steps={t.max_steps}; * = casillas de salida)")
        print(t.layout.render(marks=t.starts if t.start_cells else ()))
    df = difficulty_table(tasks)
    cols = ["task", "nrow", "ncol", "hole_density", "slip", "max_steps", "start_distance",
            "p_random", "expected_random_episodes", "exploration_difficulty", "p_optimal"]
    with pd.option_context("display.float_format", "{:.4g}".format, "display.width", 200):
        print("\n" + df[cols].to_string(index=False))
    print(f"\nObjetivo: {cfg['target']}")

    if args.plot:
        import matplotlib
        matplotlib.use("Agg")
        from curriculum_rl import plotting
        plotting.style()
        plotting.plot_tasks(tasks).savefig(args.plot)
        print(f"Figura en {args.plot}")


if __name__ == "__main__":
    main()
