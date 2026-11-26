"""Estudio de la fórmula de dificultad (sugerencia del profesor).

Genera muchos mapas variando los mandos (tamaño, densidad de agujeros, resbalamiento),
calcula su dificultad de exploración exacta D_exp = log10(1 / p_random) y ajusta una fórmula
lineal D_exp ≈ w · mandos + b. Guarda la tabla y una figura de predicho frente a real.

    python experiments/difficulty_study.py --n 600
"""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.stdout.reconfigure(encoding="utf-8")  # consola de Windows (cp1252)

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from curriculum_rl import plotting  # noqa: E402
from curriculum_rl.difficulty import difficulty_report, fit_difficulty_formula, sample_task  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--n", type=int, default=600, help="número de mapas")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default=str(ROOT / "results" / "difficulty_study"))
    args = p.parse_args()

    rng = np.random.default_rng(args.seed)
    rows = [difficulty_report(sample_task(rng, name=f"m{i}")) for i in range(args.n)]
    df = pd.DataFrame(rows)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "maps.csv", index=False)

    # D_exp está acotada por P_FLOOR; los mapas "imposibles al azar" sesgarían el ajuste.
    fit_df = df[df["p_random"] > 1e-14]
    formulas = {
        "mandos": fit_difficulty_formula(fit_df, ("side", "hole_density", "slip", "start_distance")),
        "camino": fit_difficulty_formula(fit_df, ("shortest_path", "hole_density", "slip")),
    }
    for name, f in formulas.items():
        print(f"[{name}] {f}")

    plotting.style()
    fig, axes = plt.subplots(1, len(formulas), figsize=(4 * len(formulas), 3.6))
    for ax, (name, f) in zip(axes, formulas.items()):
        ax.scatter(fit_df[f.target], f.predict(fit_df), s=8, alpha=0.6, color=plotting.PALETTE[0], lw=0)
        lim = [0, fit_df[f.target].max()]
        ax.plot(lim, lim, color=plotting.MUTED, lw=0.8, ls="--")
        ax.set_xlabel("D_exp real  (log10 episodios al azar)")
        ax.set_ylabel("D_exp predicha")
        ax.set_title(f"{name}  (R² = {f.r2:.2f})")
    fig.tight_layout()
    fig.savefig(out / "formula.png")
    fig.savefig(out / "formula.pdf")
    print(f"Resultados en {out}")


if __name__ == "__main__":
    main()
