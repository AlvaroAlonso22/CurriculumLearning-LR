"""Genera las figuras de un experimento ya ejecutado.

    python experiments/make_figures.py results/reverse_curriculum
    python experiments/make_figures.py results/reverse_curriculum --typst   # copia los PDF a memoria_typst/figuras

Figuras (PDF para la memoria y PNG para verlas rápido):
  niveles            mapas de cada nivel (casillas de salida recuadradas)
  curvas_fuerte      éxito en el objetivo vs pasos totales (transferencia fuerte)
  curvas_debil       éxito en el objetivo vs pasos en el objetivo (transferencia débil)
  metricas           barras de AUC, asintótico y jumpstart
  calendario_<estr>  fracción de pasos en cada nivel a lo largo del entrenamiento
"""

import argparse
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.stdout.reconfigure(encoding="utf-8")  # consola de Windows (cp1252)

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from curriculum_rl import plotting  # noqa: E402
from curriculum_rl.experiment import load_results, tasks_of  # noqa: E402


def save(fig, out: Path, name: str, saved: list) -> None:
    for ext in ("pdf", "png"):
        fig.savefig(out / f"{name}.{ext}")
    plt.close(fig)
    saved.append(out / f"{name}.pdf")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("results", help="carpeta de resultados (o solo el nombre del experimento)")
    p.add_argument("--typst", action="store_true", help="copiar los PDF a memoria_typst/figuras/<name>/")
    args = p.parse_args()

    res = load_results(args.results)
    cfg, target = res.config, res.config["target"]
    out = res.out_dir / "figures"
    out.mkdir(exist_ok=True)
    plotting.style()
    strategies = list(res.summary["strategy"])
    colors = plotting.colors_for(strategies)
    tasks = tasks_of(cfg)
    p_opt = float(res.tasks.loc[res.tasks["task"] == target, "p_optimal"].iloc[0])
    thr = cfg.get("threshold", 0.8) * (p_opt if cfg.get("threshold_relative", True) else 1)
    saved: list[Path] = []

    save(plotting.plot_tasks(tasks), out, "niveles", saved)

    for kind, name in (("strong", "curvas_fuerte"), ("weak", "curvas_debil")):
        fig, ax = plt.subplots(figsize=(7, 3.6))
        plotting.plot_learning_curves(res.evals, target, kind, strategies, ax, threshold=thr, colors=colors)
        ax.axhline(p_opt, color=plotting.MUTED, lw=0.8, ls=":")
        ax.text(ax.get_xlim()[1], p_opt, " óptimo", va="center", fontsize=7, color=plotting.MUTED)
        save(fig, out, name, saved)

    metrics = [("auc_strong", "AUC (transferencia fuerte)"), ("asymptotic", "éxito asintótico"),
               ("jumpstart", "jumpstart")]
    fig, axes = plt.subplots(1, len(metrics), figsize=(10, 0.35 * len(strategies) + 1.2), sharey=True)
    for ax, (m, label) in zip(axes, metrics):
        plotting.plot_metric(res.summary, m, ax, colors, label)
    fig.tight_layout()
    save(fig, out, "metricas", saved)

    if not res.episodes.empty:
        for s in strategies:
            if res.episodes.loc[res.episodes["strategy"] == s, "task"].nunique() > 1:
                fig, ax = plt.subplots(figsize=(7, 2.4))
                plotting.plot_task_schedule(res.episodes, list(tasks), s, ax=ax)
                safe = "".join(ch if ch.isalnum() else "_" for ch in s.lower())
                save(fig, out, f"calendario_{safe}", saved)

    print(f"{len(saved)} figuras en {out}")
    if args.typst:
        dest = ROOT / "memoria_typst" / "figuras" / cfg["name"]
        dest.mkdir(parents=True, exist_ok=True)
        for f in saved:
            shutil.copy(f, dest / f.name)
        print(f"Copiadas a {dest}")


if __name__ == "__main__":
    main()
