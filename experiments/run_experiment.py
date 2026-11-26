"""Ejecuta un experimento definido en YAML y guarda los resultados en results/<name>/.

    python experiments/run_experiment.py configs/reverse_curriculum.yaml --jobs 8
    python experiments/run_experiment.py configs/smoke.yaml --seeds 2 --budget 10000
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.stdout.reconfigure(encoding="utf-8")  # consola de Windows (cp1252)

from curriculum_rl.experiment import load_config, run_experiment  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("config", help="ruta al YAML del experimento")
    p.add_argument("--jobs", type=int, default=1, help="procesos en paralelo")
    p.add_argument("--seeds", type=int, help="sobrescribe el número de semillas")
    p.add_argument("--budget", type=int, help="sobrescribe budget_steps")
    p.add_argument("--out", help="carpeta de salida (por defecto results/<name>)")
    p.add_argument("--name", help="sobrescribe el nombre del experimento")
    args = p.parse_args()

    cfg = load_config(args.config)
    if args.seeds is not None:
        cfg["seeds"] = args.seeds
    if args.budget is not None:
        cfg["budget_steps"] = args.budget
    if args.name:
        cfg["name"] = args.name
    res = run_experiment(cfg, out_dir=args.out or "auto", n_jobs=args.jobs)

    cols = ["strategy", "jumpstart", "time_to_threshold_strong", "reached_strong",
            "time_to_threshold_weak", "asymptotic", "auc_strong", "auc_weak"]
    print("\nResumen (media sobre semillas):")
    print(res.summary[[c for c in cols if c in res.summary]].round(3).to_string(index=False))
    print(f"\nFiguras: python experiments/make_figures.py {res.out_dir}")


if __name__ == "__main__":
    main()
