"""A6 final test: the last checkpoint of every finished run, once, on the 300 final R tasks (seed 1402000).

    python -m faza7.a6_final
Existing results are never overwritten (the final set is used only once).
"""
import csv
import hashlib
import json
import shutil

from common import settings as cfg
from faza7 import a6_tasks
from faza7.train_a6 import RUNS, evaluate

OUT = cfg.ROOT / "results" / "A6"
MODELS = cfg.ROOT / "models" / "A6"
FIELDS = ["id", "success", "reason", "steps", "position_error_cm", "angle_error_deg"]


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    _, final = a6_tasks.load()
    (OUT / "final").mkdir(parents=True, exist_ok=True)
    (OUT / "curves").mkdir(parents=True, exist_ok=True)
    MODELS.mkdir(parents=True, exist_ok=True)
    for arm in ("scratch", "transfer"):
        for seed in a6_tasks.SEED_OFFSETS:
            run, name = RUNS / arm / f"seed{seed}", f"{arm}_seed{seed}"
            config = json.loads((run / "config.json").read_text()) if (run / "config.json").exists() else {}
            if "total_interactions" not in config:
                print("not finished:", name)
                continue
            shutil.copy(run / "dev_curve.json", OUT / "curves" / f"{name}_dev_curve.json")
            shutil.copy(run / "config.json", OUT / "curves" / f"{name}_config.json")
            shutil.copy(run / "progress.csv", OUT / "curves" / f"{name}_progress.csv")
            shutil.copy(run / "last.zip", MODELS / f"{name}.zip")
            target = OUT / "final" / f"{name}.csv"
            if target.exists():
                print("already evaluated:", name)
                continue
            rows = evaluate(final, 12, run / "last.zip")
            with open(target, "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
                w.writeheader()
                w.writerows(dict(r, success=int(r["success"])) for r in rows)
            print(name, sum(r["success"] for r in rows), "/", len(rows), flush=True)
    sums = {p.name: sha256(p) for p in sorted(MODELS.glob("*.zip"))}
    (OUT / "models_sha256.json").write_text(json.dumps(sums, indent=1))


if __name__ == "__main__":
    main()
