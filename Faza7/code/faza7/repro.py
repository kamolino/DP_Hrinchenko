"""Reproduction check: the final word configuration (A1-4, Stage 2 and Stage 3) re-run with the Phase 7 code on the
first 50 final scenes (seed 1202000) and compared scene by scene with the stored Phase 6 records.

    python -m faza7.repro
"""
import json

from common import settings as cfg
from faza7.audit import FAZA6, OUT

RUNS = {"stage2": "repro/stage2_first50", "stage3": "repro/stage3_first50"}
KEYS = ("word_success", "steps", "failure", "disturbed", "final", "repairs", "phases")


def strip(r):
    r = json.loads(json.dumps({k: r[k] for k in KEYS}))
    for p in list(r["phases"].values()) + r["repairs"]:
        p.pop("scripted", None)
    return r


def main():
    lines = ["Phase 7 code, final configuration (A1-4), first 50 of the 500 final scenes (seed 1202000), compared with "
             "the stored Phase 6 records (success, steps, failure, disturbances, final errors, every phase):", "",
             "| Stage | Scenes | Identical | Successes (new / stored) |", "|---|---|---|---|"]
    for stage, path in RUNS.items():
        new_path = cfg.ROOT / "results" / "audit" / path / "episodes.json"
        if not new_path.exists():
            lines.append(f"| {stage} | – | not run | – |")
            continue
        new = json.loads(new_path.read_text())
        old = json.loads((FAZA6 / f"A1/{stage}/repair4" / "episodes.json").read_text())[:len(new)]
        same = sum(strip(a) == strip(b) for a, b in zip(new, old))
        lines.append(f"| {stage} | {len(new)} | {same}/{len(new)} | {sum(r['word_success'] for r in new)} / "
                     f"{sum(r['word_success'] for r in old)} |")
    (OUT / "reproduction.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
