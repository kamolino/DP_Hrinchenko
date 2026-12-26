"""F7.1 audit of the Phase 6 results, computed only from the stored per-scene records (Faza6/results/**/episodes.json).

    python -m faza7.audit
Writes results/audit/: success_validation.csv/.md, scenes_validated/<variant>.csv, A2_budget.md,
metrics_A3_A5.md/.csv, comparisons_A3_A5.md and audit_summary.json.

Definitions (Phase 7 assignment, section 2.1):
  S_pose = all three letters < 2 cm and < 10 deg at the end of the scene (the Phase 6 `word_success`);
  F_phys = a physical failure recorded by the simulator (raw field `failure` is not empty);
  S      = S_pose and not F_phys and steps <= 9000.
"""
import csv
import json
from pathlib import Path

import numpy as np

from common import settings as cfg
from faza7 import stats

FAZA6 = cfg.ROOT.parent / "Faza6" / "results"
OUT = cfg.ROOT / "results" / "audit"
ORDER = "ARM"
LIMIT = 9000
SEEDS = (0, 10000, 20000)
VARIANTS = (
    [(f"A1/{st}/repair{r}", f"{st} A1-{r}") for st in ("stage2", "stage3") for r in (0, 1, 2, 4)]
    + [(f"A2/{st}/segment{s}", f"{st} A2-{n}") for st in ("stage2", "stage3")
       for s, n in (("0", "direct"), ("0.06", "6"), ("0.12", "12"), ("0.24", "24"))]
    + [("A3/start", "A3-start")]
    + [(f"A3/{v}/seed{s}", f"A3-{v} seed {s}") for v in ("single", "mixed") for s in SEEDS]
    + [(f"A4/bez/seed{s}", f"A4-bez seed {s}") for s in SEEDS]
    + [(f"A5/{v}/seed{s}", f"A5-{v} seed {s}") for v in ("id", "noid") for s in SEEDS]
    + [(f"../../Faza5/results/stage{st}_word_episodes.json", f"Phase 5 final, stage {st} word (300, seed 992000)")
       for st in (2, 3)]
)
PHYSICAL = (("_outside", "letter_outside"), ("_fell", "letter_fell"), ("_lifted", "letter_lifted"),
            ("_tilted", "letter_tilted"))


def physical_category(failure):
    reason = failure.split(": ")[1]
    for suffix, label in PHYSICAL:
        if reason.endswith(suffix):
            return label
    return reason


def validated(r):
    """Per-scene record with S_pose, F_phys, S and the step split (policy / scripted)."""
    attempts = list(r["phases"].values()) + r["repairs"]
    policy_steps = sum(a["steps"] for a in attempts)
    s_pose = bool(r["word_success"])
    f_phys = bool(r["failure"])
    s = s_pose and not f_phys and r["steps"] <= LIMIT
    if f_phys:
        category = physical_category(r["failure"])
    elif s:
        category = "success"
    elif r["steps"] >= LIMIT or r.get("total_limit"):
        category = "total_limit"
    else:
        category = "passes_exhausted"
    row = dict(id=r["id"], S_pose=int(s_pose), F_phys=int(f_phys), S=int(s), failure_raw=r["failure"],
               failure_mode=r.get("failure_mode", ""), category_phase6=r.get("category", ""), category=category,
               steps=r["steps"], policy_steps=policy_steps, scripted_steps=r["steps"] - policy_steps,
               attempts=len(attempts), repair_phases=len(r["repairs"]), disturbed_events=len(r["disturbed"]),
               disturbed=int(bool(r["disturbed"])))
    for n in ORDER:
        f = r["final"][n]
        row.update({f"{n}_ok": int(f["ok"]), f"{n}_cm": f["cm"], f"{n}_deg": f["deg"]})
    return row


def load(path):
    p = FAZA6 / path if path.endswith(".json") else FAZA6 / path / "episodes.json"
    return [validated(r) for r in json.loads(p.read_text())] if p.exists() else None


def write_csv(rows, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def md_table(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    out += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return "\n".join(out)


def pct(k, n):
    low, high = stats.wilson(k, n)
    return f"{k}/{n} ({100 * k / n:.1f} %, {100 * low:.1f}–{100 * high:.1f})"


def success_validation(data):
    rows, table = [], []
    for path, label in VARIANTS:
        v = data.get(path)
        if v is None:
            rows.append(dict(variant=label, path=path, status="missing (unverifiable)"))
            continue
        n = len(v)
        conflicts = [r["id"] for r in v if r["S_pose"] and r["F_phys"]]
        over = [r for r in v if r["steps"] > LIMIT]
        entry = dict(variant=label, path=path, scenes=n, S_pose=sum(r["S_pose"] for r in v),
                     F_phys=sum(r["F_phys"] for r in v), conflicts=len(conflicts),
                     conflict_ids=" ".join(map(str, conflicts)), S=sum(r["S"] for r in v),
                     at_limit=sum(r["steps"] == LIMIT for r in v),
                     success_at_limit=sum(r["steps"] == LIMIT and r["S"] for r in v),
                     over_limit=len(over), over_limit_success=sum(r["S_pose"] for r in over),
                     max_steps=max(r["steps"] for r in v),
                     category_changed=sum(r["category"] != r["category_phase6"] for r in v if r["category_phase6"]))
        rows.append(entry)
        table.append([label, n, entry["S_pose"], entry["F_phys"], entry["conflicts"], entry["conflict_ids"] or "–",
                      entry["S"], entry["at_limit"], entry["over_limit"], entry["over_limit_success"],
                      entry["max_steps"]])
    write_csv(rows, OUT / "success_validation.csv")
    text = md_table(["Variant", "Scenes", "S_pose (Phase 6)", "F_phys", "Conflicts S_pose ∧ F_phys", "Conflict scene IDs",
                     "S (validated)", "Scenes ending at 9000", "Scenes > 9000", "of them S_pose", "Max steps"], table)
    (OUT / "success_validation.md").write_text(text + "\n")
    return rows


def a2_budget(data):
    rows = []
    for st in ("stage2", "stage3"):
        for s, name in (("0", "direct"), ("0.06", "6 cm"), ("0.12", "12 cm"), ("0.24", "24 cm")):
            v = data.get(f"A2/{st}/segment{s}")
            if v is None:
                continue
            total = np.array([r["steps"] for r in v])
            pol = np.array([r["policy_steps"] for r in v])
            scr = np.array([r["scripted_steps"] for r in v])
            att = np.array([r["attempts"] for r in v])
            rows.append([st, name, f"{sum(r['S'] for r in v)}/{len(v)}", f"{total.mean():.0f} / {np.median(total):.0f}",
                         f"{pol.mean():.0f} / {np.median(pol):.0f}", f"{scr.mean():.0f} / {np.median(scr):.0f}",
                         f"{att.mean():.2f}", f"{(scr / att).mean():.0f}", f"{100 * scr.sum() / total.sum():.1f} %"])
    text = md_table(["Stage", "A2 variant", "S", "Total steps mean / median", "Policy steps mean / median",
                     "Scripted steps mean / median", "Attempts per scene", "Scripted steps per attempt",
                     "Scripted share"], rows)
    (OUT / "A2_budget.md").write_text(text + "\n")
    return rows


def metric_row(label, v):
    steps = np.array([r["steps"] for r in v])
    reps = np.array([r["repair_phases"] for r in v])
    out = dict(variant=label, scenes=len(v), S_pose=sum(r["S_pose"] for r in v), S=sum(r["S"] for r in v),
               median_steps=float(np.median(steps)), mean_steps=round(float(steps.mean()), 1),
               mean_repair_phases=round(float(reps.mean()), 3), median_repair_phases=float(np.median(reps)),
               disturbed_scenes=sum(r["disturbed"] for r in v))
    for n in ORDER:
        for unit in ("cm", "deg"):
            x = np.array([r[f"{n}_{unit}"] for r in v])
            out[f"{n}_{unit}_median"] = round(float(np.median(x)), 2)
            out[f"{n}_{unit}_p90"] = round(float(np.percentile(x, 90)), 2)
    cats = {}
    for r in v:
        cats[r["category"]] = cats.get(r["category"], 0) + 1
    out["categories"] = cats
    return out


def metrics_a3_a5(data):
    groups = [("A3-start", ["A3/start"]), ("A3-single", [f"A3/single/seed{s}" for s in SEEDS]),
              ("A3-mixed = A4-s", [f"A3/mixed/seed{s}" for s in SEEDS]), ("A4-bez", [f"A4/bez/seed{s}" for s in SEEDS]),
              ("A5-id", [f"A5/id/seed{s}" for s in SEEDS]), ("A5-noid", [f"A5/noid/seed{s}" for s in SEEDS])]
    rows = []
    for name, paths in groups:
        for p in paths:
            if data.get(p) is not None:
                seed = p.split("seed")[1] if "seed" in p else "–"
                rows.append(dict(group=name, seed=seed, **metric_row(name, data[p])))
        if len(paths) > 1 and all(data.get(p) is not None for p in paths):
            rows.append(dict(group=name, seed="pooled (3 × 500)", **metric_row(name, sum((data[p] for p in paths), []))))
    flat = [{k: (json.dumps(v) if isinstance(v, dict) else v) for k, v in r.items() if k != "variant"} for r in rows]
    write_csv(flat, OUT / "metrics_A3_A5.csv")
    table = []
    for r in rows:
        errors = " · ".join(f"{n} {r[f'{n}_cm_median']:.2f}/{r[f'{n}_cm_p90']:.2f} cm, "
                            f"{r[f'{n}_deg_median']:.1f}/{r[f'{n}_deg_p90']:.1f}°" for n in ORDER)
        cats = ", ".join(f"{k} {v}" for k, v in sorted(r["categories"].items(), key=lambda kv: -kv[1]) if k != "success")
        table.append([r["group"], r["seed"], pct(r["S"], r["scenes"]), r["median_steps"],
                      f"{r['mean_repair_phases']:.2f} / {r['median_repair_phases']:.0f}", errors, cats])
    text = md_table(["Variant", "Training seed", "S (validated), Wilson 95 %", "Median steps",
                     "Repair phases mean / median", "Final error median/P90 per letter (all scenes)",
                     "Failure categories (physical first)"], table)
    (OUT / "metrics_A3_A5.md").write_text(text + "\n")
    return rows


def per_seed(data, prefix, key):
    return [np.array([r[key] for r in data[f"{prefix}/seed{s}"]], float) for s in SEEDS]


PRIMARY = [("A3: mixed − single", "A3/mixed", "A3/single"), ("A4: with − without disturbance penalty", "A3/mixed", "A4/bez"),
           ("A5: with − without one-hot ID", "A5/id", "A5/noid")]


def comparisons(data):
    lines = ["Primary comparisons (declared in Phase 7 before these statistics were computed; the Phase 6 success "
             "rates were already known): validated success S, paired by training seed offset and scene, hierarchical "
             "bootstrap (seed pairs, then scenes, 10 000 resamples), Holm correction over the three tests.", ""]
    rows, pvals = [], []
    for name, x, y in PRIMARY:
        a, b = per_seed(data, x, "S"), per_seed(data, y, "S")
        mean, low, high = stats.seed_bootstrap_paired(a, b)
        p = stats.bootstrap_p(a, b)
        pvals.append(p)
        seeds = " / ".join(f"{100 * (ai.mean() - bi.mean()):+.1f}" for ai, bi in zip(a, b))
        rows.append([name, seeds, f"{100 * mean:+.1f}", f"{100 * low:+.1f} … {100 * high:+.1f}", f"{p:.3f}"])
    for row, adj in zip(rows, stats.holm(pvals)):
        row.append(f"{adj:.3f}")
    lines.append(md_table(["Comparison", "Δ S per seed pair 0 / 10000 / 20000 [pp]", "Mean Δ [pp]",
                           "95 % CI (seed+scene bootstrap)", "bootstrap p", "Holm p"], rows))
    lines += ["", "Exploratory: A3 mixed − single on the other metrics (same pairing and bootstrap; no correction).", ""]
    ex = []
    for key, label, scale in (("steps", "steps per scene", 1), ("repair_phases", "repair phases per scene", 1),
                              ("disturbed", "scenes with disturbance [pp]", 100), ("disturbed_events", "disturbance events per scene", 1)):
        a, b = per_seed(data, "A3/mixed", key), per_seed(data, "A3/single", key)
        mean, low, high = stats.seed_bootstrap_paired(a, b)
        seeds = " / ".join(f"{scale * (ai.mean() - bi.mean()):+.2f}" for ai, bi in zip(a, b))
        ex.append([label, seeds, f"{scale * mean:+.2f}", f"{scale * low:+.2f} … {scale * high:+.2f}"])
    lines.append(md_table(["Metric (mixed − single)", "Per seed pair 0 / 10000 / 20000", "Mean Δ",
                           "95 % CI (seed+scene bootstrap)"], ex))
    lines += ["", "Three training seeds per arm: the seed level of the bootstrap has only 3 values, so the intervals "
              "understate the training variance; 3 × 500 evaluations are not independent trainings."]
    (OUT / "comparisons_A3_A5.md").write_text("\n".join(lines) + "\n")
    return rows, ex


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    data = {path: load(path) for path, _ in VARIANTS}
    for path, label in VARIANTS:
        if data[path] is not None:
            name = path.replace("../../Faza5/results/", "phase5_").replace(".json", "").replace("/", "_")
            write_csv(data[path], OUT / "scenes_validated" / (name + ".csv"))
    validation = success_validation(data)
    budget = a2_budget(data)
    metrics = metrics_a3_a5(data)
    primary, exploratory = comparisons(data)
    degs = [r[f"{n}_deg"] for v in data.values() if v for r in v for n in ORDER]
    summary = dict(conflicts_total=sum(r.get("conflicts", 0) for r in validation),
                   over_limit_total=sum(r.get("over_limit", 0) for r in validation),
                   over_limit_success_total=sum(r.get("over_limit_success", 0) for r in validation),
                   max_angle_error_deg=max(degs), primary=primary, exploratory=exploratory)
    (OUT / "audit_summary.json").write_text(json.dumps(summary, indent=1, default=str))
    print((OUT / "success_validation.md").read_text())
    print((OUT / "A2_budget.md").read_text())
    print((OUT / "comparisons_A3_A5.md").read_text())
    print(json.dumps({k: v for k, v in summary.items() if k not in ("primary", "exploratory")}))


if __name__ == "__main__":
    main()
