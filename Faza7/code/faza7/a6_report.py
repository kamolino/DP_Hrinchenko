"""A6 tables and learning curves from results/A6 (dev curves + final CSVs).

    python -m faza7.a6_report
AUC (pre-registered in PROTOCOL_A6.md): success rate s(t) on the 200 dev tasks against real target-environment
interactions t (warm-up included), trapezoidal rule on [0, T], T = the smallest final interaction count of all runs,
linear interpolation at T, no extrapolation; AUC_norm = integral / T.
"""
import csv
import json

import numpy as np

from common import settings as cfg
from faza7 import a6_tasks, stats

RESULTS = cfg.ROOT / "results" / "A6"
PLOTS = cfg.ROOT / "plots"
ARMS = ("scratch", "transfer")
THRESHOLD = 0.8


def load_runs():
    runs = {}
    for arm in ARMS:
        for seed in a6_tasks.SEED_OFFSETS:
            name = f"{arm}_seed{seed}"
            curve = RESULTS / "curves" / f"{name}_dev_curve.json"
            if not curve.exists():
                continue
            run = dict(arm=arm, seed=seed, curve=json.loads(curve.read_text()),
                       config=json.loads((RESULTS / "curves" / f"{name}_config.json").read_text()))
            final = RESULTS / "final" / f"{name}.csv"
            if final.exists():
                with open(final) as f:
                    run["final"] = list(csv.DictReader(f))
            runs[name] = run
    return runs


def curve_xy(run):
    x = np.array([p["interactions"] for p in run["curve"]], float)
    y = np.array([p["rate"] for p in run["curve"]], float)
    return x, y


def auc(x, y, T):
    """Normalised area under s(t) on [0, T], trapezoids, linear interpolation at T."""
    keep = x < T
    xs, ys = np.r_[x[keep], T], np.r_[y[keep], np.interp(T, x, y)]
    return float(np.sum((xs[1:] - xs[:-1]) * (ys[1:] + ys[:-1]) / 2) / T)


def to_threshold(x, y, threshold=THRESHOLD):
    """Interactions at the first evaluation with dev success >= threshold (None = not reached)."""
    hit = np.flatnonzero(y >= threshold)
    return int(x[hit[0]]) if len(hit) else None


def final_stats(run):
    rows = run["final"]
    ok = np.array([int(r["success"]) for r in rows])
    cm = np.array([float(r["position_error_cm"]) for r in rows])
    deg = np.array([float(r["angle_error_deg"]) for r in rows])
    steps = np.array([int(r["steps"]) for r in rows])
    reasons = {}
    for r in rows:
        if not int(r["success"]):
            reasons[r["reason"]] = reasons.get(r["reason"], 0) + 1
    k, n = int(ok.sum()), len(ok)
    low, high = stats.wilson(k, n)
    return dict(ok=ok, k=k, n=n, ci=(low, high), cm=(np.median(cm), np.percentile(cm, 90)),
                deg=(np.median(deg), np.percentile(deg, 90)), steps_success=float(np.median(steps[ok == 1])) if k else None,
                reasons=reasons)


def fmt_int(v):
    return "not reached" if v is None else f"{v / 1e6:.2f} M"


def main():
    runs = load_runs()
    if not runs:
        print("no A6 runs yet")
        return
    T = min(curve_xy(r)[0][-1] for r in runs.values())
    table, summary = [], {}
    for name, run in runs.items():
        x, y = curve_xy(run)
        c = run["config"]
        entry = dict(arm=run["arm"], seed=run["seed"], auc=auc(x, y, T), dev_start=y[0], dev_after_warmup=y[1],
                     dev_last=y[-1], to_80=to_threshold(x, y), interactions=c.get("total_interactions"),
                     warmup_interactions=c.get("warmup_interactions"), train_min=c.get("train_minutes_without_eval"),
                     wall_min=c.get("wall_minutes"), env_seeds=f"{c['env_seeds'][0]}–{c['env_seeds'][-1]}")
        if "final" in run:
            entry["final"] = final_stats(run)
        table.append(entry)
        summary[name] = {k: v for k, v in entry.items() if k != "final"}
        if "final" in entry:
            f = entry["final"]
            summary[name]["final"] = dict(k=f["k"], n=f["n"], ci=f["ci"], median_p90_cm=f["cm"],
                                          median_p90_deg=f["deg"], median_steps_success=f["steps_success"],
                                          failures=f["reasons"])

    lines = [f"Common interval T = {T / 1e6:.4f} M interactions (warm-up included); dev = {a6_tasks.DEV_COUNT} tasks "
             f"(seed {a6_tasks.DEV_SEED}); final = {a6_tasks.FINAL_COUNT} tasks (seed {a6_tasks.FINAL_SEED}).", "",
             "| Variant | Seed | Env seeds | AUC_norm (dev) | Dev: start / after warm-up / last | Interactions to 80 % (dev) "
             "| Final success k/n | Wilson 95 % CI | Final pos. error median / P90 [cm] | Final angle error median / P90 [°] "
             "| Interactions | Training time [min] (without eval) |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for e in table:
        f = e.get("final")
        final_cells = (f"{f['k']}/{f['n']} ({100 * f['k'] / f['n']:.1f} %)", f"{100 * f['ci'][0]:.1f}–{100 * f['ci'][1]:.1f} %",
                       f"{f['cm'][0]:.2f} / {f['cm'][1]:.2f}", f"{f['deg'][0]:.1f} / {f['deg'][1]:.1f}") if f else ("–",) * 4
        lines.append(f"| A6-{e['arm']} | {e['seed']} | {e['env_seeds']} | {e['auc']:.3f} | {100 * e['dev_start']:.1f} / "
                     f"{100 * e['dev_after_warmup']:.1f} / {100 * e['dev_last']:.1f} % | {fmt_int(e['to_80'])} | "
                     + " | ".join(final_cells) + f" | {e['interactions']:,} | {e['train_min']} ({e['wall_min']} wall) |")

    pairs, pair_lines = [], ["", "Paired by training seed (transfer − scratch):", "",
                             "| Seed | ΔAUC_norm | Δ final success [pp] | paired 95 % CI (Newcombe) | McNemar p |",
                             "|---|---|---|---|---|"]
    by = {(e["arm"], e["seed"]): e for e in table}
    for seed in a6_tasks.SEED_OFFSETS:
        s, t = by.get(("scratch", seed)), by.get(("transfer", seed))
        if not (s and t):
            continue
        d_auc = t["auc"] - s["auc"]
        cells = ["–", "–", "–"]
        if "final" in s and "final" in t:
            c = stats.compare(t["final"]["ok"], s["final"]["ok"])
            cells = [f"{c['diff_pp']:+.1f}", f"{c['ci_pp'][0]:+.1f} … {c['ci_pp'][1]:+.1f}", f"{c['p_mcnemar']:.3g}"]
        pairs.append(d_auc)
        pair_lines.append(f"| {seed} | {d_auc:+.3f} | " + " | ".join(cells) + " |")
    if pairs:
        d = np.array(pairs)
        line = f"ΔAUC_norm over {len(d)} seed pairs: mean {d.mean():+.3f}, range {d.min():+.3f} … {d.max():+.3f}"
        if len(d) > 1:
            half = stats.t_quantile(len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d))
            line += f", t-interval 95 % {d.mean() - half:+.3f} … {d.mean() + half:+.3f} (df = {len(d) - 1}; only a few seeds, so the interval is wide)"
        pair_lines += ["", line + "."]
        finals = [(by[("transfer", s)]["final"]["ok"], by[("scratch", s)]["final"]["ok"]) for s in a6_tasks.SEED_OFFSETS
                  if ("transfer", s) in by and ("scratch", s) in by and "final" in by[("transfer", s)]
                  and "final" in by[("scratch", s)]]
        if finals:
            mean, low, high = stats.seed_bootstrap_paired([a for a, _ in finals], [b for _, b in finals])
            pair_lines.append(f"Final success transfer − scratch (paired seed + task bootstrap): {100 * mean:+.1f} pp "
                              f"[{100 * low:+.1f}, {100 * high:+.1f}].")
        summary["paired_auc_differences"] = pairs
    (RESULTS / "A6_results.md").write_text("\n".join(lines + pair_lines) + "\n")
    (RESULTS / "A6_summary.json").write_text(json.dumps(summary, indent=1, default=float))
    plot(runs, T)
    print("\n".join(lines + pair_lines))


def plot(runs, T):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    colors = dict(scratch="C0", transfer="C3")
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    for arm in ARMS:
        curves = [curve_xy(r) for r in runs.values() if r["arm"] == arm]
        for i, (x, y) in enumerate(curves):
            ax.plot(x / 1e6, 100 * y, color=colors[arm], alpha=0.35, lw=1, marker="o", ms=3)
        if curves:
            x = curves[0][0]
            mean = np.mean([np.interp(x, cx, cy) for cx, cy in curves], axis=0)
            ax.plot(x / 1e6, 100 * mean, color=colors[arm], lw=2.2, label=f"A6-{arm} (mean of {len(curves)} seeds)")
    warmup = next(iter(runs.values()))["curve"][1]["interactions"]
    ax.axvline(warmup / 1e6, color="0.5", ls="--", lw=1)
    ax.text(warmup / 1e6, 2, " end of critic warm-up", color="0.4", fontsize=8)
    ax.set_xlim(0, T / 1e6)
    ax.set_ylim(-4, 100)
    for arm in ARMS:
        ys = [curve_xy(r)[1] for r in runs.values() if r["arm"] == arm]
        if ys and max(float(np.max(y)) for y in ys) == 0:
            ax.text(0.9, 4, f"A6-{arm}: 0 % at every evaluation", color=colors[arm], ha="left", fontsize=9)
    ax.set_xlabel("interactions with the target environment (letter R) [millions]")
    ax.set_ylabel(f"dev success rate [%] ({a6_tasks.DEV_COUNT} tasks)")
    ax.set_title("A6: letter R from the block policy (transfer) vs. random initialisation (scratch)")
    ax.grid(alpha=0.3)
    ax.legend(loc="lower right")
    fig.tight_layout()
    PLOTS.mkdir(exist_ok=True)
    fig.savefig(PLOTS / "A6_learning_curves.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
