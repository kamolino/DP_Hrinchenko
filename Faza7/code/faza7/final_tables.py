"""F7.3 (4.2): one set of final tables and plots for the thesis, regenerated from the stored raw results.

    python -m faza7.final_tables
Inputs: Faza5/results (Phase 5 final + robustness), results/audit (validated Phase 6 scenes), Faza6/results
(letters.json), results/final/stage2_vs_stage3.*, results/A6, training logs (Phase 6/7 runs).
Output: results/final/TABLES.md, results/final/*.csv, plots/*.png.
"""
import csv
import json

import numpy as np

from common import settings as cfg
from faza7 import stats
from faza7.audit import FAZA6, OUT as AUDIT, md_table

FAZA5 = cfg.ROOT.parent / "Faza5" / "results"
OUT = cfg.ROOT / "results" / "final"
PLOTS = cfg.ROOT / "plots"
SEEDS = (0, 10000, 20000)


def wil(k, n):
    low, high = stats.wilson(k, n)
    return f"{k}/{n} ({100 * k / n:.1f} %; {100 * low:.1f}–{100 * high:.1f})"


def scenes(name):
    with open(AUDIT / "scenes_validated" / f"{name}.csv") as f:
        return list(csv.DictReader(f))


def col(rows, key, cast=float):
    return np.array([cast(r[key]) for r in rows])


def table1():
    s = json.loads((FAZA5 / "summary.json").read_text())
    rows = [["Block pose (Stage 1)", "one policy (DAgger + PPO)", "Phase 5 final, 300 tasks, seed 950000",
             wil(s["stage1_one_policy"]["success"], 300)],
            ["Block pose (Stage 1)", "task manager (rotation + pushing policy)", "Phase 5 final, 300 tasks, seed 950000",
             wil(s["stage1_manager"]["success"], 300)]]
    for st, label in (("stage2_letters", "3 letter policies (Stage 2)"), ("stage3_letters", "1 shared policy (Stage 3)")):
        for n, seed in zip("ARM", (961000, 971000, 981000)):
            rows.append([f"Letter {n}", label, f"Phase 5 final, 300 tasks, seed {seed}", wil(s[st][n]["success"], 300)])
    for st, label in (("phase5_stage2_word_episodes", "3 letter policies + manager"),
                      ("phase5_stage3_word_episodes", "1 shared policy + manager")):
        v = scenes(st)
        rows.append(["Word ARM", label, "Phase 5 final, 300 scenes, seed 992000, validated S",
                     wil(int(col(v, "S").sum()), len(v)) + f" (Phase 5: {int(col(v, 'S_pose').sum())})"])
    return md_table(["Task", "Model", "Protocol", "Success (Wilson 95 %)"], rows)


A1A2 = [("A1_{}_repair0", "A1-0"), ("A1_{}_repair1", "A1-1"), ("A1_{}_repair2", "A1-2"), ("A1_{}_repair4", "A1-4 (= A2 reference protocol of Phase 5)"),
        ("A2_{}_segment0", "A2-direct"), ("A2_{}_segment0.06", "A2-6 cm"), ("A2_{}_segment0.12", "A2-12 cm"), ("A2_{}_segment0.24", "A2-24 cm")]


def table3():
    rows, data = [], {}
    for st in ("stage2", "stage3"):
        for name, label in A1A2:
            v = scenes(name.format(st))
            ok = col(v, "S")
            data[(st, label)] = ok
            rows.append([st, label, wil(int(ok.sum()), len(v)), int(col(v, "S_pose").sum()),
                         f"{col(v, 'steps').mean():.0f} / {np.median(col(v, 'steps')):.0f}",
                         f"{col(v, 'policy_steps').mean():.0f}", f"{col(v, 'scripted_steps').mean():.0f}",
                         f"{col(v, 'repair_phases').mean():.2f}", f"{100 * col(v, 'disturbed').mean():.0f} %"])
    text = md_table(["Stage", "Variant", "S validated (Wilson 95 %)", "Phase 6 S_pose", "Steps mean / median",
                     "Policy steps mean", "Scripted steps mean", "Repair phases mean",
                     "Scenes with disturbance (end of manipulation phase)"], rows)
    return text, data


def table4():
    groups = [("A3-start", ["A3_start"], ["A3/start"]), ("A3-single", [f"A3_single_seed{s}" for s in SEEDS], [f"A3/single/seed{s}" for s in SEEDS]),
              ("A3-mixed = A4-s", [f"A3_mixed_seed{s}" for s in SEEDS], [f"A3/mixed/seed{s}" for s in SEEDS]),
              ("A4-bez", [f"A4_bez_seed{s}" for s in SEEDS], [f"A4/bez/seed{s}" for s in SEEDS]),
              ("A5-id", [f"A5_id_seed{s}" for s in SEEDS], [f"A5/id/seed{s}" for s in SEEDS]),
              ("A5-noid", [f"A5_noid_seed{s}" for s in SEEDS], [f"A5/noid/seed{s}" for s in SEEDS])]
    rows, per_seed = [], {}
    for label, names, paths in groups:
        vals = []
        for name, path in zip(names, paths):
            v = scenes(name)
            k = int(col(v, "S").sum())
            vals.append(k / len(v))
            letters = json.loads((FAZA6 / path / "letters.json").read_text()) if (FAZA6 / path / "letters.json").exists() else {}
            lt = " / ".join(f"{letters[n]['success']}" for n in "ARM") if letters else "–"
            seed = name.split("seed")[1] if "seed" in name else "–"
            rows.append([label, seed, wil(k, len(v)), lt, f"{np.median(col(v, 'steps')):.0f}",
                         f"{col(v, 'repair_phases').mean():.2f}", f"{100 * col(v, 'disturbed').mean():.1f} %"])
        if len(vals) > 1:
            rows.append([label, "mean ± SD of seeds", f"{100 * np.mean(vals):.1f} ± {100 * np.std(vals, ddof=1):.1f} %",
                         "", "", "", ""])
        per_seed[label] = vals
    text = md_table(["Variant", "Training seed", "Word S validated (Wilson 95 %, 500 scenes)",
                     "Single letters A / R / M of 300 (seeds 1301/1311/1321000)", "Median steps",
                     "Repair phases mean", "Scenes with disturbance"], rows)
    return text, per_seed


def table6():
    r = json.loads((FAZA5 / "robustness.json").read_text())
    rows = []
    for cond, v in r.items():
        if cond == "seed_spread":
            continue
        cells = []
        for st in ("stage2", "stage3"):
            d = v.get(st)
            cells.append(wil(d["word_success"], d["scenes"]) if d else "–")
        rows.append([cond, *cells])
    spread = r.get("seed_spread", {})
    text = md_table(["Condition (Phase 5, evaluation only, 100 scenes, seed 994000)", "Stage 2 word", "Stage 3 word"], rows)
    if spread:
        text += "\n\nNominal on five further scene sets (995000–999000): " + json.dumps(spread)[:400]
    return text + ("\n\nOnly summaries were stored for the robustness runs, so the S_pose/F_phys conflict check of the "
                   "audit cannot be repeated for them (unverifiable; the other Phase 5/6 sets had 0–2 conflicts per 500 scenes).")


FAILURE_SETS = [("A1_stage2_repair4", "A1-4 stage 2"), ("A1_stage3_repair4", "A1-4 stage 3"),
                ("A2_stage3_segment0", "A2-direct stage 3"), ("A2_stage3_segment0.06", "A2-6 stage 3"),
                ("A3_mixed_seed0+10000+20000", "A3-mixed (3 seeds)"), ("A5_id_seed0+10000+20000", "A5-id (3 seeds)")]


def table7():
    cats_all, rows = {}, []
    for name, label in FAILURE_SETS:
        if "+" in name:
            base, seeds = name.split("_seed")
            v = sum((scenes(f"{base}_seed{s}") for s in seeds.split("+")), [])
        else:
            v = scenes(name)
        cats = {}
        for r in v:
            if r["category"] != "success":
                cats[r["category"]] = cats.get(r["category"], 0) + 1
        cats_all[label] = (cats, len(v))
    keys = sorted({k for c, _ in cats_all.values() for k in c}, key=lambda k: -sum(c.get(k, 0) for c, _ in cats_all.values()))
    for label, (c, n) in cats_all.items():
        rows.append([label, n, *[f"{c.get(k, 0)} ({100 * c.get(k, 0) / n:.1f} %)" for k in keys]])
    return md_table(["Configuration", "Scenes", *keys], rows), cats_all, keys


LOG_CACHE = OUT / "training_logs_extract.json"


def training_costs():
    """Known training stages; numbers from the stored logs, 'n/a' where nothing was stored. The extracted values are
    cached in results/final/training_logs_extract.json, so the table can be rebuilt without the local log folders."""
    base = cfg.ROOT.parent.parent.parent  # the local project folder that holds Faza5/ and github/repo/
    cache = json.loads(LOG_CACHE.read_text()) if LOG_CACHE.exists() else {}

    def progress(path):
        p = base / path
        if not p.exists():
            return cache.get(path)
        rows = list(csv.DictReader(open(p)))
        total, last = 0.0, 0.0
        for r in rows:
            e = float(r["time/time_elapsed"])
            if e < last:
                total += last
            last = e
        cache[path] = (int(float(rows[-1]["time/total_timesteps"])), (total + last) / 3600)
        return cache[path]

    def dagger(path):
        p = base / path
        if not p.exists():
            return cache.get(path)
        log = json.loads(p.read_text())
        cache[path] = (len(log), log[-1]["samples"], round(sum(e.get("minutes", 0) for e in log), 1))
        return cache[path]

    def wall_minutes(path):
        """Wall time from a DevEval log (minutes since the start, evaluations included); the counter restarts
        when a run is resumed, so the segments are added."""
        p = base / path
        if not p.exists():
            return cache.get(path)
        total, last = 0.0, 0.0
        for e in json.loads(p.read_text()):
            if e["minutes"] < last:
                total += last
            last = e["minutes"]
        cache[path] = round(total + last, 1)
        return cache[path]

    def push_chain():
        """Lineage of the Phase 5 pushing policy (model 32): experiment 01 (PPO from random weights, Phase 4 code)
        and the fine-tunings 02-18, 23, 31, 32, each continuing the selected checkpoint of the previous one.
        Steps on the lineage = selected step - first logged step of the run; spent = whole run budget."""
        links = ["", *[f"_{n:02d}" for n in (2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 13, 14, 15, 16, 17, 18)], "_23", "_31", "_32"]
        runs = {"": "pose_01", "_02": "direction_02", "_03": "direction_03", "_04": "direction_04", "_23": "paired_23/smooth_seed42",
                "_31": "pilot31", "_32": "exp32"}
        if not (base / "Faza5/stage1_rectangle").exists():
            return cache.get("push_chain")
        lineage = spent = 0
        envs = set()
        for link in links:
            run = base / f"Faza5/stage1_rectangle{link}/runs" / runs.get(link, f"pose{link}")
            rows = list(csv.DictReader(open(run / "validation.csv")))
            first, last = int(rows[0]["steps"]), int(rows[-1]["steps"])
            best = int(json.loads((run / "best.json").read_text())["steps"])
            lineage += best - first
            spent += last - first
            envs.add(json.loads((run / "config.json").read_text()).get("n_envs", "?"))
        cache["push_chain"] = (len(links), lineage, spent, sorted(str(e) for e in envs))
        return cache["push_chain"]

    def a6_runs():
        out = []
        for arm in ("scratch", "transfer"):
            vals = []
            for s in SEEDS:
                c = cfg.ROOT / "results" / "A6" / "curves" / f"{arm}_seed{s}_config.json"
                if c.exists():
                    vals.append(json.loads(c.read_text()))
            out.append(vals)
        return out

    F5 = "Faza5"
    rows = []
    rot = progress(f"{F5}/stage1_rotate/runs/rot2/progress.csv")
    rows.append(["Block: rotation policy (rot2)", "PPO from scratch, discrete 11×11 actions", "–",
                 f"{rot[0]:,} env steps" if rot else "n/a", "1", "12", f"{rot[1]:.1f} h (SB3 log)" if rot else "n/a"])
    ch = push_chain()
    rows.append(["Block: pushing policy (model 32)", f"PPO from random weights (exp. 01) + {ch[0] - 1 if ch else 'n'} PPO "
                 "fine-tunings (exp. 02–18, 23, 31, 32), curricula on direction, turn and start yaw", "random init (Phase 4 code, not weights)",
                 f"{ch[1]:,} PPO steps on the lineage of the final model; {ch[2]:,} spent in these {ch[0]} runs "
                 "(side experiments 11, 19–22, 24–30 not counted)" if ch else "n/a", "1 per run",
                 " / ".join(ch[3]) if ch else "n/a", "not logged"])
    dg = dagger(f"{F5}/stage1_single/runs/dagger/dagger_log.json")
    rows.append(["Block: one policy, DAgger", "DAgger, teacher = task manager (rot2 + pushing policy)", "random init (seed 0)",
                 f"{dg[1]:,} labelled states in {dg[0]} iterations (= env steps driven by student/teacher mix); "
                 "optimisation: MSE on the aggregated set per iteration" if dg else "n/a", "1", "12 workers",
                 f"{dg[2]} min in total (rollouts + fit + dev evaluation, log)" if dg and len(dg) > 2 else "n/a"])
    pp = progress(f"{F5}/stage1_single/runs/ppo/progress.csv")
    pw = wall_minutes(f"{F5}/stage1_single/runs/ppo/dev_log.json")
    rows.append(["Block: one policy, PPO (+ decaying BC)", "PPO fine-tuning", "DAgger student",
                 f"{pp[0]:,} PPO steps" if pp else "n/a", "1", "12", f"{pw / 60:.2f} h wall incl. dev evaluations (run log)" if pw else "n/a"])
    for n in "ARM":
        a = progress(f"{F5}/stage2_letters_separate/step2_single_letter/runs/{n}_ppo/progress.csv")
        b = progress(f"{F5}/stage2_letters_separate/step2_single_letter/runs/{n}_small/progress.csv")
        c = progress(f"{F5}/stage2_letters_separate/step7_tcp_box/runs/{n}_box/progress.csv")
        wa = wall_minutes(f"{F5}/stage2_letters_separate/step2_single_letter/runs/{n}_ppo/dev_log.json")
        wb = wall_minutes(f"{F5}/stage2_letters_separate/step2_single_letter/runs/{n}_small/dev_log.json")
        times = [f"{wa / 60:.2f}" if wa else "n/a", f"{wb / 60:.2f}" if wb else "n/a", f"{c[1]:.2f}" if c else "n/a"]
        rows.append([f"Letter {n}: three PPO steps", "PPO single letter 8×8 → 6×6 fine-tune → word-state fine-tune (box)",
                     "block one policy", " + ".join(f"{x[0] / 1e6:.2f} M" for x in (a, b, c) if x) + " PPO steps",
                     "1", "12 / 12 / 3", " + ".join(times) + " h (wall incl. evaluations / wall incl. evaluations / SB3 training time)"])
    dg3 = dagger(f"{F5}/stage3_letters_shared/runs/dagger_box/dagger_log.json")
    rows.append(["Shared policy (Stage 3), DAgger", "DAgger, teachers = 3 letter policies", "letter A policy (+ small random ID weights)",
                 f"{dg3[1]:,} labelled states in {dg3[0]} iterations" if dg3 else "n/a", "1", "12 workers",
                 f"{dg3[2]} min in total (log)" if dg3 and len(dg3) > 2 else "n/a"])
    a3 = []
    for v in ("A3-single", "A3-mixed", "A4-bez"):
        t = [progress(f"github/repo/Faza6/runs/train/{v}/seed{s}/{n}/progress.csv") for s in SEEDS for n in "ARM"]
        t = [x for x in t if x]
        if t:
            a3.append([f"Phase 6 {v}", "PPO word-state fine-tune (100 k critic warm-up + 1.5 M)", "single-letter step-1 policies",
                       f"9 runs × {t[0][0] / 1e6:.2f} M PPO steps (+100 k warm-up each)", "3", "3",
                       f"{np.mean([x[1] for x in t]):.2f} h per run (4 runs in parallel)"])
    rows += a3
    for arm in ("id", "noid"):
        d = [dagger(f"github/repo/Faza6/runs/train/A5-{arm}/seed{s}/dagger_log.json") for s in SEEDS]
        d = [x for x in d if x]
        if d:
            rows.append([f"Phase 6 A5-{arm}", "DAgger, 4 iterations, 30 epochs per fit", "letter A policy",
                         f"{np.mean([x[1] for x in d]):,.0f} labelled states per run", "3", "12 workers",
                         f"{np.mean([x[2] for x in d]):.1f} min per run (log)" if all(len(x) > 2 for x in d) else "n/a"])
    for arm, vals in zip(("scratch", "transfer"), a6_runs()):
        if vals:
            rows.append([f"Phase 7 A6-{arm}", "PPO single letter R (critic warm-up + 3 M)",
                         "random" if arm == "scratch" else "block one policy",
                         f"{vals[0]['total_interactions']:,} interactions per run", str(len(vals)), "12",
                         f"{np.mean([v['train_minutes_without_eval'] for v in vals]) / 60:.2f} h per run without eval "
                         f"(2 runs in parallel)"])
    LOG_CACHE.write_text(json.dumps(cache, indent=1))
    text = md_table(["Stage", "Method", "Source model", "Interactions / samples", "Seeds", "Environments", "Time"], rows)
    return text + ("\n\nHardware: one PC, 12 CPU cores, 30 GB RAM; all training on the CPU (the RTX 5060 Ti was not used). "
                   "SB3 `time_elapsed` excludes the dev evaluations; the run-log times include them (segments of resumed runs "
                   "added). The pushing-policy chain did not log its wall time. DAgger: labelled states "
                   "are environment steps whose action was labelled by the teacher; the optimisation steps are separate "
                   "supervised epochs on the aggregated data, not PPO updates. Phase 5 and Phase 6 results are separate "
                   "protocols with separate scene sets and are not pooled into one test set.")


def plots(a1a2, per_seed, cats_all, keys):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    PLOTS.mkdir(exist_ok=True)
    fig, ax = plt.subplots(figsize=(10, 4))
    labels = [l for _, l in A1A2]
    x = np.arange(len(labels))
    for j, (st, color) in enumerate((("stage2", "C0"), ("stage3", "C3"))):
        vals = [a1a2[(st, l)] for l in labels]
        p = np.array([v.mean() for v in vals])
        ci = np.array([stats.wilson(int(v.sum()), len(v)) for v in vals])
        ax.bar(x + (j - 0.5) * 0.38, 100 * p, 0.38, color=color, alpha=0.85,
               yerr=[100 * (p - ci[:, 0]), 100 * (ci[:, 1] - p)], capsize=2,
               label="Stage 2 (3 policies)" if st == "stage2" else "Stage 3 (shared policy)")
    ax.set_xticks(x, [l.split(" (")[0] for l in labels], rotation=0, fontsize=8)
    ax.set_ylabel("validated word success S [%]")
    ax.set_ylim(0, 100)
    ax.set_title("A1 (repair passes) and A2 (path pieces): 500 final scenes, Wilson 95 % CI")
    ax.legend(loc="upper left", fontsize=8)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(PLOTS / "final_A1_A2_validated.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 3.8))
    names = list(per_seed)
    for i, n in enumerate(names):
        v = 100 * np.array(per_seed[n])
        ax.scatter([i] * len(v), v, color="C0", zorder=3, label="training seed" if i == 0 else None)
        ax.hlines(v.mean(), i - 0.25, i + 0.25, color="C3", label="mean" if i == 0 else None)
    ax.set_xticks(range(len(names)), names, fontsize=8)
    ax.set_ylabel("validated word success S [%]")
    ax.set_title("A3–A5: word success per training seed (500 final scenes each)")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(PLOTS / "final_A3_A5_seeds.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 4))
    left = np.zeros(len(cats_all))
    labels = list(cats_all)
    for k_i, k in enumerate(keys):
        vals = np.array([100 * cats_all[l][0].get(k, 0) / cats_all[l][1] for l in labels])
        ax.barh(labels, vals, left=left, label=k, color=plt.cm.tab10(k_i % 10))
        left += vals
    ax.set_xlabel("share of scenes [%] (failed scenes only; physical failure has priority)")
    ax.set_title("Why the word fails")
    ax.invert_yaxis()
    ax.legend(fontsize=7, loc="lower right")
    fig.tight_layout()
    fig.savefig(PLOTS / "final_failure_causes.png", dpi=150)
    plt.close(fig)
    plot_stages(plt)
    plot_robustness(plt)


def plot_stages(plt):
    """Stage 2 vs Stage 3: success per protocol (Wilson CI) and the paired difference (Newcombe CI)."""
    path = OUT / "stage2_vs_stage3.json"
    if not path.exists():
        return
    protocols = json.loads(path.read_text())["protocols"]
    names = [p["protocol"].split(":")[0] for p in protocols]
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(10, 3.8), gridspec_kw=dict(width_ratios=[1.4, 1]))
    x = np.arange(len(protocols))
    for j, (key, label, color) in enumerate((("stage2", "Stage 2 (3 policies)", "C0"), ("stage3", "Stage 3 (shared policy)", "C3"))):
        k = np.array([p[key]["k"] for p in protocols])
        n = np.array([p[key]["n"] for p in protocols])
        ci = np.array([p[key]["ci"] for p in protocols])
        rate = k / n
        ax.bar(x + (j - 0.5) * 0.38, 100 * rate, 0.38, color=color, alpha=0.85, label=label,
               yerr=[100 * (rate - ci[:, 0]), 100 * (ci[:, 1] - rate)], capsize=3)
    for i, p in enumerate(protocols):
        ax.text(i, 3, f"only St2 {p['only_stage2']}\nonly St3 {p['only_stage3']}", ha="center", fontsize=7, color="white")
    ax.set_xticks(x, names)
    ax.set_ylim(0, 100)
    ax.set_ylabel("validated word success S [%]")
    ax.set_title("Success on the same 500 scenes (Wilson 95 % CI)", fontsize=10)
    ax.legend(loc="upper left", fontsize=8)
    ax.grid(axis="y", alpha=0.3)
    d = np.array([p["diff_pp"] for p in protocols])
    lo = np.array([p["ci_pp"][0] for p in protocols])
    hi = np.array([p["ci_pp"][1] for p in protocols])
    bx.errorbar(d, x, xerr=[d - lo, hi - d], fmt="o", color="0.2", capsize=4)
    bx.axvline(0, color="0.5", ls="--", lw=1)
    for i, p in enumerate(protocols):
        bx.text(hi[i] + 0.3, i, f"McNemar p = {p['p_mcnemar']:.2f}", va="center", fontsize=7)
    bx.set_yticks(x, names)
    bx.invert_yaxis()
    bx.set_xlim(min(lo.min(), -5) - 1, max(hi.max(), 5) + 4)
    bx.set_xlabel("Stage 3 − Stage 2 [pp], paired 95 % CI (Newcombe)")
    bx.set_title("Paired difference", fontsize=10)
    bx.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(PLOTS / "final_stage2_vs_stage3.png", dpi=150)
    plt.close(fig)


ROBUSTNESS_LABELS = {"nominal": "nominal", "friction_0.7": "friction ×0.7", "friction_1.3": "friction ×1.3",
                     "mass_0.5": "letter mass ×0.5", "mass_2": "letter mass ×2", "noise_pos_2mm": "obs. noise 2 mm",
                     "noise_pos_5mm": "obs. noise 5 mm", "noise_ang_1deg": "obs. noise 1°", "noise_ang_3deg": "obs. noise 3°",
                     "order_RAM": "order R→A→M", "order_MRA": "order M→R→A", "layout_y+5": "goal row y +5 cm",
                     "layout_y-5": "goal row y −5 cm", "layout_x-5": "goal row x −5 cm", "layout_gap6": "letter gap 6 cm",
                     "delay_1": "action delay 1 step"}


def plot_robustness(plt):
    """Existing Phase 5 robustness tests (evaluation only, 100 scenes per condition, seed 994000)."""
    r = json.loads((FAZA5 / "robustness.json").read_text())
    conds = [c for c in r if c != "seed_spread"]
    fig, ax = plt.subplots(figsize=(8, 5.5))
    y = np.arange(len(conds))
    for j, (st, label, color) in enumerate((("stage2", "Stage 2 (3 policies)", "C0"), ("stage3", "Stage 3 (shared policy)", "C3"))):
        k = np.array([r[c][st]["word_success"] for c in conds])
        n = np.array([r[c][st]["scenes"] for c in conds])
        ci = np.array([stats.wilson(int(a), int(b)) for a, b in zip(k, n)])
        rate = k / n
        ax.errorbar(100 * rate, y + (j - 0.5) * 0.3, xerr=[100 * (rate - ci[:, 0]), 100 * (ci[:, 1] - rate)],
                    fmt="o", color=color, capsize=2, ms=4, label=label)
    nominal = np.mean([r["nominal"][st]["word_success"] / r["nominal"][st]["scenes"] for st in ("stage2", "stage3")])
    ax.axvline(100 * nominal, color="0.6", ls="--", lw=1)
    ax.set_yticks(y, [ROBUSTNESS_LABELS.get(c, c) for c in conds], fontsize=8)
    ax.invert_yaxis()
    ax.set_xlim(40, 100)
    ax.set_xlabel("word success [%] (100 scenes, Wilson 95 % CI); dashed = nominal")
    ax.set_title("Phase 5 robustness tests (evaluation only, no retraining)", fontsize=10)
    ax.grid(axis="x", alpha=0.3)
    ax.legend(loc="lower left", fontsize=8)
    fig.tight_layout()
    fig.savefig(PLOTS / "phase5_robustness.png", dpi=150)
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    t3, a1a2 = table3()
    t4, per_seed = table4()
    t7, cats_all, keys = table7()
    sections = [
        ("1. Block and letter success (Phase 5 final models)", table1()),
        ("2. Stage 2 vs Stage 3 (paired, Phase 6 final scenes)",
         ((OUT / "stage2_vs_stage3.md").read_text() + "\n![Stage 2 vs Stage 3](../../plots/final_stage2_vs_stage3.png)")
         if (OUT / "stage2_vs_stage3.md").exists() else "run `python -m faza7.stage_compare`"),
        ("3. A1 and A2: success and cost (500 final scenes, seed 1202000)", t3),
        ("4. A3–A5: results per training seed", t4 + "\n\n" + ((AUDIT / "comparisons_A3_A5.md").read_text()
                                                                 if (AUDIT / "comparisons_A3_A5.md").exists() else "")),
        ("5. A6: learning curves and AUC (letter R)",
         ((cfg.ROOT / "results" / "A6" / "A6_results.md").read_text() + "\n![A6](../../plots/A6_learning_curves.png)")
         if (cfg.ROOT / "results" / "A6" / "A6_results.md").exists() else "A6 not finished yet."),
        ("6. Robustness (existing Phase 5 tests)", table6() + "\n\n![Robustness](../../plots/phase5_robustness.png)"),
        ("7. Causes of failure (validated categories)", t7),
        ("Training stages and costs", training_costs()),
    ]
    head = ("# Final tables (Phase 7)\n\nGenerated by `python -m faza7.final_tables` from the stored raw results. "
            "Success of a word scene = validated S (all letters < 2 cm and < 10° at the end, no recorded physical "
            "failure, ≤ 9000 control steps). Disturbance = a placed letter moved > 1 cm or > 5°, detected at the end "
            "of a manipulation phase (not the maximum displacement during the episode and not the number of contacts).\n")
    (OUT / "TABLES.md").write_text(head + "\n".join(f"\n## {t}\n\n{body}\n" for t, body in sections))
    plots(a1a2, per_seed, cats_all, keys)
    print("written", OUT / "TABLES.md")


if __name__ == "__main__":
    main()
