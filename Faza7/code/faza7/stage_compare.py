"""F7.3 (4.1): three letter policies (Stage 2) vs one shared policy (Stage 3) on the same 500 Phase 6 scenes.

    python -m faza7.stage_compare
Uses the validated per-scene records of the audit (results/audit/scenes_validated) and the Phase 5 final models.
"""
import io
import json
import time

import numpy as np
import torch

from common import policy, settings as cfg
from faza7 import stats
from faza7.audit import FAZA6, OUT as AUDIT, md_table
from stage2_letters.word_manager import make_scenes

OUT = cfg.ROOT / "results" / "final"
PROTOCOLS = [("A1/{}/repair4", "A1-4: original coordinator, 4 repair passes (primary)"),
             ("A2/{}/segment0.12", "A2-12: 12 cm pieces, attempt budget 1600"),
             ("A2/{}/segment0.06", "A2-6: 6 cm pieces, attempt budget 1600 (best tried, not a confirmed optimum)")]
MODELS = {"stage2": [cfg.MODELS / f"stage2_letter_{n}.zip" for n in "ARM"], "stage3": [cfg.MODELS / "stage3_shared.zip"]}


def scenes(path):
    import csv
    f = AUDIT / "scenes_validated" / (path.replace("/", "_") + ".csv")
    with open(f) as fh:
        return {int(r["id"]): r for r in csv.DictReader(fh)}


def meta(path):
    m = json.loads((FAZA6 / path / "summary.json").read_text())
    return {k: m.get(k) for k in ("seed", "scenes", "repair", "segment_length", "attempt_budget", "condition")}


def compare(template, label):
    p2, p3 = template.format("stage2"), template.format("stage3")
    m2, m3 = meta(p2), meta(p3)
    s2, s3 = scenes(p2), scenes(p3)
    ids = sorted(set(s2) & set(s3))
    expected = make_scenes(m2["scenes"], m2["seed"])
    checks = dict(same_conditions=m2 == m3, missing_stage2=m2["scenes"] - len(s2), missing_stage3=m3["scenes"] - len(s3),
                  common_ids=len(ids), ids_match_scene_list=ids == [s["id"] for s in expected])
    x = np.array([int(s2[i]["S"]) for i in ids])
    y = np.array([int(s3[i]["S"]) for i in ids])
    a, b, c, d = stats.paired_counts(x, y)
    comp = stats.compare(y, x)  # Stage 3 − Stage 2
    res = dict(protocol=label, conditions=m2, checks=checks, both=a, only_stage2=b, only_stage3=c, neither=d,
               stage2=dict(k=int(x.sum()), n=len(x), ci=stats.wilson(int(x.sum()), len(x))),
               stage3=dict(k=int(y.sum()), n=len(y), ci=stats.wilson(int(y.sum()), len(y))),
               stage2_original=sum(int(s2[i]["S_pose"]) for i in ids), stage3_original=sum(int(s3[i]["S_pose"]) for i in ids),
               diff_pp=comp["diff_pp"], ci_pp=comp["ci_pp"], p_mcnemar=comp["p_mcnemar"])
    for key in ("steps", "repair_phases", "disturbed"):
        u = np.array([float(s2[i][key]) for i in ids])
        v = np.array([float(s3[i][key]) for i in ids])
        res[key] = dict(stage2_mean=float(u.mean()), stage2_median=float(np.median(u)), stage3_mean=float(v.mean()),
                        stage3_median=float(np.median(v)), diff_mean=stats.paired_bootstrap(v, u),
                        diff_median=stats.paired_bootstrap(v, u, statistic=np.median))
    both = [i for i in ids if int(s2[i]["S"]) and int(s3[i]["S"])]
    u = np.array([float(s2[i]["steps"]) for i in both])
    v = np.array([float(s3[i]["steps"]) for i in both])
    res["steps_both_successful"] = dict(scenes=len(both), diff_mean=stats.paired_bootstrap(v, u))
    return res


def actor_size(model):
    p = model.policy
    tensors = [*p.mlp_extractor.policy_net.parameters(), *p.action_net.parameters(), p.log_std]
    count = sum(t.numel() for t in tensors)
    buf = io.BytesIO()
    torch.save({k: v for k, v in p.state_dict().items() if not k.startswith(("mlp_extractor.value_net", "value_net"))}, buf)
    critic = sum(t.numel() for t in [*p.mlp_extractor.value_net.parameters(), *p.value_net.parameters()])
    return count, critic, len(buf.getvalue())


def latency(model, obs_dim, calls=5000):
    torch.set_num_threads(1)
    obs = np.random.default_rng(0).normal(size=(calls, obs_dim)).astype(np.float32)
    for o in obs[:200]:
        model.predict(o, deterministic=True)
    times = []
    for o in obs:
        t = time.perf_counter()
        model.predict(o, deterministic=True)
        times.append(time.perf_counter() - t)
    times = np.array(times) * 1e6
    return float(np.median(times)), float(np.percentile(times, 90))


def deployment():
    out = {}
    for stage, paths in MODELS.items():
        models = [policy.load(p) for p in paths]
        sizes = [actor_size(m) for m in models]
        lat = latency(models[0], models[0].observation_space.shape[0])
        out[stage] = dict(networks=len(models), actor_parameters=sum(s[0] for s in sizes),
                          actor_parameters_each=[s[0] for s in sizes], critic_parameters=sum(s[1] for s in sizes),
                          actor_file_bytes=sum(s[2] for s in sizes), saved_model_bytes=sum(p.stat().st_size for p in paths),
                          inputs=models[0].observation_space.shape[0], latency_us_median_p90=lat,
                          files=[p.name for p in paths])
    return out


def fmt_ci(k, n, ci):
    return f"{k}/{n} ({100 * k / n:.1f} %; {100 * ci[0]:.1f}–{100 * ci[1]:.1f})"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    results = [compare(t, l) for t, l in PROTOCOLS]
    dep = deployment()
    lines = ["Same 500 final Phase 6 scenes (seed 1202000), validated success S (Phase 7 audit). Stage 2 = three "
             "letter policies, Stage 3 = one shared policy with one-hot ID; manager, scenes and protocol identical "
             "within each row. Paired difference Stage 3 − Stage 2 with the Newcombe 95 % interval; exact McNemar test "
             "on the discordant scenes; steps / repairs: paired bootstrap of the mean difference (10 000 resamples).", ""]
    rows = []
    for r in results:
        ck = r["checks"]
        ok = "yes" if ck["same_conditions"] and ck["ids_match_scene_list"] and not ck["missing_stage2"] and not ck["missing_stage3"] else "NO"
        rows.append([r["protocol"], f"{r['stage2_original']} / {r['stage3_original']}",
                     fmt_ci(r["stage2"]["k"], r["stage2"]["n"], r["stage2"]["ci"]),
                     fmt_ci(r["stage3"]["k"], r["stage3"]["n"], r["stage3"]["ci"]),
                     f"{r['both']} / {r['only_stage2']} / {r['only_stage3']} / {r['neither']}",
                     f"{r['diff_pp']:+.1f} [{r['ci_pp'][0]:+.1f}, {r['ci_pp'][1]:+.1f}]", f"{r['p_mcnemar']:.3f}", ok])
    lines.append(md_table(["Protocol", "Phase 6 S_pose st2 / st3", "Stage 2 S (Wilson 95 %)", "Stage 3 S (Wilson 95 %)",
                           "both / only st2 / only st3 / neither", "Δ st3 − st2 [pp] (95 % CI)", "McNemar p",
                           "records complete, same conditions"], rows))
    lines += ["", "Cost per scene (all 500 scenes; Δ = Stage 3 − Stage 2, paired bootstrap 95 % CI):", ""]
    rows = []
    for r in results:
        for key, label in (("steps", "control steps"), ("repair_phases", "repair phases"), ("disturbed", "disturbed scene (0/1)")):
            v = r[key]
            dm = v["diff_mean"]
            rows.append([r["protocol"].split(":")[0], label, f"{v['stage2_mean']:.2f} / {v['stage2_median']:.0f}",
                         f"{v['stage3_mean']:.2f} / {v['stage3_median']:.0f}", f"{dm[0]:+.2f} [{dm[1]:+.2f}, {dm[2]:+.2f}]"])
        sb = r["steps_both_successful"]
        rows.append([r["protocol"].split(":")[0], f"control steps, scenes solved by both (n = {sb['scenes']})", "", "",
                     f"{sb['diff_mean'][0]:+.1f} [{sb['diff_mean'][1]:+.1f}, {sb['diff_mean'][2]:+.1f}]"])
    lines.append(md_table(["Protocol", "Metric", "Stage 2 mean / median", "Stage 3 mean / median", "Δ mean (95 % CI)"], rows))
    lines += ["", "Deployed actors (critic and optimizer state not counted; latency = one `predict` call, 1 CPU thread, "
              "batch 1, the same machine):", ""]
    rows = []
    for stage, d in dep.items():
        rows.append([stage, d["networks"], d["inputs"], f"{d['actor_parameters']:,}" + (f" ({' + '.join(f'{c:,}' for c in d['actor_parameters_each'])})" if d["networks"] > 1 else ""),
                     f"{d['critic_parameters']:,}", f"{d['actor_file_bytes'] / 1024:.0f} KiB",
                     f"{d['saved_model_bytes'] / 1024:.0f} KiB", f"{d['latency_us_median_p90'][0]:.0f} / {d['latency_us_median_p90'][1]:.0f} µs"])
    lines.append(md_table(["Stage", "Networks", "Inputs", "Actor parameters", "Critic parameters (training only)",
                           "Actor weights file", "Saved SB3 models (actor+critic+optimizer)", "Latency median / P90"], rows))
    ratio = dep["stage2"]["actor_parameters"] / dep["stage3"]["actor_parameters"]
    lines += ["", f"Stage 2 deploys {ratio:.2f}× more actor parameters. The number of networks is not the number of "
              "parameters, and neither says anything about the total training time (see the training cost table). "
              "A non-significant difference is not evidence of equivalence; both results come from one fixed model "
              "per stage, not from independent replications of the whole training."]
    (OUT / "stage2_vs_stage3.md").write_text("\n".join(lines) + "\n")
    (OUT / "stage2_vs_stage3.json").write_text(json.dumps(dict(protocols=results, deployment=dep), indent=1, default=float))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
