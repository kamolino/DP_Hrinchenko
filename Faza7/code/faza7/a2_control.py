"""A2 control (Phase 7, section 2.3): Stage 3, straight path vs 12 cm pieces, with one limit on ALL control steps of
a placement attempt (scripted move + descent + policy), compared with the Phase 6 protocol (1600 policy steps).

    python -m faza7.a2_control
"""
import json

import numpy as np

from common import settings as cfg
from faza7 import stats
from faza7.audit import FAZA6, OUT, md_table, validated

CONTROL = OUT / "A2_control"
LIMIT_FILE = cfg.ROOT / "configs" / "A2_control.json"


def episodes(path):
    p = path / "episodes.json"
    return json.loads(p.read_text()) if p.exists() else None


def scripted_per_attempt(rows):
    return [a["scripted"] for r in rows for a in list(r["phases"].values()) + r["repairs"]]


def main():
    dev = {s: episodes(CONTROL / "dev_phase6_protocol" / f"segment{s}") for s in ("0", "0.12")}
    if any(v is None for v in dev.values()):
        print("A2 control: dev runs missing")
        return
    scripted = sum((scripted_per_attempt(v) for v in dev.values()), [])
    limit = int(np.ceil((1600 + max(scripted)) / 100) * 100)
    LIMIT_FILE.write_text(json.dumps(dict(rule="1600 policy steps + max scripted steps per attempt on the dev set "
                                               "(seed 1102000, 150 scenes, both variants, Phase 6 protocol), rounded "
                                               "up to 100", dev_scripted_median=float(np.median(scripted)),
                                          dev_scripted_p95=float(np.percentile(scripted, 95)),
                                          dev_scripted_max=int(max(scripted)), dev_attempts=len(scripted),
                                          attempt_total_limit=limit, global_limit=9000), indent=1))
    lines = [f"Limit chosen on the dev set before the final control runs: scripted steps per attempt median "
             f"{np.median(scripted):.0f}, P95 {np.percentile(scripted, 95):.0f}, max {max(scripted)} "
             f"({len(scripted)} attempts) → all-step limit per attempt = {limit} (global limit 9000 unchanged).", ""]
    final = {s: episodes(CONTROL / "final" / f"stage3_segment{s}") for s in ("0", "0.12")}
    if any(v is None for v in final.values()):
        (OUT / "A2_control.md").write_text("\n".join(lines + ["Final control runs not finished."]) + "\n")
        print("A2 control: final runs missing")
        return
    old = {s: json.loads((FAZA6 / f"A2/stage3/segment{s}" / "episodes.json").read_text()) for s in ("0", "0.12")}
    rows, success = [], {}
    for proto, data in (("Phase 6: 1600 policy steps per attempt", old), (f"Phase 7 control: {limit} control steps per attempt", final)):
        for s, name in (("0", "direct"), ("0.12", "12 cm")):
            v = [validated(r) for r in data[s]]
            ok = np.array([r["S"] for r in v])
            success[(proto, s)] = ok
            low, high = stats.wilson(int(ok.sum()), len(ok))
            steps = np.array([r["steps"] for r in v])
            pol = np.array([r["policy_steps"] for r in v])
            att = np.array([r["attempts"] for r in v])
            rows.append([proto, name, f"{ok.sum()}/{len(ok)} ({100 * ok.mean():.1f} %; {100 * low:.1f}–{100 * high:.1f})",
                         f"{steps.mean():.0f} / {np.median(steps):.0f}", f"{pol.mean():.0f}", f"{att.mean():.2f}",
                         f"{(steps > 9000).sum()}"])
    lines.append(md_table(["Protocol (Stage 3, 4 repairs, 500 final scenes)", "Variant", "S (Wilson 95 %)",
                           "Steps mean / median", "Policy steps mean", "Attempts per scene", "Scenes > 9000"], rows))
    lines += ["", "Paired 12 cm − direct on the same scenes:", ""]
    rows = []
    for proto in ("Phase 6: 1600 policy steps per attempt", f"Phase 7 control: {limit} control steps per attempt"):
        c = stats.compare(success[(proto, "0.12")], success[(proto, "0")])
        rows.append([proto, f"{c['diff_pp']:+.1f}", f"{c['ci_pp'][0]:+.1f} … {c['ci_pp'][1]:+.1f}", f"{c['p_mcnemar']:.2g}",
                     f"{c['only_first']} / {c['only_second']}"])
    lines.append(md_table(["Protocol", "Δ S [pp]", "Newcombe 95 % CI", "McNemar p", "only 12 cm / only direct"], rows))
    (OUT / "A2_control.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
