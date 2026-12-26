"""Architecture schemes for the thesis (drawn with matplotlib, no data needed).

    python -m faza7.diagrams
Writes plots/architecture_word_manager.png, plots/architecture_policies.png, plots/architecture_training.png.
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch, Rectangle  # noqa: E402

from common import settings as cfg  # noqa: E402

PLOTS = cfg.ROOT / "plots"
STYLE = dict(  # fill, edge
    script=("#eef3f8", "#4a6a8a"), policy=("#fbefe7", "#a0522d"), check=("#eef6ea", "#4f7a3a"),
    data=("#f5f5f5", "#666666"), new=("#f3eef8", "#6a4a8a"))
TEXT, LINE = "#222222", "#444444"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8})


def canvas(w, h, title):
    fig, ax = plt.subplots(figsize=(w, h))
    ax.set_xlim(0, w)
    ax.set_ylim(0, h)
    ax.axis("off")
    ax.text(0.25, h - 0.35, title, fontsize=11.5, weight="bold", color=TEXT, va="center")
    return fig, ax


def box(ax, x, y, w, h, title, sub="", kind="data", dashed=False, bold=True):
    fill, edge = STYLE[kind]
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0,rounding_size=0.06",
                                fc=fill, ec=edge, lw=1.0, ls="--" if dashed else "-", zorder=2))
    if sub:
        ax.text(x, y + h / 2 - 0.2, title, ha="center", va="center", fontsize=8.8, weight="bold", color=TEXT, zorder=3)
        ax.text(x, y - 0.1, sub, ha="center", va="center", fontsize=7.6, color="#333333", linespacing=1.3, zorder=3)
    else:
        ax.text(x, y, title, ha="center", va="center", fontsize=8.8 if bold else 8.2, weight="bold" if bold else "normal",
                color=TEXT, zorder=3)


def path(ax, pts, label="", at=None, ha="center", va="center", dashed=False):
    """Orthogonal connector through `pts`, arrow head at the end; the label sits at `at` on a white background,
    beside the line (never on it)."""
    ls = "--" if dashed else "-"
    for a, b in zip(pts[:-2], pts[1:-1]):
        ax.plot([a[0], b[0]], [a[1], b[1]], color=LINE, lw=1.0, ls=ls, zorder=1, solid_capstyle="butt")
    ax.annotate("", xy=pts[-1], xytext=pts[-2], zorder=1,
                arrowprops=dict(arrowstyle="-|>", color=LINE, lw=1.0, ls=ls, mutation_scale=10, shrinkA=0, shrinkB=0))
    if label:
        ax.text(*at, label, ha=ha, va=va, fontsize=7.5, color="#333333", zorder=4,
                bbox=dict(fc="white", ec="none", pad=1.2))


def group(ax, x0, y0, x1, y1, title):
    ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fc="#fafafa", ec="#c8c8c8", lw=0.8, zorder=0))
    ax.text(x0 + 0.12, y1 - 0.2, title, fontsize=8, color="#555555", weight="bold", va="center", zorder=1)


def legend(ax, x, y, items):
    for i, (kind, label) in enumerate(items):
        fill, edge = STYLE[kind]
        ax.add_patch(Rectangle((x, y - i * 0.3 - 0.08), 0.28, 0.16, fc=fill, ec=edge, lw=0.9))
        ax.text(x + 0.4, y - i * 0.3, label, fontsize=7.6, color="#333333", va="center")


def save(fig, name):
    fig.savefig(PLOTS / name, dpi=170, bbox_inches="tight", pad_inches=0.15, facecolor="white")
    plt.close(fig)


def word_manager():
    fig, ax = canvas(13, 7.4, "Word manager for ARM (shared by Stage 2 and Stage 3)")
    W, H = 2.55, 1.0
    box(ax, 1.55, 6.05, W, H, "Pass scheduler", "pass 0: A → R → M\npasses 1–4: letters not at the goal", "script")
    box(ax, 4.75, 6.05, W, H, "Scene", "letters A, R, M at\nrandom start poses", "data")
    path(ax, [(3.47, 6.05), (2.83, 6.05)], "start", (3.15, 6.2), va="bottom")
    xs = [1.55, 4.55, 7.55, 10.75]
    steps = [("1  Lift and move", "to the start point\nabove the table", "script"),
             ("2  Safe descent", "next to the letter,\nat a free spot", "script"),
             ("3  Route", "straight path to the slot,\npieces ≤ 12 cm", "script"),
             ("4  Letter policy", "pushes along the pieces\n≤ 500 steps per piece, last ≤ 600", "policy")]
    for (t, s, k), x in zip(steps, xs):
        box(ax, x, 4.25, W if k != "policy" else 2.9, H, t, s, k)
    for a, b in zip(xs, xs[1:]):
        path(ax, [(a + W / 2, 4.25), (b - (1.45 if b == xs[-1] else W / 2), 4.25)])
    path(ax, [(1.55, 5.55), (1.55, 4.75)], "for each letter", (1.68, 5.15), ha="left")
    box(ax, 10.75, 2.3, 2.9, H, "TCP controller + MuJoCo", "x, y, z target, wrist yaw fixed\n0.002 s × 25 sub-steps = 20 Hz", "script")
    path(ax, [(10.3, 3.75), (10.3, 2.8)], "action (3)", (10.18, 3.28), ha="right")
    path(ax, [(11.2, 2.8), (11.2, 3.75)], "observation (30)", (11.32, 3.28), ha="left")
    box(ax, 6.6, 2.3, 3.4, H, "End of the manipulation phase",
        "letter at the goal (< 2 cm, < 10°)?\nplaced letters moved > 1 cm / 5° → disturbed", "check")
    path(ax, [(9.3, 2.3), (8.3, 2.3)], "phase ends", (8.8, 2.45), va="bottom")
    path(ax, [(4.9, 2.3), (0.12, 2.3), (0.12, 6.05), (0.27, 6.05)], "next letter / next pass", (2.6, 2.45), va="bottom")
    box(ax, 10.75, 0.75, 2.9, 0.85, "Physical failure → scene stops",
        "outside, fallen, too high / top contact", "check", dashed=True)
    path(ax, [(10.75, 1.8), (10.75, 1.18)], "any step", (10.88, 1.49), ha="left", dashed=True)
    box(ax, 5.2, 0.75, 6.4, 0.85, "Word success S",
        "all letters < 2 cm and < 10° at the end · no physical failure · ≤ 9000 control steps", "check")
    path(ax, [(6.6, 1.8), (6.6, 1.18)], "after the last pass", (6.73, 1.49), ha="left")
    legend(ax, 8.9, 6.35, [("script", "scripted, no learning"), ("policy", "learned policy (PPO)"), ("check", "test / decision")])
    save(fig, "architecture_word_manager.png")


def mlp(ax, x, title, inputs, kind="policy"):
    box(ax, x, 4.55, 2.5, 0.42, title, kind=kind)
    layers = [f"input {inputs}", "256 · tanh", "256 · tanh", "3 · tanh-bounded mean"]
    ys = [3.95, 3.35, 2.75, 2.15]
    for t, y in zip(layers, ys):
        box(ax, x, y, 2.5, 0.38, t, kind="data", bold=False)
    for a, b in zip(ys, ys[1:]):
        path(ax, [(x, a - 0.19), (x, b + 0.19)])
    ax.text(x, 1.7, "σ = exp(log-std) ∈ [0.05, 0.5]", ha="center", fontsize=7.3, color="#555555")


def policies():
    fig, ax = canvas(13, 6.0, "Deployed actors: Stage 2 (three letter policies) vs. Stage 3 (one shared policy)")
    group(ax, 0.2, 1.35, 8.95, 5.25, "Stage 2 · 3 networks · 3 × 74 502 = 223 506 parameters")
    for i, n in enumerate("ARM"):
        mlp(ax, 1.75 + 2.85 * i, f"Policy {n}", "30")
    group(ax, 9.3, 1.35, 12.85, 5.25, "Stage 3 · 1 network · 75 270 parameters")
    mlp(ax, 11.07, "Shared policy", "30 + one-hot ID (3)")
    ax.text(0.25, 0.95, "Observation (30): object − TCP, goal − object (world and goal frame), TCP in the object frame, "
            "cos/sin of the yaw, goal yaw and turn,\nobject velocities, TCP velocity, controller lag, TCP position, "
            "last applied action.", fontsize=7.6, color="#333333", va="center", linespacing=1.4)
    ax.text(0.25, 0.45, "One-hot ID: A = [1, 0, 0], R = [0, 1, 0], M = [0, 0, 1]. The critic (the same MLP with one "
            "output) is used only during training and is not deployed.", fontsize=7.6, color="#333333", va="center")
    save(fig, "architecture_policies.png")


def training():
    fig, ax = canvas(13, 7.2, "Training pipeline of the final models and the A6 arms")
    W, H = 2.55, 0.9
    group(ax, 0.2, 3.45, 6.05, 6.65, "Stage 1 · block (Phase 5)")
    group(ax, 6.35, 0.25, 9.25, 6.65, "Stages 1–3 · policies")
    group(ax, 9.55, 2.0, 12.8, 6.65, "Phase 7 · A6 (letter R)")
    box(ax, 1.65, 5.65, W, H, "Pushing policy, exp. 01", "PPO from random weights", "policy")
    box(ax, 1.65, 4.2, W, H, "Pushing policy, model 32", "19 PPO fine-tunings\n(exp. 02–18, 23, 31, 32)", "policy")
    box(ax, 4.6, 5.65, W, H, "Rotation policy rot2", "PPO, 10 M steps", "policy")
    box(ax, 4.6, 4.2, W, H, "Task manager", "rotate, then push", "script")
    path(ax, [(1.65, 5.2), (1.65, 4.65)], "continue", (1.78, 4.93), ha="left")
    path(ax, [(2.93, 4.2), (3.32, 4.2)])
    path(ax, [(4.6, 5.2), (4.6, 4.65)])
    box(ax, 7.8, 4.2, W, H, "One block policy", "DAgger (5 it.) + PPO 6 M", "policy")
    path(ax, [(5.88, 4.2), (6.52, 4.2)], "teacher", (6.2, 4.36), va="bottom")
    box(ax, 7.8, 2.55, W, H, "Letter policies A, R, M", "single letter → 6 × 6\n→ word states (TCP box)", "policy")
    path(ax, [(7.8, 3.75), (7.8, 3.0)], "initialisation", (7.93, 3.38), ha="left")
    box(ax, 7.8, 0.95, W, H, "Shared policy (Stage 3)", "DAgger from A, R, M", "policy")
    path(ax, [(7.8, 2.1), (7.8, 1.4)], "teachers", (7.93, 1.75), ha="left")
    box(ax, 4.6, 1.75, W, H, "Word manager", "Stage 2 or Stage 3", "script")
    path(ax, [(6.52, 2.55), (5.6, 2.55), (5.6, 2.2)], "Stage 2", (6.05, 2.7), va="bottom")
    path(ax, [(6.52, 0.95), (5.6, 0.95), (5.6, 1.3)], "Stage 3", (6.05, 0.8), va="top")
    box(ax, 11.17, 4.2, W, H, "A6-transfer", "PPO on R, initialised\nwith the block policy", "new")
    box(ax, 11.17, 2.75, W, H, "A6-scratch", "PPO on R,\nrandom initialisation", "new")
    path(ax, [(9.08, 4.2), (9.89, 4.2)], "all weights", (9.48, 4.36), va="bottom")
    ax.text(11.17, 5.6, "same architecture, PPO settings,\nwarm-up and budget; 3 seeds each", ha="center",
            fontsize=7.5, color="#555555", va="center")
    legend(ax, 0.35, 2.9, [("policy", "learned policy"), ("script", "scripted component"), ("new", "new in Phase 7")])
    save(fig, "architecture_training.png")


def main():
    PLOTS.mkdir(exist_ok=True)
    word_manager()
    policies()
    training()
    print("written", PLOTS)


if __name__ == "__main__":
    main()
