"""Architecture schemes for the thesis (drawn with matplotlib, no data needed).

    python -m faza7.diagrams
Writes plots/architecture_word_manager.png, plots/architecture_policies.png, plots/architecture_training.png.
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

from common import settings as cfg  # noqa: E402

PLOTS = cfg.ROOT / "plots"
COLORS = dict(script="#dbe7f3", policy="#f8dccb", check="#e3efd9", data="#eeeeee", new="#f3e3f3")


def box(ax, x, y, w, h, text, kind="data", size=9, bold=False):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                fc=COLORS[kind], ec="0.35", lw=1))
    ax.text(x, y, text, ha="center", va="center", fontsize=size, weight="bold" if bold else "normal", wrap=True)


def arrow(ax, a, b, text="", style="-|>", rad=0.0, size=8):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle=style, mutation_scale=12, lw=1, color="0.3",
                                 connectionstyle=f"arc3,rad={rad}"))
    if text:
        ax.text((a[0] + b[0]) / 2, (a[1] + b[1]) / 2, text, fontsize=size, color="0.25", ha="center", va="bottom")


def canvas(w, h):
    fig, ax = plt.subplots(figsize=(w, h))
    ax.set_xlim(0, w)
    ax.set_ylim(0, h)
    ax.axis("off")
    return fig, ax


def legend(ax, x, y):
    for i, (kind, label) in enumerate((("script", "scripted (no learning)"), ("policy", "learned policy"),
                                       ("check", "test / decision"))):
        box(ax, x + i * 2.3, y, 2.1, 0.32, label, kind, size=7)


def word_manager():
    fig, ax = canvas(13, 7.2)
    ax.text(6.5, 6.95, "Word manager: assembling ARM (Stage 2 and Stage 3 share it)", ha="center", fontsize=12, weight="bold")
    box(ax, 1.4, 5.9, 2.4, 0.8, "Scene: letters A, R, M\nat random start poses", "data")
    box(ax, 4.3, 5.9, 2.6, 0.8, "pass 0: A → R → M\nrepair passes 1–4: letters\nnot at the goal", "check")
    arrow(ax, (2.6, 5.9), (3.0, 5.9))
    steps = [("1. lift and move to the\nstart point above the table", "script"),
             ("2. safe descent next to\nthe letter (free spot)", "script"),
             ("3. straight path to the slot\ncut into pieces ≤ 12 cm", "script"),
             ("4. letter policy pushes\nalong the pieces\n(≤ 500 steps / piece, last ≤ 600)", "policy")]
    xs = [1.6, 4.6, 7.6, 10.8]
    for (t, k), x in zip(steps, xs):
        box(ax, x, 4.1, 2.7 if k != "policy" else 3.0, 1.0, t, k, size=8.5)
    for a, b in zip(xs, xs[1:]):
        arrow(ax, (a + 1.35, 4.1), (b - (1.5 if b == xs[-1] else 1.35), 4.1))
    arrow(ax, (4.3, 5.5), (1.6, 4.6), "for each letter", rad=0.15)
    box(ax, 10.8, 2.35, 3.0, 0.9, "TCP controller (x, y, z target,\nwrist yaw fixed) → MuJoCo\n0.002 s × 25 sub-steps = 20 Hz", "script", size=8)
    arrow(ax, (10.8, 3.6), (10.8, 2.8), "action (3)")
    arrow(ax, (12.2, 2.35), (12.2, 3.6), "observation (30)", rad=0.0)
    box(ax, 6.2, 2.35, 3.6, 0.95, "end of the manipulation phase:\nletter at goal? (< 2 cm, < 10°)\nplaced letters moved > 1 cm / 5°? → disturbed",
        "check", size=8)
    arrow(ax, (9.3, 2.35), (8.0, 2.35))
    box(ax, 1.9, 2.35, 3.0, 0.95, "physical failure (outside, fallen,\nhigh / top contact) → scene stops", "check", size=8)
    arrow(ax, (4.4, 2.35), (3.4, 2.35), "checked every step")
    box(ax, 6.2, 0.8, 7.8, 0.7, "word success S: all letters < 2 cm and < 10° at the end, no physical failure, ≤ 9000 steps",
        "check", size=8.5, bold=True)
    arrow(ax, (6.2, 1.85), (6.2, 1.15))
    legend(ax, 6.9, 6.0)
    fig.tight_layout()
    fig.savefig(PLOTS / "architecture_word_manager.png", dpi=160)
    plt.close(fig)


def mlp(ax, x, y, title, inputs, kind="policy"):
    box(ax, x, y + 0.95, 2.6, 0.45, title, kind, size=8.5, bold=True)
    layers = [f"input {inputs}", "256 tanh", "256 tanh", "3 → tanh (mean)\nσ = exp(log-std) ∈ [0.05, 0.5]"]
    for i, t in enumerate(layers):
        box(ax, x, y + 0.35 - 0.62 * i, 2.6, 0.46 if i < 3 else 0.62, t, "data", size=7.5)
        if i:
            arrow(ax, (x, y + 0.35 - 0.62 * (i - 1) - 0.23), (x, y + 0.35 - 0.62 * i + (0.23 if i < 3 else 0.31)))


def policies():
    fig, ax = canvas(13, 5.6)
    ax.text(6.5, 5.35, "Deployed actors: Stage 2 (three letter policies) vs Stage 3 (one shared policy)", ha="center",
            fontsize=12, weight="bold")
    ax.text(4.6, 4.85, "Stage 2: 3 × 74 502 = 223 506 actor parameters", ha="center", fontsize=9)
    for i, n in enumerate("ARM"):
        mlp(ax, 1.7 + 2.9 * i, 3.4, f"policy {n}", "30")
    ax.text(11.0, 4.85, "Stage 3: 75 270 actor parameters", ha="center", fontsize=9)
    mlp(ax, 11.0, 3.4, "shared policy", "30 + one-hot (3)")
    box(ax, 6.6, 0.75, 12.0, 0.75,
        "Observation (30): object − TCP, goal − object (world and goal frame), TCP in the object frame, cos/sin of yaw, goal yaw "
        "and turn, object velocities, TCP velocity, controller lag, TCP position, last applied action.\n"
        "One-hot ID: A = [1,0,0], R = [0,1,0], M = [0,0,1]. Critic (same MLP with 1 output) is used only during training.",
        "data", size=7.5)
    fig.tight_layout()
    fig.savefig(PLOTS / "architecture_policies.png", dpi=160)
    plt.close(fig)


def training():
    fig, ax = canvas(13, 6.6)
    ax.text(6.5, 6.35, "Training pipeline of the final models (and the A6 arms)", ha="center", fontsize=12, weight="bold")
    box(ax, 1.5, 5.3, 2.4, 0.7, "pushing policy, exp. 01\n(PPO from random weights)", "policy", size=8)
    box(ax, 1.5, 4.1, 2.4, 0.7, "19 PPO fine-tunings\n(02–18, 23, 31, 32) → model 32", "policy", size=8)
    box(ax, 4.4, 5.3, 2.4, 0.7, "rotation policy rot2\n(PPO, 10 M steps)", "policy", size=8)
    box(ax, 4.4, 4.1, 2.4, 0.7, "task manager\n(rotate, then push)", "script", size=8)
    arrow(ax, (1.5, 4.95), (1.5, 4.45))
    arrow(ax, (2.7, 4.1), (3.2, 4.1))
    arrow(ax, (4.4, 4.95), (4.4, 4.45))
    box(ax, 7.4, 4.1, 2.6, 0.7, "one block policy:\nDAgger (5 it.) + PPO 6 M", "policy", size=8)
    arrow(ax, (5.6, 4.1), (6.1, 4.1), "teacher")
    box(ax, 7.4, 2.6, 2.6, 0.9, "letter policies A, R, M:\nPPO single letter → 6×6\n→ word states (TCP box)", "policy", size=8)
    arrow(ax, (7.4, 3.75), (7.4, 3.05), "init")
    box(ax, 7.4, 1.1, 2.6, 0.8, "shared policy (Stage 3):\nDAgger from A, R, M", "policy", size=8)
    arrow(ax, (7.4, 2.15), (7.4, 1.5), "teachers")
    box(ax, 4.0, 1.1, 2.6, 0.8, "word manager\n(Stage 2 / Stage 3)", "script", size=8)
    arrow(ax, (6.1, 1.1), (5.3, 1.1))
    arrow(ax, (6.1, 2.6), (5.0, 1.5), "Stage 2", rad=0.1)
    box(ax, 11.2, 4.1, 2.6, 0.8, "A6-transfer: PPO on R\ninit = block policy", "new", size=8)
    box(ax, 11.2, 2.6, 2.6, 0.8, "A6-scratch: PPO on R\nrandom init", "new", size=8)
    arrow(ax, (8.7, 4.1), (9.9, 4.1), "all parameters")
    ax.text(11.2, 1.75, "same architecture, PPO settings,\nwarm-up and budget (3 seeds each)", ha="center", fontsize=8, color="0.3")
    box(ax, 11.2, 0.8, 2.6, 0.5, "Phase 7 (new)", "new", size=8)
    fig.tight_layout()
    fig.savefig(PLOTS / "architecture_training.png", dpi=160)
    plt.close(fig)


def main():
    PLOTS.mkdir(exist_ok=True)
    word_manager()
    policies()
    training()
    print("written", PLOTS)


if __name__ == "__main__":
    main()
