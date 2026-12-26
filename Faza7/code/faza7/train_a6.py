"""A6: PPO on the single letter R from random weights (scratch) or from the block policy (transfer).

Both arms are built the same way: the same seed, the same policy class and settings (copied from the block model),
the same PPO hyperparameters, environments, warm-up and budget. The only difference: in the transfer arm the new
model receives the block model's parameters (actor, critic and log-std) before training. Optimizer state, step
counters and rollout data are never transferred.

    python -m faza7.train_a6 --arm scratch --seed 0
    python -m faza7.train_a6 --arm transfer --seed 10000 --steps 3000000 --warmup 300000
"""
import argparse
import json
import shutil
import time
from functools import partial

import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.logger import configure
from stable_baselines3.common.utils import set_random_seed

from common import policy, rollout, settings as cfg
from common.policy import BoundedMeanPolicy
from common.training import FINETUNE, actor_parameters, vec_env
from faza7 import a6_tasks
from stage1_cube.evaluate import POLICY as BLOCK_POLICY
from stage2_letters.letter_env import LetterEnv

RUNS = cfg.RUNS / "A6"


def evaluate(tasks, workers, path):
    rows, _, _ = rollout.run(tasks, partial(LetterEnv, a6_tasks.LETTER), student_path=path, workers=workers)
    return rows


def build(arm, seed, env):
    block = policy.load(BLOCK_POLICY)
    kwargs = dict(block.policy_kwargs)
    set_random_seed(seed)
    model = PPO(BoundedMeanPolicy, env, policy_kwargs=kwargs, device="cpu", verbose=0, **FINETUNE)
    transferred = []
    if arm == "transfer":
        state = block.policy.state_dict()
        model.policy.load_state_dict(state)
        transferred = sorted(state)
    return model, kwargs, transferred


class Curve(BaseCallback):
    """Evaluates the current policy on the dev tasks at the start of the first rollout after every `every` PPO steps
    (i.e. after the update of the previous rollout), and once more at the end."""

    def __init__(self, out, every, tasks, workers, warmup_interactions):
        super().__init__()
        self.out, self.every, self.tasks, self.workers = out, every, tasks, workers
        self.warmup_interactions, self.next, self.rows = warmup_interactions, every, []
        self.started, self.eval_seconds = time.time(), 0.0

    def _on_step(self):
        return True

    def _on_rollout_start(self):
        if self.model.num_timesteps >= self.next:
            self.next += self.every
            self.evaluate("ppo")

    def evaluate(self, phase, ppo_steps=None):
        ppo_steps = self.model.num_timesteps if ppo_steps is None else ppo_steps
        interactions = ppo_steps + (self.warmup_interactions if phase != "before_warmup" else 0)
        path = self.out / f"checkpoint_{interactions}.zip"
        self.model.save(path)
        t = time.time()
        rows = evaluate(self.tasks, self.workers, path)
        self.eval_seconds += time.time() - t
        s = rollout.summary(rows)
        entry = dict(phase=phase, ppo_steps=ppo_steps, interactions=interactions, success=s["success"],
                     episodes=s["episodes"], rate=s["success"] / s["episodes"], median_cm=s["median_cm"],
                     median_deg=s["median_deg"], wall_minutes=round((time.time() - self.started) / 60, 2),
                     eval_minutes=round(self.eval_seconds / 60, 2))
        self.rows.append(entry)
        (self.out / "dev_curve.json").write_text(json.dumps(self.rows, indent=1))
        (self.out / f"dev_rows_{interactions}.json").write_text(json.dumps(rows))
        print(json.dumps(entry), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--arm", required=True, choices=["scratch", "transfer"])
    parser.add_argument("--seed", type=int, required=True, help="offset: model seed and environment seeds")
    parser.add_argument("--steps", type=int, default=3_000_000)
    parser.add_argument("--warmup", type=int, default=300_000)
    parser.add_argument("--eval-every", type=int, default=500_000)
    parser.add_argument("--n-envs", type=int, default=a6_tasks.N_ENVS)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--dev-tasks", type=int, default=a6_tasks.DEV_COUNT)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()
    torch.set_num_threads(2)
    out = cfg.ROOT / args.out if args.out else RUNS / args.arm / f"seed{args.seed}"
    out.mkdir(parents=True, exist_ok=True)
    dev, _ = a6_tasks.load()
    dev = dev[:args.dev_tasks]

    env_seeds = a6_tasks.env_seeds(args.seed, args.n_envs)
    env = vec_env([partial(LetterEnv, a6_tasks.LETTER, s) for s in env_seeds])
    env.seed(env_seeds[0])  # passed to the environments at the first reset: env i -> env_seeds[i]
    model, kwargs, transferred = build(args.arm, args.seed, env)
    model.set_logger(configure(str(out), ["csv"]))
    config = dict(arm=args.arm, seed_offset=args.seed, model_seed=args.seed, env_seeds=env_seeds,
                  letter=a6_tasks.LETTER, ppo_steps=args.steps, warmup_steps=args.warmup,
                  eval_every=args.eval_every, n_envs=args.n_envs, dev_seed=a6_tasks.DEV_SEED, dev_tasks=len(dev),
                  hyperparameters=FINETUNE, policy_kwargs={k: str(v) for k, v in kwargs.items()},
                  init=str(BLOCK_POLICY) if args.arm == "transfer" else "random",
                  transferred_tensors=transferred, bc_term=False, torch_threads=2)
    (out / "config.json").write_text(json.dumps(config, indent=1))

    started = time.time()
    curve = Curve(out, args.eval_every, dev, args.workers, warmup_interactions=0)
    curve.init_callback(model)
    curve.evaluate("before_warmup", ppo_steps=0)

    # critic warm-up: the actor (and log-std) is frozen, only the value network learns
    for p in actor_parameters(model.policy):
        p.requires_grad_(False)
    if args.warmup:
        model.learn(total_timesteps=args.warmup, reset_num_timesteps=True)
    for p in actor_parameters(model.policy):
        p.requires_grad_(True)
    curve.warmup_interactions = model.num_timesteps
    model.num_timesteps = 0
    warmup_minutes = (time.time() - started) / 60
    curve.evaluate("after_warmup", ppo_steps=0)

    model.learn(total_timesteps=args.steps, callback=curve, reset_num_timesteps=False)
    if curve.rows[-1]["ppo_steps"] != model.num_timesteps:
        curve.evaluate("ppo")
    final = curve.out / f"checkpoint_{curve.rows[-1]['interactions']}.zip"
    shutil.copy(final, out / "last.zip")
    total = time.time() - started
    config.update(warmup_interactions=curve.warmup_interactions, ppo_interactions=model.num_timesteps,
                  total_interactions=curve.warmup_interactions + model.num_timesteps,
                  wall_minutes=round(total / 60, 1), warmup_minutes=round(warmup_minutes, 1),
                  eval_minutes=round(curve.eval_seconds / 60, 1),
                  train_minutes_without_eval=round((total - curve.eval_seconds) / 60, 1))
    (out / "config.json").write_text(json.dumps(config, indent=1))
    env.close()


if __name__ == "__main__":
    main()
