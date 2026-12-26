"""A6 task sets for the single letter R: dev (learning curves) and final (last checkpoints only).

    python -m faza7.a6_tasks          # writes configs/A6_tasks.json and prints the disjointness checks
"""
import json

import numpy as np

from common import settings as cfg
from stage2_letters.evaluate_letters import FAZA6_SEEDS
from stage2_letters.letter_env import DEV_SEEDS, TEST_SEEDS, TRAIN_SEEDS, make_tasks

LETTER = "R"
DEV_SEED, DEV_COUNT = 1302000, 200
FINAL_SEED, FINAL_COUNT = 1402000, 300
SEED_OFFSETS = [0, 10000, 20000]
N_ENVS = 12
PATH = cfg.ROOT / "configs" / "A6_tasks.json"


def env_seeds(offset, n_envs=N_ENVS):
    """Task streams of the training environments: env i draws its tasks from default_rng(722000 + offset + i)."""
    return [TRAIN_SEEDS[LETTER] + offset + i for i in range(n_envs)]


def key(task):
    return tuple(np.round([*task["object"], task["yaw"], *task["goal"], task["goal_yaw"]], 6))


def training_task_seeds(seed, draws):
    """Seeds of the first `draws` training tasks of one environment (each reset draws one integer)."""
    return np.random.default_rng(seed).integers(1 << 30, size=draws)


def build():
    dev = make_tasks(LETTER, DEV_COUNT, DEV_SEED)
    final = make_tasks(LETTER, FINAL_COUNT, FINAL_SEED)
    old = {name: make_tasks(LETTER, 300, seed) for name, seed in
           (("phase5_dev", DEV_SEEDS[LETTER]), ("phase5_test", TEST_SEEDS[LETTER]), ("phase6_letters", FAZA6_SEEDS[LETTER]))}
    checks = dict(dev_final_common=len({key(t) for t in dev} & {key(t) for t in final}))
    for name, tasks in old.items():
        keys = {key(t) for t in tasks}
        checks[f"dev_{name}_common"] = len({key(t) for t in dev} & keys)
        checks[f"final_{name}_common"] = len({key(t) for t in final} & keys)
    # A training task is generated from a fresh seed; it can repeat an evaluation task only if that seed equals the
    # set seed (first task of the set). Upper bound of resets per environment: every step ends an episode.
    draws = (300_000 + 3_000_000) // N_ENVS + 1024
    hits = 0
    for offset in SEED_OFFSETS:
        for s in env_seeds(offset):
            seeds = training_task_seeds(s, draws)
            hits += int(np.isin(seeds, [DEV_SEED, FINAL_SEED]).sum())
    checks["training_seed_hits"] = hits
    checks["training_draws_checked_per_env"] = draws
    data = dict(letter=LETTER, dev=dict(seed=DEV_SEED, tasks=dev), final=dict(seed=FINAL_SEED, tasks=final),
                training_env_seeds={str(o): env_seeds(o) for o in SEED_OFFSETS}, checks=checks)
    PATH.parent.mkdir(parents=True, exist_ok=True)
    PATH.write_text(json.dumps(data, indent=1))
    return data


def load():
    data = json.loads(PATH.read_text()) if PATH.exists() else build()
    return data["dev"]["tasks"], data["final"]["tasks"]


if __name__ == "__main__":
    print(json.dumps(build()["checks"], indent=1))
