"""Worst-case training over the published ranges (notebook Section 11).

An adversary picks the least favorable values within the widest published ranges (see calibration.py and the
notebook's Section 2 table), and the defender is fine-tuned on the normal world plus the worst worlds found so far.
As in the adaptive-attacker training, the round with the best worst case on separate validation worlds is kept.
"""
import itertools
import os
import tempfile
from copy import deepcopy

import numpy as np
from sb3_contrib import MaskablePPO

from .calibration import TARGETED_TYPES
from .config import LEGIT
from .evaluation import evaluate, summarize
from .ppo import make_train_vec_multi, ppo_policy
from .store import code_hash

# The widest published ranges, as listed in calibration.parameter_rows(); the cells in a group move together.
RANGE_GROUPS = [
    ("targeted attackers pass the knowledge check", [("knowledge_q", t) for t in TARGETED_TYPES], 0.30, 0.70),
    ("targeted attackers pass the trusted-device prompt", [("trusted_device", t) for t in TARGETED_TYPES], 0.01, 0.19),
    ("deepfakes pass the selfie check", [("selfie_check", "atk_deepfake")], 0.52, 0.90),
    ("owners pass the selfie check", [("selfie_check", t) for t in LEGIT], 0.25, 0.97),
    ("SIM swaps succeed (SMS check)", [("sms_code", "atk_sim_swap")], 0.65, 0.87),
]


def world_with(cfg, values):
    """A copy of cfg with each range group set to the given value (one value per group, in RANGE_GROUPS order)."""
    w = deepcopy(cfg)
    for (_, cells, _, _), value in zip(RANGE_GROUPS, values):
        for check, t in cells:
            w["p_pass"][check][t] = float(value)
    return w


def corner_worlds(cfg):
    """Every combination of the low and high ends of the ranges (2^5 = 32 worlds), as (values, cfg) pairs."""
    ends = [(lo, hi) for _, _, lo, hi in RANGE_GROUPS]
    return [(combo, world_with(cfg, combo)) for combo in itertools.product(*ends)]


def random_worlds(cfg, n, seed):
    """n worlds with every range group drawn uniformly within its range, as (values, cfg) pairs."""
    rng = np.random.default_rng(seed)
    worlds = []
    for _ in range(n):
        combo = tuple(float(rng.uniform(lo, hi)) for _, _, lo, hi in RANGE_GROUPS)
        worlds.append((combo, world_with(cfg, combo)))
    return worlds


def _rewards(policy, worlds, n):
    return [float(summarize(evaluate(policy, w, n=n))["avg reward"]) for _, w in worlds]


def worst_case_training(base_model_path, cfg, rounds=3, steps_per_round=100_000, n_eval=2000, worst_k=2, n_val=16,
                        val_seed=1, p_train=0.5, learning_rate=1e-4, ent_coef=0.001):
    """Fine-tune a PPO defender against the worst worlds within the published ranges.

    Each round scores the current policy in all 32 corner worlds, adds the worst_k corners not chosen yet to the
    training set, and fine-tunes on 4 copies of the normal world plus 4 copies cycling through the chosen worlds.
    The round with the best worst-case reward on n_val random validation worlds is kept. Returns (model, meta).
    """
    corners = corner_worlds(cfg)
    validation = random_worlds(cfg, n_val, val_seed)
    model = MaskablePPO.load(base_model_path, env=make_train_vec_multi([cfg], p_train=p_train),
                             custom_objects={"learning_rate": learning_rate, "lr_schedule": lambda _: learning_rate})
    model.ent_coef = ent_coef
    best_path = os.path.join(tempfile.mkdtemp(), "best.zip")
    chosen, log, best_val, best_round = [], [], None, 0
    for rnd in range(rounds + 1):
        policy = ppo_policy(model)
        corner_rewards = _rewards(policy, corners, n_eval)
        val_rewards = _rewards(policy, validation, n_eval)
        log.append({"round": rnd, "worst corner reward": min(corner_rewards),
                    "worst validation reward": min(val_rewards),
                    "mean validation reward": float(np.mean(val_rewards)), "adversarial worlds": len(chosen)})
        if best_val is None or min(val_rewards) > best_val:
            best_val, best_round = min(val_rewards), rnd
            model.save(best_path)
        print(f"  round {rnd}: worst corner reward {min(corner_rewards):.2f}, "
              f"worst validation reward {min(val_rewards):.2f}")
        if rnd == rounds:
            break
        for i in np.argsort(corner_rewards):                       # worst corners first
            if len(chosen) >= worst_k * (rnd + 1):
                break
            if int(i) not in chosen:
                chosen.append(int(i))
        adversarial = [corners[i][1] for i in chosen]
        env_cfgs = [cfg] * 4 + [adversarial[k % len(adversarial)] for k in range(4)]
        model.set_env(make_train_vec_multi(env_cfgs, p_train=p_train))
        model.learn(steps_per_round, reset_num_timesteps=False)
    meta = {"log": log, "best_round": best_round, "adversarial worlds": [list(corners[i][0]) for i in chosen]}
    return MaskablePPO.load(best_path, device="cpu"), meta


def cached_worst_case(store, name, base_meta, cfg, **kwargs):
    """worst_case_training() once from a stored base model; later calls load the result. Returns (model, meta)."""
    params = {"algo": "worst_case_training", "base": base_meta["key"], "cfg": cfg, "kwargs": kwargs,
              "groups": [[label, lo, hi] for label, _, lo, hi in RANGE_GROUPS],
              "code": code_hash("config", "env", "ppo", "robust")}
    return store.ppo(name, params, lambda: worst_case_training(base_meta["path"], cfg, **kwargs))
