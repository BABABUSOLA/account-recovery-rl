"""Adaptive attackers (RQ3): fictitious play between the defender and a best-responding attacker mix."""
import os
import tempfile
from copy import deepcopy

import numpy as np
from sb3_contrib import MaskablePPO

from .config import ATTACK
from .evaluation import evaluate
from .ppo import make_train_vec, ppo_policy
from .store import code_hash


def attacker_success(policy, cfg, n=10_000, return_counts=False, seed=20_000):
    """Takeover rate for each attacker type, measured with an even attacker mix."""
    probe = deepcopy(cfg)
    probe["p_attack"], probe["attack_mix"] = 0.5, {t: 0.25 for t in ATTACK}
    df = evaluate(policy, probe, n=n, seed=seed)
    grouped = df[df.attacker].groupby("requester").granted
    rates = grouped.mean().reindex(ATTACK).fillna(0.0)
    if return_counts:
        return rates, grouped.sum().reindex(ATTACK).fillna(0).astype(int), grouped.size().reindex(ATTACK).fillna(0).astype(int)
    return rates


def fictitious_play(base_model_path, cfg, rounds=4, eta=30.0, steps_per_round=100_000, val_seed=30_000,
                    n_eval=10_000, p_train=0.5, learning_rate=1e-4, ent_coef=0.001):
    """Fine-tune a PPO defender against the running average of attacker best responses.

    Keeps the round with the lowest worst-case takeover rate on a VALIDATION probe (val_seed);
    report results on a different test probe so the choice does not inflate them.
    Returns (best model, {"log": per-round validation rates, "best_round": int}).
    """
    mix_cfg = deepcopy(cfg)
    model = MaskablePPO.load(base_model_path, env=make_train_vec(mix_cfg, p_train=p_train),
                             custom_objects={"learning_rate": learning_rate, "lr_schedule": lambda _: learning_rate})
    model.ent_coef = ent_coef
    best_path = os.path.join(tempfile.mkdtemp(), "best.zip")
    past_mixes, best_val, best_round, log = [], None, 0, []
    for rnd in range(rounds + 1):
        val = attacker_success(ppo_policy(model), cfg, n=n_eval, seed=val_seed)
        log.append({"round": rnd, **{f"takeover: {t.replace('atk_', '')}": float(val[t]) for t in ATTACK},
                    "worst-case takeover (validation)": float(val.max())})
        if best_val is None or val.max() < best_val:
            best_val, best_round = float(val.max()), rnd
            model.save(best_path)
        print(f"  round {rnd}: validation worst case {val.max():.1%} ({val.idxmax().replace('atk_', '')})")
        if rnd == rounds:
            break
        best_response = np.exp(eta * val.values)
        past_mixes.append(best_response / best_response.sum())
        mix_cfg["attack_mix"] = dict(zip(ATTACK, np.mean(past_mixes, axis=0)))      # fictitious play
        model.set_env(make_train_vec(mix_cfg, p_train=p_train))
        model.learn(steps_per_round, reset_num_timesteps=False)
    return MaskablePPO.load(best_path, device="cpu"), {"log": log, "best_round": best_round}


def cached_adversarial(store, name, base_meta, cfg, **kwargs):
    """fictitious_play() once from a stored base model; later calls load the result. Returns (model, meta)."""
    params = {"algo": "fictitious_play", "base": base_meta["key"], "cfg": cfg, "kwargs": kwargs,
              "code": code_hash("config", "env", "ppo", "adversarial")}
    return store.ppo(name, params, lambda: fictitious_play(base_meta["path"], cfg, **kwargs))
