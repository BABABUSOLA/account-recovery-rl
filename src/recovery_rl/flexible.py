"""Attackers that also choose how they appear (notebook Section 9).

The adaptive attackers in adversarial.py only reweight the four attacker types. Here each type has two strategies:
connect through a VPN in the victim's region, as the login data show (the published location rates), or connect
from abroad (never in the usual location). Fictitious play runs over these eight strategies. Location is drawn
independently for each request, so any mix of a type's two strategies is exactly one location probability for that
type, and every mixed strategy is an ordinary simulator world that the defender can train in.
"""
import os
import tempfile
from copy import deepcopy

import numpy as np
import pandas as pd
from sb3_contrib import MaskablePPO

from .config import ATTACK
from .evaluation import evaluate
from .ppo import make_train_vec, ppo_policy
from .store import code_hash

BEHAVIORS = ("vpn", "abroad")
STRATEGIES = [(t, b) for t in ATTACK for b in BEHAVIORS]


def strategy_label(t, b):
    return f"{t.replace('atk_', '').replace('_', ' ')}, {'VPN' if b == 'vpn' else 'no VPN'}"


LABELS = [strategy_label(t, b) for t, b in STRATEGIES]


def strategy_world(cfg, weights):
    """The world whose attackers follow `weights`, a mix over STRATEGIES (any non-negative numbers)."""
    weights = np.asarray(weights, dtype=float)
    weights = weights / weights.sum()
    w = deepcopy(cfg)
    for t in ATTACK:
        w_vpn, w_abroad = weights[STRATEGIES.index((t, "vpn"))], weights[STRATEGIES.index((t, "abroad"))]
        w["attack_mix"][t] = float(w_vpn + w_abroad)
        if w_vpn + w_abroad > 0:
            w["p_location_match"][t] = float(w_vpn * cfg["p_location_match"][t] / (w_vpn + w_abroad))
    return w


def strategy_success(policy, cfg, n=10_000, seed=20_000, return_counts=False):
    """Takeover rate of each strategy, each measured on n // 4 requests, half of them from that strategy."""
    m = max(1, n // 4)
    rates, granted, attempts = {}, {}, {}
    for (t, b), label in zip(STRATEGIES, LABELS):
        probe = deepcopy(cfg)
        probe["p_attack"] = 0.5
        probe["attack_mix"] = {a: float(a == t) for a in ATTACK}
        if b == "abroad":
            probe["p_location_match"][t] = 0.0
        df = evaluate(policy, probe, n=m, seed=seed)
        att = df[df.attacker]
        rates[label] = float(att.granted.mean()) if len(att) else 0.0
        granted[label], attempts[label] = int(att.granted.sum()), int(len(att))
    rates = pd.Series(rates)
    if return_counts:
        return rates, pd.Series(granted), pd.Series(attempts)
    return rates


def flexible_play(base_model_path, cfg, rounds=4, eta=30.0, steps_per_round=100_000, val_seed=30_000, n_eval=10_000,
                  p_train=0.5, learning_rate=1e-4, ent_coef=0.001):
    """Fictitious play over STRATEGIES, as fictitious_play() does over attacker types.

    Keeps the round with the lowest worst-case takeover on a validation probe (val_seed); report results on a
    different test probe. Returns (best model, {"log", "best_round", "attacker mixes"}).
    """
    model = MaskablePPO.load(base_model_path, env=make_train_vec(cfg, p_train=p_train),
                             custom_objects={"learning_rate": learning_rate, "lr_schedule": lambda _: learning_rate})
    model.ent_coef = ent_coef
    best_path = os.path.join(tempfile.mkdtemp(), "best.zip")
    past, best_val, best_round, log, mixes = [], None, 0, [], []
    for rnd in range(rounds + 1):
        val = strategy_success(ppo_policy(model), cfg, n=n_eval, seed=val_seed)
        log.append({"round": rnd, **{f"takeover: {k}": float(v) for k, v in val.items()},
                    "worst-case takeover (validation)": float(val.max())})
        if best_val is None or val.max() < best_val:
            best_val, best_round = float(val.max()), rnd
            model.save(best_path)
        print(f"  round {rnd}: validation worst case {val.max():.1%} ({val.idxmax()})")
        if rnd == rounds:
            break
        response = np.exp(eta * val.values)
        past.append(response / response.sum())
        mix = np.mean(past, axis=0)                                # fictitious play: the average best response
        mixes.append([float(x) for x in mix])
        model.set_env(make_train_vec(strategy_world(cfg, mix), p_train=p_train))
        model.learn(steps_per_round, reset_num_timesteps=False)
    return MaskablePPO.load(best_path, device="cpu"), {"log": log, "best_round": best_round, "attacker mixes": mixes}


def cached_flexible(store, name, base_meta, cfg, **kwargs):
    """flexible_play() once from a stored base model; later calls load the result. Returns (model, meta)."""
    params = {"algo": "flexible_play", "base": base_meta["key"], "cfg": cfg, "kwargs": kwargs,
              "code": code_hash("config", "env", "ppo", "flexible")}
    return store.ppo(name, params, lambda: flexible_play(base_meta["path"], cfg, **kwargs))
