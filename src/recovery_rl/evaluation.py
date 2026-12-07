"""Evaluation on common random numbers, confidence intervals, and paired comparisons.

Stored evaluations are fingerprinted with this module's code, so keep only result-relevant code here.
"""
import numpy as np
import pandas as pd

from .env import RecoveryEnv
from .store import code_hash


def evaluate(policy, cfg, n=10_000, seed=10_000):
    """Run n episodes. Episode i always uses seed + i, so every policy faces the same requesters."""
    env = RecoveryEnv(cfg)
    rows = []
    for i in range(n):
        obs, _ = env.reset(seed=seed + i)
        total, done = 0.0, False
        while not done:
            obs, r, terminated, truncated, info = env.step(policy(obs, env.action_masks()))
            total += r
            done = terminated or truncated
        rows.append({**info, "reward": total})
    return pd.DataFrame(rows)


def cached_eval(store, label, policy, world, deps, n=10_000, seed=10_000):
    """evaluate(), stored on first use. `deps` must identify the policy (a model key, or a baseline's name and config)."""
    params = {"deps": deps, "world": world, "n": n, "seed": seed,
              "code": code_hash("config", "env", "evaluation", "baselines")}
    return store.result("eval", params, lambda: evaluate(policy, world, n=n, seed=seed), label=label)


def wilson(k, n, z=1.96):
    """95% Wilson confidence interval for a proportion of k successes out of n."""
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(0.0, centre - half), min(1.0, centre + half)


def summarize(df):
    owners, attackers = df[~df.attacker], df[df.attacker]
    lo, hi = wilson(int(attackers.granted.sum()), len(attackers))
    return {
        "avg reward": df.reward.mean(),
        "takeover rate": attackers.granted.mean(),
        "takeover CI low": lo,
        "takeover CI high": hi,
        "worst attacker type": attackers.groupby("requester").granted.mean().max(),
        "owner recovery": owners.granted.mean(),
        "checks per owner": owners.n_checks.mean(),
        "friction per owner": owners.friction.mean(),
        "escalation rate": df.escalated.mean(),
    }


def paired(a, b, col, mask):
    """Mean of a - b over identical requests (common random numbers), and its standard error."""
    assert (a.requester.values == b.requester.values).all(), "evaluations must use the same requests"
    d = a.loc[mask, col].astype(float).values - b.loc[mask, col].astype(float).values
    return d.mean(), d.std(ddof=1) / np.sqrt(len(d))


def verdict(a, b, col, mask, higher_is_better):
    """'yes' if a is significantly better than b (more than 2 standard errors), 'NO' if significantly worse, else 'tie'."""
    d, se = paired(a, b, col, mask)
    better = d > 2 * se if higher_is_better else d < -2 * se
    worse = d < -2 * se if higher_is_better else d > 2 * se
    return "yes" if better else ("NO" if worse else "tie")
