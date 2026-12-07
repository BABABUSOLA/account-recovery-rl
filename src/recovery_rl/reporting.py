"""Formatting helpers, the protocol's paired-comparison table, and readable episode traces."""
import numpy as np
import pandas as pd

from .config import ACTIONS, N_CHECKS
from .env import RecoveryEnv
from .evaluation import paired

PCT_KEYS = ("rate", "recovery", "worst", "takeover")


def fmt_value(col, v):
    return f"{100 * v:.1f}%" if any(k in col for k in PCT_KEYS) else f"{v:.2f}"


def fmt_summary(s):
    """One summary -> formatted strings."""
    return {k: fmt_value(k, v) for k, v in s.items()}


def fmt_seeds(summaries):
    """Several per-seed summaries -> 'mean ± std' strings."""
    df = pd.DataFrame(summaries)
    out = {}
    for col in df.columns:
        m, sd = df[col].mean(), (df[col].std(ddof=1) if len(df) > 1 else 0.0)
        if "CI" in col:
            out[col] = f"{100 * m:.1f}%"     # average of the per-seed interval bounds
        else:
            out[col] = f"{100 * m:.1f}% ± {100 * sd:.1f}" if any(k in col for k in PCT_KEYS) else f"{m:.2f} ± {sd:.2f}"
    return out


def mean_sd(values, pct=True):
    """'mean ± standard deviation' over seeds, as a percentage or a number."""
    values = pd.Series(values, dtype=float)
    m, sd = values.mean(), (values.std(ddof=1) if len(values) > 1 else 0.0)
    return f"{100 * m:.1f}% ± {100 * sd:.1f}" if pct else f"{m:.2f} ± {sd:.2f}"


def show(table):
    """Display a numeric results table with readable formatting (in a notebook)."""
    from IPython.display import display
    display(table.apply(lambda col: col.map(lambda v: fmt_value(col.name, v))))


def compare_runs(evals_a, evals_b, metrics, diff_label):
    """Paired comparison of two sets of per-seed evaluations on the same requests.

    metrics: list of (name, column, request mask, is_percentage).
    A difference counts as real when it exceeds both 2 standard errors and the spread across seeds.
    """
    rows = []
    for name, col, mask, pct in metrics:
        per_seed = [paired(a, b, col, mask) for a, b in zip(evals_a, evals_b)]
        diffs = np.array([d for d, _ in per_seed])
        diff, se = diffs.mean(), float(np.mean([s for _, s in per_seed]))
        spread = diffs.std(ddof=1) if len(diffs) > 1 else 0.0
        scale, unit = (100, " pp") if pct else (1, "")
        rows.append({"metric": name, diff_label: f"{scale * diff:+.2f}{unit}",
                     "2 x standard error": f"{scale * 2 * se:.2f}{unit}",
                     "spread across seeds": f"{scale * spread:.2f}{unit}",
                     "real?": "yes" if abs(diff) > 2 * se and abs(diff) > spread else "no"})
    return rows


def trace_episode(policy, cfg, seed):
    """Run one episode and return a readable one-line summary."""
    env = RecoveryEnv(cfg)
    obs, _ = env.reset(seed=seed)
    steps, total, done = [], 0.0, False
    while not done:
        a = policy(obs, env.action_masks())
        obs, r, terminated, truncated, info = env.step(a)
        total += r
        done = terminated or truncated
        steps.append(f"{ACTIONS[a]} ({'pass' if obs[4 + a] > 0 else 'fail'})" if a < N_CHECKS else ACTIONS[a].upper())
    ctx = f"{'usual' if env.ctx[0] else 'new'} location, {'known' if env.ctx[1] else 'new'} device"
    result = "granted" if info["granted"] else "denied"
    return f"{env.requester:<19} [{ctx}]: " + " -> ".join(steps) + f"  => {result}, reward {total:+.1f}"


def seed_for(requester, cfg, start=0):
    """Find a seed whose episode has the given requester type."""
    env, s = RecoveryEnv(cfg), start
    while True:
        env.reset(seed=s)
        if env.requester == requester:
            return s
        s += 1
