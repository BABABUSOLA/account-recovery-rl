"""When the planner's model is wrong (notebook Section 11): attacker skill correlated across checks.

In a world where each attacker has one hidden skill level that scales the odds of passing every check (the
simulator's `attacker_skill_range`, log-uniform per episode), check outcomes are correlated given the attacker
type. A planner built on the usual independence model uses each check's average pass rate; a structure-aware
planner tracks a belief over (type, skill level) jointly and is the oracle for this world.
"""
from copy import deepcopy

import numpy as np

from .baselines import BayesPolicy
from .config import ATTACK, CHECKS, TYPES


def skill_levels(skill_range, k):
    """k skill multipliers at the midpoints of k equal-probability bins of a log-uniform distribution."""
    lo, hi = np.log(skill_range)
    edges = np.linspace(lo, hi, k + 1)
    return np.exp((edges[:-1] + edges[1:]) / 2)


def shift_odds(p, s):
    """Pass probability after multiplying the odds of passing by s (as the simulator applies skill)."""
    p = np.asarray(p, dtype=float)
    return s * p / (1 - p + s * p)


def marginal_config(cfg, grid=400):
    """The independence model of a skill world: every attacker pass rate replaced by its average over skill."""
    m = deepcopy(cfg)
    s = skill_levels(cfg["attacker_skill_range"], grid)
    for k in CHECKS:
        for t in ATTACK:
            m["p_pass"][k][t] = float(np.mean(shift_odds(cfg["p_pass"][k][t], s)))
    m["attacker_skill_range"] = None
    return m


class SkillAwarePlanner(BayesPolicy):
    """Exact planner over (type, skill level) hypotheses; the skill distribution is discretized into k levels."""

    def __init__(self, cfg, k=9, depth=None):
        base = deepcopy(cfg)
        base["attacker_skill_range"] = None
        super().__init__(base, depth=depth)
        levels = skill_levels(cfg["attacker_skill_range"], k)
        prior, legit, cols = [], [], [[] for _ in CHECKS]
        ctx = {key: [] for key in self.ctx_lik}
        for i, t in enumerate(TYPES):
            skills = list(levels) if t in ATTACK else [1.0]
            for s in skills:
                prior.append(self.prior[i] / len(skills))
                legit.append(bool(self.legit[i]))
                for j in range(len(CHECKS)):
                    cols[j].append(float(shift_odds(self.p[j][i], s)) if t in ATTACK else float(self.p[j][i]))
                for key in ctx:
                    ctx[key].append(float(self.ctx_lik[key][i]))
        self.prior, self.legit = np.array(prior), np.array(legit)
        self.p = [np.array(col) for col in cols]
        self.ctx_lik = {key: np.array(v) for key, v in ctx.items()}
        self.memo = {}
