"""Baseline policies: the naive flow, a fixed script, risk tiers, and Bayesian planners that know the parameters."""
from copy import deepcopy

import numpy as np

from .config import CHECKS, DENY, ESCALATE, GRANT, IDX, LEGIT, N_CHECKS, TYPES


def _results(obs):
    return dict(zip(CHECKS, obs[4:4 + N_CHECKS]))


def make_random_policy(seed=0):
    """Uniformly random valid actions (for sanity checks)."""
    rng = np.random.default_rng(seed)
    return lambda obs, mask: int(rng.choice(np.flatnonzero(mask)))


def naive_policy(obs, mask):
    """Instagram-style flaw: send a code to whatever address the requester gives, then grant."""
    r = _results(obs)
    if r["email_code"] == 0:
        return IDX["email_code"]
    return GRANT if r["email_code"] == 1 else DENY


def fixed_script(obs, mask):
    """Typical static workflow. Trusts location: a request from the usual region only needs knowledge questions."""
    r = _results(obs)
    if obs[0] == 1:
        if r["knowledge_q"] == 0:
            return IDX["knowledge_q"]
        if r["knowledge_q"] == 1:
            return GRANT
    if r["email_code"] == 0:
        return IDX["email_code"]
    if r["email_code"] == 1:
        return GRANT
    if mask[IDX["sms_code"]]:
        return IDX["sms_code"]
    return GRANT if r["sms_code"] == 1 else DENY


def risk_tiers(obs, mask):
    """Risk-based authentication style: count red flags in the context, then apply a fixed check bundle."""
    r = _results(obs)
    risk = int(obs[0] == 0) + int(obs[1] == 0)          # new location, new device
    if risk == 0:
        if r["email_code"] == 0:
            return IDX["email_code"]
        return GRANT if r["email_code"] == 1 else DENY
    if risk == 1:
        for chk in ["email_code", "selfie_check"]:
            if r[chk] == 0:
                return IDX[chk]
            if r[chk] == -1:
                return DENY
        return GRANT
    return ESCALATE


class BayesPolicy:
    """Planner that KNOWS the simulator's true parameters (unrealistic, so it serves as a reference).

    depth=1    -> one-step lookahead (myopic value of information).
    depth=None -> exact Bayes-optimal policy for this POMDP (full lookahead) = upper bound.
    """

    def __init__(self, cfg, depth=None):
        c = self.cfg = deepcopy(cfg)
        self.depth, self.memo = depth, {}
        legit_total, attack_total = sum(c["legit_mix"].values()), sum(c["attack_mix"].values())
        self.prior = np.array([(1 - c["p_attack"]) * c["legit_mix"][t] / legit_total if t in LEGIT
                               else c["p_attack"] * c["attack_mix"][t] / attack_total for t in TYPES])
        self.legit = np.array([t in LEGIT for t in TYPES])
        self.p = [np.array([c["p_pass"][k][t] for t in TYPES]) for k in CHECKS]
        self.cost = np.array([c["check_cost"][k] for k in CHECKS])
        loc = np.array([c["p_location_match"][t] for t in TYPES])
        dev = np.array([c["p_known_device"][t] for t in TYPES])
        self.ctx_lik = {(l, d): (loc if l else 1 - loc) * (dev if d else 1 - dev) for l in (0, 1) for d in (0, 1)}

    def _terminal_values(self, w):
        c = self.cfg
        wl, wa = w[self.legit].sum(), w[~self.legit].sum()
        grant = wl * c["r_restore"] - wa * c["c_takeover"]
        deny = -wl * c["c_lockout"]
        hl, ha = c["p_human_grant_legit"], c["p_human_grant_attack"]
        escalate = (wl * (hl * c["r_restore"] - (1 - hl) * c["c_lockout"])
                    - wa * ha * c["c_takeover"] - (wl + wa) * c["c_escalate"])
        return np.array([grant, deny, escalate])

    def _value(self, ctx, history, avail, depth):
        key = (ctx, history, avail, depth)
        if key in self.memo:
            return self.memo[key]
        w = self.prior * self.ctx_lik[ctx]              # unnormalized belief over requester types
        for k, passed in history:
            w = w * (self.p[k] if passed else 1 - self.p[k])
        term = self._terminal_values(w)
        best = (term.max(), N_CHECKS + int(term.argmax()))
        if depth != 0:
            nxt = None if depth is None else depth - 1
            wl = w[self.legit].sum()
            for k in avail:
                rest = tuple(a for a in avail if a != k)
                v = (-self.cost[k] * wl
                     + self._value(ctx, history | {(k, True)}, rest, nxt)[0]
                     + self._value(ctx, history | {(k, False)}, rest, nxt)[0])
                if v > best[0] + 1e-9:
                    best = (v, k)
        self.memo[key] = best
        return best

    def __call__(self, obs, mask):
        ctx = (int(obs[0]), int(obs[1]))
        history = frozenset((k, bool(obs[4 + k] > 0)) for k in range(N_CHECKS) if obs[4 + k] != 0)
        avail = tuple(k for k in range(N_CHECKS) if mask[k])
        return self._value(ctx, history, avail, self.depth)[1]
