"""Triple-Q (Wei, Liu, and Ying, AISTATS 2022) for the capped recovery problem: a tabular constrained-RL baseline.

The observation records the context and every check result so far, so it is a valid state (methods document,
Proposition 1), and the state space is small: a few thousand states, 9 actions, at most N_CHECKS + 1 steps.
Triple-Q keeps a reward Q-table and a utility Q-table (utility 1 unless the request ends in a takeover), both with
an optimism bonus, and a virtual queue Z; actions maximize Q_reward + (Z / eta) * Q_utility.

Practical variant, since the paper's theoretical constants are far too conservative for a realistic budget: the
bonus and step sizes are tuned, the tables are kept across frames instead of being reset, and Z is updated once per
frame from the measured takeover rate, aiming at `margin` x cap as PPO-Lagrangian does. The formal zero-violation
guarantee therefore does not carry over.
"""
import numpy as np

from .config import N_ACTIONS, N_CHECKS
from .env import RecoveryEnv
from .store import code_hash

R_SCALE = 40.0             # rewards are divided by this, so an episode's return lies roughly in [-1, 0.25]
_N_STATE = 4 + N_CHECKS    # context values and check results; the number of checks used is the step index


def _state(obs):
    return tuple(int(round(float(v))) for v in obs[:_N_STATE])


def _step(obs):
    return int(round(float(obs[_N_STATE]) * N_CHECKS))


def _greedy(q, c, lam, mask):
    return int(np.argmax(np.where(mask, q + lam * c, -np.inf)))


class TripleQPolicy:
    """Greedy policy of trained Triple-Q tables, as a function (obs, mask) -> action."""

    def __init__(self, q, c, z, eta, q0, c0):
        self.q, self.c, self.z, self.eta, self.q0, self.c0 = q, c, z, eta, q0, c0

    def __call__(self, obs, mask):
        key = (_step(obs),) + _state(obs)
        q = self.q.get(key, np.full(N_ACTIONS, self.q0))
        c = self.c.get(key, np.full(N_ACTIONS, self.c0))
        return _greedy(q, c, self.z / self.eta, np.asarray(mask, dtype=bool))


def train_triple_q(cfg, cap, episodes, seed, frame=5000, margin=0.8, eta=0.4, bonus=0.05, chi=None):
    """Train Triple-Q on cfg; set cfg["c_takeover"] = 0 so the cap, not a fixed penalty, prices takeovers.

    With R_SCALE = 40 and eta = 0.4, a queue value Z costs a takeover 100 * Z in the original reward units, so Z = 1
    matches the abstract's takeover penalty. Returns (policy, meta).
    """
    rng = np.random.default_rng(seed)
    env = RecoveryEnv(cfg)
    chi = float(episodes) ** 0.2 if chi is None else chi
    q0 = cfg["r_restore"] / R_SCALE + bonus          # optimistic: no request earns more than r_restore
    c0 = 1.0 + bonus                                 # optimistic: utility is at most 1
    Q, C, N, V, W = {}, {}, {}, {}, {}
    z, attackers, takeovers, history = 0.0, 0, 0, []
    for k in range(episodes):
        obs, _ = env.reset(seed=int(rng.integers(1 << 31)))
        h, done = 0, False
        while not done:
            key = (h,) + _state(obs)
            if key not in Q:
                Q[key] = np.full(N_ACTIONS, q0)
                C[key] = np.full(N_ACTIONS, c0)
                N[key] = np.zeros(N_ACTIONS, dtype=np.int64)
            mask = env.action_masks()
            a = _greedy(Q[key], C[key], z / eta, mask)
            obs2, r, terminated, truncated, info = env.step(a)
            done = terminated or truncated
            g = 0.0
            if done:
                takeover = bool(info.get("attacker")) and bool(info.get("granted"))
                g = 0.0 if takeover else 1.0
                if info.get("attacker"):
                    attackers += 1
                    takeovers += int(takeover)
                v_next = w_next = 0.0
            else:
                key2 = (h + 1,) + _state(obs2)
                v_next, w_next = V.get(key2, q0), W.get(key2, c0)
            N[key][a] += 1
            t = N[key][a]
            alpha = (chi + 1.0) / (chi + t)                      # Triple-Q's step size
            b = bonus * np.sqrt((chi + 1.0) / (chi + t))         # optimism bonus, shrinking with visits
            Q[key][a] = (1 - alpha) * Q[key][a] + alpha * (r / R_SCALE + v_next + b)
            C[key][a] = (1 - alpha) * C[key][a] + alpha * (g + w_next + b)
            best = _greedy(Q[key], C[key], z / eta, mask)
            V[key], W[key] = Q[key][best], C[key][best]
            obs, h = obs2, h + 1
        if (k + 1) % frame == 0:
            rate = takeovers / attackers if attackers else 0.0
            z = max(0.0, z + rate / cap - margin)               # virtual queue: grows while takeovers exceed target
            history.append([k + 1, z, rate])
            attackers = takeovers = 0
    return TripleQPolicy(Q, C, z, eta, q0, c0), {"z_history": history, "final_z": z, "states": len(Q)}


def cached_triple_q(store, name, cfg, cap, episodes, seed, **kwargs):
    """train_triple_q() once; later calls load the stored tables. Returns (policy, meta), meta["key"] identifying it."""
    params = {"algo": "triple_q", "cfg": cfg, "cap": cap, "episodes": episodes, "seed": seed, "kwargs": kwargs,
              "code": code_hash("config", "env", "triple_q")}
    policy, meta = store.result(name, params, lambda: train_triple_q(cfg, cap, episodes, seed, **kwargs))
    return policy, {**meta, "key": store.key(name, params)}
