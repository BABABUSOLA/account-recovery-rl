"""The account-recovery POMDP as a Gymnasium environment, and the attacker-oversampling wrapper."""
from copy import deepcopy

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from .config import ATTACK, CHECKS, ESCALATE, GRANT, IDX, N_ACTIONS, N_CHECKS, default_config


class RecoveryEnv(gym.Env):
    """One episode = one account-recovery request.

    Hidden state: the requester type (owner or attacker).
    Observation: [location_match, known_device, has_phone, has_trusted_device,
                  6 check results (+1 passed, -1 failed, 0 not tried), checks_used / 6,
                  and, if cfg["observe_attack_share"], log10(attacker share) + 1 clipped to [-1, 1]]
    Actions: 6 verification checks + grant / deny / escalate.
    """

    metadata = {"render_modes": []}

    def __init__(self, cfg=None):
        super().__init__()
        self.cfg = deepcopy(cfg) if cfg is not None else default_config()
        self.lam = 0.0   # extra takeover penalty, set by the PPO-Lagrangian callback
        self.p_true = self.cfg["p_attack"]
        n_obs = 4 + N_CHECKS + 1 + (1 if self.cfg.get("observe_attack_share") else 0)
        self.observation_space = spaces.Box(-1.0, 1.0, shape=(n_obs,), dtype=np.float32)
        self.action_space = spaces.Discrete(N_ACTIONS)

    def _sample_requester(self):
        c, rng = self.cfg, self.np_random
        p_sample = c.get("sampling_p_attack") or self.p_true      # training oversamples attackers; see make_env
        mix = c["attack_mix"] if rng.random() < p_sample else c["legit_mix"]
        names = list(mix)
        probs = np.array([mix[n] for n in names], dtype=float)
        return names[rng.choice(len(names), p=probs / probs.sum())]

    def _obs(self):
        parts = [self.ctx, self.results, [self.n_checks / N_CHECKS]]
        if self.cfg.get("observe_attack_share"):
            parts.append([float(np.clip(np.log10(self.p_true) + 1.0, -1.0, 1.0))])
        return np.concatenate(parts).astype(np.float32)

    def action_masks(self):
        m = np.ones(N_ACTIONS, dtype=bool)
        m[:N_CHECKS] = ~self.used                       # each check at most once
        if not self.ctx[2]:
            m[IDX["sms_code"]] = False                  # no phone on file
        if not self.ctx[3]:
            m[IDX["trusted_device"]] = False            # no logged-in device
        for name in self.cfg.get("disabled_checks", ()):
            m[IDX[name]] = False                        # checks with no published data (calibration.py)
        return m

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        c, rng = self.cfg, self.np_random
        if c.get("p_attack_range") is not None:                 # the attacker share of this episode
            lo, hi = c["p_attack_range"]
            self.p_true = float(np.exp(rng.uniform(np.log(lo), np.log(hi))))
        else:
            self.p_true = c["p_attack"]
        t = self.requester = self._sample_requester()
        self.is_attacker = t in ATTACK
        vpn_rate = c["attacker_vpn_rate"] if c["vpn_range"] is None else rng.uniform(*c["vpn_range"])
        uses_vpn = self.is_attacker and rng.random() < vpn_rate
        p_loc = 0.95 if uses_vpn else c["p_location_match"][t]
        self.ctx = np.array([
            rng.random() < p_loc,
            rng.random() < c["p_known_device"][t],
            rng.random() < c["p_has_phone"],
            rng.random() < c["p_has_trusted_device"],
        ], dtype=np.float32)

        # Pre-draw the outcome of every check, so all policies face identical requesters.
        p_pass = {k: dict(v) for k, v in c["p_pass"].items()}
        if c["deepfake_range"] is not None:
            p_pass["selfie_check"]["atk_deepfake"] = rng.uniform(*c["deepfake_range"])
        if c.get("attacker_skill_range") is not None and self.is_attacker:
            skill = float(np.exp(rng.uniform(*np.log(c["attacker_skill_range"]))))   # one draw shared by all checks
            for k in CHECKS:
                p_pass[k][t] = skill * p_pass[k][t] / (1 - p_pass[k][t] + skill * p_pass[k][t])
        self.would_pass = {k: bool(rng.random() < p_pass[k][t]) for k in CHECKS}
        if c["naive_email"]:
            self.would_pass["email_code"] = True        # attacker supplies the address, so the code always "works"
        p_human = c["p_human_grant_attack"] if self.is_attacker else c["p_human_grant_legit"]
        self.human_grants = bool(rng.random() < p_human)

        self.results = np.zeros(N_CHECKS, dtype=np.float32)
        self.used = np.zeros(N_CHECKS, dtype=bool)
        self.n_checks, self.steps, self.friction = 0, 0, 0.0
        return self._obs(), {}

    def _finish(self, granted, reward, escalated):
        c = self.cfg
        if granted:
            reward += -(c["c_takeover"] + self.lam) if self.is_attacker else c["r_restore"]
        elif not self.is_attacker:
            reward -= c["c_lockout"]
        info = {"requester": self.requester, "attacker": self.is_attacker, "granted": granted,
                "escalated": escalated, "n_checks": self.n_checks, "friction": self.friction}
        return reward, info

    def step(self, action):
        c, a = self.cfg, int(action)
        self.steps += 1
        if not self.action_masks()[a]:                  # invalid action: small penalty, nothing happens
            if self.steps >= c["max_steps"]:
                r, info = self._finish(False, -1.0, False)
                return self._obs(), r, False, True, info
            return self._obs(), -1.0, False, False, {}

        if a < N_CHECKS:                                # run a verification check
            name = CHECKS[a]
            self.used[a] = True
            self.results[a] = 1.0 if self.would_pass[name] else -1.0
            self.n_checks += 1
            cost = 0.0 if self.is_attacker else c["check_cost"][name]
            self.friction += cost
            return self._obs(), -cost, False, False, {}

        if a == ESCALATE:                               # a human makes the call
            r, info = self._finish(self.human_grants, -c["c_escalate"], True)
        else:
            r, info = self._finish(a == GRANT, 0.0, False)
        return self._obs(), r, True, False, info


class Reweight(gym.Wrapper):
    """Oversample attackers during training and reweight rewards so the objective is unchanged (Proposition 3)."""

    def __init__(self, env, p_true, p_train):
        super().__init__(env)
        self.p_train = p_train
        self.w_attacker, self.w_owner = p_true / p_train, (1 - p_true) / (1 - p_train)

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        env = self.env.unwrapped
        if env.cfg.get("sampling_p_attack") is not None:         # the share varies by episode: weight by this one's
            p = env.p_true
            self.w = p / self.p_train if env.is_attacker else (1 - p) / (1 - self.p_train)
        else:
            self.w = self.w_attacker if env.is_attacker else self.w_owner
        return obs, info

    def step(self, action):
        obs, r, terminated, truncated, info = self.env.step(action)
        return obs, r * self.w, terminated, truncated, info
