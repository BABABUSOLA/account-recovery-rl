"""Masked PPO and PPO-Lagrangian (takeover-rate cap) training."""
from copy import deepcopy

import numpy as np
from sb3_contrib import MaskablePPO
from sb3_contrib.common.wrappers import ActionMasker
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from .env import RecoveryEnv, Reweight
from .evaluation import evaluate, summarize
from .store import code_hash


def make_env(cfg, oversample=True, p_train=0.5):
    """One training environment. With oversampling, attackers make up p_train of requests and rewards are reweighted."""
    if oversample:
        train_cfg = deepcopy(cfg)
        if cfg.get("p_attack_range") is not None:
            train_cfg["sampling_p_attack"] = p_train     # sample at p_train; the share shown still varies by episode
        else:
            train_cfg["p_attack"] = p_train
        env = Reweight(RecoveryEnv(train_cfg), cfg["p_attack"], p_train)
    else:
        env = RecoveryEnv(cfg)
    return ActionMasker(Monitor(env), lambda e: e.unwrapped.action_masks())


def make_vec(cfg, n_envs=8, oversample=True, p_train=0.5):
    return DummyVecEnv([lambda: make_env(cfg, oversample, p_train) for _ in range(n_envs)])


def make_train_vec(cfg, n_envs=8, oversample=True, p_train=0.5, normalize_reward=True):
    """Training environments. Rewards are divided by a running estimate of their spread (VecNormalize), which keeps
    PPO from collapsing early into a trivial policy such as granting everyone. Observations are not normalized, and
    evaluation always uses the raw rewards."""
    venv = make_vec(cfg, n_envs=n_envs, oversample=oversample, p_train=p_train)
    return VecNormalize(venv, norm_obs=False, norm_reward=True, gamma=1.0) if normalize_reward else venv


def make_train_vec_multi(cfgs, p_train=0.5, normalize_reward=True, n_envs=8):
    """Training environments where copy k uses cfgs[k % len(cfgs)], so one model trains on several worlds at once."""
    venv = DummyVecEnv([lambda c=cfgs[k % len(cfgs)]: make_env(c, True, p_train) for k in range(n_envs)])
    return VecNormalize(venv, norm_obs=False, norm_reward=True, gamma=1.0) if normalize_reward else venv


def ppo_policy(model):
    """Greedy policy of a trained model, as a function (obs, mask) -> action."""
    return lambda obs, mask: int(model.predict(obs, action_masks=mask, deterministic=True)[0])


class TrainingCallback(BaseCallback):
    """Records a learning curve and, in capped runs, updates the Lagrange multiplier lambda (Section 8).

    lambda reacts to the takeover rate of the GREEDY policy, the one that is reported, measured every few rollouts
    on a probe of requests with an even attacker mix, and it aims at cap_margin x cap to leave room for noise.
    The update is multiplicative: lambda grows when the rate is above the target and shrinks when it is below, by at
    most a factor exp(lam_step) per update; that bound shrinks linearly to 20% of itself over training, so lambda
    settles instead of oscillating. An additive update overshot to lambda > 10,000 with the published numbers
    and then could not come back down within the training budget.
    """

    def __init__(self, eval_cfg=None, eval_every=None, cap=None, cap_cfg=None, lam0=100.0, lam_step=0.5,
                 probe_every=5, probe_n=800, cap_margin=0.8, total_steps=None):
        super().__init__()
        self.eval_cfg, self.eval_every, self.next_eval = eval_cfg, eval_every, eval_every
        self.cap, self.cap_cfg, self.lam, self.lam_step = cap, cap_cfg, lam0, lam_step
        self.probe_every, self.probe_n, self.rollouts, self.cap_margin = probe_every, probe_n, 0, cap_margin
        self.total_steps = total_steps
        self.curve, self.lam_history = [], []

    def _set_lam(self):
        venv = self.training_env
        while not hasattr(venv, "envs"):               # unwrap VecNormalize
            venv = venv.venv
        for e in venv.envs:
            e.unwrapped.lam = self.lam

    def _on_training_start(self):
        if self.cap is not None:
            self._set_lam()

    def _on_step(self):
        if self.eval_every and self.num_timesteps >= self.next_eval:
            s = summarize(evaluate(ppo_policy(self.model), self.eval_cfg, n=2000, seed=50_000))
            self.curve.append((self.num_timesteps, s["avg reward"]))
            self.next_eval += self.eval_every
        return True

    def _on_rollout_end(self):
        if self.cap is None:
            return
        self.rollouts += 1
        if self.rollouts % self.probe_every:
            return
        probe = deepcopy(self.cap_cfg)
        probe["p_attack"] = 0.5                  # more attackers per probe, so a less noisy estimate
        df = evaluate(ppo_policy(self.model), probe, n=self.probe_n, seed=70_000 + 1000 * (self.rollouts % 7))
        rate = df[df.attacker].granted.mean()
        target = self.cap_margin * self.cap
        progress = self.num_timesteps / self.total_steps if self.total_steps else 0.0
        bound = self.lam_step * max(0.2, 1.0 - progress)
        step = float(np.clip((rate - target) / target, -bound, bound))
        self.lam = float(np.clip(self.lam * np.exp(step), 1.0, 1e5))
        self.lam_history.append((self.num_timesteps, self.lam, rate))
        self._set_lam()


def train_ppo(train_cfg, total_steps, seed, eval_cfg=None, eval_every=None, cap=None, oversample=True,
              n_steps=256, batch_size=256, p_train=0.5, cap_margin=0.8, lam_step=0.5, normalize_reward=True,
              learning_rate=3e-4, ent_coef=0.01, n_envs=8):
    """Train masked PPO; with `cap`, PPO-Lagrangian (set train_cfg['c_takeover'] = 0 so lambda is the only price)."""
    env = make_train_vec(train_cfg, n_envs=n_envs, oversample=oversample, p_train=p_train,
                         normalize_reward=normalize_reward)
    model = MaskablePPO("MlpPolicy", env, gamma=1.0, n_steps=n_steps, batch_size=batch_size,
                        learning_rate=learning_rate, ent_coef=ent_coef, seed=seed, verbose=0)
    cb = TrainingCallback(eval_cfg=eval_cfg or train_cfg, eval_every=eval_every, cap=cap, cap_cfg=train_cfg,
                          lam0=100.0, lam_step=lam_step, cap_margin=cap_margin, total_steps=total_steps)
    model.learn(total_steps, callback=cb)
    return model, cb


def callback_meta(cb):
    """The parts of a TrainingCallback worth keeping, as JSON-friendly data."""
    return {"curve": [[int(s), float(r)] for s, r in cb.curve], "lam": float(cb.lam),
            "lam_history": [[int(s), float(l), float(r)] for s, l, r in cb.lam_history]}


def cached_ppo(store, name, train_cfg, total_steps, seed, **train_kwargs):
    """train_ppo() once; later calls with the same settings and code load the stored model. Returns (model, meta)."""
    params = {"algo": "maskable_ppo", "cfg": train_cfg, "steps": total_steps, "seed": seed, "kwargs": train_kwargs,
              "code": code_hash("config", "env", "ppo")}

    def train():
        model, cb = train_ppo(train_cfg, total_steps, seed, **train_kwargs)
        return model, callback_meta(cb)

    return store.ppo(name, params, train)
