"""Double DQN with invalid-action masking, the second algorithm for RQ1."""
from copy import deepcopy

import numpy as np
import torch

from .config import N_ACTIONS
from .env import RecoveryEnv, Reweight
from .store import code_hash


class QNet(torch.nn.Module):
    def __init__(self, n_obs, n_actions, hidden=64):
        super().__init__()
        self.net = torch.nn.Sequential(torch.nn.Linear(n_obs, hidden), torch.nn.ReLU(),
                                       torch.nn.Linear(hidden, hidden), torch.nn.ReLU(),
                                       torch.nn.Linear(hidden, n_actions))

    def forward(self, x):
        return self.net(x)


def masked_argmax(q, mask):
    """Best action among the valid ones (q and mask are tensors of shape [batch, actions])."""
    return q.masked_fill(~mask, -1e9).argmax(dim=1)


def train_double_dqn(train_cfg, total_steps, seed, p_train=0.5, n_envs=8, lr=5e-4, batch=256, gamma=1.0,
                     buffer_size=100_000, learning_starts=5_000, target_every=2_000, eps_end=0.05, eps_frac=0.3,
                     reward_scale=0.1):
    """Double DQN on the same oversampled, reweighted environment as PPO. Returns the trained Q-network."""
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    envs = []
    for _ in range(n_envs):
        tcfg = deepcopy(train_cfg)
        tcfg["p_attack"] = p_train
        envs.append(Reweight(RecoveryEnv(tcfg), train_cfg["p_attack"], p_train))
    n_obs = envs[0].observation_space.shape[0]
    q, q_target = QNet(n_obs, N_ACTIONS), QNet(n_obs, N_ACTIONS)
    q_target.load_state_dict(q.state_dict())
    opt = torch.optim.Adam(q.parameters(), lr=lr)
    S = np.zeros((buffer_size, n_obs), np.float32)
    S2 = np.zeros((buffer_size, n_obs), np.float32)
    A = np.zeros(buffer_size, np.int64)
    R = np.zeros(buffer_size, np.float32)
    D = np.zeros(buffer_size, np.float32)
    M2 = np.zeros((buffer_size, N_ACTIONS), bool)
    ptr = size = steps = 0
    obs = np.stack([e.reset(seed=int(seed * 1000 + k))[0] for k, e in enumerate(envs)])
    while steps < total_steps:
        eps = max(eps_end, 1.0 - (1.0 - eps_end) * steps / (eps_frac * total_steps))
        masks = np.stack([e.unwrapped.action_masks() for e in envs]).astype(bool)
        with torch.no_grad():
            greedy = masked_argmax(q(torch.as_tensor(obs)), torch.as_tensor(masks)).numpy()
        for k, e in enumerate(envs):
            a = int(rng.choice(np.flatnonzero(masks[k]))) if rng.random() < eps else int(greedy[k])
            o2, r, terminated, truncated, _ = e.step(a)
            S[ptr], A[ptr], R[ptr], D[ptr] = obs[k], a, r * reward_scale, float(terminated or truncated)
            S2[ptr], M2[ptr] = o2, np.asarray(e.unwrapped.action_masks(), dtype=bool)   # next state's mask, before reset
            ptr, size = (ptr + 1) % buffer_size, min(size + 1, buffer_size)
            if terminated or truncated:
                o2, _ = e.reset(seed=int(rng.integers(1 << 30)))
            obs[k] = o2
        steps += n_envs
        if size >= learning_starts:
            idx = rng.integers(0, size, batch)
            s, a_t, r_t = torch.as_tensor(S[idx]), torch.as_tensor(A[idx]), torch.as_tensor(R[idx])
            s2, d_t, m2 = torch.as_tensor(S2[idx]), torch.as_tensor(D[idx]), torch.as_tensor(M2[idx])
            with torch.no_grad():
                a2 = masked_argmax(q(s2), m2)                                     # online network picks
                q2 = q_target(s2).gather(1, a2.unsqueeze(1)).squeeze(1)           # target network evaluates
                y = r_t + gamma * (1.0 - d_t) * q2
            q_sa = q(s).gather(1, a_t.unsqueeze(1)).squeeze(1)
            loss = torch.nn.functional.smooth_l1_loss(q_sa, y)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(q.parameters(), 10.0)
            opt.step()
        if steps % target_every < n_envs:
            q_target.load_state_dict(q.state_dict())
    q.eval()
    return q


def dqn_policy(qnet):
    """Greedy policy of a trained Q-network, as a function (obs, mask) -> action."""
    def act(obs, mask):
        with torch.no_grad():
            qv = qnet(torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0))
        return int(masked_argmax(qv, torch.as_tensor(np.asarray(mask, dtype=bool)).unsqueeze(0))[0])
    return act


def cached_dqn(store, name, train_cfg, total_steps, seed, **train_kwargs):
    """train_double_dqn() once; later calls with the same settings and code load it. Returns (qnet, meta)."""
    params = {"algo": "double_dqn", "cfg": train_cfg, "steps": total_steps, "seed": seed, "kwargs": train_kwargs,
              "code": code_hash("config", "env", "dqn")}
    n_obs = RecoveryEnv(train_cfg).observation_space.shape[0]
    return store.torch_model(name, params,
                             train=lambda: (train_double_dqn(train_cfg, total_steps, seed, **train_kwargs), {}),
                             build=lambda: QNet(n_obs, N_ACTIONS))
