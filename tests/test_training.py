"""Tiny training runs: they check that training, saving, and loading work, not that the policies are good."""
import numpy as np

from recovery_rl.adversarial import attacker_success, cached_adversarial
from recovery_rl.config import default_config
from recovery_rl.dqn import cached_dqn, dqn_policy
from recovery_rl.env import RecoveryEnv
from recovery_rl.ppo import cached_ppo, ppo_policy
from recovery_rl.store import ArtifactStore

TINY_PPO = dict(n_steps=64, batch_size=64)


def _actions(policy, n=30):
    env, out = RecoveryEnv(default_config()), []
    for s in range(n):
        obs, _ = env.reset(seed=s)
        mask = env.action_masks()
        a = policy(obs, mask)
        assert mask[a]
        out.append(a)
    return out


def test_ppo_is_trained_once_then_loaded(tmp_path):
    store = ArtifactStore(tmp_path, "test")
    model, meta = cached_ppo(store, "tiny", default_config(), 1024, 0, eval_every=512, **TINY_PPO)
    again, meta2 = cached_ppo(store, "tiny", default_config(), 1024, 0, eval_every=512, **TINY_PPO)
    assert meta2["key"] == meta["key"] and len(meta2["curve"]) == len(meta["curve"]) > 0
    assert _actions(ppo_policy(model)) == _actions(ppo_policy(again))


def test_capped_ppo_records_lambda(tmp_path):
    cfg = default_config()
    cfg["c_takeover"] = 0.0
    _, meta = cached_ppo(ArtifactStore(tmp_path, "test"), "tiny_cap", cfg, 2560, 0, cap=0.05, **TINY_PPO)
    assert meta["lam_history"] and meta["lam"] >= 0


def test_double_dqn_is_trained_once_then_loaded(tmp_path):
    store = ArtifactStore(tmp_path, "test")
    kw = dict(learning_starts=200, buffer_size=2000, batch=32)
    net, meta = cached_dqn(store, "tiny_dqn", default_config(), 800, 0, **kw)
    net2, meta2 = cached_dqn(store, "tiny_dqn", default_config(), 800, 0, **kw)
    assert meta2["key"] == meta["key"]
    assert _actions(dqn_policy(net)) == _actions(dqn_policy(net2))


def test_fictitious_play_runs(tmp_path):
    store = ArtifactStore(tmp_path, "test")
    _, base_meta = cached_ppo(store, "tiny_base", default_config(), 512, 0, **TINY_PPO)
    model, meta = cached_adversarial(store, "tiny_adv", base_meta, default_config(), rounds=1, steps_per_round=512,
                                     n_eval=100)
    assert len(meta["log"]) == 2 and meta["best_round"] in (0, 1)
    rates = attacker_success(ppo_policy(model), default_config(), n=100)
    assert np.all((rates >= 0) & (rates <= 1))


def test_share_aware_ppo_trains(tmp_path):
    cfg = default_config()
    cfg["p_attack_range"], cfg["observe_attack_share"] = (0.02, 0.5), True
    model, meta = cached_ppo(ArtifactStore(tmp_path, "test"), "tiny_share", cfg, 1024, 0, **TINY_PPO)
    env = RecoveryEnv({**cfg, "p_attack_range": None, "p_attack": 0.4})
    obs, _ = env.reset(seed=0)
    assert obs.shape == (12,) and env.action_masks()[ppo_policy(model)(obs, env.action_masks())]
