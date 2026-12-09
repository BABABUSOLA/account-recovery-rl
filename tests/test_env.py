import numpy as np
from stable_baselines3.common.env_checker import check_env

from recovery_rl.config import IDX, N_CHECKS, default_config
from recovery_rl.env import RecoveryEnv, Reweight


def test_passes_gymnasium_checker():
    check_env(RecoveryEnv(default_config()))


def test_same_seed_gives_same_requester_and_outcomes():
    a, b = RecoveryEnv(default_config()), RecoveryEnv(default_config())
    for s in range(100):
        a.reset(seed=s)
        b.reset(seed=s)
        assert a.requester == b.requester and a.would_pass == b.would_pass


def test_masked_episodes_end_after_at_most_all_checks_plus_a_decision():
    env, rng = RecoveryEnv(default_config()), np.random.default_rng(0)
    for s in range(300):
        env.reset(seed=s)
        done, steps, info = False, 0, {}
        while not done:
            _, _, terminated, truncated, info = env.step(int(rng.choice(np.flatnonzero(env.action_masks()))))
            done, steps = terminated or truncated, steps + 1
        assert steps <= N_CHECKS + 1 and "granted" in info


def test_sms_is_masked_without_a_phone_on_file():
    cfg = default_config()
    cfg["p_has_phone"] = 0.0
    env = RecoveryEnv(cfg)
    env.reset(seed=1)
    assert not env.action_masks()[IDX["sms_code"]]


def test_reweighting_keeps_the_objective():
    w = Reweight(RecoveryEnv(default_config()), p_true=0.25, p_train=0.5)
    assert abs(w.w_attacker - 0.5) < 1e-12 and abs(w.w_owner - 1.5) < 1e-12


def test_attacker_skill_changes_attackers_only():
    skilled = default_config()
    skilled["attacker_skill_range"] = (4.0, 4.0)
    a, b = RecoveryEnv(default_config()), RecoveryEnv(skilled)
    base_passes = skilled_passes = 0
    for s in range(500):
        a.reset(seed=s)
        b.reset(seed=s)
        if a.is_attacker:
            base_passes += sum(a.would_pass.values())
            skilled_passes += sum(b.would_pass.values())
        else:
            assert a.would_pass == b.would_pass
    assert skilled_passes > base_passes


def test_attack_share_observation_and_per_episode_share():
    cfg = default_config()
    cfg["p_attack_range"], cfg["observe_attack_share"] = (0.02, 0.5), True
    env = RecoveryEnv(cfg)
    check_env(env)
    shares = []
    for s in range(200):
        obs, _ = env.reset(seed=s)
        assert obs.shape == (12,) and abs(obs[-1] - min(1.0, max(-1.0, np.log10(env.p_true) + 1))) < 1e-6
        shares.append(env.p_true)
    assert 0.02 <= min(shares) < 0.05 and 0.3 < max(shares) <= 0.5


def test_share_is_unchanged_for_existing_configs():
    a = RecoveryEnv(default_config())
    obs, _ = a.reset(seed=3)
    assert obs.shape == (11,) and a.p_true == default_config()["p_attack"]


def test_oversampling_weights_follow_each_episodes_share():
    cfg = default_config()
    cfg["p_attack_range"], cfg["observe_attack_share"], cfg["sampling_p_attack"] = (0.02, 0.5), True, 0.5
    w = Reweight(RecoveryEnv(cfg), p_true=0.25, p_train=0.5)
    attackers = 0
    for s in range(400):
        w.reset(seed=s)
        e = w.unwrapped
        expected = e.p_true / 0.5 if e.is_attacker else (1 - e.p_true) / 0.5
        assert abs(w.w - expected) < 1e-12
        attackers += e.is_attacker
    assert 150 < attackers < 250            # requesters are sampled at the training share, 0.5
