import numpy as np

from recovery_rl.baselines import BayesPolicy
from recovery_rl.config import ATTACK, CHECKS, default_config
from recovery_rl.env import RecoveryEnv
from recovery_rl.misspec import SkillAwarePlanner, marginal_config, shift_odds, skill_levels


def test_skill_levels_and_odds():
    levels = skill_levels((0.5, 4.0), 9)
    assert len(levels) == 9 and 0.5 < levels[0] < levels[-1] < 4.0
    assert abs(float(shift_odds(0.5, 3.0)) - 0.75) < 1e-12 and float(shift_odds(0.0, 3.0)) == 0.0


def test_degenerate_skill_matches_the_plain_planner():
    cfg = default_config()
    cfg["attacker_skill_range"] = (1.0, 1.0)
    marg = marginal_config(cfg)
    assert all(abs(marg["p_pass"][k][t] - cfg["p_pass"][k][t]) < 1e-12 for k in CHECKS for t in ATTACK)
    aware, plain = SkillAwarePlanner(cfg, k=3), BayesPolicy(marg, depth=None)
    assert len(aware.prior) == 3 + 4 * 3 and abs(aware.prior.sum() - plain.prior.sum()) < 1e-12
    env = RecoveryEnv(default_config())
    for s in range(30):
        obs, _ = env.reset(seed=s)
        mask = env.action_masks()
        assert aware(obs, mask) == plain(obs, mask)


def test_skill_aware_planner_runs_in_a_skill_world():
    cfg = default_config()
    cfg["attacker_skill_range"] = (0.5, 4.0)
    planner = SkillAwarePlanner(cfg, k=5)
    env = RecoveryEnv(cfg)
    obs, _ = env.reset(seed=0)
    assert env.action_masks()[planner(obs, env.action_masks())]
    assert np.all(planner.p[0] >= 0) and np.all(planner.p[0] <= 1)
