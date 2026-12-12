import numpy as np

from recovery_rl.config import ACTIONS, ATTACK, default_config
from recovery_rl.flexible import LABELS, STRATEGIES, cached_flexible, strategy_success, strategy_world
from recovery_rl.ppo import cached_ppo
from recovery_rl.store import ArtifactStore

GRANT, DENY = ACTIONS.index("grant"), ACTIONS.index("deny")


def test_strategy_world_mixes_location_exactly():
    cfg = default_config()
    weights = np.zeros(len(STRATEGIES))
    weights[STRATEGIES.index(("atk_deepfake", "vpn"))] = 1.0
    weights[STRATEGIES.index(("atk_deepfake", "abroad"))] = 3.0
    w = strategy_world(cfg, weights)
    assert w["attack_mix"]["atk_deepfake"] == 1.0
    assert all(w["attack_mix"][t] == 0.0 for t in ATTACK if t != "atk_deepfake")
    assert abs(w["p_location_match"]["atk_deepfake"] - 0.25 * cfg["p_location_match"]["atk_deepfake"]) < 1e-12


def test_strategy_success_bounds():
    cfg = default_config()
    always_grant = strategy_success(lambda obs, mask: GRANT, cfg, n=200)
    always_deny = strategy_success(lambda obs, mask: DENY, cfg, n=200)
    assert list(always_grant.index) == LABELS
    assert (always_grant == 1.0).all() and (always_deny == 0.0).all()


def test_flexible_play_runs(tmp_path):
    store = ArtifactStore(tmp_path, "test")
    _, base_meta = cached_ppo(store, "tiny_base", default_config(), 512, 0, n_steps=64, batch_size=64)
    _, meta = cached_flexible(store, "tiny_flex", base_meta, default_config(), rounds=1, steps_per_round=512,
                              n_eval=80)
    assert len(meta["log"]) == 2 and meta["best_round"] in (0, 1) and len(meta["attacker mixes"]) == 1
