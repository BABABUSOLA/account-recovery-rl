import pickle

from recovery_rl.config import default_config
from recovery_rl.env import RecoveryEnv
from recovery_rl.store import ArtifactStore
from recovery_rl.triple_q import cached_triple_q, train_triple_q


def _capped():
    cfg = default_config()
    cfg["c_takeover"] = 0.0
    return cfg


def test_triple_q_trains_and_acts_validly():
    policy, meta = train_triple_q(_capped(), cap=0.1, episodes=3000, seed=0, frame=500)
    assert len(meta["z_history"]) == 6 and meta["states"] > 0 and meta["final_z"] >= 0
    env = RecoveryEnv(default_config())
    for s in range(50):
        obs, _ = env.reset(seed=s)
        mask = env.action_masks()
        assert mask[policy(obs, mask)]
    pickle.loads(pickle.dumps(policy))


def test_triple_q_is_trained_once_then_loaded(tmp_path):
    store = ArtifactStore(tmp_path, "test")
    _, first = cached_triple_q(store, "tq", _capped(), 0.1, 1000, 0, frame=500)
    _, again = cached_triple_q(store, "tq", _capped(), 0.1, 1000, 0, frame=500)
    assert first["key"] == again["key"] and first["final_z"] == again["final_z"]
