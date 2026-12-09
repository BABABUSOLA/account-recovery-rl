from recovery_rl.calibration import parameter_rows
from recovery_rl.config import default_config
from recovery_rl.ppo import cached_ppo
from recovery_rl.robust import RANGE_GROUPS, cached_worst_case, corner_worlds, random_worlds, world_with
from recovery_rl.store import ArtifactStore

MEASURED = {"owners": {"usual location": 0.8, "known device": 0.6, "logins": 900},
            "attackers": {"usual location": 0.1, "known device": 0.05, "logins": 100}}


def test_range_groups_match_the_published_ranges():
    rows = {r["parameter"]: r for r in parameter_rows(MEASURED)}
    for _, cells, lo, hi in RANGE_GROUPS:
        for check, t in cells:
            assert (rows[f"p_pass.{check}.{t}"]["low"], rows[f"p_pass.{check}.{t}"]["high"]) == (lo, hi)


def test_worlds_stay_within_the_ranges():
    cfg = default_config()
    corners = corner_worlds(cfg)
    assert len(corners) == 2 ** len(RANGE_GROUPS)
    for values, w in corners + random_worlds(cfg, 10, seed=0):
        for (_, cells, lo, hi), v in zip(RANGE_GROUPS, values):
            assert lo <= v <= hi and all(w["p_pass"][check][t] == v for check, t in cells)
    assert world_with(cfg, [g[2] for g in RANGE_GROUPS])["p_pass"]["selfie_check"]["atk_deepfake"] == 0.52


def test_worst_case_training_runs_for_both_objectives(tmp_path):
    store = ArtifactStore(tmp_path, "test")
    _, base_meta = cached_ppo(store, "tiny_base", default_config(), 512, 0, n_steps=64, batch_size=64)
    for objective in ("reward", "regret"):
        _, meta = cached_worst_case(store, f"tiny_robust_{objective}", base_meta, default_config(), objective=objective,
                                    rounds=1, steps_per_round=512, n_eval=20, n_val=2)
        assert meta["objective"] == objective and len(meta["log"]) == 2 and meta["best_round"] in (0, 1)
        assert len(meta["adversarial worlds"]) == 2 and "largest validation gap" in meta["log"][0]
