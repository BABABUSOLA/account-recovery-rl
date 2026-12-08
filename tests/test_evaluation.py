import numpy as np

from recovery_rl.baselines import BayesPolicy, fixed_script, risk_tiers
from recovery_rl.config import default_config
from recovery_rl.evaluation import evaluate, paired, summarize, verdict, wilson
from recovery_rl.reporting import compare_runs, mean_sd
from recovery_rl.worlds import UNMEASURED_WORLDS, perturbed, scale_odds, unmeasured_world, world_label


def test_wilson_interval_contains_the_estimate():
    lo, hi = wilson(5, 100)
    assert lo < 0.05 < hi
    assert all(np.isnan(wilson(0, 0)))


def test_all_policies_face_the_same_requests():
    cfg = default_config()
    a, b = evaluate(fixed_script, cfg, n=300), evaluate(risk_tiers, cfg, n=300)
    assert (a.requester.values == b.requester.values).all()


def test_paired_difference_of_identical_runs_is_zero():
    a = evaluate(fixed_script, default_config(), n=200)
    d, se = paired(a, a, "reward", np.ones(len(a), dtype=bool))
    assert d == 0 and se == 0
    assert verdict(a, a, "reward", np.ones(len(a), dtype=bool), True) == "tie"


def test_exact_planner_beats_fixed_script():
    cfg = default_config()
    planner = summarize(evaluate(BayesPolicy(cfg), cfg, n=1500))
    script = summarize(evaluate(fixed_script, cfg, n=1500))
    assert planner["avg reward"] > script["avg reward"]
    assert planner["takeover rate"] < script["takeover rate"]


def test_compare_runs_and_formatting():
    cfg = default_config()
    a, b = evaluate(BayesPolicy(cfg), cfg, n=400), evaluate(fixed_script, cfg, n=400)
    att = a.attacker.values
    rows = compare_runs([a], [b], [("takeover rate", "granted", att, True)], "a minus b")
    assert rows[0]["metric"] == "takeover rate" and rows[0]["a minus b"].endswith(" pp")
    assert mean_sd([0.1, 0.2]) == "15.0% ± 7.1"


def test_worlds():
    assert abs(scale_odds(0.3, 1.0) - 0.3) < 1e-12 and scale_odds(0.3, 2.0) > 0.3
    cfg = default_config()
    assert perturbed(cfg, "nominal", None) == cfg
    assert perturbed(cfg, "attacker share", 0.4)["p_attack"] == 0.4
    assert perturbed(cfg, "VPN share", 1.0)["p_location_match"]["atk_sim_swap"] == 0.95


def test_unmeasured_worlds_change_one_value():
    cfg = default_config()
    for kind, value in UNMEASURED_WORLDS:
        w = unmeasured_world(cfg, kind, value)
        assert abs(sum(w["legit_mix"].values()) - 1) < 1e-9 and abs(sum(w["attack_mix"].values()) - 1) < 1e-9
        assert world_label(kind, value)
    assert unmeasured_world(cfg, "owner mix", "owner_lost_phone")["legit_mix"]["owner_lost_phone"] == 0.6
    assert unmeasured_world(cfg, "phone on file", 0.5)["p_has_phone"] == 0.5
