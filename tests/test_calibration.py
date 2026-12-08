from recovery_rl.baselines import BayesPolicy, fixed_script
from recovery_rl.calibration import DESIGN, DISABLED_CHECKS, data_config, parameter_rows, sources_table
from recovery_rl.config import CHECKS, IDX, TYPES, default_config
from recovery_rl.env import RecoveryEnv
from recovery_rl.evaluation import evaluate, summarize

MEASURED = {"owners": {"usual location": 0.8, "known device": 0.6, "logins": 900},
            "attackers": {"usual location": 0.1, "known device": 0.05, "logins": 100}}


def test_every_pass_rate_has_a_source_and_is_a_probability():
    cfg = data_config(default_config(), MEASURED)
    listed = {r["parameter"] for r in parameter_rows(MEASURED)}
    for k in CHECKS:
        for t in TYPES:
            assert 0.0 <= cfg["p_pass"][k][t] <= 1.0
            if k in DISABLED_CHECKS:
                assert f"p_pass.{k}.{t}" not in listed and cfg["p_pass"][k][t] == 0.0
            else:
                assert f"p_pass.{k}.{t}" in listed
    assert abs(cfg["p_attack"] - 0.1) < 1e-12
    assert cfg["p_pass"]["sms_code"]["atk_sim_swap"] == 0.78


def test_waiting_period_is_disabled():
    env = RecoveryEnv(data_config(default_config(), MEASURED))
    env.reset(seed=0)
    assert not env.action_masks()[IDX["waiting_period"]]


def test_policies_run_in_the_calibrated_world():
    cfg = data_config(default_config(), MEASURED)
    planner = summarize(evaluate(BayesPolicy(cfg), cfg, n=300))
    script = summarize(evaluate(fixed_script, cfg, n=300))
    assert 0.0 <= planner["takeover rate"] <= 1.0 and planner["avg reward"] >= script["avg reward"] - 1.0


def test_sources_table_lists_every_number():
    cfg = data_config(default_config(), MEASURED)
    table = sources_table(cfg, MEASURED)
    assert table.loc["p_pass.sms_code.atk_sim_swap", "source"] == "Lee et al. 2020"
    assert table.loc["c_takeover", "value"] == 100.0 and table.loc["c_takeover", "source"] == DESIGN
