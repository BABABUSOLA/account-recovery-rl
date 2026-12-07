import pandas as pd

from recovery_rl import rba
from recovery_rl.config import default_config


def test_measure_context_on_a_tiny_log():
    logins = pd.DataFrame({
        "User ID": [1, 1, 1, 2, 2],
        "Country": ["NO", "NO", "US", "DE", "DE"],
        "User Agent String": ["a", "a", "b", "c", "d"],
        "Is Attack IP": [False, False, True, False, False],
    })
    m = rba.measure_context(logins)
    assert m["rows with history"] == 3
    assert m["owners"]["usual location"] == 1.0 and m["owners"]["known device"] == 0.5
    assert m["attackers"]["usual location"] == 0.0 and m["attackers"]["logins"] == 1


def test_calibration_matches_the_target_average():
    cfg = default_config()
    measured = {"owners": {"usual location": 0.8, "known device": 0.5},
                "attackers": {"usual location": 0.2, "known device": 0.05}}
    rba_cfg, table = rba.calibrated_config(cfg, measured)
    assert (table["calibrated simulator rate"] - table["RBA data rate"]).abs().max() < 1e-6
    assert rba_cfg["p_pass"] == cfg["p_pass"]               # only the context rates change
