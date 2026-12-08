"""Data-calibrated simulator parameters: every number, its value, and where it comes from.

How the abstract's requester types map onto published measurements:
    atk_breached_data  -> "automated bots" in Doerfler et al. (2019), Table 3
    atk_location_spoof -> "targeted attackers" in Doerfler et al. (2019), Table 3, on a VPN in the victim's region
                          as in the Meta/Instagram incident (2026)
    atk_sim_swap       -> targeted attackers, except the SMS check: SIM-swap success from Lee et al. (2020)
    atk_deepfake       -> targeted attackers, except the selfie check: deepfake success from Li et al. (2022)

How the checks map onto measured challenges:
    email_code     -> "OTP to backup email"                    Doerfler et al. (2019)
    sms_code       -> "Device SMS OTP"                          Doerfler et al. (2019)
    trusted_device -> "Device Prompt"                           Doerfler et al. (2019)
    knowledge_q    -> "Known pre-registered phone number"       Doerfler et al. (2019): the only knowledge-based
                      challenge measured both for owners in account recovery and for all three attacker classes
    selfie_check   -> commercial facial liveness APIs           Li et al. (2022)
    waiting_period -> disabled: no published measurements

Owners' pass rates are Doerfler et al.'s adjusted pass rates in the account-recovery context (owners who attempt
the check); an owner who lost a factor fails the checks that need it, by definition of their type.
Request context comes from the RBA login dataset (Wiefling et al., 2022), measured by rba.measure_context().
"""
from copy import deepcopy

import pandas as pd

from .config import ATTACK, CHECKS, LEGIT

DOERFLER = "Doerfler et al. 2019"
LEE = "Lee et al. 2020"
LI = "Li et al. 2022"
RBA = "Wiefling et al. 2022 (RBA dataset)"
META = "Meta/Instagram incident reports, 2026"
DEFINITION = "definition of the requester type"
NO_DATA = "no published data"
DESIGN = "design choice (abstract)"

TARGETED_TYPES = ["atk_location_spoof", "atk_sim_swap", "atk_deepfake"]
DISABLED_CHECKS = ["waiting_period"]


def _row(key, value, source, where, note="", low=None, high=None):
    return {"parameter": ".".join(key), "key": key, "value": value, "low": low, "high": high,
            "source": source, "where in source": where, "note": note}


def parameter_rows(rba_measured):
    """Every simulator number with its source. `rba_measured` is the output of rba.measure_context()."""
    rows = []

    # ---- owners: adjusted pass rates in account recovery (Doerfler et al. 2019, Table 6)
    owner_checks = {
        "email_code": (0.87, 0.86, 0.88, "Table 6: recovery, adjusted pass rate, OTP to backup email (87% ± 1%)"),
        "sms_code": (0.92, 0.91, 0.93, "Table 6: recovery, adjusted pass rate, device SMS OTP (92%)"),
        "trusted_device": (0.89, 0.88, 0.90, "Table 6: recovery, adjusted pass rate, device prompt (89%)"),
        "knowledge_q": (0.83, 0.82, 0.84, "Table 6: recovery, adjusted pass rate, known pre-registered phone (83% ± 1%)"),
    }
    lost = {"owner_lost_phone": {"sms_code", "trusted_device"}, "owner_lost_email": {"email_code"}}
    for check, (value, low, high, where) in owner_checks.items():
        for t in LEGIT:
            if check in lost.get(t, set()):
                rows.append(_row(("p_pass", check, t), 0.0, DEFINITION, "-", "this owner lost the factor the check needs"))
            else:
                rows.append(_row(("p_pass", check, t), value, DOERFLER, where, "owners who attempt the check", low, high))
    for t in LEGIT:
        rows.append(_row(("p_pass", "selfie_check", t), 0.62, LI,
                         "Table 3: legitimate videos on silence-based liveness APIs (25%, 62%, 62%, 72%, 97%)",
                         "median across 5 vendors", 0.25, 0.97))

    # ---- automated bots = breached-data attacker (Doerfler et al. 2019, Table 3; pass = 1 - prevention rate)
    bots = "atk_breached_data"
    for check, where, high in [("email_code", "Table 3: bots, OTP to backup email, 100% ± 1% prevented", 0.01),
                               ("sms_code", "Table 3: bots, device SMS OTP, 100% ± 1% prevented", 0.01),
                               ("trusted_device", "Table 3: bots, device prompt, 100% ± 1% prevented", 0.01),
                               ("knowledge_q", "Table 3: bots, known pre-registered phone, 100% ± 16% prevented", 0.16)]:
        rows.append(_row(("p_pass", check, bots), 0.0, DOERFLER, where, "pass = 1 - prevention rate", 0.0, high))

    # ---- targeted attackers = location-spoof, SIM-swap and deepfake attackers (Table 3)
    targeted = {
        "sms_code": (0.24, 0.18, 0.30, DOERFLER, "Table 3: targeted, device SMS OTP, 76% ± 6% prevented",
                     "pass = 1 - prevention rate"),
        "trusted_device": (0.10, 0.01, 0.19, DOERFLER, "Table 3: targeted, device prompt, 90% ± 9% prevented",
                           "pass = 1 - prevention rate"),
        "knowledge_q": (0.50, 0.30, 0.70, DOERFLER, "Table 3: targeted, known pre-registered phone, 50% ± 20% prevented",
                        "pass = 1 - prevention rate"),
        "email_code": (0.08, 0.05, 0.11, DOERFLER, "Table 3: phishing, OTP to backup email, 92% ± 3% prevented",
                       "targeted sample too small; phishing value used because targeted attacks were mostly "
                       "spear phishing (Section 3.1.3)"),
    }
    for t in TARGETED_TYPES:
        for check, (value, low, high, source, where, note) in targeted.items():
            if t == "atk_sim_swap" and check == "sms_code":
                rows.append(_row(("p_pass", check, t), 0.78, LEE, "39 of 50 SIM-swap attempts succeeded",
                                 "after a successful swap the SMS code reaches the attacker; Wilson 95% CI", 0.65, 0.87))
            else:
                rows.append(_row(("p_pass", check, t), value, source, where, note, low, high))

    # ---- selfie check for attackers (Li et al. 2022)
    for t in ATTACK:
        if t == "atk_deepfake":
            rows.append(_row(("p_pass", "selfie_check", t), 0.83, LI,
                             "Table 8: deepfake attack success on global liveness APIs (52%, 82%, 84%, 90%)",
                             "median across 4 APIs", 0.52, 0.90))
        else:
            rows.append(_row(("p_pass", "selfie_check", t), 0.02, LI,
                             "Table 11: replayed-media presentation attacks, 0%-4.9% overall evasion",
                             "attackers without a deepfake; mean of 4 measurements", 0.0, 0.05))

    # ---- request context (RBA login dataset, measured in the notebook's Section 2)
    owners, attackers = rba_measured["owners"], rba_measured["attackers"]
    for t in LEGIT:
        if t == "owner_traveling":
            rows.append(_row(("p_location_match", t), 0.0, DEFINITION, "-", "traveling means away from the usual location"))
        else:
            rows.append(_row(("p_location_match", t), owners["usual location"], RBA,
                             "ordinary logins to accounts with earlier logins: share from a previously used country",
                             "measured in the notebook, Section 2"))
        rows.append(_row(("p_known_device", t), owners["known device"], RBA,
                         "ordinary logins: share from a previously used user-agent string", "measured in the notebook"))
    for t in ATTACK:
        if t == "atk_location_spoof":
            rows.append(_row(("p_location_match", t), 1.0, META,
                             "attackers used VPNs to appear in the target's region", "by definition of this attacker"))
        else:
            rows.append(_row(("p_location_match", t), attackers["usual location"], RBA,
                             "attack-IP logins: share from a country the account used before", "measured in the notebook"))
        rows.append(_row(("p_known_device", t), attackers["known device"], RBA,
                         "attack-IP logins: share from a user-agent string the account used before",
                         "measured in the notebook"))
    share = attackers["logins"] / (attackers["logins"] + owners["logins"])
    rows.append(_row(("p_attack",), share, RBA, "share of logins (to accounts with earlier logins) from attack IPs",
                     "logins, not recovery requests"))

    # ---- quantities without published data, and design choices
    for t in LEGIT:
        rows.append(_row(("legit_mix", t), 1 / 3, NO_DATA, "-", "why owners need recovery is not published; equal shares"))
    for t in ATTACK:
        rows.append(_row(("attack_mix", t), 0.25, NO_DATA, "-", "which attackers try recovery is not published; equal shares"))
    rows.append(_row(("p_has_phone",), 1.0, NO_DATA, "-", "every account has a phone on file; the owner type decides access"))
    rows.append(_row(("p_has_trusted_device",), 1.0, NO_DATA, "-",
                     "every account has a logged-in device; the owner type decides access"))
    rows.append(_row(("p_human_grant_legit",), 0.938, DOERFLER,
                     "Table 7: account recovery, users who failed a challenge but regained access within one week",
                     "the slower, assisted path"))
    rows.append(_row(("p_human_grant_attack",), 0.78, LEE,
                     "carrier customer-service representatives approved 39 of 50 impersonation requests",
                     "a human reviewer fooled by an impersonator; Wilson 95% CI", 0.65, 0.87))
    for key in [("r_restore",), ("c_takeover",), ("c_lockout",), ("c_escalate",)]:
        rows.append(_row(key, None, DESIGN, "reward definition", "operator preference; RQ2 varies the price of a takeover"))
    for k in CHECKS:
        if k not in DISABLED_CHECKS:               # disabled checks are never offered, so they have no rows
            rows.append(_row(("check_cost", k), None, DESIGN, "friction costs", "owner effort in reward units"))
    return rows


def _set(cfg, key, value):
    d = cfg
    for k in key[:-1]:
        d = d[k]
    d[key[-1]] = value


def _get(cfg, key):
    d = cfg
    for k in key:
        d = d[k]
    return d


def data_config(base, rba_measured):
    """Copy of `base` with every number that has a published source replaced by it; waiting period disabled."""
    cfg = deepcopy(base)
    for r in parameter_rows(rba_measured):
        if r["value"] is not None:
            _set(cfg, r["key"], r["value"])
    for check in DISABLED_CHECKS:                  # never offered; zeroed so no placeholder value is left behind
        for t in LEGIT + ATTACK:
            cfg["p_pass"][check][t] = 0.0
    cfg["disabled_checks"] = list(DISABLED_CHECKS)
    return cfg


def sources_table(cfg, rba_measured):
    """One row per simulator number: its value in `cfg`, published range, source, and where in the source."""
    rows = [{"parameter": r["parameter"], "value": _get(cfg, r["key"]),
             "range": "" if r["low"] is None else f"{r['low']:.2f} to {r['high']:.2f}",
             "source": r["source"], "where in source": r["where in source"], "note": r["note"]}
            for r in parameter_rows(rba_measured)]
    return pd.DataFrame(rows).set_index("parameter")


def source_kind(source):
    """Group a source into: published measurement, definition, no published data, or design choice."""
    return source if source in (DEFINITION, NO_DATA, DESIGN) else "published measurement"
