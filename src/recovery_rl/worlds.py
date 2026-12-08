"""Perturbed worlds for the sensitivity analysis (Section 11) and the VPN experiments (Section 10)."""
from copy import deepcopy

from .config import ATTACK, CHECKS, LEGIT

GROUPED_WORLDS = [("nominal", None),
                  ("attacker strength", 0.5), ("attacker strength", 2), ("attacker strength", 4),
                  ("owner reliability", 0.5), ("owner reliability", 2),
                  ("attacker share", 0.10), ("attacker share", 0.40),
                  ("VPN share", 0.5), ("VPN share", 1.0)]


# The values no study has measured (calibration.py uses neutral choices for them). Each world changes one of them.
UNMEASURED_WORLDS = ([("owner mix", t) for t in LEGIT] + [("attacker mix", t) for t in ATTACK]
                     + [("phone on file", 0.8), ("phone on file", 0.5), ("device on file", 0.6), ("device on file", 0.3)])


def unmeasured_world(cfg, kind, value):
    """A copy of cfg with one unmeasured value changed: one owner (60%) or attacker (55%) type dominating the mix,
    or fewer accounts with a phone or a logged-in device on file."""
    w = deepcopy(cfg)
    if kind == "owner mix":
        w["legit_mix"] = {t: (0.6 if t == value else 0.2) for t in LEGIT}
    elif kind == "attacker mix":
        w["attack_mix"] = {t: (0.55 if t == value else 0.15) for t in ATTACK}
    elif kind == "phone on file":
        w["p_has_phone"] = value
    elif kind == "device on file":
        w["p_has_trusted_device"] = value
    else:
        raise ValueError(f"unknown unmeasured value: {kind}")
    return w


def world_label(kind, value):
    if isinstance(value, str):
        return f"{kind}: mostly {value.replace('owner_', '').replace('atk_', '').replace('_', ' ')}"
    return f"{kind} {value:.0%}"


def scale_odds(p, f):
    """Multiply the odds p / (1 - p) by f."""
    return f * p / (1 - p + f * p)


def vpn_world(cfg, v):
    """Every attacker uses a VPN with probability v (the same as this location probability, Proposition 2)."""
    w = deepcopy(cfg)
    for t in ATTACK:
        w["p_location_match"][t] = 0.95 * v + (1 - v) * cfg["p_location_match"][t]
    return w


def perturbed(cfg, kind, value):
    """A copy of cfg with one group of parameters changed ('nominal' or value None returns an unchanged copy)."""
    w = deepcopy(cfg)
    if value is None or kind == "nominal":
        return w
    if kind == "attacker strength":
        for k in CHECKS:
            for t in ATTACK:
                w["p_pass"][k][t] = scale_odds(w["p_pass"][k][t], value)
    elif kind == "owner reliability":
        for k in CHECKS:
            for t in LEGIT:
                w["p_pass"][k][t] = scale_odds(w["p_pass"][k][t], value)
    elif kind == "attacker share":
        w["p_attack"] = value
    elif kind == "VPN share":
        w = vpn_world(cfg, value)
    else:
        raise ValueError(f"unknown perturbation: {kind}")
    return w
