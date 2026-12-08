"""Requester types, verification checks, actions, and the template configuration.

default_config() holds placeholder probabilities plus the abstract's rewards and friction costs. The notebook never
uses the placeholder probabilities directly: calibration.data_config() replaces every number that has a published
source (see calibration.py and REFERENCES.md). Rewards and friction costs are design choices from the abstract.
"""

LEGIT = ["owner_lost_phone", "owner_traveling", "owner_lost_email"]
ATTACK = ["atk_breached_data", "atk_sim_swap", "atk_location_spoof", "atk_deepfake"]
TYPES = LEGIT + ATTACK

CHECKS = ["email_code", "sms_code", "selfie_check", "knowledge_q", "trusted_device", "waiting_period"]
TERMINALS = ["grant", "deny", "escalate"]
ACTIONS = CHECKS + TERMINALS
N_CHECKS, N_ACTIONS = len(CHECKS), len(ACTIONS)
GRANT, DENY, ESCALATE = N_CHECKS, N_CHECKS + 1, N_CHECKS + 2
IDX = {name: i for i, name in enumerate(ACTIONS)}


def by_type(*values):
    """One number per requester type, in TYPES order (3 owners, then 4 attackers)."""
    assert len(values) == len(TYPES)
    return dict(zip(TYPES, values))


def default_config():
    return {
        # Who is asking?
        "p_attack": 0.25,
        "legit_mix": {"owner_lost_phone": 0.4, "owner_traveling": 0.3, "owner_lost_email": 0.3},
        "attack_mix": {t: 0.25 for t in ATTACK},
        # Context the agent sees for free with the request
        #                          lost_ph trav  lost_em breach sim   loc   deepf
        "p_location_match": by_type(0.90, 0.10, 0.90,   0.30, 0.30, 0.95, 0.30),
        "p_known_device":   by_type(0.30, 0.05, 0.80,   0.02, 0.02, 0.02, 0.02),
        "p_has_phone": 0.8,            # account has a phone number on file
        "p_has_trusted_device": 0.6,   # account has a device that is still logged in
        # P(pass) for each check, by requester type
        "p_pass": {
            "email_code":     by_type(0.95, 0.95, 0.05,   0.05, 0.20, 0.05, 0.05),
            "sms_code":       by_type(0.05, 0.80, 0.90,   0.02, 0.95, 0.02, 0.02),
            "selfie_check":   by_type(0.90, 0.90, 0.90,   0.05, 0.05, 0.05, 0.50),
            "knowledge_q":    by_type(0.60, 0.60, 0.60,   0.70, 0.30, 0.30, 0.30),
            "trusted_device": by_type(0.10, 0.70, 0.85,   0.02, 0.02, 0.02, 0.02),
            "waiting_period": by_type(0.98, 0.98, 0.98,   0.30, 0.30, 0.30, 0.30),
        },
        "naive_email": False,      # True = Instagram flaw: the code goes to an address the requester supplies
        "deepfake_range": None,    # e.g. (0.2, 0.9): deepfake pass rate drawn each episode; equivalent to its mean
        "attacker_vpn_rate": 0.0,  # share of attackers using a VPN exit in the victim's region (location looks normal)
        "vpn_range": None,         # e.g. (0.0, 1.0): VPN share drawn each episode; equivalent to its mean
        "attacker_skill_range": None,  # e.g. (0.5, 4.0): one odds multiplier for all of an attacker's checks, per episode
        "p_attack_range": None,        # e.g. (0.02, 0.5): attacker share drawn per episode (log-uniform)
        "observe_attack_share": False, # True: the policy sees the current attacker share as one extra observation value
        # Human reviewer used by "escalate"
        "p_human_grant_legit": 0.90,
        "p_human_grant_attack": 0.15,   # humans can be socially engineered too
        # Rewards and costs
        "r_restore": 10.0,     # a legitimate owner gets their account back
        "c_takeover": 100.0,   # an attacker gets the account
        "c_lockout": 30.0,     # a legitimate owner is turned away
        "c_escalate": 8.0,     # human support cost, charged on every escalation
        "check_cost": {        # friction, charged only when the requester is a real owner
            "email_code": 0.5, "sms_code": 0.5, "selfie_check": 1.5,
            "knowledge_q": 1.0, "trusted_device": 0.5, "waiting_period": 3.0,
        },
        "max_steps": 20,       # safety limit for agents that ignore action masks
    }
