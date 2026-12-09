"""Adaptive verification policies for AI-assisted account recovery (RL course project).

Modules
-------
config       requester types, checks, actions, and the template configuration
calibration  data-calibrated parameters, each with its published source
env          the recovery POMDP as a Gymnasium environment, plus attacker oversampling
baselines    naive flow, fixed script, risk tiers, and the Bayesian planners
evaluation   evaluation on common random numbers, confidence intervals, paired comparisons
reporting    formatting helpers for tables
ppo          masked PPO and PPO-Lagrangian training
dqn          Double DQN with action masking
adversarial  adaptive attackers via fictitious play
flexible     adaptive attackers that also choose where to connect from
robust       worst-case training over the published ranges
triple_q     Triple-Q, a tabular constrained-RL baseline for the takeover cap
parallel     training many models at once, one process per job
worlds       perturbed worlds for sensitivity analysis
rba          calibration of the request context to the RBA login dataset
store        artifact store: train or compute once, load on every later run
plotting     saving figures for the report
"""

__version__ = "0.3.0"

from .config import (ACTIONS, ATTACK, CHECKS, DENY, ESCALATE, GRANT, IDX, LEGIT, N_ACTIONS, N_CHECKS, TERMINALS,
                     TYPES, by_type, default_config)
from .env import RecoveryEnv, Reweight
