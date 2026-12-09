# References

Every number in the simulator and every method in the notebook traces back to a source below. Cite them in the
report; [`references.bib`](references.bib) has the same entries as BibTeX (keys in brackets). Merge this list with
the references already in your extended abstract (for example, the RL-for-authentication papers).

## Data sources for the simulator's numbers

| Source | What it sets in the simulator | Where in the source |
|---|---|---|
| Doerfler et al. 2019 [`doerfler2019challenges`] | Owners' pass rates for the email code, SMS code, trusted-device prompt, and knowledge question (recovery context); pass rates for the breached-data attacker (Google's "automated bots") and the targeted attackers (location-spoof, SIM-swap, and deepfake attackers on their other checks); owners' success on the slower, assisted path | Table 3 (prevention rates), Table 6 (recovery pass rates), Table 7 (success within one week), Section 3.1.3 |
| Lee et al. 2020 [`lee2020simswap`] | The SIM-swap attacker's SMS pass rate (39 of 50 swaps succeeded); the rate at which a human reviewer is fooled by an impersonator (carrier representatives, 39 of 50) | Results on carrier authentication |
| Li et al. 2022 [`li2022seeing`] | Selfie check: owners' pass rate (legitimate videos), the deepfake attacker's pass rate, and other attackers' pass rate (replayed media) | Tables 3, 8, and 11 |
| Wiefling et al. 2022 [`wiefling2022rba`, `wiefling2022rbadataset`] | Request context (usual location, known device) for owners and attackers, and the attacker share | RBA login dataset on Zenodo, measured in notebook Section 2 |
| Meta/Instagram incident, 2026 [`bleepingcomputer2026meta`, `helpnet2026instagram`] | Motivation; the naive baseline (reset link sent to an attacker-supplied email); location-spoofing attackers on VPNs | News reports of Meta's disclosure and its filing with the Maine Attorney General |
| Thomas and Moscicki 2019 [`thomas2019hygiene`] | Plain-language summary of the Google study above (SMS and device-prompt protection rates) | Google Security Blog |

## Background (related work and discussion)

| Source | Use in the report |
|---|---|
| Bonneau et al. 2015 [`bonneau2015secrets`] | Security questions are unreliable for owners and guessable by attackers |
| Thomas et al. 2017 [`thomas2017breaches`] | The scale of breached, phished, and keylogged credentials |
| Bursztein et al. 2014 [`bursztein2014handcrafted`] | Manual hijackers mostly appear to originate from a handful of countries; motivates the attackers-abroad scenarios (no share is given) |
| Amft et al. 2023 [`amft2023mfa`] | Deployed MFA recovery procedures are often weak; email access is frequently enough |
| Ngan et al. 2023, NIST IR 8491 [`ngan2023fatepad`] | Presentation-attack detection varies widely across algorithms |

## Methods

| Source | Use in the notebook |
|---|---|
| Kaelbling et al. 1998 [`kaelbling1998pomdp`] | POMDP formulation |
| Schulman et al. 2017 [`schulman2017ppo`] | PPO |
| Huang and Ontañón 2022 [`huang2022masking`] | Invalid-action masking (MaskablePPO) |
| Raffin et al. 2021 [`raffin2021sb3`] | Stable-Baselines3 and sb3-contrib implementations |
| Towers et al. 2024 [`towers2024gymnasium`] | Gymnasium environment interface |
| Mnih et al. 2015 [`mnih2015dqn`]; van Hasselt et al. 2016 [`vanhasselt2016double`] | DQN and Double DQN |
| Altman 1999 [`altman1999cmdp`]; Ray et al. 2019 [`ray2019safety`] | Constrained MDPs; PPO-Lagrangian |
| Wei et al. 2022 [`wei2022tripleq`] | Triple-Q, the tabular constrained baseline for the takeover cap (Section 8) |
| Brown 1951 [`brown1951fictitious`] | Fictitious play for adaptive attackers |
| Wilson 1927 [`wilson1927`] | Wilson confidence intervals for takeover rates |

## What has no published source

State these plainly in the report: the owner mix and attacker mix (equal shares), phone and device registration
(assumed registered; the owner type decides access), and the waiting period (the check is disabled). Rewards and
friction costs are design choices from the abstract, and RQ2 varies the price of a takeover.
