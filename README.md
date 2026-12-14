# Who's Really Locked Out? Learning Adaptive Verification Policies for AI-Assisted Account Recovery

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/BABABUSOLA/account-recovery-rl/blob/main/notebooks/account_recovery_rl.ipynb)

**[▶ View the finished notebook in your browser](https://raw.githack.com/BABABUSOLA/account-recovery-rl/main/notebooks/account_recovery_rl.html)**: every output, figure and table, and the interactive demo, with nothing to install or run.

Course project for CptS 580: Reinforcement Learning.

Account recovery decides whether someone who lost a password or device gets back into an account, and it often
bypasses multi-factor authentication. In June 2026, Meta disclosed that attackers hijacked 20,225 Instagram accounts by
abusing its AI-assisted recovery flow. This project models recovery verification as a POMDP: the agent sees the request
context, chooses verification checks one at a time, and finally grants, denies, or escalates to a human, without
knowing whether the requester is the owner or an attacker. It compares learned policies (masked PPO, PPO-Lagrangian,
Triple-Q, Double DQN) with static workflows and with a Bayesian planner that knows the true parameters.

The code is a small, tested Python package (`src/recovery_rl/`). The notebook (`notebooks/account_recovery_rl.ipynb`)
runs every experiment and stores every trained model and result, so a rerun loads them instead of retraining.

## Research questions

| | Question | Notebook section |
|---|---|---|
| RQ1 | Whether reinforcement learning cuts takeovers versus static workflows without lowering owner recovery | 6–7 |
| RQ2 | What friction a takeover cap costs | 8 |
| RQ3 | Whether adaptive-attacker training lowers worst-case takeovers | 9 |
| RQ4 | Whether training with half of attackers on VPNs stays robust when all are | 10 |

Section 11 tests how the conclusions depend on the parameters, and Section 12 states the answers. The interactive demo
comes right after Section 10, and the link at the top of the notebook jumps to it.

## Where the numbers come from

Every probability in the simulator comes from a published measurement where one exists. The notebook's Section 2
prints each number with its value, published range and source.

| Requester type or check | Data source |
|---|---|
| Breached-data attacker | Google's automated bots (Doerfler et al., WWW 2019, Table 3) |
| Location-spoofing attacker | Google's targeted attackers (Doerfler et al. 2019, Table 3), on a VPN as in the Instagram incident |
| SIM-swap attacker | Targeted attackers; SMS check from Lee et al. (SOUPS 2020): 39 of 50 swaps succeeded |
| Deepfake attacker | Targeted attackers; selfie check from Li et al. (USENIX Security 2022) |
| Owners | Adjusted pass rates in account recovery (Doerfler et al. 2019, Table 6) |
| Email, SMS, trusted-device, knowledge checks | Google's backup-email OTP, SMS OTP, device prompt, known phone number (Doerfler et al. 2019) |
| Selfie check | Commercial liveness APIs (Li et al. 2022, Tables 3, 8, 11) |
| Request context, attacker share | RBA login dataset (Wiefling et al. 2022) |
| Human reviewer | Doerfler et al. 2019, Table 7 (owners); Lee et al. 2020 (attackers) |

No published data exists for the owner and attacker mixes (equal shares) or for phone and device registration
(assumed registered), and the waiting period is disabled. Rewards and friction costs are design choices. Full
citations are in [`REFERENCES.md`](REFERENCES.md) and [`references.bib`](references.bib).

## How to run the notebook: two options

The same notebook runs on your own computer or in Google Colab. Both store every trained model and result, so a
rerun loads what already exists and computes only what is missing.

### Option 1: on your own computer (JupyterLab)

One-time setup (Python 3.12):

```bash
git clone https://github.com/BABABUSOLA/account-recovery-rl.git
cd account-recovery-rl
conda create -n recovery-rl python=3.12 -y
conda activate recovery-rl
pip install torch --index-url https://download.pytorch.org/whl/cpu    # CPU-only PyTorch, a smaller download
pip install -e . jupyterlab
```

Each time you run it:

```bash
cd account-recovery-rl/notebooks
conda activate recovery-rl
caffeinate -is jupyter lab        # on a Mac, keeps the computer awake during a long run; elsewhere: jupyter lab
```

Then open `account_recovery_rl.ipynb` and choose *Run → Run All Cells*.

- **Code:** whatever is checked out in your local copy. Run `git pull` first to get the latest `main`.
- **Results:** stored in `artifacts/` at the top of the repository (ignored by git). A rerun takes minutes.
- **Speed:** set `N_WORKERS` in the settings cell to the number of CPU cores you can spare; Section 2b then trains the
  models in parallel.
- **Quick test:** set `FAST_MODE = True` for a short run; it is stored separately from the full run.

### Option 2: in Google Colab (pulls the `main` branch from GitHub)

1. Open the notebook: click the badge at the top of this README, or go to
   <https://colab.research.google.com/github/BABABUSOLA/account-recovery-rl/blob/main/notebooks/account_recovery_rl.ipynb>.
2. Choose *Runtime → Run all*, and approve Google Drive access when asked. The first code cell clones this repository
   and runs the branch named in `BRANCH` (`main` by default), printing the branch and commit it used.
3. **Results** are stored in your Google Drive. **If Colab disconnects, just run all again:** everything finished is
   loaded from Drive, and the run continues from the first unfinished item. An interruption costs at most the one
   model being trained at that moment.
4. **Quick test first:** set `FAST_MODE = True` in the second code cell. It takes about 10 minutes, including the
   one-time 1.1 GB RBA download. A full first run takes many hours on Colab's free CPU.

### Viewing the results without running anything

A full run from scratch takes hours, so the finished run is also kept as a web page: **[open it in your browser](https://raw.githack.com/BABABUSOLA/account-recovery-rl/main/notebooks/account_recovery_rl.html)**.
It shows every output, figure and table, and the interactive demo. If the link doesn't load, download
`notebooks/account_recovery_rl.html` and open it in any browser. (On GitHub, the
`.ipynb` file shows code only: `nbstripout` removes outputs when the notebook is committed, to keep the repository small.)

## Repository layout

```
account-recovery-rl/
├── README.md
├── pyproject.toml                  `pip install -e .` installs recovery_rl and its dependencies
├── requirements.txt                runtime dependencies (requirements-dev.txt adds the test tools)
├── REFERENCES.md, references.bib   every data source and method reference
├── src/recovery_rl/                the code; the notebook imports it
│   ├── config.py, calibration.py   requester types, checks and actions; every number with its source
│   ├── env.py                      the POMDP (Gymnasium) and attacker oversampling
│   ├── baselines.py                static workflows and the Bayesian planners
│   ├── evaluation.py, reporting.py evaluation on identical requests, confidence intervals, paired tests
│   ├── ppo.py, dqn.py, triple_q.py masked PPO and PPO-Lagrangian, Double DQN, Triple-Q
│   ├── adversarial.py, flexible.py fictitious play over attacker types and over where attackers connect from
│   ├── robust.py, misspec.py       worst-case training; correlated attacker skill
│   ├── worlds.py, rba.py           test worlds; the RBA login data
│   ├── explorer.py                 the interactive demo
│   └── store.py, parallel.py, plotting.py   storage of results, parallel training, figures
├── notebooks/
│   ├── account_recovery_rl.ipynb   the notebook: experiments, figures, answers, interactive demo
│   └── account_recovery_rl.html    the finished run, with every output
├── tests/                          unit tests, including tiny training runs
└── tools/check_notebook.py         checks the notebook without running it
```

## Tests and checks

```bash
pip install -r requirements-dev.txt
pytest                                        # 44 unit tests, about 1 minute
python tools/check_notebook.py                # notebook check without running it
```

The tests cover the environment, evaluation, storage, calibration, and tiny training runs that save and reload each
learner. GitHub Actions runs both on every push.

## Reproducibility

- The results in the report come from commit `af2166e` (tag `report-final`).
- Every policy is evaluated on the same requests (episode *i* uses seed 10,000 + *i*), so differences between
  policies are paired and have small standard errors.
- `environment.txt`, exported with the results, records the library versions used for a run.

## Data and references

The RBA login dataset is by Wiefling, Jørgensen, Thunem, and Lo Iacono (2022), Zenodo, doi:10.5281/zenodo.6782156.
It is downloaded at run time and not redistributed here; check its licence on Zenodo before reusing it elsewhere.
