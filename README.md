# Who's Really Locked Out? Learning Adaptive Verification Policies for AI-Assisted Account Recovery

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/BABABUSOLA/account-recovery-rl/blob/main/notebooks/account_recovery_rl.ipynb)

Account recovery decides whether someone who lost a password or device gets back into an account, and it often
bypasses multi-factor authentication. In June 2026, Meta disclosed that attackers hijacked 20,225 Instagram accounts by
abusing its AI-assisted recovery flow. This project models recovery verification as a POMDP: the agent sees the request
context, chooses verification checks one at a time, and finally grants, denies, or escalates to a human, without
knowing whether the requester is the owner or an attacker. It compares learned policies (masked PPO, PPO-Lagrangian,
Double DQN) with static workflows and with a Bayesian planner that knows the true parameters.

The code is a small, tested Python package (`src/recovery_rl/`). The notebook runs the experiments on your own
computer (JupyterLab) or in Google Colab, and stores every trained model and result, locally in `artifacts/` or in
Google Drive, so a rerun loads them instead of retraining. See *How to run the notebook: two options* below.

## Research questions

| | Question | Notebook section |
|---|---|---|
| RQ1 | Does a learned policy reduce takeovers relative to static workflows without lowering owner recovery? | 6–7 |
| RQ2 | How much owner friction does a given takeover-rate cap cost? | 8 |
| RQ3 | Does training against adaptive attackers lower the worst-case takeover rate? | 9 |
| RQ4 | Does training in a mixture world where half of attackers use VPNs make the policy robust when every attacker spoofs location? | 10 |

Section 11 tests how the conclusions depend on the parameters.

## Where the numbers come from

Every probability in the simulator comes from a published measurement where one exists. The notebook's Section 2
prints each number with its value, published range, source, and exact location in the source (table or section);
`src/recovery_rl/calibration.py` holds the same information in code.

| Abstract's type or check | Data source |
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

No published data exists for the owner and attacker mixes (equal shares), phone and device registration (assumed
registered; the owner type decides access), or the waiting period (the check is disabled). Rewards and friction
costs are design choices from the abstract. Full citations, with what each source is used for, are in
[`REFERENCES.md`](REFERENCES.md) and as BibTeX in [`references.bib`](references.bib).

## Repository layout

```
account-recovery-rl/
├── README.md                       this file
├── pyproject.toml                  package metadata; `pip install -e .` installs recovery_rl and its dependencies
├── requirements.txt                runtime dependencies, with the tested versions in comments
├── requirements-dev.txt            requirements.txt + pytest, pyflakes, nbformat, nbstripout, jupyterlab
├── .gitignore                      keeps models, results, datasets, zips, docs/, and LaTeX build files out of Git
├── REFERENCES.md                   every data source and method reference, and what each is used for
├── references.bib                  the same references as BibTeX, for the report
├── .github/workflows/tests.yml     GitHub Actions: unit tests + notebook check on every push
├── src/recovery_rl/                the code; the notebook imports it
│   ├── config.py                   requester types, checks, actions, default_config(): template (rewards, costs)
│   ├── calibration.py              data-calibrated numbers, each with its published source (Section 2)
│   ├── env.py                      RecoveryEnv (the POMDP, Gymnasium API) and Reweight (attacker oversampling)
│   ├── baselines.py                naive flow, fixed script, risk tiers, BayesPolicy (one-step and exact planners)
│   ├── evaluation.py               evaluate() on common random numbers, Wilson CIs, paired tests, cached_eval()
│   ├── reporting.py                table formatting, compare_runs() (the "is it real?" rule), episode traces
│   ├── ppo.py                      masked PPO, the PPO-Lagrangian callback, cached_ppo()
│   ├── dqn.py                      Double DQN with action masking, cached_dqn()
│   ├── adversarial.py              attacker_success(), fictitious play, cached_adversarial()
│   ├── misspec.py                  correlated attacker skill: the independence model and a skill-aware planner
│   ├── flexible.py                 adaptive attackers that also choose where to connect from
│   ├── robust.py                   worst-case training over the published ranges (reward and regret objectives)
│   ├── triple_q.py                 Triple-Q, a tabular constrained-RL baseline for the takeover cap
│   ├── parallel.py                 trains many models at once, one process per job
│   ├── worlds.py                   perturbed worlds for the sensitivity and VPN experiments
│   ├── rba.py                      RBA dataset download, context measurement, calibration
│   ├── store.py                    ArtifactStore: fingerprints, code hashes, atomic save and load
│   └── plotting.py                 save_figure() as PNG (200 dpi) and PDF
├── notebooks/
│   └── account_recovery_rl.ipynb   the course notebook: narrative, experiments, figures, answers to the RQs
├── tests/                          fast unit tests, including tiny training runs (about 1 minute)
├── tools/
│   └── check_notebook.py           checks the notebook without running it (syntax, undefined names)
├── docs/                           your abstract and methods document; kept locally, git-ignored
└── results/                        final figures and tables you choose to commit (see results/README.md)
```

> `docs/` is git-ignored because the documents contain your student ID. Since the repository is public, consider
> adding a `LICENSE` file (MIT is common for course code).

## What lives where

| What | Where | Why |
|---|---|---|
| Code, notebook (without outputs), documents, tests | Git (GitHub) | small text files with history worth keeping |
| HTML copy of the finished run (`notebooks/account_recovery_rl.html`) | Git (GitHub) | lets anyone read every output without running anything |
| Trained models (PPO `.zip`, Double DQN `.pt`, each with `.json` metadata) | `artifacts/` locally, or Google Drive in Colab | binary, regenerable, hours of compute |
| Per-request evaluations and sweep results (`.pkl`) | `artifacts/` locally, or Google Drive in Colab | regenerable, tens of MB |
| Figures (`.png`, `.pdf`) and tables (`.csv`) | `artifacts/` or Google Drive, plus `report_outputs.zip` | commit a final set to `results/` |
| RBA login dataset (1.1 GB zip) | `artifacts/data/` locally, or Google Drive `data/` in Colab | downloaded once, never redistributed |

The notebook creates this structure in `artifacts/` at the top of the repository on a local run, or in Google Drive in Colab:

```
MyDrive/account-recovery-rl-artifacts/
├── full/                          full runs (FAST_MODE = False)
│   ├── models/                    e.g. ppo_main_seed0__3fa1c2d9e0b4.zip + .json, dqn_seed1__….pt + .json
│   ├── results/                   e.g. eval__….pkl, sweep_grouped__….pkl, adv_test_seed0__….pkl
│   ├── figures/                   learning_curve.png/.pdf, cap_frontier.png/.pdf, …
│   └── tables/                    lagrangian.csv, uncertainty.csv, …, environment.txt
├── fast/                          the same structure, for FAST_MODE smoke tests only
└── data/
    └── rba-dataset.zip
```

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

For editing and testing the code:

```bash
pip install -r requirements-dev.txt
pytest                                        # unit tests, about 1 minute
python tools/check_notebook.py                # notebook check without running it
nbstripout --install                          # strip notebook outputs on every commit (see below)
```

### Option 2: in Google Colab (pulls the `main` branch from GitHub)

1. Open the notebook: click the badge at the top of this README, or go to
   <https://colab.research.google.com/github/BABABUSOLA/account-recovery-rl/blob/main/notebooks/account_recovery_rl.ipynb>.
2. Choose *Runtime → Run all*, and approve Google Drive access when asked. The first code cell clones this repository
   and runs the branch named in `BRANCH` (`main` by default), printing the branch and commit it used.
3. **Results** are stored in your Google Drive. **If Colab disconnects, just run all again:** everything finished is
   loaded from Drive, and the run continues from the first unfinished item. An interruption costs at most the one
   model being trained at that moment.
4. **Quick test first:** set `FAST_MODE = True` in the second code cell. It takes about 10 minutes, including the
   one-time 1.1 GB RBA download. A full first run takes many hours on Colab's free CPU (see *Runtime* below).

**Private repository?** Colab needs a token to clone it:
1. On GitHub: *Settings → Developer settings → Personal access tokens → Fine-grained tokens → Generate new token*.
   Give it access to this repository only, with *Contents: Read-only*.
2. In Colab: open the *Secrets* panel (key icon on the left), add `GITHUB_TOKEN` with the token as its value, and allow
   the notebook to access it.
3. In the notebook's first cell, uncomment the two lines under "Private repository".

**Forked or renamed the repository?** Change `REPO_URL` in the notebook's first code cell and the badge link at the top
of this README. If the branch in `BRANCH` no longer exists on GitHub, the cell falls back to `main`.

### Viewing the results without running anything

A full run from scratch takes hours, so the finished run is also kept for reading:

- **HTML copy:** `notebooks/account_recovery_rl.html` shows every output, figure and table, and the interactive demo,
  in any browser. Make it after a full run with `jupyter nbconvert --to html notebooks/account_recovery_rl.ipynb`,
  then commit it.
- **On GitHub, the `.ipynb` file shows code only:** `nbstripout` removes outputs when the notebook is committed, to keep
  the repository small.

### Keeping the notebook and code in sync with GitHub

- **Notebook edits made in Colab:** *File → Save a copy in GitHub*, choose your repository, branch `main`, and the path
  `notebooks/account_recovery_rl.ipynb`, then write a commit message.
- **Package code (`src/`):** edit locally (or press `.` on the GitHub repository page to open the web editor), commit,
  and push. In an open Colab session, choose *Runtime → Restart session*, then *Run all*: the first cell pulls the new
  code, and only artifacts whose code changed are recomputed.
- Pull before you edit locally (`git pull`) if you also saved from Colab, so the two never diverge.

### Putting your own copy on GitHub (once)

Unzip the repository, then:

```bash
cd account-recovery-rl
git init -b main
git add .
git commit -m "Initial commit: recovery_rl package, notebook, docs, tests"
```

On github.com, create an **empty** repository named `account-recovery-rl` (no README, .gitignore, or licence), then:

```bash
git remote add origin https://github.com/BABABUSOLA/account-recovery-rl.git
git push -u origin main
```

## How the stored results work

Every expensive step goes through `ArtifactStore` (`src/recovery_rl/store.py`):

- **Models:** `cached_ppo()`, `cached_dqn()`, and `cached_adversarial()` train once and save the model with its
  learning curve and λ history.
- **Results:** `ev()` in the notebook (`cached_eval()` in the package) stores each evaluation's per-request table, and
  each sweep is stored as one result.

Each artifact's file name is `<name>__<fingerprint>`. The fingerprint hashes everything the artifact depends on: the
simulator configuration, the training settings and seed, the evaluation size and seed, the keys of the models it uses,
and a hash of the relevant package code. The code hash ignores comments, docstrings, and formatting, so editing those
never triggers a retrain, but any real code change does.

| You change… | What is recomputed |
|---|---|
| nothing | nothing: everything loads (a few minutes in total) |
| a parameter in `default_config()` or `cfg` | every model and evaluation that uses that configuration |
| `N_EVAL` or `N_SWEEP` | evaluations and sweeps only; models load |
| PPO settings (`STEPS`, `BATCH`, `CAP_MARGIN`, …) | the affected models, then their evaluations |
| code in `config.py`, `env.py` | everything |
| code in `ppo.py` / `dqn.py` / `adversarial.py` | the models of that algorithm, then their evaluations |
| code in `evaluation.py`, `baselines.py`, `worlds.py` | evaluations and sweeps; models load |
| `reporting.py`, `plotting.py`, notebook display code | nothing; tables and figures are redrawn from stored data |
| `RUN[...] = False` | that part is skipped; its stored results stay in Drive for later |

To force a recomputation, put the names in `FORCE` in the second code cell (wildcards work, e.g.
`FORCE = {"ppo_cap*"}`), run, then set `FORCE = set()` again, or it recomputes on every run. To invalidate everything,
increase `CACHE_VERSION` in `store.py`. Deleting a file in Drive also works.

Messages show what happened: `[store] loaded ppo_main_seed0` or `[store] trained ppo_main_seed0 in 212s and saved it`.
The second code cell prints how many artifacts are stored and their size; expect under 150 MB plus the 1.1 GB dataset.

## Settings in the notebook

| Setting | Default | Meaning |
|---|---|---|
| `REPO_URL` | your repository | where Colab clones the code from |
| `FAST_MODE` | `False` | tiny runs for smoke tests, stored under `fast/` |
| `SEEDS` | `list(range(10))` | seeds for every experiment |
| `MAIN_SEEDS` | same as `SEEDS` | seeds for the main comparison (Section 6) |
| `HP_VARIANTS` | learning rate 1e-4 or 1e-3; entropy coefficient 0 or 0.05 | PPO's hyperparameter sensitivity, one change at a time (Section 6) |
| `STEPS` | 300k per run; 600k per capped, share-aware, or registration run; 100k per adversarial or worst-case round | training budget |
| `CAPS`, `FRONTIER_CAPS` | 5%, 10%, 20%; plus 7%, 15% | takeover-rate caps for PPO-Lagrangian and the cap sweep (the feasible range with published numbers) |
| `N_EVAL`, `N_EVAL_CAP`, `N_SWEEP` | 10,000; 30,000; 5,000 | simulated requests per evaluation, per capped evaluation, and per one-at-a-time world |
| `ADV_SEEDS`, `VPN_SEEDS` | all seeds | seeds for RQ3 and RQ4 |
| `STRICT_SEEDS`, `SWEEP_SEEDS` | all seeds | stricter penalties, cap sweep, and attacker-skill training |
| `RBA_ROWS` | 2,000,000 | logins read from the RBA dataset |
| `RUN` | all `True` | switch off Double DQN, the hyperparameter test, the cap sweep, the extra sweeps, or the attacker-share, registration, or worst-case experiments |
| `ROBUST_ROUNDS`, `ROBUST_EVAL` | 3; 2,000 | worst-case training rounds, and requests per world when scoring worlds |
| `CAMPAIGN` | 50 days | the attack-campaign simulation (Section 11) |
| `FLEX_SEEDS`, `MISSPEC_WIDE`, `MISSPEC_LEVELS`, `ABROAD_SHARES` | seeds 0–9; 0.1–10; 9; 1%, 10%, 50% | location-choice seeds; the wide skill range and the oracle's skill levels; assumed shares of local attackers |
| `TRIPLE_Q_EPISODES` | 2,000,000 | simulated requests per Triple-Q training run (Section 8) |
| `WORST_CASE_OBJECTIVES` | reward, regret | what "worst" means in worst-case training: lowest reward (comparison) or largest gap to the best possible policy (method) |
| `SHARE_RANGE`, `SHARE_TEST` | 2–50%; 2%, 5%, 20%, 40% | attacker shares the share-aware policy trains on, and is tested at |
| `N_WORKERS` | performance cores − 1 | training jobs run at once (Section 2b); 1 means each section trains its own models |
| `FORCE` | empty | names to recompute even if stored |

## Runtime on Colab's free CPU

First-run estimates are from the previous full run (about 2 hours) plus the parts added since. Later runs load
everything. These times were measured with 3 seeds; every experiment now uses 10 seeds, so a first run takes
roughly three times as long, or less with more parallel workers (`N_WORKERS`).

| Section | First run | Later runs |
|---|---|---|
| 4–5 Baselines | 3 min | seconds |
| 6 PPO, 3 seeds | 12 min | seconds |
| 6 Oversampling ablation, 3 seeds | 11 min | seconds |
| 6 Double DQN, 3 seeds | 15 min | seconds |
| 8 PPO-Lagrangian, 3 caps × 3 seeds | 50 min | seconds |
| 8 Cap sweep, 2 caps | 12 min | seconds |
| 9 Adaptive attackers, 3 seeds | 27 min | seconds |
| 10 Mixture world, 3 seeds | 18 min | seconds |
| 10 Stricter penalties, 1 seed | 17 min | seconds |
| 11 Grouped, one-at-a-time, and correlated-skill sweeps | 22 min | seconds |
| 2 RBA measurement (first time: download and read) | 4 min | seconds |
| **Total** | **about 3½ hours** | **a few minutes** |

To shorten the first run, switch parts off with `RUN`, or set `ADV_SEEDS` and `VPN_SEEDS` to `SEEDS[:1]` (saves
about 30 minutes). You can also run it in pieces: whatever finished is stored.

## Outputs for the report

The last section writes every table to `full/tables/` as CSV (including `parameter_sources.csv`, every simulator
number with its source), records the package versions in `environment.txt`, and
downloads `report_outputs.zip` with all figures and tables. When a run is final, unzip it into `results/` and commit it
(see `results/README.md`).

| Figure | Content |
|---|---|
| `learning_curve` | PPO learning curves per seed, with the exact planner and fixed script as references (RQ1) |
| `results` | Takeovers, owner recovery, and escalations for every policy (RQ1) |
| `algorithm_comparison` | PPO vs. Double DQN, mean ± s.d. over seeds (RQ1) |
| `lagrangian` | Learned takeover penalty per seed, and the security–friction trade-off by cap (RQ2) |
| `cap_frontier` | PPO-Lagrangian against the best possible trade-off from the planner (RQ2) |
| `adaptive_attackers` | Worst-case takeovers before and after adaptive-attacker training (RQ3) |
| `vpn_robustness` | Takeovers under normal conditions and when every attacker uses a VPN (RQ4) |
| `strict_tradeoff` | Stricter takeover penalties with every attacker on a VPN (RQ4) |
| `sensitivity_tornado` | Change in PPO's takeover rate when one check's pass rates change |
| `attacker_strength_robustness` | Nominal vs. correlated-skill PPO as attackers get stronger |
| `security_usability` | Every policy on one chart: takeovers vs. owners recovered, with the best possible trade-off |
| `pass_rate_heatmap`, `parameter_sources` | The published pass rates as a heat map; where the numbers come from |
| `granted_heatmap`, `decision_paths` | Who gets in under each policy; PPO's most common decision paths |
| `adaptive_attackers_rounds` | Each attacker type's success across adaptive-attacker training rounds |
| `verdict_grid` | Whether PPO's advantages hold in each sensitivity world |
| `device_dumbbell`, `attack_share_dumbbell` | Before-and-after views of the missing-device and share-aware experiments |
| `worst_case_map` | Gap to the best possible policy per world, and where PPO falls furthest short |
| `flexible_attackers` | Each attacker strategy's success after training against attackers who choose where to connect from |
| `better_liveness`, `campaign` | What better liveness detection would be worth; estimating the attack level during a campaign |
| `cap_violations`, `cap_robustness` | Cap violations during training; whether caps survive a shift |
| `flexible_seeds`, `attackers_abroad` | Location-choice training over ten seeds; shortcuts learned from other location regularities |
| `misspecification`, `behavior_fingerprints` | Learning vs. planning with the wrong model; what each training choice changes in behavior |
| `no_vpn_attackers` | Takeovers as attackers stop using VPNs: the learned location shortcut is exploitable |
| `triple_q_vs_lagrangian`, `device_robustness`, `attack_share_adaptation`, `worst_case_training`, `unmeasured_values` | The extension experiments' main charts |

For the course submission, also download the executed notebook from Colab (*File → Download → Download .ipynb*), or
save a copy to GitHub under `results/` with a name such as `account_recovery_rl_executed.ipynb`.

## Tests and checks

- `pytest` runs 23 tests: the environment (Gymnasium checker, seeding, masks, reweighting, attacker skill), evaluation
  (confidence intervals, common random numbers, paired tests, planner beats the fixed script), the store (fingerprints,
  computing once, `FORCE`, fast and full kept apart), tiny training runs that save and reload PPO, PPO-Lagrangian,
  Double DQN, and fictitious play, and the RBA measurement and calibration on a small synthetic log.
- `python tools/check_notebook.py` parses every code cell and reports undefined names, without running anything.
- GitHub Actions runs both on every push (`.github/workflows/tests.yml`); the result shows next to each commit.

## Git habits that help

- One change per commit, with a message that says what and why, e.g. `ppo: warm-start lambda near the needed price`.
- Try risky changes on a branch: `git switch -c exp/longer-capped-runs`, merge when it works.
- Tag the commit that produced the reported numbers: `git tag -a report-final -m "results in the final report"` and
  `git push --tags`. The tag plus the stored artifacts reproduce every number.
- Run `nbstripout --install` once locally so notebook outputs never bloat the history.

## Status

**Done:** POMDP simulator; static baselines and Bayesian planners; masked PPO with oversampling and its ablation;
Double DQN; PPO-Lagrangian with a warm-started, greedy-probe multiplier; cap sweep against the planner's trade-off
curve; adaptive attackers with validation-based round selection (3 seeds); mixture-world VPN robustness (3 seeds) and
stricter penalties; grouped, one-check-at-a-time, and correlated-skill sweeps; data-calibrated parameters with
sources;
report-ready figures and tables; the package split, stored results, tests, and CI.

**Next, for the final report:**
1. Set `REPO_URL`, run `FAST_MODE` once, then the full run.
2. Check whether the 1% and 2% caps are now met (Section 8). If not, train the capped runs longer or lower `CAP_MARGIN`.
3. Commit the final `report_outputs.zip` contents to `results/` and tag the commit.
4. Update the methods document (`docs/methods/`) with Double DQN, the warm-started cap, the sweeps, and the
   data-calibrated parameters (cite the sources in `REFERENCES.md`), using the new results.

**Open research directions:**
- Real recovery data for the numbers with no published measurements (owner and attacker mixes, phone and device
  registration, the waiting period).
- More seeds for the exploratory parts (`SWEEP_SEEDS`, `STRICT_SEEDS`).
- Worst-case training over an uncertainty set of parameters, max over policies of the min over θ in U of J_θ(π).
- Triple-Q as a tabular constrained baseline with zero-violation guarantees.
- An LLM support agent fine-tuned with PPO or GRPO, using this simulator's reward as the verifier.

## Reproducibility notes

- All policies are evaluated on the same requests: episode *i* uses seed 10,000 + *i* (common random numbers), so
  differences between policies are paired and have small standard errors.
- Other fixed seeds: learning curves 50,000; λ probes 70,000+; RQ3 validation probe 30,000 and test probe 20,000.
- Numbers can shift slightly across library versions; `environment.txt` in the exported tables records the versions
  used for a run.

## Data and references

The RBA login dataset is by Wiefling, Jørgensen, Thunem, and Lo Iacono (2022), Zenodo, doi:10.5281/zenodo.6782156.
It is downloaded at run time and not redistributed here; check its licence on Zenodo before reusing it elsewhere.
Every data source and method reference, and what each is used for, is listed in [`REFERENCES.md`](REFERENCES.md).
