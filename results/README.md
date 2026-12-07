# results/

Snapshots of the outputs used in the report, committed on purpose.

The notebook's last section writes `report_outputs.zip` (figures as PNG and PDF, tables as CSV).
When a run is final, unzip it here:

    results/figures/   e.g. learning_curve.png, cap_frontier.pdf
    results/tables/    e.g. lagrangian.csv, uncertainty.csv

and commit with a message naming the run, for example `results: full run 2026-12-03, 3 seeds`.

Trained models and per-request evaluations are not stored here; they stay in Google Drive
(`MyDrive/account-recovery-rl-artifacts/`), which the notebook reads and writes automatically.
