"""Calibrating the request context to the public RBA login dataset (Wiefling et al., Zenodo 2022).

The dataset (about 1.1 GB zipped) is downloaded once into the artifact store's data folder; it is not part of Git.
Only average context rates are matched: logins are not recovery requests, and attack-IP logins are not the
simulator's attacker types.
"""
import os
import urllib.request
import zipfile
from copy import deepcopy
from pathlib import Path

import numpy as np
import pandas as pd

from .config import ATTACK, LEGIT
from .worlds import scale_odds

RBA_URL = "https://zenodo.org/api/records/6782156/files/rba-dataset.zip/content"
RBA_CSV = "rba-dataset.csv"
COLUMNS = ["User ID", "Country", "User Agent String", "Is Attack IP"]


def download(path, url=RBA_URL):
    """Download the zip once; later calls return the existing file."""
    path = Path(path)
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".part")
        print("Downloading the RBA login dataset (about 1.1 GB)...")
        urllib.request.urlretrieve(url, tmp)
        os.replace(tmp, path)
    return path


def load_logins(zip_path, nrows):
    """The first nrows logins (the file is in time order), only the columns needed."""
    with zipfile.ZipFile(zip_path) as z, z.open(RBA_CSV) as f:
        return pd.read_csv(f, usecols=COLUMNS, nrows=nrows)


def measure_context(logins):
    """For logins to accounts with earlier ordinary logins: share from a country, and from a user-agent string,
    that the account's earlier ORDINARY logins used. Earlier attack-IP logins never count as the owner's history,
    so an attacker's repeated attempts cannot make their own location or device look familiar."""
    df = logins.copy()
    df["attack"] = df["Is Attack IP"].astype(str).str.lower() == "true"
    ordinary = (~df["attack"]).astype(int)
    df["_ordinary"] = ordinary

    def earlier_ordinary(keys):
        return df.groupby(keys, dropna=False)["_ordinary"].cumsum() - ordinary

    df["history"] = earlier_ordinary("User ID") > 0
    df["usual location"] = earlier_ordinary(["User ID", "Country"]) > 0
    df["known device"] = earlier_ordinary(["User ID", "User Agent String"]) > 0
    seen = df[df["history"]]
    out = {"rows read": int(len(df)), "rows with history": int(len(seen))}
    for group, sel in [("owners", ~seen["attack"]), ("attackers", seen["attack"])]:
        out[group] = {"usual location": float(seen.loc[sel, "usual location"].mean()),
                      "known device": float(seen.loc[sel, "known device"].mean()),
                      "logins": int(sel.sum())}
    return out


def group_mean(prob, types, mix):
    return sum(mix[t] * prob[t] for t in types) / sum(mix[t] for t in types)


def calibrate(prob, types, mix, target):
    """Scale the odds of prob[t] for these types so that their mix-weighted mean equals target."""
    target = float(np.clip(target, 0.005, 0.995))
    lo, hi = -10.0, 10.0
    for _ in range(60):                                   # bisection on the log odds multiplier
        mid = (lo + hi) / 2
        if group_mean({t: scale_odds(prob[t], np.exp(mid)) for t in types}, types, mix) < target:
            lo = mid
        else:
            hi = mid
    return {t: scale_odds(prob[t], np.exp((lo + hi) / 2)) for t in types}


def calibrated_config(cfg, measured):
    """Copy of cfg whose owner and attacker context rates match the measurements on average.

    Returns (calibrated cfg, table comparing assumed, measured, and calibrated average rates).
    """
    rba_cfg, rows = deepcopy(cfg), {}
    for group, types, mix in [("owners", LEGIT, cfg["legit_mix"]), ("attackers", ATTACK, cfg["attack_mix"])]:
        for feature, key in [("usual location", "p_location_match"), ("known device", "p_known_device")]:
            rba_cfg[key].update(calibrate(cfg[key], types, mix, measured[group][feature]))
            rows[f"{group}: {feature}"] = {"simulator (assumed) rate": group_mean(cfg[key], types, mix),
                                           "RBA data rate": measured[group][feature],
                                           "calibrated simulator rate": group_mean(rba_cfg[key], types, mix)}
    return rba_cfg, pd.DataFrame(rows).T
