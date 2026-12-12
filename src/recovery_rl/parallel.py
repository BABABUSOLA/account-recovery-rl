"""Train many models at once, one process per job.

Each job calls the same cached_ppo / cached_dqn / cached_adversarial as the notebook, so it saves to the artifact
store under the same fingerprint. The notebook's later sections then find every model already stored and just load
it: results are identical, only produced sooner. Jobs that are already stored finish almost instantly.
"""
import multiprocessing as mp
import os
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor, as_completed


def default_workers():
    """Performance cores minus one on a Mac, all cores minus one elsewhere, and at least 1."""
    try:
        out = subprocess.run(["sysctl", "-n", "hw.perflevel0.physicalcpu"], capture_output=True, text=True, timeout=5)
        if out.returncode == 0 and out.stdout.strip():
            return max(1, int(out.stdout.strip()) - 1)
    except (OSError, ValueError, subprocess.SubprocessError):
        pass
    return max(1, (os.cpu_count() or 2) - 1)


def ppo_job(name, train_cfg, steps, seed, **kwargs):
    return {"kind": "ppo", "name": name, "train_cfg": train_cfg, "steps": steps, "seed": seed, "kwargs": kwargs}


def dqn_job(name, train_cfg, steps, seed, **kwargs):
    return {"kind": "dqn", "name": name, "train_cfg": train_cfg, "steps": steps, "seed": seed, "kwargs": kwargs}


def adversarial_job(name, base_meta, cfg, **kwargs):
    return {"kind": "adversarial", "name": name, "base_meta": base_meta, "cfg": cfg, "kwargs": kwargs}


def robust_job(name, base_meta, cfg, **kwargs):
    return {"kind": "robust", "name": name, "base_meta": base_meta, "cfg": cfg, "kwargs": kwargs}


def flexible_job(name, base_meta, cfg, **kwargs):
    return {"kind": "flexible", "name": name, "base_meta": base_meta, "cfg": cfg, "kwargs": kwargs}


def triple_q_job(name, train_cfg, cap, episodes, seed, **kwargs):
    return {"kind": "triple_q", "name": name, "train_cfg": train_cfg, "cap": cap, "episodes": episodes, "seed": seed,
            "kwargs": kwargs}


def _run(job, base, run_name, force):
    """Runs in a separate process: train the job (or load it if stored) and save it to the store."""
    import torch
    torch.set_num_threads(1)
    from .store import ArtifactStore
    store = ArtifactStore(base, run_name, force=force)
    t0 = time.time()
    if job["kind"] == "ppo":
        from .ppo import cached_ppo
        cached_ppo(store, job["name"], job["train_cfg"], job["steps"], job["seed"], **job["kwargs"])
    elif job["kind"] == "dqn":
        from .dqn import cached_dqn
        cached_dqn(store, job["name"], job["train_cfg"], job["steps"], job["seed"], **job["kwargs"])
    elif job["kind"] == "adversarial":
        from .adversarial import cached_adversarial
        cached_adversarial(store, job["name"], job["base_meta"], job["cfg"], **job["kwargs"])
    elif job["kind"] == "robust":
        from .robust import cached_worst_case
        cached_worst_case(store, job["name"], job["base_meta"], job["cfg"], **job["kwargs"])
    elif job["kind"] == "flexible":
        from .flexible import cached_flexible
        cached_flexible(store, job["name"], job["base_meta"], job["cfg"], **job["kwargs"])
    elif job["kind"] == "triple_q":
        from .triple_q import cached_triple_q
        cached_triple_q(store, job["name"], job["train_cfg"], job["cap"], job["episodes"], job["seed"], **job["kwargs"])
    else:
        raise ValueError(f"unknown job kind: {job['kind']}")
    return job["name"], time.time() - t0


def run_parallel(store, jobs, workers):
    """Run `jobs` with `workers` processes at a time, printing progress every 10% of jobs."""
    unique = list({job["name"]: job for job in jobs}.values())       # the same name means the same job
    t0, done = time.time(), 0
    context = mp.get_context("spawn")                                 # safe with PyTorch on macOS and Linux
    with ProcessPoolExecutor(max_workers=workers, mp_context=context) as pool:
        futures = [pool.submit(_run, job, str(store.base), store.root.name, set(store.force)) for job in unique]
        for future in as_completed(futures):
            name, seconds = future.result()
            done += 1
            if done == len(unique) or done % max(1, len(unique) // 10) == 0:
                print(f"  {done}/{len(unique)} jobs done | {time.time() - t0:.0f}s elapsed", flush=True)
