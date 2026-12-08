from recovery_rl.config import default_config
from recovery_rl.parallel import default_workers, ppo_job, run_parallel
from recovery_rl.ppo import cached_ppo
from recovery_rl.store import ArtifactStore


def test_parallel_jobs_are_stored_under_the_notebooks_fingerprints(tmp_path):
    store, cfg = ArtifactStore(tmp_path, "test"), default_config()
    kw = dict(n_steps=64, batch_size=64)
    run_parallel(store, [ppo_job(f"tiny_seed{s}", cfg, 512, s, **kw) for s in (0, 1)], workers=2)
    assert len(list(store.models.glob("*.zip"))) == 2
    calls = []
    original = store.ppo
    store.ppo = lambda name, params, train: original(name, params, lambda: calls.append(name) or train())
    cached_ppo(store, "tiny_seed1", cfg, 512, 1, **kw)                  # same call as a notebook cell would make
    assert calls == []                                                 # loaded, not retrained
    assert default_workers() >= 1
