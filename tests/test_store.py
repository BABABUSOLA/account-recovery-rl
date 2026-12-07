from recovery_rl.store import ArtifactStore, code_hash, fingerprint


def test_fingerprint_ignores_key_order_and_sees_values():
    assert fingerprint({"a": 1, "b": 2}) == fingerprint({"b": 2, "a": 1})
    assert fingerprint({"a": 1}) != fingerprint({"a": 2})


def test_code_hash_is_stable():
    assert code_hash("env") == code_hash("env") and len(code_hash("env", "ppo")) == 12


def test_results_are_computed_once(tmp_path):
    store, calls = ArtifactStore(tmp_path, "test"), []

    def compute():
        calls.append(1)
        return {"x": 1}

    assert store.result("thing", {"a": 1}, compute) == {"x": 1}
    assert store.result("thing", {"a": 1}, compute) == {"x": 1}
    assert len(calls) == 1
    store.result("thing", {"a": 2}, compute)          # new parameters -> recomputed
    assert len(calls) == 2


def test_force_recomputes(tmp_path):
    calls = []
    ArtifactStore(tmp_path, "test").result("ppo_cap0.01", {}, lambda: calls.append(1))
    ArtifactStore(tmp_path, "test", force={"ppo_cap*"}).result("ppo_cap0.01", {}, lambda: calls.append(1))
    assert len(calls) == 2


def test_fast_and_full_runs_are_kept_apart(tmp_path):
    fast, full = ArtifactStore(tmp_path, "fast"), ArtifactStore(tmp_path, "full")
    fast.result("x", {}, lambda: "fast")
    assert full.result("x", {}, lambda: "full") == "full"
