"""Artifact store: train or compute something once, save it (e.g. in Google Drive), and load it on every later run.

Each artifact is saved under `<name>__<fingerprint>`, where the fingerprint hashes everything it depends on:
simulator parameters, training settings, seed, and (via `code_hash`) the code itself, ignoring comments,
docstrings, and formatting. Change any of these and the artifact is recomputed; change nothing and it is loaded.

Layout under the root folder:
    <root>/<run_name>/models/    trained models (.zip for PPO, .pt for Double DQN) + .json metadata
    <root>/<run_name>/results/   evaluations and sweep results (.pkl)
    <root>/<run_name>/figures/   report figures (.png + .pdf)
    <root>/<run_name>/tables/    report tables (.csv)
    <root>/data/                 downloaded datasets, shared by all runs
"""
import ast
import fnmatch
import hashlib
import importlib
import io
import json
import os
import pickle
import shutil
import tempfile
import time
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path

CACHE_VERSION = 1   # bump to invalidate every stored artifact at once


def _jsonable(o):
    if callable(o):
        raise TypeError("artifact parameters must be data, not functions")
    if hasattr(o, "item"):              # numpy scalars
        return o.item()
    if isinstance(o, (set, frozenset)):
        return sorted(o)
    if isinstance(o, Path):
        return str(o)
    return repr(o)


def fingerprint(params):
    """Stable 12-character hash of JSON-serializable parameters (key order does not matter)."""
    blob = json.dumps({"cache_version": CACHE_VERSION, "params": params}, sort_keys=True, default=_jsonable)
    return hashlib.sha1(blob.encode()).hexdigest()[:12]


@lru_cache(maxsize=None)
def code_hash(*modules):
    """Hash of recovery_rl modules' code that ignores comments, docstrings, and formatting."""
    h = hashlib.sha1()
    for name in modules:
        mod = importlib.import_module(f"recovery_rl.{name}")
        tree = ast.parse(Path(mod.__file__).read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            body = getattr(node, "body", None)
            if (isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)) and body
                    and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant)
                    and isinstance(body[0].value.value, str)):
                node.body = body[1:] or [ast.Pass()]
        h.update(ast.dump(tree).encode())
    return h.hexdigest()[:12]


def _atomic_write_bytes(path, data):
    """Write to a temporary file first, so an interrupted run never leaves a half-written artifact."""
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        f.write(data)
    os.replace(tmp, path)


def _atomic_copy(src, dst):
    dst = Path(dst)
    tmp = dst.with_name(dst.name + ".tmp")
    shutil.copyfile(src, tmp)
    os.replace(tmp, dst)


class ArtifactStore:
    def __init__(self, root, run_name="full", force=()):
        self.base = Path(root)
        self.root = self.base / run_name
        self.models, self.results = self.root / "models", self.root / "results"
        self.figures, self.tables = self.root / "figures", self.root / "tables"
        for d in (self.models, self.results, self.figures, self.tables, self.base / "data"):
            d.mkdir(parents=True, exist_ok=True)
        self.force = set(force)
        self.quiet = False      # True inside silenced(): loading prints nothing

    @contextmanager
    def silenced(self):
        """Within this block, loading saved artifacts prints nothing; training and computing still report."""
        before, self.quiet = self.quiet, True
        try:
            yield
        finally:
            self.quiet = before

    # ------------------------------------------------------------------ helpers
    def data_path(self, filename):
        """Path for a downloaded dataset, shared by fast and full runs."""
        return self.base / "data" / filename

    def _forced(self, *names):
        return any(fnmatch.fnmatch(n, pattern) for n in names if n for pattern in self.force)

    @staticmethod
    def _safe(name):
        return "".join(ch if ch.isalnum() or ch in "._-" else "_" for ch in name)

    def key(self, name, params):
        return f"{self._safe(name)}__{fingerprint(params)}"

    # ------------------------------------------------------------------ any picklable result
    def result(self, name, params, compute, label=None):
        """Return the stored result for (name, params), or compute it, store it, and return it."""
        path = self.results / f"{self.key(name, params)}.pkl"
        if path.exists() and not self._forced(name, label):
            with open(path, "rb") as f:
                value = pickle.load(f)
            if not self.quiet:
                print(f"[store] already saved, loaded {label or name}")
            return value
        t0 = time.time()
        value = compute()
        _atomic_write_bytes(path, pickle.dumps(value, protocol=pickle.HIGHEST_PROTOCOL))
        print(f"[store] computed {label or name} in {time.time() - t0:.0f}s and saved it")
        return value

    # ------------------------------------------------------------------ MaskablePPO models
    def ppo(self, name, params, train):
        """`train()` must return (model, meta) with meta JSON-serializable. Returns (model, meta)."""
        from sb3_contrib import MaskablePPO
        key = self.key(name, params)
        path, meta_path = self.models / f"{key}.zip", self.models / f"{key}.json"
        if path.exists() and meta_path.exists() and not self._forced(name):
            model = MaskablePPO.load(str(path), device="cpu")
            meta = json.loads(meta_path.read_text())
            if not self.quiet:
                print(f"[store] already saved, loaded {name}")
        else:
            t0 = time.time()
            model, meta = train()
            meta = {**meta, "name": name, "key": key, "train_seconds": round(time.time() - t0, 1)}
            tmp = Path(tempfile.mkdtemp()) / "model.zip"
            model.save(str(tmp))
            _atomic_copy(tmp, path)
            _atomic_write_bytes(meta_path, json.dumps(meta, default=_jsonable).encode())   # written last = complete
            print(f"[store] trained {name} in {meta['train_seconds']:.0f}s and saved it")
        meta.update(name=name, key=key, path=str(path))
        return model, meta

    # ------------------------------------------------------------------ PyTorch modules (Double DQN)
    def torch_model(self, name, params, train, build):
        """`train()` returns (module, meta); `build()` returns an untrained module of the same shape."""
        import torch
        key = self.key(name, params)
        path, meta_path = self.models / f"{key}.pt", self.models / f"{key}.json"
        if path.exists() and meta_path.exists() and not self._forced(name):
            net = build()
            net.load_state_dict(torch.load(path, map_location="cpu"))
            net.eval()
            meta = json.loads(meta_path.read_text())
            if not self.quiet:
                print(f"[store] already saved, loaded {name}")
        else:
            t0 = time.time()
            net, meta = train()
            meta = {**meta, "name": name, "key": key, "train_seconds": round(time.time() - t0, 1)}
            buf = io.BytesIO()
            torch.save(net.state_dict(), buf)
            _atomic_write_bytes(path, buf.getvalue())
            _atomic_write_bytes(meta_path, json.dumps(meta, default=_jsonable).encode())
            print(f"[store] trained {name} in {meta['train_seconds']:.0f}s and saved it")
        meta.update(name=name, key=key, path=str(path))
        return net, meta

    # ------------------------------------------------------------------ overview
    def inventory(self):
        """Print how many artifacts are stored and how much space they use."""
        for d in (self.models, self.results, self.figures, self.tables, self.base / "data"):
            files = [p for p in d.iterdir() if p.is_file() and not p.name.endswith(".tmp")]
            size = sum(p.stat().st_size for p in files) / 1e6
            print(f"  {str(d.relative_to(self.base)):<14} {len(files):4d} files {size:9.1f} MB")
