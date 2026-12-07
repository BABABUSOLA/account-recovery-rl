"""Make `import recovery_rl` work without installing the package (pip install -e . also works)."""
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
