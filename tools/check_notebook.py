"""Check the notebook without running it: every code cell must parse, and every name must be defined somewhere.

Usage:  python tools/check_notebook.py [notebooks/account_recovery_rl.ipynb]
Exit code 1 if there is a syntax error or an undefined name (pyflakes), so it can run in CI.
"""
import sys

import nbformat
from pyflakes import api, messages

NOTEBOOK_BUILTINS = "display = get_ipython = None\n"     # names Jupyter/Colab provide


class Collector:
    def __init__(self):
        self.flakes, self.errors = [], []

    def unexpectedError(self, filename, message):
        self.errors.append(str(message))

    def syntaxError(self, filename, msg, lineno, offset, text):
        self.errors.append(f"syntax error, line {lineno}: {msg}")

    def flake(self, message):
        self.flakes.append(message)


def main(path):
    nb = nbformat.read(path, as_version=4)
    code = NOTEBOOK_BUILTINS + "\n\n".join(c.source for c in nb.cells if c.cell_type == "code")
    report = Collector()
    api.check(code, path, report)
    undefined = [m for m in report.flakes if isinstance(m, (messages.UndefinedName, messages.UndefinedLocal))]
    for m in report.errors + undefined:
        print(m)
    n_code = sum(c.cell_type == "code" for c in nb.cells)
    print(f"{path}: {n_code} code cells, {len(report.errors)} syntax errors, {len(undefined)} undefined names")
    return 1 if report.errors or undefined else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else "notebooks/account_recovery_rl.ipynb"))
