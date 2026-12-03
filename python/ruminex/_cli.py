from __future__ import annotations

import sys

from ruminex._ruminex import run_cli


def main() -> None:
    code = run_cli(list(sys.argv))
    raise SystemExit(code)
