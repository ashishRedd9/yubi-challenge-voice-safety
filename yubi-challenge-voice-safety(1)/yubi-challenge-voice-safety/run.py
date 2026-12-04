"""Cross-platform one-command runner (works in cmd.exe, PowerShell, bash, and CI without PYTHONPATH)."""

from __future__ import annotations

import os
import sys
from pathlib import Path

_SRC = str(Path(__file__).resolve().parent / "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)
os.environ["PYTHONPATH"] = _SRC

from voice_audit.cli import main  # noqa: E402

if __name__ == "__main__":
    args = sys.argv[1:] if len(sys.argv) > 1 else ["run-all", "--calls", "100000"]
    sys.exit(main(args))
