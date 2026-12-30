#!/usr/bin/env python3
"""MLX eval backend: run the compiled `lipread --eval` helper on a .gray clip.

Stdout is the hybrid decoder transcript (the shipping Mac path). The helper's
COMILLA_EVAL sidecar on stderr is forwarded unchanged. Research-only checkpoint.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import lipread_bin, mlx_model_prefix  # noqa: E402


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        print("usage: mlx.py <clip.gray>", file=sys.stderr)
        return 2
    clip = Path(argv[1])
    cmd = [str(lipread_bin()), "--eval", str(mlx_model_prefix()), str(clip)]
    env = os.environ.copy()
    frameworks = [
        Path.home() / "Applications/Comilla.app/Contents/Frameworks",
        Path("/Applications/Comilla.app/Contents/Frameworks"),
        Path(__file__).resolve().parents[2] / ".build/Comilla.app/Contents/Frameworks",
    ]
    mlx_framework = next((path for path in frameworks if (path / "libmlx.dylib").is_file()), None)
    if mlx_framework is not None:
        existing = env.get("DYLD_FALLBACK_LIBRARY_PATH")
        env["DYLD_FALLBACK_LIBRARY_PATH"] = (
            f"{mlx_framework}:{existing}" if existing else str(mlx_framework)
        )
    completed = subprocess.run(cmd, env=env)
    return completed.returncode


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
