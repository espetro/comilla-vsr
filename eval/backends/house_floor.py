#!/usr/bin/env python3
"""House-floor yield and alignment measurement backend (spike S10).

This is not a recognition backend: it reports the data-source measurements that
decide whether the US House floor is usable at all. The clip named in ``{clip}``
is a session-day directory produced by ``house_spike.py measure``, and the printed
hypothesis is a JSON object of measurements.

The harness's WER comparison then becomes the spike's gate: the suite's reference
is the expected residual and yield, and the measured value is scored against it.
No model is loaded and no checkpoint is scored.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        print("usage: house_floor.py <session-day-dir>", file=sys.stderr)
        return 2
    day_dir = Path(argv[1])
    spike = day_dir / "spike.json"
    if not spike.exists():
        print(f"{spike} is missing; run tools/vsr_data/house_spike.py measure", file=sys.stderr)
        return 1
    data = json.loads(spike.read_text(encoding="utf-8"))
    print(json.dumps(data, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
