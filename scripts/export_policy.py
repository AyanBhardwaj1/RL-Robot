"""Export a trained stepping policy (stepper.npz) to the plain-text format cpp/policy.hpp reads.

    python scripts/export_policy.py runs/humanoid/rl/stepper.npz runs/humanoid/rl/stepper.txt
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from breakpoint.humanoid_rl import StepPolicy


def export(src: str | Path, dst: str | Path) -> None:
    j = StepPolicy.load(src).to_json()
    lines = [f"{j['mode']} {j['max_residual']!r} {len(j['W'])}",
             " ".join(repr(float(v)) for v in j["obs_mean"]),
             " ".join(repr(float(v)) for v in j["obs_var"])]
    for w, b in zip(j["W"], j["b"]):
        lines.append(f"{len(w)} {len(b)}")
        lines.append(" ".join(repr(float(v)) for row in w for v in row))
        lines.append(" ".join(repr(float(v)) for v in b))
    Path(dst).write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    export(sys.argv[1], sys.argv[2])
    print(f"wrote {sys.argv[2]}")
