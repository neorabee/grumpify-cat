"""Parse a training log and plot the six CycleGAN losses."""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

LOSS_KEYS = ("loss_G", "loss_gan", "loss_cyc", "loss_id", "loss_D_A", "loss_D_B")
LINE_RE = re.compile(r"^epoch (\d+) step (\d+) (.*?) lr_G=")


def parse_log(path: Path) -> tuple[list[int], dict[str, list[float]]]:
    """Return step numbers and six loss histories parsed from a train.log."""
    steps: list[int] = []
    losses: dict[str, list[float]] = {k: [] for k in LOSS_KEYS}
    for line in path.read_text().splitlines():
        m = LINE_RE.match(line)
        if not m:
            continue
        steps.append(int(m.group(2)))
        values = dict(re.findall(r"(\w+)=([-+0-9.eE]+)", m.group(3)))
        for k in LOSS_KEYS:
            if k not in values:
                raise ValueError(f"Missing {k} in log line: {line}")
            losses[k].append(float(values[k]))
    if not steps:
        raise ValueError(f"No step summary lines found in {path}")
    return steps, losses


def main() -> None:
    """Parse log, plot losses and save the PNG."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--log", type=Path, default=Path("outputs/baseline/train.log"))
    parser.add_argument("--out", type=Path, default=Path("outputs/baseline/loss_curves.png"))
    args = parser.parse_args()
    steps, losses = parse_log(args.log)
    fig, axes = plt.subplots(2, 3, figsize=(15, 8), sharex=True)
    for ax, key in zip(axes.flat, LOSS_KEYS):
        ax.plot(steps, losses[key])
        ax.set_title(key)
        ax.set_xlabel("step")
        ax.grid(alpha=0.3)
    fig.suptitle("CycleGAN baseline training losses")
    fig.tight_layout()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=120)
    print(f"saved {args.out} from {len(steps)} logged points (steps {steps[0]}..{steps[-1]})")


if __name__ == "__main__":
    main()
