"""Run pytorch-fid CLI on translated/real folders and write a JSON summary."""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path


def run_fid(path1: Path, path2: Path, device: str) -> float:
    """Run `python -m pytorch_fid path1 path2` and return the final FID float."""
    cmd = [sys.executable, "-m", "pytorch_fid", str(path1), str(path2),
           "--device", device, "--batch-size", "32", "--num-workers", "0"]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"pytorch_fid failed ({cmd}):\n{proc.stdout}\n{proc.stderr}")
    matches = re.findall(r"FID:\s*([0-9]+(?:\.[0-9]+)?)", proc.stdout)
    if not matches:
        raise RuntimeError(f"No FID in output for {cmd}:\n{proc.stdout}\n{proc.stderr}")
    return float(matches[-1])


def main() -> None:
    """Compute required FID pairs and save scores to JSON."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--gen_a2b", type=Path, default=Path("outputs/eval/A2B"))
    parser.add_argument("--gen_b2a", type=Path, default=Path("outputs/eval/B2A"))
    parser.add_argument("--train_a", type=Path, default=Path("data/trainA"))
    parser.add_argument("--train_b", type=Path, default=Path("data/trainB"))
    parser.add_argument("--test_a", type=Path, default=Path("data/testA"))
    parser.add_argument("--test_b", type=Path, default=Path("data/testB"))
    parser.add_argument("--out", type=Path, default=Path("outputs/eval/fid.json"))
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--baselines", action="store_true")
    args = parser.parse_args()
    pairs = {
        "A2B_vs_testB": (args.gen_a2b, args.test_b),
        "A2B_vs_trainB": (args.gen_a2b, args.train_b),
        "B2A_vs_testA": (args.gen_b2a, args.test_a),
        "B2A_vs_trainA": (args.gen_b2a, args.train_a),
    }
    if args.baselines:
        pairs.update({
            "baseline_testA_vs_testB": (args.test_a, args.test_b),
            "baseline_testA_vs_trainB": (args.test_a, args.train_b),
            "baseline_testB_vs_trainA": (args.test_b, args.train_a),
        })
    scores: dict[str, float] = {}
    for name, (p1, p2) in pairs.items():
        if not p1.is_dir() or not p2.is_dir():
            raise FileNotFoundError(f"Missing folder for {name}: {p1} / {p2}")
        scores[name] = run_fid(p1, p2, args.device)
        print(f"{name} = {scores[name]:.4f}", flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(scores, indent=2))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
