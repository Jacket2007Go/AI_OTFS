"""
run_allOTFS.py  —  Master runner: train all 4 OTFS model variants, then plot.

Trains all 4 variants sequentially (or a subset via --models), saves
.npy curves to results/, then calls plot_comparisons.py to generate figures.

Usage:
  # Full paper run
  python run_allOTFS.py --num_uavs 3

  # Quick smoke-test
  python run_allOTFS.py --num_uavs 3 --episodes 200

  # Specific models only
  python run_allOTFS.py --num_uavs 3 --models dc dccert

  # Skip training, regenerate plots from existing results
  python run_allOTFS.py --num_uavs 3 --skip_training
"""

import argparse
import subprocess
import sys
import os
import time

# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
parser = argparse.ArgumentParser(
    description="Train all 4 OTFS UAV JSC variants + plot")
parser.add_argument("--num_uavs",     type=int,  default=3)
parser.add_argument("--episodes",     type=int,  default=None,
                    help="Override episode budget for all models")
parser.add_argument("--models",       nargs="+",
                    choices=["original", "cert", "dc", "dccert"],
                    default=["original", "cert", "dc", "dccert"])
parser.add_argument("--skip_training", action="store_true")
parser.add_argument("--results_dir",  type=str,  default="results")
parser.add_argument("--figures_dir",  type=str,  default="figures")
parser.add_argument("--smooth",       type=int,  default=30)
parser.add_argument("--num_seeds",    type=int,  default=3)

# OTFS parameters (forwarded to train_modelOTFS.py)
parser.add_argument("--otfs_M",      type=int,   default=32)
parser.add_argument("--otfs_N",      type=int,   default=16)
parser.add_argument("--wfrft_alpha", type=float, default=0.9)

# Canyon / cluster parameters (forwarded)
parser.add_argument("--num_clusters",  type=int,   default=3)
parser.add_argument("--canyon_layout", type=str,   default=None)
parser.add_argument("--rho_intra",     type=float, default=0.1)
parser.add_argument("--rho_inter",     type=float, default=0.05)
parser.add_argument("--alpha_canyon",  type=float, default=0.15)

args = parser.parse_args()

os.makedirs(args.results_dir, exist_ok=True)
os.makedirs(args.figures_dir, exist_ok=True)

# Episode budgets increased by ~20% to account for larger state space
# (14-dim / 17-dim obs) and two-level ADMM overhead.
PAPER_BUDGET = {2: 600, 3: 720, 5: 1200, 20: 1200}

ORDERED = ["original", "cert", "dc", "dccert"]
models_to_run = [m for m in ORDERED if m in args.models]

# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------
def train(model_type: str, seed: int) -> bool:
    cmd = [
        sys.executable, "train_modelOTFS.py",
        "--model_type",   model_type,
        "--num_uavs",     str(args.num_uavs),
        "--results_dir",  args.results_dir,
        "--seed",         str(seed),
        # OTFS
        "--otfs_M",       str(args.otfs_M),
        "--otfs_N",       str(args.otfs_N),
        "--wfrft_alpha",  str(args.wfrft_alpha),
        # Canyon / cluster
        "--num_clusters",  str(args.num_clusters),
        "--rho_intra",     str(args.rho_intra),
        "--rho_inter",     str(args.rho_inter),
        "--alpha_canyon",  str(args.alpha_canyon),
    ]
    if args.canyon_layout is not None:
        cmd += ["--canyon_layout", args.canyon_layout]
    if args.episodes is not None:
        cmd += ["--episodes", str(args.episodes)]

    ep_budget = args.episodes or PAPER_BUDGET.get(args.num_uavs, 960)
    print(f"\n{'='*65}")
    print(f"  Training: {model_type:<12} | N={args.num_uavs} | seed={seed} | "
          f"{ep_budget} episodes")
    print(f"{'='*65}")

    t0     = time.time()
    result = subprocess.run(cmd, check=False)
    elapsed = time.time() - t0

    if result.returncode != 0:
        print(f"  [WARNING] {model_type} s{seed} exited with code "
              f"{result.returncode} — continuing.")
    else:
        print(f"  [done] {model_type} s{seed} | elapsed={elapsed/60:.1f} min")
    return result.returncode == 0


if not args.skip_training:
    successes = []
    for seed in range(args.num_seeds):
        for mt in models_to_run:
            ok = train(mt, seed)
            successes.append((mt, seed, ok))

    print(f"\n{'='*65}")
    print("  Training summary:")
    for mt, seed, ok in successes:
        status = "OK" if ok else "FAILED"
        print(f"    {mt:<12}  s{seed}  {status}")
    print(f"{'='*65}")
else:
    print("[run_all] --skip_training set — loading existing results.")

# ---------------------------------------------------------------------------
# Plot
# ---------------------------------------------------------------------------
print(f"\n{'='*65}")
print(f"  Generating comparison figures  (N={args.num_uavs})")
print(f"{'='*65}")

plot_cmd = [
    sys.executable, "plot_comparisons.py",
    "--num_uavs",    str(args.num_uavs),
    "--results_dir", args.results_dir,
    "--output_dir",  args.figures_dir,
    "--smooth",      str(args.smooth),
    "--num_seeds",   str(args.num_seeds),
]
plot_result = subprocess.run(plot_cmd, check=False)

if plot_result.returncode == 0:
    print(f"\n[run_all] Complete.")
    print(f"  Results : {os.path.abspath(args.results_dir)}/")
    print(f"  Figures : {os.path.abspath(args.figures_dir)}/")
else:
    print(f"\n[run_all] plot_comparisons.py exited with error "
          f"(code {plot_result.returncode}).")
    print("  Re-run with --skip_training to regenerate plots only.")
