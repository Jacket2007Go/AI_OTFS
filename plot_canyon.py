"""
plot_canyon.py — Top-down canyon layout visualisation with UAV positions,
cluster colour coding, and cluster head markers overlaid on training results.
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from typing import Dict, List, Optional

CLUSTER_COLORS = ["#1565C0", "#C62828", "#2E7D32", "#6A1B9A", "#E65100"]


def draw_canyon_layout(
    ax:                 plt.Axes,
    buildings:          list,
    segment_boundaries: list,
    region_size:        float = 1000.0,
):
    """Draw building footprints and segment boundary lines on ax."""
    for bldg in buildings:
        poly = plt.Polygon(
            bldg, closed=True,
            facecolor="#78909C", edgecolor="#37474F",
            linewidth=1.5, alpha=0.6, zorder=2,
        )
        ax.add_patch(poly)
    for xb in segment_boundaries:
        ax.axvline(x=xb, color="#FFA000", linewidth=1.5,
                   linestyle="--", alpha=0.7, zorder=3)
    ax.set_xlim(0, region_size)
    ax.set_ylim(0, region_size)
    ax.set_aspect("equal")
    ax.set_xlabel("x [m]", fontsize=10)
    ax.set_ylabel("y [m]", fontsize=10)


def plot_uav_positions(
    ax:            plt.Axes,
    positions:     Dict[str, np.ndarray],
    cluster_ids:   Dict[str, int],
    cluster_heads: Dict[int, str],
    rx_pos:        Optional[np.ndarray] = None,
    step:          int = 0,
):
    """
    Plot UAV positions colour-coded by cluster; star marker for cluster heads.
    """
    for a, pos in positions.items():
        seg    = cluster_ids.get(a, 0)
        color  = CLUSTER_COLORS[seg % len(CLUSTER_COLORS)]
        is_hd  = (cluster_heads.get(seg) == a)
        marker = "*" if is_hd else "o"
        size   = 220  if is_hd else 90
        ax.scatter(float(pos[0]), float(pos[1]),
                   c=color, marker=marker, s=size,
                   edgecolors="k", linewidths=0.8, zorder=5)
        ax.annotate(a, xy=(float(pos[0]), float(pos[1])),
                    xytext=(4, 4), textcoords="offset points",
                    fontsize=7, color=color, zorder=6)

    if rx_pos is not None:
        ax.scatter(float(rx_pos[0]), float(rx_pos[1]),
                   c="#212121", marker="^", s=130,
                   edgecolors="k", linewidths=0.8,
                   label="Receiver", zorder=5)
    ax.set_title(f"UAV Positions — Step {step}",
                 fontsize=10, fontweight="bold")


def plot_canyon_snapshot(
    positions:          Dict[str, np.ndarray],
    cluster_ids:        Dict[str, int],
    cluster_heads:      Dict[int, str],
    buildings:          list,
    segment_boundaries: list,
    rx_pos:             Optional[np.ndarray] = None,
    region_size:        float = 1000.0,
    save_path:          Optional[str] = None,
    step:               int = 0,
):
    """
    Render a single-frame top-down canyon snapshot.

    If save_path is given the figure is saved; otherwise plt.show() is called.
    """
    fig, ax = plt.subplots(figsize=(7, 7))
    draw_canyon_layout(ax, buildings, segment_boundaries, region_size)
    plot_uav_positions(ax, positions, cluster_ids, cluster_heads, rx_pos, step)

    seen_segs = sorted(set(cluster_ids.values()))
    legend_elements = [
        Line2D([0], [0], marker="o", color="w",
               label=f"Cluster {seg}",
               markerfacecolor=CLUSTER_COLORS[seg % len(CLUSTER_COLORS)],
               markersize=8)
        for seg in seen_segs
    ]
    legend_elements.append(
        Line2D([0], [0], marker="*", color="w", label="Cluster head",
               markerfacecolor="k", markersize=12)
    )
    ax.legend(handles=legend_elements, loc="upper right", fontsize=8)
    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150)
        plt.close(fig)
    else:
        plt.show()


def plot_canyon_training_overlay(
    results_dir: str,
    model_type:  str,
    num_uavs:    int,
    seed:        int = 0,
    save_path:   Optional[str] = None,
):
    """
    Plot PAPR and per-cluster Jain index curves from saved training results.

    Expects:
      {prefix}_PAPR.npy         — (episodes,) array of per-episode mean PAPR
      {prefix}_Cluster_Jain.npy — (episodes, num_clusters) per-cluster Jain

    Parameters
    ----------
    results_dir : directory containing .npy files
    model_type  : e.g. "dc"
    num_uavs    : swarm size
    seed        : training seed used to select the file prefix
    save_path   : if provided, save figure here; otherwise show
    """
    prefix = os.path.join(results_dir, f"{model_type}_N{num_uavs}_s{seed}")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    # ── PAPR ────────────────────────────────────────────────────────────
    papr_path = f"{prefix}_PAPR.npy"
    if os.path.exists(papr_path):
        papr = np.load(papr_path)
        w    = min(20, max(1, len(papr) // 10))
        smth = np.convolve(np.pad(papr, (w//2, w//2), mode="edge"),
                           np.ones(w)/w, mode="valid")[:len(papr)]
        axes[0].plot(papr, alpha=0.25, color="#1565C0")
        axes[0].plot(smth, color="#1565C0", linewidth=2,
                     label=f"smoothed (w={w})")
        axes[0].set_xlabel("Episode"); axes[0].set_ylabel("PAPR (dB)")
        axes[0].set_title("OTFS PAPR over Training", fontweight="bold")
        axes[0].legend(fontsize=8); axes[0].grid(True, alpha=0.3)
    else:
        axes[0].text(0.5, 0.5, "PAPR data not found",
                     ha="center", va="center", transform=axes[0].transAxes)

    # ── Per-cluster Jain ────────────────────────────────────────────────
    jain_path = f"{prefix}_Cluster_Jain.npy"
    if os.path.exists(jain_path):
        jain = np.load(jain_path)
        if jain.ndim == 1:
            jain = jain[:, None]
        for seg in range(jain.shape[1]):
            col = CLUSTER_COLORS[seg % len(CLUSTER_COLORS)]
            y   = jain[:, seg]
            w   = min(20, max(1, len(y) // 10))
            smth = np.convolve(np.pad(y, (w//2, w//2), mode="edge"),
                               np.ones(w)/w, mode="valid")[:len(y)]
            axes[1].plot(y, alpha=0.25, color=col)
            axes[1].plot(smth, color=col, linewidth=2, label=f"Cluster {seg}")
        axes[1].set_xlabel("Episode"); axes[1].set_ylabel("Jain Index")
        axes[1].set_title("Per-Cluster Jain Fairness", fontweight="bold")
        axes[1].legend(fontsize=8); axes[1].grid(True, alpha=0.3)
    else:
        axes[1].text(0.5, 0.5, "Cluster Jain data not found",
                     ha="center", va="center", transform=axes[1].transAxes)

    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150)
        plt.close(fig)
    else:
        plt.show()
