"""Project IRIS-NS — Phase 0 End-to-End Benchmark Runner.

Runs both Charter v2.2 synthetic scenarios:
  1. ``head_turn_only`` (100-200 deg/s yaw/pitch + walking bob, no hazard)
  2. ``looming_with_rotation`` (120 deg/s yaw + looming hazard TTC 1.5 -> 0.25 s + 20% drop)

Prints quantitative verification metrics and generates a 3-panel diagnostic
plot at ``sim/phase0_demo.png``.
"""

from __future__ import annotations

from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# Ensure repository root is on sys.path when invoked as `python sim/run_phase0_benchmark.py`
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from sim.event_gen import generate_scenario
from sim.iris_types import (
    IRIS_TOKEN_RING_ENTRIES,
    IRIS_TTC_NONE,
    IRIS_WFST_INDEX_BYTES,
    IRIS_WFST_MAX_EDGES,
    SCENE_TOKEN_SIZE,
    WFST_EDGE_SIZE,
)
from sim.tier1_divergence import Tier1Config, run_tier1_pipeline


def make_diagnostic_plot(
    res_turn,
    res_loom,
    cfg: Tier1Config,
    out_path: Path,
) -> None:
    """Save 3-panel Phase 0 diagnostic benchmark figure."""
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6), dpi=140)
    fig.suptitle(
        "Project IRIS-NS (Charter v2.2) — Phase 0 Tier 1 Neuromorphic Benchmark",
        fontsize=12,
        fontweight="bold",
        y=0.99,
    )

    # Panel (a): head_turn_only — raw vs IMU-compensated divergence
    ax = axes[0]
    ax.plot(res_turn.t_s, res_turn.div_raw_peak, label="Raw SAE div (no IMU)", color="#d62728", lw=1.8, alpha=0.85)
    ax.plot(res_turn.t_s, res_turn.div_comp_peak, label="IMU-compensated div", color="#1f77b4", lw=2.0)
    ax.axhline(cfg.tau_div, color="#2ca02c", ls="--", lw=1.4, label=f"$\\tau_{{div}}$ = {cfg.tau_div:.2f} s$^{{-1}}$")
    ax.set_title(f"(a) head_turn_only\nRejection: {res_turn.rejection_rate * 100:.1f}% (target ≥ 85%)")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Peak Half-Divergence (s$^{-1}$)")
    ax.set_xlim(0.0, 1.0)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper right", fontsize=8)

    # Panel (b): looming_with_rotation — divergence peak triggering Tier 2 wakeup
    ax = axes[1]
    ax.plot(res_loom.t_s, res_loom.div_comp_peak, label="IMU-compensated div", color="#1f77b4", lw=2.0)
    ax.axhline(cfg.tau_div, color="#2ca02c", ls="--", lw=1.4, label=f"$\\tau_{{div}}$ = {cfg.tau_div:.2f} s$^{{-1}}$")
    wake_t = res_loom.t_s[res_loom.wakeup]
    wake_d = res_loom.div_comp_peak[res_loom.wakeup]
    if wake_t.size > 0:
        ax.fill_between(
            res_loom.t_s,
            0.0,
            res_loom.div_comp_peak,
            where=res_loom.wakeup,
            color="#ff7f0e",
            alpha=0.22,
            label="Tier 2 wakeup active",
        )
    ax.set_title("(b) looming_with_rotation (20% drop)\nTier 2 Wakeup Trigger")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Peak Half-Divergence (s$^{-1}$)")
    ax.set_xlim(0.0, 1.0)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper left", fontsize=8)

    # Panel (c): estimated TTC vs ground-truth TTC curve
    ax = axes[2]
    ax.plot(res_loom.t_s, res_loom.gt_ttc_ms, label="Ground-truth TTC", color="#111111", lw=2.2, ls="--")
    valid = res_loom.ttc_est_ms != IRIS_TTC_NONE
    if np.any(valid):
        ax.plot(
            res_loom.t_s[valid],
            res_loom.ttc_est_ms[valid],
            label="Tier 1 TTC est.",
            color="#ff7f0e",
            lw=2.0,
        )
    ax.axhspan(300.0, 1200.0, color="#1f77b4", alpha=0.07, label="Eval band [0.3, 1.2] s")
    mae_str = f"{res_loom.ttc_mae_pct:.2f}%" if res_loom.ttc_mae_pct is not None else "N/A"
    ax.set_title(f"(c) TTC Tracking Accuracy\nMAE: {mae_str} (target < 15%)")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Time-to-Collision (ms)")
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1800.0)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper right", fontsize=8)

    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.94))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


def main() -> int:
    cfg = Tier1Config()
    print("=== Project IRIS-NS (Charter v2.2) — Phase 0 Benchmark ===")
    print(
        f"Data contracts: wfst_edge_t={WFST_EDGE_SIZE} B "
        f"({IRIS_WFST_MAX_EDGES * WFST_EDGE_SIZE + IRIS_WFST_INDEX_BYTES} B table+index), "
        f"iris_scene_token_t={SCENE_TOKEN_SIZE} B "
        f"({IRIS_TOKEN_RING_ENTRIES * SCENE_TOKEN_SIZE} B ring buffer)"
    )

    stream_turn = generate_scenario("head_turn_only", duration_s=1.0, seed=42)
    res_turn = run_tier1_pipeline(stream_turn, cfg)

    stream_loom = generate_scenario("looming_with_rotation", duration_s=1.0, seed=42)
    res_loom = run_tier1_pipeline(stream_loom, cfg)

    print(
        f"\n[Scenario 1: head_turn_only] events={stream_turn.t_us.size:,}\n"
        f"  Raw peak div max      : {res_turn.div_raw_peak.max():.3f} s^-1\n"
        f"  IMU-comp peak div max : {res_turn.div_comp_peak.max():.3f} s^-1\n"
        f"  Clutter rejection     : {res_turn.rejection_rate * 100:.2f}% "
        f"(false wakeup: {res_turn.false_wakeup_rate * 100:.2f}%)  [target >= 85%]"
    )
    print(
        f"\n[Scenario 2: looming_with_rotation] events={stream_loom.t_us.size:,} "
        f"(drop={stream_loom.event_drop_rate * 100:.0f}%)\n"
        f"  Wakeup windows        : {int(np.sum(res_loom.wakeup))} / {res_loom.t_s.size}\n"
        f"  Scene tokens emitted  : {len(res_loom.tokens)}\n"
        f"  TTC MAE [0.3, 1.2] s  : "
        f"{f'{res_loom.ttc_mae_pct:.2f}%' if res_loom.ttc_mae_pct is not None else 'N/A'}  [target < 15%]"
    )

    out_path = REPO_ROOT / "sim" / "phase0_demo.png"
    make_diagnostic_plot(res_turn, res_loom, cfg, out_path)
    print(f"\nSaved diagnostic plot: {out_path}")

    ok_rej = res_turn.rejection_rate >= 0.85
    ok_mae = res_loom.ttc_mae_pct is not None and res_loom.ttc_mae_pct < 15.0
    print(f"\nExit criteria: rejection={'PASS' if ok_rej else 'FAIL'}, ttc_mae={'PASS' if ok_mae else 'FAIL'}")
    return 0 if (ok_rej and ok_mae) else 1


if __name__ == "__main__":
    raise SystemExit(main())
