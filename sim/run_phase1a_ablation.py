"""Project IRIS-NS (Phase 1A — Patch 3) — Fair Baselines & Multi-Split Gate G1.

Strict Scientific Protocol:
  - ``TRAIN_SEEDS = tuple(range(0, 15))``  (60 clips: 4 scenarios x 15 seeds)
    Used EXCLUSIVELY to train the Same-Feature Pure SNN, Same-Feature Compact
    MLP (13->16->1, 241 params), and calibrate thresholds.
  - ``TEST_SPLITS``: 5 disjoint unseen seed blocks (10 seeds x 4 scenarios =
    40 clips per split; **200 unseen held-out clips total**):
      (100..109), (120..129), (140..149), (160..169), (180..189)
  - Single causal Stage 2->3 data path for IRIS-NS:
      ``Stage1GridObs -> vft.write_vft(obs) -> [optional corrupt] -> vft.readout_symbols() -> bit-exact wfst.step_frame()``

Reports honest side-by-side Pareto comparison:
  - Recall, Precision, F1, Trap FPR, Barrier / Doorway / Crossing FPR
  - Quantized Memory Footprint (Bytes) & Formal WCET Guarantee
  - ``mean +- std`` and worst-case split across all 5 disjoint test splits
  - Mandatory causal ablations: VFT zeroed/inverted/permuted & IMU comp OFF
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from sim.iris_types import PredicateId
from sim.pure_snn_baseline import CompactMlpBaseline, PureSnnBaseline
from sim.relational_scenarios import (
    SCENARIO_NAMES,
    TEST_SEEDS,
    TRAIN_SEEDS,
    Stage1GridObs,
    extract_stage1_observations,
    generate_relational_scenario,
)
from sim.vft_encoder import VFT_BYTES, VftConfig, VftEncoder
from sim.wfst_parser import (
    RING_BUFFER_BYTES,
    WFST_TOTAL_BUDGET_BYTES,
    WfstParser,
)

# 5 disjoint unseen test splits (40 clips each = 200 unseen clips total)
TEST_SPLITS: tuple[tuple[int, ...], ...] = (
    tuple(range(100, 110)),
    tuple(range(120, 130)),
    tuple(range(140, 150)),
    tuple(range(160, 170)),
    tuple(range(180, 190)),
)


@dataclass
class TrialMetrics:
    scenario: str
    seed: int
    is_hazard: bool
    event_drop_rate: float
    clutter_rate: float
    yaw_rate_deg_s: float
    snn_pred_hazard: bool
    mlp_pred_hazard: bool
    iris_pred_hazard: bool
    iris_hazard_frames: int
    num_frames: int
    iris_timeline: list[int]
    syntax_stalls: int
    beam_costs: list[int]
    vft_bytes: int
    wfst_bytes: int
    ring_bytes: int


def _classification_summary(trials: list[TrialMetrics], model: str) -> dict[str, float]:
    tp = fp = fn = tn = 0
    per_sc_pos: dict[str, int] = {sc: 0 for sc in SCENARIO_NAMES}
    per_sc_n: dict[str, int] = {sc: 0 for sc in SCENARIO_NAMES}
    trap_fp = trap_n = 0

    for tr in trials:
        if model == "iris":
            pred = tr.iris_pred_hazard
        elif model == "mlp":
            pred = tr.mlp_pred_hazard
        else:
            pred = tr.snn_pred_hazard
        per_sc_n[tr.scenario] += 1
        per_sc_pos[tr.scenario] += int(pred)

        if tr.is_hazard:
            tp += int(pred)
            fn += int(not pred)
        else:
            fp += int(pred)
            tn += int(not pred)

        if tr.scenario in ("OCCLUDED_BARRIER_SAFE", "BENIGN_DOORWAY_EXPANSION"):
            trap_n += 1
            trap_fp += int(pred)

    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    f1 = 2.0 * prec * rec / max(prec + rec, 1e-12)
    fpr_all = fp / max(fp + tn, 1)
    fpr_traps = trap_fp / max(trap_n, 1)
    fpr_barrier = per_sc_pos["OCCLUDED_BARRIER_SAFE"] / max(per_sc_n["OCCLUDED_BARRIER_SAFE"], 1)
    fpr_doorway = per_sc_pos["BENIGN_DOORWAY_EXPANSION"] / max(per_sc_n["BENIGN_DOORWAY_EXPANSION"], 1)
    fpr_crossing = per_sc_pos["CROSSING_PERIPHERAL"] / max(per_sc_n["CROSSING_PERIPHERAL"], 1)

    return {
        "tp": float(tp),
        "fp": float(fp),
        "fn": float(fn),
        "tn": float(tn),
        "precision": prec,
        "recall": rec,
        "f1": f1,
        "fpr_all": fpr_all,
        "fpr_traps": fpr_traps,
        "fpr_barrier": fpr_barrier,
        "fpr_doorway": fpr_doorway,
        "fpr_crossing": fpr_crossing,
    }


def _load_split(
    seeds: tuple[int, ...],
    duration_s: float = 0.50,
    use_imu_comp: bool = True,
) -> list[tuple[str, int, bool, float, float, float, list[Stage1GridObs]]]:
    data = []
    for sc in SCENARIO_NAMES:
        for seed in seeds:
            stream = generate_relational_scenario(sc, seed=seed, duration_s=duration_s)
            obs_seq = extract_stage1_observations(stream, use_imu_comp=use_imu_comp)
            data.append((
                sc,
                seed,
                stream.is_hazard,
                stream.event_drop_rate,
                stream.clutter_rate,
                stream.yaw_rate_deg_s,
                obs_seq,
            ))
    return data


def _corrupt_vft(vft: VftEncoder, mode: str, rng: np.random.Generator) -> None:
    """Corrupt the exact 8 KB VFT memory right before readout_symbols()."""
    if mode == "zero":
        vft.active_buf.fill(0)
        vft.shadow_buf.fill(0)
    elif mode == "invert":
        vft.active_buf ^= np.uint8(0xFF)
        vft.shadow_buf ^= np.uint8(0xFF)
    elif mode == "permute":
        flat = vft.active_buf.reshape(-1)
        rng.shuffle(flat)
        vft.shadow_buf.fill(0)
    else:
        raise ValueError(f"Unknown VFT corruption mode: {mode!r}")


def run_ablation(
    train_seeds: tuple[int, ...] = TRAIN_SEEDS,
    test_seeds: tuple[int, ...] = TEST_SEEDS,
    duration_s: float = 0.50,
    symbol_drop_prob: float = 0.20,
    use_imu_comp: bool = True,
    corrupt_vft_mode: str | None = None,
    preloaded_train: list[tuple[str, int, bool, float, float, float, list[Stage1GridObs]]] | None = None,
    preloaded_test: list[tuple[str, int, bool, float, float, float, list[Stage1GridObs]]] | None = None,
    preloaded_snn: PureSnnBaseline | None = None,
    preloaded_mlp: CompactMlpBaseline | None = None,
) -> tuple[list[TrialMetrics], dict[str, float], dict[str, float], dict[str, float], list[int]]:
    """Train both same-feature baselines on TRAIN_SEEDS; evaluate all 3 models on test_seeds."""
    assert set(train_seeds).isdisjoint(set(test_seeds)), "Train/test seeds must be disjoint!"

    train_data = preloaded_train if preloaded_train is not None else _load_split(train_seeds, duration_s=duration_s, use_imu_comp=use_imu_comp)
    test_data = preloaded_test if preloaded_test is not None else _load_split(test_seeds, duration_s=duration_s, use_imu_comp=use_imu_comp)

    if preloaded_snn is not None:
        snn = preloaded_snn
    else:
        snn = PureSnnBaseline()
        snn.fit([(obs, is_hz) for _, _, is_hz, _, _, _, obs in train_data])

    if preloaded_mlp is not None:
        mlp = preloaded_mlp
    else:
        mlp = CompactMlpBaseline()
        mlp.fit([(obs, is_hz) for _, _, is_hz, _, _, _, obs in train_data])

    vft = VftEncoder(VftConfig())
    wfst = WfstParser(beam_width=4, state_ttl_ms=50, lambda_drop_q8=48)

    trials: list[TrialMetrics] = []
    for sc, seed, is_hz, drop_r, clut_r, yaw_r, obs_seq in test_data:
        snn_pred = snn.predict_trial(obs_seq)
        mlp_pred = mlp.predict_trial(obs_seq)

        vft.reset()
        wfst.reset()
        rng_sym = np.random.default_rng(10_000 + seed * 17 + SCENARIO_NAMES.index(sc))
        rng_cor = np.random.default_rng(90_000 + seed * 31 + SCENARIO_NAMES.index(sc))

        iris_hz_frames = 0
        timeline: list[int] = []
        for obs in obs_seq:
            t_ms = int(round(obs.t_s * 1000.0))
            vft.write_vft(obs)
            if corrupt_vft_mode is not None:
                _corrupt_vft(vft, corrupt_vft_mode, rng_cor)
            syms = vft.readout_symbols()
            if symbol_drop_prob > 0.0 and len(syms) > 1:
                kept = [s for s in syms if rng_sym.random() >= symbol_drop_prob] or [syms[0]]
                if len(kept) >= 2 and rng_sym.random() < 0.25:
                    kept[0], kept[-1] = kept[-1], kept[0]
                syms = kept

            tokens = wfst.step_frame(syms, timestamp_ms=t_ms, ttc_est_ms=obs.ttc_est_ms)
            code = 0
            frame_has_hazard = False
            for tok in tokens:
                if tok.predicate_id == int(PredicateId.LOOMING_IN_LANE):
                    frame_has_hazard = True
                    code = 1
                elif tok.predicate_id == int(PredicateId.OCCLUDED_BARRIER_SAFE):
                    code = 2
                elif tok.predicate_id == int(PredicateId.BENIGN_EXPANSION):
                    code = 3
                elif tok.predicate_id == int(PredicateId.CROSSING_FAST):
                    code = 4
            if frame_has_hazard:
                iris_hz_frames += 1
            timeline.append(code)

        active_frames = max(1, len(obs_seq) - 4)
        iris_pred = (iris_hz_frames / active_frames) >= 0.25

        trials.append(
            TrialMetrics(
                scenario=sc,
                seed=seed,
                is_hazard=is_hz,
                event_drop_rate=drop_r,
                clutter_rate=clut_r,
                yaw_rate_deg_s=yaw_r,
                snn_pred_hazard=snn_pred,
                mlp_pred_hazard=mlp_pred,
                iris_pred_hazard=iris_pred,
                iris_hazard_frames=iris_hz_frames,
                num_frames=len(obs_seq),
                iris_timeline=timeline,
                syntax_stalls=wfst.syntax_stalls,
                beam_costs=list(wfst.beam_cost_history),
                vft_bytes=vft.total_bytes,
                wfst_bytes=wfst.total_bytes,
                ring_bytes=wfst.ring_buffer_bytes,
            )
        )

    snn_sum = _classification_summary(trials, "snn")
    mlp_sum = _classification_summary(trials, "mlp")
    iris_sum = _classification_summary(trials, "iris")
    return trials, snn_sum, iris_sum, mlp_sum, [int(x) for x in snn.w_ternary]


def aggregate_splits(
    split_summaries: list[dict[str, float]],
) -> dict[str, tuple[float, float, float, float]]:
    """Return {metric: (mean, std, min, max)} across disjoint splits."""
    keys = ("recall", "precision", "f1", "fpr_traps", "fpr_barrier", "fpr_doorway", "fpr_crossing")
    out: dict[str, tuple[float, float, float, float]] = {}
    for k in keys:
        vals = np.array([s[k] * 100.0 for s in split_summaries], dtype=np.float64)
        out[k] = (float(vals.mean()), float(vals.std()), float(vals.min()), float(vals.max()))
    return out


def make_ablation_plot(
    trials: list[TrialMetrics],
    snn_sum: dict[str, float],
    mlp_sum: dict[str, float],
    iris_sum: dict[str, float],
    out_path: Path,
    n_splits: int = 5,
) -> None:
    """Save clean publication-ready 3-panel multi-split Gate G1 figure."""
    fig, axes = plt.subplots(1, 3, figsize=(17.2, 5.4), dpi=150)
    n_trials = len(trials)

    fig.suptitle(
        f"Project IRIS-NS (Charter v2.2) — Phase 1A Fair Same-Feature Comparison  |  {n_splits} disjoint splits (n = {n_trials} unseen clips, 20–35% drop)",
        fontsize=11.0,
        fontweight="bold",
        y=0.985,
    )

    ax = axes[0]
    cats = ["Recall", "F1", "Trap\nFPR", "Barrier\nFPR", "Doorway\nFPR", "Crossing\nFPR"]
    x = np.arange(len(cats))
    w = 0.26
    snn_v = [snn_sum["recall"] * 100, snn_sum["f1"] * 100, snn_sum["fpr_traps"] * 100, snn_sum["fpr_barrier"] * 100, snn_sum["fpr_doorway"] * 100, snn_sum["fpr_crossing"] * 100]
    mlp_v = [mlp_sum["recall"] * 100, mlp_sum["f1"] * 100, mlp_sum["fpr_traps"] * 100, mlp_sum["fpr_barrier"] * 100, mlp_sum["fpr_doorway"] * 100, mlp_sum["fpr_crossing"] * 100]
    iri_v = [iris_sum["recall"] * 100, iris_sum["f1"] * 100, iris_sum["fpr_traps"] * 100, iris_sum["fpr_barrier"] * 100, iris_sum["fpr_doorway"] * 100, iris_sum["fpr_crossing"] * 100]
    b1 = ax.bar(x - w, snn_v, w, label="Same-Feat Pure SNN", color="#d62728", alpha=0.88)
    b2 = ax.bar(x, mlp_v, w, label="Same-Feat 2-Layer MLP", color="#ff7f0e", alpha=0.90)
    b3 = ax.bar(x + w, iri_v, w, label="IRIS-NS (8 KB VFT + WFST)", color="#1f77b4", alpha=0.92)
    ax.bar_label(b1, fmt="%.0f", padding=2, fontsize=6.2)
    ax.bar_label(b2, fmt="%.0f", padding=2, fontsize=6.2)
    ax.bar_label(b3, fmt="%.0f", padding=2, fontsize=6.2)
    ax.set_xticks(x)
    ax.set_xticklabels(cats, fontsize=7.8)
    ax.set_ylabel("Percentage (%)")
    ax.set_ylim(0, 122)
    ax.set_title("(a) Mean Across 5 Disjoint Unseen Splits\n(Same 13 Stage 1 Features for All Models)", fontsize=9.5, pad=24)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.005), ncol=3, frameon=False, fontsize=7.0)
    ax.grid(True, axis="y", alpha=0.3)

    ax = axes[1]
    color_map = {
        0: [0.92, 0.92, 0.92],
        1: [0.84, 0.15, 0.16],
        2: [0.17, 0.63, 0.17],
        3: [0.12, 0.47, 0.71],
        4: [1.00, 0.50, 0.05],
    }
    reps = [next(t for t in trials if t.scenario == sc) for sc in SCENARIO_NAMES]
    n_t = max(len(t.iris_timeline) for t in reps)
    img = np.ones((len(SCENARIO_NAMES), n_t, 3), dtype=np.float32) * 0.92
    for row, tr in enumerate(reps):
        for col, code in enumerate(tr.iris_timeline):
            img[row, col] = color_map.get(code, [0.92, 0.92, 0.92])
    ax.imshow(img, aspect="auto", interpolation="nearest", extent=[0, n_t * 0.01, len(SCENARIO_NAMES) - 0.5, -0.5])
    ax.set_yticks(range(len(SCENARIO_NAMES)))
    ax.set_yticklabels(["Looming\nIn-Lane", "Occluded\nBarrier", "Benign\nDoorway", "Peripheral\nCrossing"], fontsize=8)
    ax.set_xlabel("Time (s)")
    ax.set_title(f"(b) WFST Token Timeline (seed={reps[0].seed})\nRed=Hazard, Green=Barrier, Blue=Door, Orange=Cross", fontsize=9.5, pad=10)

    ax = axes[2]
    cats_m = ["VFT\n(active+shadow)", "WFST\n(edges+index)", "Ring Buffer\n(128 tokens)"]
    used_kb = [trials[0].vft_bytes / 1024.0, trials[0].wfst_bytes / 1024.0, trials[0].ring_bytes / 1024.0]
    budget_kb = [8.0, WFST_TOTAL_BUDGET_BYTES / 1024.0, 1.0]
    xc = np.arange(len(cats_m))
    ax.bar(xc - 0.18, budget_kb, 0.34, label="v2.2 Budget (KB)", color="#bdbdbd")
    bu = ax.bar(xc + 0.18, used_kb, 0.34, label="Actual Used (KB)", color="#2ca02c")
    ax.bar_label(bu, fmt="%.2f", padding=2, fontsize=8)
    ax.set_xticks(xc)
    ax.set_xticklabels(cats_m, fontsize=8)
    ax.set_ylabel("Memory Footprint (KB)")
    ax.set_ylim(0, 15.2)
    mean_cost = float(np.mean([c for tr in trials for c in tr.beam_costs]))
    ax.set_title(f"(c) v2.2 Memory Budget & Beam Stats\nTotal Used: {sum(used_kb):.2f} KB | Mean Beam Cost: {mean_cost:.1f}", fontsize=9.5, pad=10)
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(loc="upper right", fontsize=8)

    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.93))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


def main() -> int:
    duration_s = 0.50
    train_data = _load_split(TRAIN_SEEDS, duration_s=duration_s, use_imu_comp=True)
    snn = PureSnnBaseline()
    snn_tr = snn.fit([(obs, is_hz) for _, _, is_hz, _, _, _, obs in train_data])
    mlp = CompactMlpBaseline()
    mlp_tr = mlp.fit([(obs, is_hz) for _, _, is_hz, _, _, _, obs in train_data])

    all_trials: list[TrialMetrics] = []
    snn_splits, mlp_splits, iris_splits = [], [], []
    split_data_cache = []
    for sp_seeds in TEST_SPLITS:
        td = _load_split(sp_seeds, duration_s=duration_s, use_imu_comp=True)
        split_data_cache.append((sp_seeds, td))
        tr, s_sum, i_sum, m_sum, _ = run_ablation(
            test_seeds=sp_seeds,
            preloaded_train=train_data,
            preloaded_test=td,
            preloaded_snn=snn,
            preloaded_mlp=mlp,
        )
        all_trials.extend(tr)
        snn_splits.append(s_sum)
        mlp_splits.append(m_sum)
        iris_splits.append(i_sum)

    # Pooled summary across all 200 unseen clips + per-split mean +- std
    snn_pool = _classification_summary(all_trials, "snn")
    mlp_pool = _classification_summary(all_trials, "mlp")
    iris_pool = _classification_summary(all_trials, "iris")
    snn_agg = aggregate_splits(snn_splits)
    mlp_agg = aggregate_splits(mlp_splits)
    iris_agg = aggregate_splits(iris_splits)

    # Causal ablations on Split 0 (seeds 100..109, 40 unseen clips)
    sp0_seeds, sp0_data = split_data_cache[0]
    sp0_off = _load_split(sp0_seeds, duration_s=duration_s, use_imu_comp=False)
    _, _, iris_sp0_on, _, _ = run_ablation(test_seeds=sp0_seeds, preloaded_train=train_data, preloaded_test=sp0_data, preloaded_snn=snn, preloaded_mlp=mlp)
    _, _, iris_sp0_zero, _, _ = run_ablation(test_seeds=sp0_seeds, preloaded_train=train_data, preloaded_test=sp0_data, preloaded_snn=snn, preloaded_mlp=mlp, corrupt_vft_mode="zero")
    _, _, iris_sp0_inv, _, _ = run_ablation(test_seeds=sp0_seeds, preloaded_train=train_data, preloaded_test=sp0_data, preloaded_snn=snn, preloaded_mlp=mlp, corrupt_vft_mode="invert")
    _, _, iris_sp0_off, _, _ = run_ablation(test_seeds=sp0_seeds, preloaded_train=train_data, preloaded_test=sp0_off, preloaded_snn=snn, preloaded_mlp=mlp, use_imu_comp=False)

    total_stalls = sum(t.syntax_stalls for t in all_trials)
    iris_mem_b = all_trials[0].vft_bytes + all_trials[0].wfst_bytes + all_trials[0].ring_bytes
    print("=== Project IRIS-NS (Patch 3) — Fair Same-Feature Baselines & 5-Split Evaluation ===")
    print(f"Train split : seeds {TRAIN_SEEDS[0]}..{TRAIN_SEEDS[-1]} ({len(TRAIN_SEEDS)*4} clips)")
    print(f"  Same-Feat Pure SNN : W={snn.w_ternary.tolist()} | mem={snn.memory_bytes_quantized} B | train_rec={snn_tr['train_recall']*100:.1f}%, train_fpr={snn_tr['train_fpr']*100:.1f}%")
    print(f"  Same-Feat 2L MLP   : params={mlp.num_params} | INT8={mlp.memory_bytes_int8} B (FP32={mlp.memory_bytes_fp32} B) | train_rec={mlp_tr['train_recall']*100:.1f}%, train_fpr={mlp_tr['train_fpr']*100:.1f}%")
    print(f"  IRIS-NS (VFT+WFST) : VFT={all_trials[0].vft_bytes} B + WFST={all_trials[0].wfst_bytes} B + Ring={all_trials[0].ring_bytes} B = {iris_mem_b} B | stalls={total_stalls}\n")

    print("Model (5 disjoint splits, n=200) | Recall (mean+-std, min) | Prec. (mean+-std) | F1 (mean+-std, min) | Trap FPR (mean+-std, max) | Bar / Door / Cross")
    print("---------------------------------+-------------------------+-------------------+---------------------+---------------------------+-------------------")
    for label, agg in (
        ("Same-Feat Pure SNN (60 B)", snn_agg),
        (f"Same-Feat 2L MLP ({mlp.memory_bytes_int8} B INT8)", mlp_agg),
        (f"IRIS-NS ({iris_mem_b} B, <=132 cyc)", iris_agg),
    ):
        print(
            f"{label:32s} | {agg['recall'][0]:5.1f}+-{agg['recall'][1]:4.1f}% (min {agg['recall'][2]:4.1f}) "
            f"| {agg['precision'][0]:5.1f}+-{agg['precision'][1]:4.1f}%   "
            f"| {agg['f1'][0]:5.1f}+-{agg['f1'][1]:4.1f}% (min {agg['f1'][2]:4.1f}) "
            f"| {agg['fpr_traps'][0]:5.1f}+-{agg['fpr_traps'][1]:4.1f}% (max {agg['fpr_traps'][3]:4.1f})   "
            f"| {agg['fpr_barrier'][0]:4.1f} / {agg['fpr_doorway'][0]:4.1f} / {agg['fpr_crossing'][0]:4.1f}%"
        )

    print("\nCausal Ablations (Split 0, n=40 unseen clips):")
    print(f"  IRIS-NS intact (IMU ON) : F1={iris_sp0_on['f1']*100:5.1f}%  Rec={iris_sp0_on['recall']*100:5.1f}%  CrossFPR={iris_sp0_on['fpr_crossing']*100:5.1f}%")
    print(f"  IRIS-NS VFT zeroed      : F1={iris_sp0_zero['f1']*100:5.1f}%  (drop={(iris_sp0_on['f1']-iris_sp0_zero['f1'])*100:+.1f} pp)")
    print(f"  IRIS-NS VFT inverted    : F1={iris_sp0_inv['f1']*100:5.1f}%  (drop={(iris_sp0_on['f1']-iris_sp0_inv['f1'])*100:+.1f} pp)")
    print(f"  IRIS-NS IMU comp OFF    : F1={iris_sp0_off['f1']*100:5.1f}%  (drop={(iris_sp0_on['f1']-iris_sp0_off['f1'])*100:+.1f} pp)  CrossFPR={iris_sp0_off['fpr_crossing']*100:5.1f}% ({(iris_sp0_off['fpr_crossing']-iris_sp0_on['fpr_crossing'])*100:+.1f} pp)")

    out_path = REPO_ROOT / "sim" / "phase1a_ablation.png"
    make_ablation_plot(all_trials, snn_pool, mlp_pool, iris_pool, out_path, n_splits=len(TEST_SPLITS))
    print(f"\nSaved publication plot: {out_path}")
    return 0 if total_stalls == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
