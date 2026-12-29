"""Project IRIS-NS (Phase 1A-Temporal — Patch 5) — Identical-Tail Occlusion Benchmark.

Evaluates 4 completely fair, un-poisoned models across 5 disjoint unseen splits
(``n = 120`` clips total) where the final ``150 ms`` (``[0.45, 0.60] s``, 15 frames)
are **mathematically identical in distribution** across both classes:
  - ``LOOM_INTO_OCCLUSION_HAZARD`` (HAZARD): looms in-lane ``[0.00, 0.45] s``,
    then enters ``150 ms`` static-barrier occlusion tail ``[0.45, 0.60] s``.
  - ``CROSS_OR_RECEDE_INTO_OCCLUSION_SAFE`` (BENIGN): crosses laterally (50%)
    or recedes (50%) ``[0.00, 0.45] s``, then enters the exact same-distribution
    ``150 ms`` static-barrier occlusion tail ``[0.45, 0.60] s``.

ALL models are scored strictly on their final ``150 ms`` tail decision under
``20-35%`` event drop + ``2-5%`` clutter + matched ``20%`` feature/symbol dropout:
  1. Stateless 2L MLP (static-trained, tail) — 310 B INT8 (clean static TRAIN_SEEDS)
  2. 3-Frame Stacked MLP (tail) — 726 B INT8 (clean tail windows of temporal TRAIN_SEEDS)
  3. Compact Stateful Elman RNN (13->12->1) — 402 B INT8 (un-poisoned sequence BPTT on tail loss)
  4. IRIS-NS (8 KB high-SNR rho^1 VFT + bit-exact 796 B WFST, 0 multipliers, <= 140 cyc WCET)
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
from sim.pure_snn_baseline import (
    CompactElmanRnnBaseline,
    CompactMlpBaseline,
    StackedMlpBaseline,
    extract_snn_features,
)
from sim.relational_scenarios import (
    IDENTICAL_TAIL_DURATION_S,
    SCENARIO_NAMES,
    TEMPORAL_SCENARIO_NAMES,
    TEMPORAL_TEST_SPLITS,
    TEMPORAL_TRAIN_SEEDS,
    TRAIN_SEEDS,
    Stage1GridObs,
    extract_stage1_observations,
    generate_relational_scenario,
    generate_temporal_scenario,
)
from sim.vft_encoder import VFT_BYTES, VftConfig, VftEncoder
from sim.wfst_parser import RING_BUFFER_BYTES, WfstParser

HAZARD_PREDS = {int(PredicateId.LOOMING_IN_LANE), int(PredicateId.OCCLUDED_HAZARD_RISK)}
SAFE_PREDS = {
    int(PredicateId.OCCLUDED_BARRIER_SAFE),
    int(PredicateId.BENIGN_EXPANSION),
    int(PredicateId.CROSSING_FAST),
}

TAIL_FRAMES = 15  # final 150 ms at 10 ms stride


@dataclass
class TemporalTrialResult:
    scenario: str
    seed: int
    is_hazard: bool
    mlp_static_pred: bool
    mlp_stack3_pred: bool
    rnn_pred: bool
    iris_pred: bool
    syntax_stalls: int


def _load_static_train(seeds: tuple[int, ...] = TRAIN_SEEDS, duration_s: float = 0.50) -> list[tuple[list[Stage1GridObs], bool]]:
    data = []
    for sc in SCENARIO_NAMES:
        for seed in seeds:
            stream = generate_relational_scenario(sc, seed=seed, duration_s=duration_s)
            data.append((extract_stage1_observations(stream, use_imu_comp=True), stream.is_hazard))
    return data


def _load_temporal_split(
    seeds: tuple[int, ...],
    duration_s: float = IDENTICAL_TAIL_DURATION_S,
) -> list[tuple[str, int, bool, list[Stage1GridObs]]]:
    data = []
    for sc in TEMPORAL_SCENARIO_NAMES:
        for seed in seeds:
            stream = generate_temporal_scenario(sc, seed=seed, duration_s=duration_s)
            obs_seq = extract_stage1_observations(stream, use_imu_comp=True)
            data.append((sc, seed, stream.is_hazard, obs_seq))
    return data


def _summarize(trials: list[TemporalTrialResult], attr: str) -> dict[str, float]:
    tp = fp = fn = tn = 0
    for tr in trials:
        pred = bool(getattr(tr, attr))
        if tr.is_hazard:
            tp += int(pred)
            fn += int(not pred)
        else:
            fp += int(pred)
            tn += int(not pred)
    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    f1 = 2.0 * prec * rec / max(1e-12, prec + rec)
    fpr = fp / max(1, fp + tn)
    acc = (tp + tn) / max(1, tp + fp + fn + tn)
    return {"acc": acc, "recall": rec, "precision": prec, "f1": f1, "fpr": fpr}


def _aggregate(sums: list[dict[str, float]]) -> dict[str, tuple[float, float, float, float]]:
    out = {}
    for k in ("acc", "recall", "precision", "f1", "fpr"):
        vals = np.array([s[k] * 100.0 for s in sums], dtype=np.float64)
        out[k] = (float(vals.mean()), float(vals.std(ddof=0)), float(vals.min()), float(vals.max()))
    return out


def _mlp_static_tail_pred(
    mlp: CompactMlpBaseline,
    obs_seq: list[Stage1GridObs],
    rng: np.random.Generator,
    drop_prob: float,
    tail_frames: int = TAIL_FRAMES,
) -> bool:
    probs = []
    for obs in obs_seq[-tail_frames:]:
        f = extract_snn_features(obs)
        if drop_prob > 0.0:
            f = f * (rng.random(f.size) >= drop_prob)
        xn = (f - mlp.feat_mean) / mlp.feat_std
        _, _, p = mlp._forward(xn.reshape(1, -1))
        probs.append(float(p[0, 0]))
    return float(np.mean(probs)) >= 0.50 if probs else False


def run_temporal_split(
    test_data: list[tuple[str, int, bool, list[Stage1GridObs]]],
    mlp_static: CompactMlpBaseline,
    mlp_stack3: StackedMlpBaseline,
    rnn: CompactElmanRnnBaseline,
    drop_prob: float = 0.20,
    tail_frames: int = TAIL_FRAMES,
) -> tuple[list[TemporalTrialResult], dict[str, dict[str, float]]]:
    """Run all 4 un-poisoned models on one identical-tail temporal split."""
    vft = VftEncoder(VftConfig())
    wfst = WfstParser(beam_width=4, state_ttl_ms=50, lambda_drop_q8=48)

    trials: list[TemporalTrialResult] = []
    for sc, seed, is_hz, obs_seq in test_data:
        base_seed = 75_000 + seed * 19 + TEMPORAL_SCENARIO_NAMES.index(sc)
        mlp_static_pred = _mlp_static_tail_pred(mlp_static, obs_seq, np.random.default_rng(base_seed), drop_prob, tail_frames)
        mlp_stack3_pred = mlp_stack3.predict_tail(obs_seq, tail_frames=tail_frames, drop_prob=drop_prob, rng=np.random.default_rng(base_seed))
        rnn_pred = rnn.predict_tail(obs_seq, tail_frames=tail_frames, drop_prob=drop_prob, rng=np.random.default_rng(base_seed))

        # IRIS-NS: strict zero-bypass streaming path evaluated ONLY on final 150 ms tail
        vft.reset()
        wfst.reset()
        rng_sym = np.random.default_rng(base_seed)
        tail_hz = 0
        tail_safe = 0
        tail_start = max(0, len(obs_seq) - tail_frames)

        for idx, obs in enumerate(obs_seq):
            t_ms = int(round(obs.t_s * 1000.0))
            vft.write_vft(obs)
            syms = vft.readout_symbols()
            if drop_prob > 0.0 and len(syms) > 1:
                kept = [s for s in syms if rng_sym.random() >= drop_prob] or [syms[0]]
                if len(kept) >= 2 and rng_sym.random() < 0.25:
                    kept[0], kept[-1] = kept[-1], kept[0]
                syms = kept
            tokens = wfst.step_frame(syms, timestamp_ms=t_ms, ttc_est_ms=obs.ttc_est_ms)
            if idx >= tail_start:
                for tok in tokens:
                    if tok.predicate_id in HAZARD_PREDS:
                        tail_hz += 1
                    elif tok.predicate_id in SAFE_PREDS:
                        tail_safe += 1

        iris_pred = tail_hz > tail_safe
        trials.append(
            TemporalTrialResult(
                scenario=sc,
                seed=seed,
                is_hazard=is_hz,
                mlp_static_pred=mlp_static_pred,
                mlp_stack3_pred=mlp_stack3_pred,
                rnn_pred=rnn_pred,
                iris_pred=iris_pred,
                syntax_stalls=wfst.syntax_stalls,
            )
        )

    summaries = {
        "mlp_static": _summarize(trials, "mlp_static_pred"),
        "mlp_stack3": _summarize(trials, "mlp_stack3_pred"),
        "rnn": _summarize(trials, "rnn_pred"),
        "iris": _summarize(trials, "iris_pred"),
    }
    return trials, summaries


def save_temporal_plot(
    aggs: dict[str, dict[str, tuple[float, float, float, float]]],
    mem_labels: dict[str, str],
    out_path: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(9.2, 4.4))
    keys = ["mlp_static", "mlp_stack3", "rnn", "iris"]
    labels = [
        f"Stateless 2L MLP\n(static-train, tail)\n{mem_labels['mlp_static']}",
        f"3-Frame Stack MLP\n(tail-only, 30 ms)\n{mem_labels['mlp_stack3']}",
        f"Stateful Elman RNN\n(BPTT, 312 MACs)\n{mem_labels['rnn']}",
        f"IRIS-NS (0 MACs)\n(8 KB VFT+WFST)\n{mem_labels['iris']}",
    ]
    x = np.arange(len(labels))
    w = 0.25

    f1_m = [aggs[k]["f1"][0] for k in keys]
    f1_s = [aggs[k]["f1"][1] for k in keys]
    rec_m = [aggs[k]["recall"][0] for k in keys]
    rec_s = [aggs[k]["recall"][1] for k in keys]
    fpr_m = [aggs[k]["fpr"][0] for k in keys]
    fpr_s = [aggs[k]["fpr"][1] for k in keys]

    b1 = ax.bar(x - w, f1_m, w, yerr=f1_s, capsize=3, label="F1 (%)", color="#1f77b4")
    b2 = ax.bar(x, rec_m, w, yerr=rec_s, capsize=3, label="Recall (%)", color="#2ca02c")
    b3 = ax.bar(x + w, fpr_m, w, yerr=fpr_s, capsize=3, label="False Alarm Rate (%)", color="#d62728")

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2.0, min(113.0, h + 3.0), f"{h:.0f}%", ha="center", va="bottom", fontsize=7.5)

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.3)
    ax.set_ylim(0, 124)
    ax.set_ylabel("Percentage (%)")
    ax.set_title("Phase 1A-Temporal (5 Disjoint Splits, n=120): Identical 150 ms Occlusion Tail", fontsize=10.5)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.0), ncol=3, frameon=False, fontsize=8.5)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> int:
    rnn_seeds = (2028, 2029, 2030, 2031, 2032)

    static_train = _load_static_train(TRAIN_SEEDS, duration_s=0.50)
    mlp_static = CompactMlpBaseline()
    mlp_static.fit(static_train)

    temp_train = _load_temporal_split(TEMPORAL_TRAIN_SEEDS, duration_s=IDENTICAL_TAIL_DURATION_S)
    temp_train_pairs = [(obs, hz) for _, _, hz, obs in temp_train]
    mlp_stack3 = StackedMlpBaseline()
    mlp_stack3.fit(temp_train_pairs, tail_frames=TAIL_FRAMES)

    rnns = []
    for sd in rnn_seeds:
        r = CompactElmanRnnBaseline(seed=sd)
        r.fit(temp_train_pairs, tail_frames=TAIL_FRAMES)
        rnns.append(r)

    wfst_tmp = WfstParser()
    iris_bytes = VFT_BYTES + wfst_tmp.total_bytes + RING_BUFFER_BYTES

    split_cache = [_load_temporal_split(sp_seeds, duration_s=IDENTICAL_TAIL_DURATION_S) for sp_seeds in TEMPORAL_TEST_SPLITS]

    # Run primary models (with RNN seed 2028) + collect 5-seed RNN stats across all 5 splits
    all_sums: dict[str, list[dict[str, float]]] = {k: [] for k in ("mlp_static", "mlp_stack3", "rnn", "iris")}
    all_trials: list[TemporalTrialResult] = []
    for td in split_cache:
        tr, sm = run_temporal_split(td, mlp_static, mlp_stack3, rnns[0], drop_prob=0.20, tail_frames=TAIL_FRAMES)
        all_trials.extend(tr)
        for k in all_sums:
            all_sums[k].append(sm[k])

    rnn_seed_means: dict[str, list[float]] = {k: [] for k in ("acc", "recall", "precision", "f1", "fpr")}
    rnn_seed_min_f1: list[float] = []
    rnn_seed_max_fpr: list[float] = []
    for r in rnns:
        per_split = []
        for td in split_cache:
            r_trials = []
            for sc, seed, is_hz, obs_seq in td:
                base_seed = 75_000 + seed * 19 + TEMPORAL_SCENARIO_NAMES.index(sc)
                pred = r.predict_tail(obs_seq, tail_frames=TAIL_FRAMES, drop_prob=0.20, rng=np.random.default_rng(base_seed))
                r_trials.append(TemporalTrialResult(sc, seed, is_hz, False, False, pred, False, 0))
            per_split.append(_summarize(r_trials, "rnn_pred"))
        r_agg = _aggregate(per_split)
        for k in rnn_seed_means:
            rnn_seed_means[k].append(r_agg[k][0])
        rnn_seed_min_f1.append(r_agg["f1"][2])
        rnn_seed_max_fpr.append(r_agg["fpr"][3])

    aggs = {k: _aggregate(v) for k, v in all_sums.items()}
    rnn_5seed = {
        k: (
            float(np.mean(v)),
            float(np.std(v, ddof=0)),
            float(np.min(v)),
            float(np.max(v)),
        )
        for k, v in rnn_seed_means.items()
    }
    aggs["rnn"] = rnn_5seed

    print("=== Project IRIS-NS (Patch 5.1) — Identical-Tail Temporal Benchmark (5 Splits, n=120) ===")
    print(f"Static train   : seeds {TRAIN_SEEDS[0]}..{TRAIN_SEEDS[-1]} ({len(static_train)} clips)")
    print(f"Temporal train : seeds {TEMPORAL_TRAIN_SEEDS[0]}..{TEMPORAL_TRAIN_SEEDS[-1]} ({len(temp_train)} clips)")
    print(f"Test splits    : 5 disjoint blocks ({len(all_trials)} unseen clips) | split-clutter 150 ms tail | matched 20% drop")
    print(f"RNN init seeds : {list(rnn_seeds)} (canonicalized QR sign)")
    print(f"WFST stats     : states={wfst_tmp.num_states}, edges={wfst_tmp.num_edges}, active={wfst_tmp.total_bytes} B, stalls={sum(t.syntax_stalls for t in all_trials)}")
    print()
    hdr = f"{'Model':38s} | {'Acc':>11s} | {'Recall':>11s} | {'F1 (mean+-std, min)':>22s} | {'FPR (mean+-std, max)':>21s} | {'Mem (INT8)':>10s}"
    print(hdr)
    print("-" * len(hdr))
    names = {
        "mlp_static": ("Stateless 2L MLP (static-train, tail)", f"{mlp_static.memory_bytes_int8} B"),
        "mlp_stack3": ("3-Frame Stacked MLP (tail, 30 ms)", f"{mlp_stack3.memory_bytes_int8} B"),
        "rnn": (f"Compact Elman RNN (5-seed, {rnns[0].macs_per_frame} MACs)", f"{rnns[0].memory_bytes_int8} B"),
        "iris": ("IRIS-NS (VFT+WFST, 0 MACs, <=140 cyc)", f"{iris_bytes} B"),
    }
    for k in ("mlp_static", "mlp_stack3", "rnn", "iris"):
        label, mem_s = names[k]
        a, r, f, fp = aggs[k]["acc"], aggs[k]["recall"], aggs[k]["f1"], aggs[k]["fpr"]
        print(
            f"{label:38s} | {a[0]:5.1f}+-{a[1]:4.1f}% | {r[0]:5.1f}+-{r[1]:4.1f}% "
            f"| {f[0]:5.1f}+-{f[1]:4.1f}% (min {f[2]:4.1f}) "
            f"| {fp[0]:5.1f}+-{fp[1]:4.1f}% (max {fp[3]:4.1f}) | {mem_s:>10s}"
        )
    print(f"\nRNN 5-seed per-seed F1 means: {[round(x, 1) for x in rnn_seed_means['f1']]} | worst split F1={min(rnn_seed_min_f1):.1f}%, worst split FPR={max(rnn_seed_max_fpr):.1f}%")

    out_plot = REPO_ROOT / "sim" / "phase1a_temporal.png"
    save_temporal_plot(
        aggs,
        {
            "mlp_static": f"{mlp_static.memory_bytes_int8} B INT8",
            "mlp_stack3": f"{mlp_stack3.memory_bytes_int8} B INT8",
            "rnn": f"{rnns[0].memory_bytes_int8} B INT8",
            "iris": f"{iris_bytes} B",
        },
        out_plot,
    )
    print(f"\nSaved temporal benchmark plot: {out_plot}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
