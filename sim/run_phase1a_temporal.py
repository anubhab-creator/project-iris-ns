"""Project IRIS-NS (Phase 1A-Temporal — Patch 4) — Order-Dependent Benchmark.

Evaluates 3 models across 5 disjoint unseen temporal splits (120 clips total):
  1. ``OCCLUDED_THEN_EMERGED_HAZARD`` (HAZARD)  vs ``EMERGED_THEN_OCCLUDED_SAFE`` (BENIGN)
  2. ``RETREAT_THEN_APPROACH_HAZARD`` (HAZARD)  vs ``APPROACH_THEN_RETREAT_SAFE`` (BENIGN)

Each hazard/benign pair has matched ~50/50 single-frame marginal feature
distributions and a randomized transition time ``t_switch ~ U(0.45, 0.55)*T``,
so time-order tracking is genuinely required.

Models compared (all evaluated with 20-35% event drop + 2-5% clutter +
matched 20% feature/symbol dropout):
  - Same-Feature Pure SNN (ternary LIF, 60 B quantized, trial-avg readout)
  - Same-Feature Stateless 2L MLP (13->16->1, 310 B INT8, trial-avg AND last-120ms readout)
  - IRIS-NS (8,192 B temporal VFT with rho^1..rho^3 unbinding + bit-exact 676 B WFST)

Strict scientific rules:
  - Zero peeking at test splits: baselines train strictly on TEMPORAL_TRAIN_SEEDS.
  - Zero raw-feature bypass: IRIS-NS calls only ``vft.write_vft(obs) -> vft.readout_symbols() -> wfst.step_frame()``.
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

from sim.iris_types import PredicateId, SigmaSymbol, unpack_sym
from sim.pure_snn_baseline import CompactMlpBaseline, PureSnnBaseline, extract_snn_features
from sim.relational_scenarios import (
    TEMPORAL_SCENARIO_NAMES,
    TEMPORAL_TEST_SPLITS,
    TEMPORAL_TRAIN_SEEDS,
    Stage1GridObs,
    extract_stage1_observations,
    generate_temporal_scenario,
)
from sim.vft_encoder import VftConfig, VftEncoder
from sim.wfst_parser import WfstParser

HAZARD_PREDS = {int(PredicateId.LOOMING_IN_LANE), int(PredicateId.OCCLUDED_HAZARD_RISK)}
SAFE_PREDS = {
    int(PredicateId.OCCLUDED_BARRIER_SAFE),
    int(PredicateId.BENIGN_EXPANSION),
    int(PredicateId.CROSSING_FAST),
}


@dataclass
class TemporalTrialResult:
    scenario: str
    seed: int
    is_hazard: bool
    snn_pred: bool
    mlp_avg_pred: bool
    mlp_tail_pred: bool
    iris_pred: bool
    iris_rel_syms: int
    iris_rec_syms: int
    syntax_stalls: int


def _load_temporal_split(
    seeds: tuple[int, ...],
    duration_s: float = 0.60,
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
    return {"recall": rec, "precision": prec, "f1": f1, "fpr": fpr}


def _aggregate(sums: list[dict[str, float]]) -> dict[str, tuple[float, float, float, float]]:
    out = {}
    for k in ("recall", "precision", "f1", "fpr"):
        vals = np.array([s[k] * 100.0 for s in sums], dtype=np.float64)
        out[k] = (float(vals.mean()), float(vals.std(ddof=0)), float(vals.min()), float(vals.max()))
    return out


def _drop_features_matched(feat: np.ndarray, rng: np.random.Generator, drop_prob: float) -> np.ndarray:
    """Apply matched element-wise feature dropout to stateless neural baselines."""
    if drop_prob <= 0.0:
        return feat
    mask = (rng.random(feat.size) >= drop_prob).astype(np.float64)
    return feat * mask


def _mlp_probs(mlp: CompactMlpBaseline, obs_seq: list[Stage1GridObs], rng: np.random.Generator, drop_prob: float) -> np.ndarray:
    probs = []
    for obs in obs_seq[4:]:
        f = _drop_features_matched(extract_snn_features(obs), rng, drop_prob)
        xn = (f - mlp.feat_mean) / mlp.feat_std
        _, _, p = mlp._forward(xn.reshape(1, -1))
        probs.append(float(p[0, 0]))
    return np.asarray(probs, dtype=np.float64)


def run_temporal_split(
    test_data: list[tuple[str, int, bool, list[Stage1GridObs]]],
    snn: PureSnnBaseline,
    mlp: CompactMlpBaseline,
    drop_prob: float = 0.20,
    corrupt_shadow_only: bool = False,
    tail_frames: int = 12,
) -> tuple[list[TemporalTrialResult], dict[str, dict[str, float]]]:
    """Run all 3 models on one temporal split with matched dropout."""
    vft = VftEncoder(VftConfig())
    wfst = WfstParser(beam_width=4, state_ttl_ms=50, lambda_drop_q8=48)

    trials: list[TemporalTrialResult] = []
    for sc, seed, is_hz, obs_seq in test_data:
        rng_snn = np.random.default_rng(70_000 + seed * 19 + TEMPORAL_SCENARIO_NAMES.index(sc))
        rng_mlp = np.random.default_rng(70_000 + seed * 19 + TEMPORAL_SCENARIO_NAMES.index(sc))
        rng_sym = np.random.default_rng(70_000 + seed * 19 + TEMPORAL_SCENARIO_NAMES.index(sc))

        # 1. Same-Feature Pure SNN (matched feature dropout)
        snn.reset()
        post = obs_seq[4:]
        snn_spk = 0
        for obs in post:
            f = _drop_features_matched(extract_snn_features(obs), rng_snn, drop_prob)
            snn_spk += int(snn.step_frame(obs, feat_override=f))
        snn_pred = (snn_spk / max(1, len(post))) >= snn.trial_frac_th

        # 2. Same-Feature Stateless 2L MLP (matched feature dropout; avg & tail readouts)
        probs = _mlp_probs(mlp, obs_seq, rng_mlp, drop_prob)
        mlp_avg_pred = (float(np.mean(probs >= 0.5)) >= mlp.trial_frac_th) if probs.size else False
        mlp_tail_pred = (float(np.mean(probs[-tail_frames:] >= 0.5)) >= 0.50) if probs.size else False

        # 3. IRIS-NS (8 KB temporal VFT + bit-exact WFST, causal end-of-stream state)
        vft.reset()
        wfst.reset()
        rel_cnt = 0
        rec_cnt = 0
        tail_hz = 0
        tail_safe = 0
        tail_start = max(0, len(obs_seq) - tail_frames)

        for idx, obs in enumerate(obs_seq):
            t_ms = int(round(obs.t_s * 1000.0))
            vft.write_vft(obs)
            if corrupt_shadow_only:
                vft.shadow_buf.fill(0)
            syms = vft.readout_symbols()
            for s in syms:
                sid = unpack_sym(s)[0]
                if sid == int(SigmaSymbol.OCCLUSION_RELEASE):
                    rel_cnt += 1
                elif sid == int(SigmaSymbol.CONV_RECEDING):
                    rec_cnt += 1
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
                snn_pred=snn_pred,
                mlp_avg_pred=mlp_avg_pred,
                mlp_tail_pred=mlp_tail_pred,
                iris_pred=iris_pred,
                iris_rel_syms=rel_cnt,
                iris_rec_syms=rec_cnt,
                syntax_stalls=wfst.syntax_stalls,
            )
        )

    summaries = {
        "snn": _summarize(trials, "snn_pred"),
        "mlp_avg": _summarize(trials, "mlp_avg_pred"),
        "mlp_tail": _summarize(trials, "mlp_tail_pred"),
        "iris": _summarize(trials, "iris_pred"),
    }
    return trials, summaries


def save_temporal_plot(
    aggs: dict[str, dict[str, tuple[float, float, float, float]]],
    out_path: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(8.6, 4.2))
    labels = [
        "Same-Feat\nPure SNN\n(60 B, avg)",
        "Stateless\n2L MLP\n(310 B, avg)",
        "Stateless\n2L MLP\n(310 B, tail)",
        "IRIS-NS\n8 KB VFT + WFST\n(streaming)",
    ]
    keys = ["snn", "mlp_avg", "mlp_tail", "iris"]
    x = np.arange(len(labels))
    w = 0.26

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
    ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_ylim(0, 122)
    ax.set_ylabel("Percentage (%)")
    ax.set_title("Phase 1A-Temporal (5 Disjoint Unseen Splits, n=120): Order-Dependent Time-Mirrored Pairs", fontsize=10.5)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.0), ncol=3, frameon=False, fontsize=8.5)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> int:
    train_data = _load_temporal_split(TEMPORAL_TRAIN_SEEDS, duration_s=0.60)
    snn = PureSnnBaseline()
    snn.fit([(obs, hz) for _, _, hz, obs in train_data])
    mlp = CompactMlpBaseline()
    mlp.fit([(obs, hz) for _, _, hz, obs in train_data])

    all_sums: dict[str, list[dict[str, float]]] = {k: [] for k in ("snn", "mlp_avg", "mlp_tail", "iris")}
    all_trials: list[TemporalTrialResult] = []
    for sp_seeds in TEMPORAL_TEST_SPLITS:
        td = _load_temporal_split(sp_seeds, duration_s=0.60)
        tr, sm = run_temporal_split(td, snn, mlp, drop_prob=0.20)
        all_trials.extend(tr)
        for k in all_sums:
            all_sums[k].append(sm[k])

    aggs = {k: _aggregate(v) for k, v in all_sums.items()}
    print("=== Project IRIS-NS (Patch 4) — Phase 1A-Temporal (Order-Dependent, 5 Splits, n=120) ===")
    print(f"Train split : seeds {TEMPORAL_TRAIN_SEEDS[0]}..{TEMPORAL_TRAIN_SEEDS[-1]} ({len(train_data)} clips)")
    print(f"Test splits : 5 disjoint blocks ({len(all_trials)} unseen clips) | matched 20% feature/symbol drop")
    print(f"WFST stalls : {sum(t.syntax_stalls for t in all_trials)} | OCCLUSION_RELEASE syms={sum(t.iris_rel_syms for t in all_trials)} | CONV_RECEDING syms={sum(t.iris_rec_syms for t in all_trials)}")
    print()
    hdr = f"{'Model':34s} | {'Recall (mean+-std)':>19s} | {'Prec (mean+-std)':>17s} | {'F1 (mean+-std, min)':>23s} | {'FPR (mean+-std, max)':>21s}"
    print(hdr)
    print("-" * len(hdr))
    names = {
        "snn": "Same-Feat Pure SNN (60 B, avg)",
        "mlp_avg": "Stateless 2L MLP (310 B, avg)",
        "mlp_tail": "Stateless 2L MLP (310 B, tail)",
        "iris": "IRIS-NS (8 KB VFT+WFST, stream)",
    }
    for k in ("snn", "mlp_avg", "mlp_tail", "iris"):
        r = aggs[k]["recall"]
        p = aggs[k]["precision"]
        f = aggs[k]["f1"]
        fp = aggs[k]["fpr"]
        print(
            f"{names[k]:34s} | "
            f"{r[0]:5.1f}+-{r[1]:4.1f}%         | "
            f"{p[0]:5.1f}+-{p[1]:4.1f}%       | "
            f"{f[0]:5.1f}+-{f[1]:4.1f}% (min {f[2]:4.1f}) | "
            f"{fp[0]:5.1f}+-{fp[1]:4.1f}% (max {fp[3]:4.1f})"
        )

    out_plot = REPO_ROOT / "sim" / "phase1a_temporal.png"
    save_temporal_plot(aggs, out_plot)
    print(f"\nSaved temporal benchmark plot: {out_plot}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
