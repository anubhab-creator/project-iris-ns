"""Project IRIS-NS (Phase 1A) — Trained Matched-Capacity Pure-SNN Baseline.

A genuinely trained ternary LIF SNN (``W in {-1, 0, +1}``, integer/shift
accumulation) operating on pooled ``16x16`` Stage 1 features (divergence,
speed, and SAE activity) WITHOUT 8 KB VFT spatial-relational hypervector
binding or 12.25 KB WFST relational parsing.

Training protocol (strictly ``TRAIN_SEEDS`` only):
  1. Extract pooled Stage 1 feature vectors per frame from ``TRAIN_SEEDS``.
  2. Fit an L2-regularized linear/logistic classifier in pure NumPy.
  3. Ternary-quantize learned weights to ``{-1, 0, +1}`` via dead-zone
     thresholding and feed them into a leaky integrate-and-fire neuron bank
     (``v_mem = (v_mem - (v_mem >> leak_shift)) + I_syn``).
  4. Calibrate the spike threshold and trial-level decision threshold strictly
     on ``TRAIN_SEEDS`` targeting high hazard recall (>= 92%) while minimizing
     benign FPR (so it cleanly learns to reject ``CROSSING_PERIPHERAL``!).

Zero ground-truth leakage: inference reads ONLY ``Stage1GridObs``.
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from sim.relational_scenarios import Stage1GridObs

NUM_FEATURES = 6


@dataclass
class PureSnnConfig:
    """Configuration for the trained ternary Pure-SNN baseline."""

    lif_leak_shift: int = 2
    lif_v_th: int = 3
    trial_frac_th: float = 0.35
    l2_reg: float = 1e-2
    lr: float = 0.15
    epochs: int = 400
    ternary_tau: float = 0.25


def extract_snn_features(obs: Stage1GridObs) -> np.ndarray:
    """Pool 16x16 Stage 1 divergence, speed, and activity features (no VFT/WFST)."""
    div_sum = float(np.sum(obs.div_map))
    div_max = float(np.max(obs.div_map))
    div_ctr = float(np.mean(obs.div_map[4:12, 4:12]))

    sp = np.hypot(obs.vx_comp, obs.vy_comp)
    sp_nz = sp[sp > 5.0]
    spd_mean = float(np.mean(sp_nz)) if sp_nz.size > 0 else 0.0

    ctr_act = float(np.mean(obs.sae_act[4:12, 3:13]))
    peri_act = float(np.mean(obs.sae_act[[0, 1, 2, 3, 12, 13, 14, 15], :]))
    return np.array([div_sum, div_max, div_ctr, spd_mean, ctr_act, peri_act], dtype=np.float64)


class PureSnnBaseline:
    """Trained ternary LIF SNN looming baseline (no VFT binding, no WFST)."""

    def __init__(self, cfg: PureSnnConfig | None = None) -> None:
        self.cfg = cfg or PureSnnConfig()
        # Default fallback ternary weights (overwritten by fit())
        self.w_ternary = np.array([+1, +1, +1, -1, +1, -1], dtype=np.int8)
        self.feat_mean = np.zeros(NUM_FEATURES, dtype=np.float64)
        self.feat_std = np.ones(NUM_FEATURES, dtype=np.float64)
        self.bias_q: float = 0.0
        self.frame_th: float = 0.0
        self.trial_frac_th: float = self.cfg.trial_frac_th
        self.v_mem: int = 0
        self.is_trained: bool = False

    def reset(self) -> None:
        self.v_mem = 0

    def fit(self, train_obs_seqs: list[tuple[list[Stage1GridObs], bool]]) -> dict[str, float]:
        """Train ternary LIF weights and calibrate threshold on TRAIN_SEEDS only."""
        xs: list[np.ndarray] = []
        ys: list[float] = []
        for obs_seq, is_hazard in train_obs_seqs:
            for obs in obs_seq[4:]:
                xs.append(extract_snn_features(obs))
                ys.append(1.0 if is_hazard else 0.0)

        X = np.vstack(xs)
        y = np.asarray(ys, dtype=np.float64)
        self.feat_mean = X.mean(axis=0)
        self.feat_std = np.maximum(X.std(axis=0), 1e-6)
        Xn = (X - self.feat_mean) / self.feat_std

        # Class-balanced L2-regularized logistic regression (pure NumPy)
        n_pos = max(1.0, float(np.sum(y == 1.0)))
        n_neg = max(1.0, float(np.sum(y == 0.0)))
        sample_w = np.where(y == 1.0, 0.5 * y.size / n_pos, 0.5 * y.size / n_neg)

        w = np.zeros(NUM_FEATURES, dtype=np.float64)
        b = 0.0
        for _ in range(self.cfg.epochs):
            z = np.clip(Xn @ w + b, -20.0, 20.0)
            p = 1.0 / (1.0 + np.exp(-z))
            diff = (p - y) * sample_w
            grad_w = (Xn.T @ diff) / y.size + self.cfg.l2_reg * w
            grad_b = float(np.mean(diff))
            w -= self.cfg.lr * grad_w
            b -= self.cfg.lr * grad_b

        # Ternary quantization W in {-1, 0, +1} (Charter v2.2 hardware constraint)
        max_abs = max(float(np.max(np.abs(w))), 1e-6)
        tau = self.cfg.ternary_tau * max_abs
        self.w_ternary = np.where(w > tau, 1, np.where(w < -tau, -1, 0)).astype(np.int8)
        if not np.any(self.w_ternary):
            self.w_ternary[int(np.argmax(np.abs(w)))] = int(np.sign(w[int(np.argmax(np.abs(w)))]))

        assert np.all(np.isin(self.w_ternary, [-1, 0, 1]))

        # Calibrate LIF bias and trial-level decision threshold strictly on TRAIN_SEEDS
        # Search over (frame_th, trial_frac_th) to achieve train Recall >= 92% with minimum FPR.
        scores_per_trial: list[tuple[np.ndarray, bool]] = []
        all_scores: list[float] = []
        for obs_seq, is_hazard in train_obs_seqs:
            seq_s = []
            for obs in obs_seq[4:]:
                xn = (extract_snn_features(obs) - self.feat_mean) / self.feat_std
                # Quantized integer synaptic drive using ternary weights W in {-1, 0, +1}
                xq = np.clip(np.rint(xn * 2.0), -4, 4).astype(np.int16)
                s_val = float(np.dot(xq, self.w_ternary.astype(np.int16)))
                seq_s.append(s_val)
                all_scores.append(s_val)
            scores_per_trial.append((np.asarray(seq_s, dtype=np.float64), is_hazard))

        arr_s = np.asarray(all_scores, dtype=np.float64)
        best_key = (-1.0, -1.0)
        best_params = (float(np.median(arr_s)), 0.35)
        for q in np.linspace(0.15, 0.80, 27):
            f_th = float(np.quantile(arr_s, q))
            rates_pos, rates_neg = [], []
            for seq_s, is_hz in scores_per_trial:
                v = 0
                spk = 0
                for sv in seq_s:
                    i_syn = int(np.clip(round(sv - f_th + 2.0), -3, 5))
                    v = max(0, v - (v >> self.cfg.lif_leak_shift) + i_syn)
                    if v >= self.cfg.lif_v_th:
                        spk += 1
                        v = 0
                rate = spk / max(1, seq_s.size)
                if is_hz:
                    rates_pos.append(rate)
                else:
                    rates_neg.append(rate)
            rp = np.asarray(rates_pos)
            rn = np.asarray(rates_neg)
            # Small-sample generalization margin on TRAIN_SEEDS:
            # require 100% train recall AND apply a 15% safety margin below the
            # tightest threshold that hits 100% train recall so unseen 20-35% drop
            # test clips stay above >= 85% recall without peeking at TEST_SEEDS.
            valid_ths = [float(t) for t in np.linspace(0.12, 0.70, 30) if float(np.mean(rp >= t)) >= 1.0]
            if not valid_ths:
                continue
            t_th_safe = 0.85 * max(valid_ths)
            fpr = float(np.mean(rn >= t_th_safe))
            margin = float(np.min(rp) - t_th_safe)
            key = (1.0 - fpr, margin)
            if key > best_key:
                best_key = key
                best_params = (f_th, t_th_safe)

        self.frame_th, self.trial_frac_th = best_params
        self.is_trained = True

        # Report train metrics for transparency
        tp = fp = fn = tn = 0
        for obs_seq, is_hazard in train_obs_seqs:
            self.reset()
            spk = sum(1 for obs in obs_seq[4:] if self.step_frame(obs))
            pred = (spk / max(1, len(obs_seq) - 4)) >= self.trial_frac_th
            if is_hazard:
                tp += int(pred)
                fn += int(not pred)
            else:
                fp += int(pred)
                tn += int(not pred)
        rec = tp / max(1, tp + fn)
        fpr = fp / max(1, fp + tn)
        return {"train_recall": rec, "train_fpr": fpr}

    def step_frame(self, obs: Stage1GridObs) -> bool:
        """Advance ternary LIF neuron by one window using integer/shift ops."""
        xn = (extract_snn_features(obs) - self.feat_mean) / self.feat_std
        xq = np.clip(np.rint(xn * 2.0), -4, 4).astype(np.int16)
        raw_drive = float(np.dot(xq, self.w_ternary.astype(np.int16)))
        i_syn = int(np.clip(round(raw_drive - self.frame_th + 2.0), -3, 5))
        self.v_mem = max(0, self.v_mem - (self.v_mem >> self.cfg.lif_leak_shift) + i_syn)
        if self.v_mem >= self.cfg.lif_v_th:
            self.v_mem = 0
            return True
        return False

    def predict_trial(self, obs_seq: list[Stage1GridObs]) -> bool:
        self.reset()
        post = obs_seq[4:]
        if not post:
            return False
        spk = sum(1 for obs in post if self.step_frame(obs))
        return (spk / len(post)) >= self.trial_frac_th
