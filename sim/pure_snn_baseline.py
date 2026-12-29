"""Project IRIS-NS (Phase 1A — Patch 3) — Fair Same-Feature Baselines.

Provides TWO honestly trained, zero-feature-blocking baselines given the EXACT
same Stage 1 observable features that IRIS-NS's Stage 2 VFT encoder receives
(divergence, TTC, central/peripheral activity, horizontal barrier edge density,
bilateral vertical doorway edge cues, and lateral crossing speed cues):

1. ``PureSnnBaseline`` (Same-Feature Ternary LIF SNN):
   - 13 same-feature inputs -> class-balanced L2 logistic regression ->
     ternary quantization ``W in {-1, 0, +1}`` -> integer/shift LIF neuron.
   - Zero grammar, zero 8 KB VFT hypervector binding.

2. ``CompactMlpBaseline`` (Same-Feature 2-Layer Neural Net, pure NumPy):
   - Architecture: ``13 -> 16 (ReLU) -> 1 (sigmoid)`` (241 parameters).
   - Trained with Adam (class-balanced BCE + L2 decay) strictly on
     ``TRAIN_SEEDS``; reports exact parameter count, INT8 quantized byte
     footprint, and FP32 footprint honestly alongside IRIS-NS's memory.

Strict scientific rules:
  - Zero ground-truth leakage: inference reads ONLY ``Stage1GridObs``.
  - Zero peeking at test seeds: all weights and thresholds are fit strictly on
    ``TRAIN_SEEDS``.
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from sim.iris_types import IRIS_TTC_NONE
from sim.relational_scenarios import Stage1GridObs

NUM_FEATURES = 13
FEATURE_NAMES: tuple[str, ...] = (
    "div_sum",
    "div_max",
    "div_ctr_mean",
    "div_ctr_2nd",
    "ttc_inv",
    "spd_mean",
    "spd_cells_120",
    "ctr_act",
    "peri_act",
    "bar_row_max",
    "vert_left",
    "vert_right",
    "vert_sym",
)


def extract_snn_features(obs: Stage1GridObs) -> np.ndarray:
    """Extract the exact 13 Stage 1 observable features available to IRIS-NS.

    No feature blocking: includes divergence, TTC, speed, activity, horizontal
    barrier edge density, and bilateral vertical doorway edge symmetry cues.
    """
    div8 = obs.div_map.reshape(8, 2, 8, 2).mean(axis=(1, 3))
    ver8 = obs.vert_edge.reshape(8, 2, 8, 2).max(axis=(1, 3))
    vx8 = obs.vx_comp.reshape(8, 2, 8, 2).mean(axis=(1, 3))
    vy8 = obs.vy_comp.reshape(8, 2, 8, 2).mean(axis=(1, 3))
    sp8 = np.hypot(vx8, vy8)

    div_sum = float(np.sum(obs.div_map))
    div_max = float(np.max(obs.div_map))
    div_ctr = float(np.mean(obs.div_map[4:12, 4:12]))
    ctr_vals = np.sort(div8[2:6, 2:6].ravel())
    div_ctr_2nd = float(ctr_vals[-2]) if ctr_vals.size >= 2 else float(ctr_vals[-1])

    ttc_inv = (1000.0 / float(obs.ttc_est_ms)) if obs.ttc_est_ms != IRIS_TTC_NONE else 0.0

    sp = np.hypot(obs.vx_comp, obs.vy_comp)
    sp_nz = sp[sp > 5.0]
    spd_mean = float(np.mean(sp_nz)) if sp_nz.size > 0 else 0.0
    spd_cells = float(np.sum(sp8 >= 120.0))

    ctr_act = float(np.mean(obs.sae_act[4:12, 3:13]))
    peri_act = float(np.mean(obs.sae_act[[0, 1, 2, 3, 12, 13, 14, 15], :]))

    # Horizontal barrier cue (same lower-half grid region as VFT)
    bar_row_max = float(np.max(np.sum(obs.horiz_edge[6:16, :] >= 0.35, axis=1)))

    # Bilateral vertical doorway cues (same left/right regions as VFT)
    vert_left = float(np.sum(ver8[:, :3] >= 0.35))
    vert_right = float(np.sum(ver8[:, 5:] >= 0.35))
    vert_sym = min(vert_left, vert_right)

    return np.array(
        [
            div_sum,
            div_max,
            div_ctr,
            div_ctr_2nd,
            ttc_inv,
            spd_mean,
            spd_cells,
            ctr_act,
            peri_act,
            bar_row_max,
            vert_left,
            vert_right,
            vert_sym,
        ],
        dtype=np.float64,
    )


@dataclass
class PureSnnConfig:
    """Configuration for the trained same-feature ternary Pure-SNN baseline."""

    lif_leak_shift: int = 2
    lif_v_th: int = 3
    trial_frac_th: float = 0.35
    l2_reg: float = 1e-2
    lr: float = 0.15
    epochs: int = 500
    ternary_tau: float = 0.22


class PureSnnBaseline:
    """Trained same-feature ternary LIF SNN baseline (no VFT, no WFST)."""

    def __init__(self, cfg: PureSnnConfig | None = None) -> None:
        self.cfg = cfg or PureSnnConfig()
        self.w_ternary = np.zeros(NUM_FEATURES, dtype=np.int8)
        self.feat_mean = np.zeros(NUM_FEATURES, dtype=np.float64)
        self.feat_std = np.ones(NUM_FEATURES, dtype=np.float64)
        self.frame_th: float = 0.0
        self.trial_frac_th: float = self.cfg.trial_frac_th
        self.v_mem: int = 0
        self.is_trained: bool = False

    @property
    def num_params(self) -> int:
        return NUM_FEATURES + 2  # weights + (frame_th, trial_frac_th)

    @property
    def memory_bytes_quantized(self) -> int:
        """2-bit packed ternary weights (4 B) + INT16 norm stats (52 B) + thresholds (4 B)."""
        w_bytes = (NUM_FEATURES * 2 + 7) // 8
        norm_bytes = NUM_FEATURES * 2 * 2  # mean + std (INT16)
        return w_bytes + norm_bytes + 4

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

        n_pos = max(1.0, float(np.sum(y == 1.0)))
        n_neg = max(1.0, float(np.sum(y == 0.0)))
        sample_w = np.where(y == 1.0, 0.5 * y.size / n_pos, 0.5 * y.size / n_neg)

        w = np.zeros(NUM_FEATURES, dtype=np.float64)
        b = 0.0
        for _ in range(self.cfg.epochs):
            z = np.clip(Xn @ w + b, -20.0, 20.0)
            p = 1.0 / (1.0 + np.exp(-z))
            diff = (p - y) * sample_w
            w -= self.cfg.lr * ((Xn.T @ diff) / y.size + self.cfg.l2_reg * w)
            b -= self.cfg.lr * float(np.mean(diff))

        max_abs = max(float(np.max(np.abs(w))), 1e-6)
        tau = self.cfg.ternary_tau * max_abs
        self.w_ternary = np.where(w > tau, 1, np.where(w < -tau, -1, 0)).astype(np.int8)
        if not np.any(self.w_ternary):
            idx = int(np.argmax(np.abs(w)))
            self.w_ternary[idx] = int(np.sign(w[idx]))
        assert np.all(np.isin(self.w_ternary, [-1, 0, 1]))

        scores_per_trial: list[tuple[np.ndarray, bool]] = []
        all_scores: list[float] = []
        for obs_seq, is_hazard in train_obs_seqs:
            seq_s = []
            for obs in obs_seq[4:]:
                xn = (extract_snn_features(obs) - self.feat_mean) / self.feat_std
                xq = np.clip(np.rint(xn * 2.0), -4, 4).astype(np.int16)
                s_val = float(np.dot(xq, self.w_ternary.astype(np.int16)))
                seq_s.append(s_val)
                all_scores.append(s_val)
            scores_per_trial.append((np.asarray(seq_s, dtype=np.float64), is_hazard))

        arr_s = np.asarray(all_scores, dtype=np.float64)
        best_key = (-1.0, -1.0)
        best_params = (float(np.median(arr_s)), 0.35)
        for q in np.linspace(0.20, 0.85, 27):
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
                (rates_pos if is_hz else rates_neg).append(rate)
            rp = np.asarray(rates_pos)
            rn = np.asarray(rates_neg)
            valid_ths = [float(t) for t in np.linspace(0.12, 0.70, 30) if float(np.mean(rp >= t)) >= 1.0]
            if not valid_ths:
                continue
            t_th_safe = 0.88 * max(valid_ths)
            fpr = float(np.mean(rn >= t_th_safe))
            margin = float(np.min(rp) - t_th_safe)
            key = (1.0 - fpr, margin)
            if key > best_key:
                best_key = key
                best_params = (f_th, t_th_safe)

        self.frame_th, self.trial_frac_th = best_params
        self.is_trained = True

        tp = fp = fn = tn = 0
        for obs_seq, is_hazard in train_obs_seqs:
            pred = self.predict_trial(obs_seq)
            if is_hazard:
                tp += int(pred)
                fn += int(not pred)
            else:
                fp += int(pred)
                tn += int(not pred)
        return {
            "train_recall": tp / max(1, tp + fn),
            "train_fpr": fp / max(1, fp + tn),
        }

    def step_frame(self, obs: Stage1GridObs, feat_override: np.ndarray | None = None) -> bool:
        feat = extract_snn_features(obs) if feat_override is None else feat_override
        xn = (feat - self.feat_mean) / self.feat_std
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


@dataclass
class CompactMlpConfig:
    """Configuration for the trained same-feature 2-layer MLP baseline."""

    hidden_dim: int = 16
    lr: float = 0.02
    l2_reg: float = 5e-3
    epochs: int = 250
    seed: int = 2026


class CompactMlpBaseline:
    """Trained same-feature 2-layer ReLU MLP (pure NumPy, zero extra deps).

    Architecture: ``13 -> 16 (ReLU) -> 1 (sigmoid)`` (241 parameters).
    """

    def __init__(self, cfg: CompactMlpConfig | None = None) -> None:
        self.cfg = cfg or CompactMlpConfig()
        h = self.cfg.hidden_dim
        self.w1 = np.zeros((NUM_FEATURES, h), dtype=np.float64)
        self.b1 = np.zeros(h, dtype=np.float64)
        self.w2 = np.zeros((h, 1), dtype=np.float64)
        self.b2 = np.zeros(1, dtype=np.float64)
        self.feat_mean = np.zeros(NUM_FEATURES, dtype=np.float64)
        self.feat_std = np.ones(NUM_FEATURES, dtype=np.float64)
        self.trial_frac_th: float = 0.35
        self.is_trained: bool = False

    @property
    def num_params(self) -> int:
        return int(self.w1.size + self.b1.size + self.w2.size + self.b2.size)

    @property
    def memory_bytes_int8(self) -> int:
        """INT8 quantized weights + FP16 biases + FP16 mean/std normalization stats."""
        w_bytes = self.w1.size + self.w2.size
        b_bytes = (self.b1.size + self.b2.size) * 2
        norm_bytes = NUM_FEATURES * 2 * 2
        return int(w_bytes + b_bytes + norm_bytes)

    @property
    def memory_bytes_fp32(self) -> int:
        """Unquantized FP32 weights, biases, and normalization stats."""
        return int((self.num_params + NUM_FEATURES * 2) * 4)

    def _forward(self, Xn: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        z1 = Xn @ self.w1 + self.b1
        a1 = np.maximum(0.0, z1)
        z2 = np.clip(a1 @ self.w2 + self.b2, -20.0, 20.0)
        p = 1.0 / (1.0 + np.exp(-z2))
        return z1, a1, p

    def fit(self, train_obs_seqs: list[tuple[list[Stage1GridObs], bool]]) -> dict[str, float]:
        """Train 2-layer MLP with Adam strictly on TRAIN_SEEDS."""
        xs: list[np.ndarray] = []
        ys: list[float] = []
        for obs_seq, is_hazard in train_obs_seqs:
            for obs in obs_seq[4:]:
                xs.append(extract_snn_features(obs))
                ys.append(1.0 if is_hazard else 0.0)

        X = np.vstack(xs)
        y = np.asarray(ys, dtype=np.float64).reshape(-1, 1)
        self.feat_mean = X.mean(axis=0)
        self.feat_std = np.maximum(X.std(axis=0), 1e-6)
        Xn = (X - self.feat_mean) / self.feat_std

        n_pos = max(1.0, float(np.sum(y == 1.0)))
        n_neg = max(1.0, float(np.sum(y == 0.0)))
        sw = np.where(y == 1.0, 0.5 * y.shape[0] / n_pos, 0.5 * y.shape[0] / n_neg)

        rng = np.random.default_rng(self.cfg.seed)
        h = self.cfg.hidden_dim
        self.w1 = rng.normal(0.0, np.sqrt(2.0 / NUM_FEATURES), size=(NUM_FEATURES, h))
        self.b1 = np.zeros(h, dtype=np.float64)
        self.w2 = rng.normal(0.0, np.sqrt(2.0 / h), size=(h, 1))
        self.b2 = np.zeros(1, dtype=np.float64)

        params = [self.w1, self.b1, self.w2, self.b2]
        m = [np.zeros_like(p) for p in params]
        v = [np.zeros_like(p) for p in params]
        b1_a, b2_a, eps = 0.9, 0.999, 1e-8
        inv_n = 1.0 / y.shape[0]

        for t in range(1, self.cfg.epochs + 1):
            z1, a1, p_hat = self._forward(Xn)
            dz2 = (p_hat - y) * sw * inv_n
            dw2 = a1.T @ dz2 + self.cfg.l2_reg * self.w2
            db2 = dz2.sum(axis=0)
            da1 = dz2 @ self.w2.T
            dz1 = da1 * (z1 > 0.0)
            dw1 = Xn.T @ dz1 + self.cfg.l2_reg * self.w1
            db1 = dz1.sum(axis=0)

            for idx, (param, grad) in enumerate(zip(params, (dw1, db1, dw2, db2))):
                m[idx] = b1_a * m[idx] + (1.0 - b1_a) * grad
                v[idx] = b2_a * v[idx] + (1.0 - b2_a) * (grad * grad)
                mh = m[idx] / (1.0 - b1_a**t)
                vh = v[idx] / (1.0 - b2_a**t)
                param -= self.cfg.lr * mh / (np.sqrt(vh) + eps)

        # Calibrate trial-level threshold strictly on TRAIN_SEEDS
        rates_pos, rates_neg = [], []
        for obs_seq, is_hz in train_obs_seqs:
            rate = self._trial_prob_rate(obs_seq)
            (rates_pos if is_hz else rates_neg).append(rate)
        rp = np.asarray(rates_pos)
        rn = np.asarray(rates_neg)
        valid_ths = [float(th) for th in np.linspace(0.15, 0.85, 36) if float(np.mean(rp >= th)) >= 1.0]
        if valid_ths:
            # Balance train FPR and unseen-drop recall margin
            best_th = 0.50
            best_fpr = 2.0
            for th in valid_ths:
                fpr = float(np.mean(rn >= th))
                if fpr <= best_fpr:
                    best_fpr = fpr
                    best_th = th
            self.trial_frac_th = float(min(0.65, 0.88 * best_th))
        else:
            self.trial_frac_th = 0.40
        self.is_trained = True

        tp = fp = fn = tn = 0
        for obs_seq, is_hz in train_obs_seqs:
            pred = self.predict_trial(obs_seq)
            if is_hz:
                tp += int(pred)
                fn += int(not pred)
            else:
                fp += int(pred)
                tn += int(not pred)
        return {
            "train_recall": tp / max(1, tp + fn),
            "train_fpr": fp / max(1, fp + tn),
        }

    def _trial_prob_rate(self, obs_seq: list[Stage1GridObs]) -> float:
        post = obs_seq[4:]
        if not post:
            return 0.0
        X = np.vstack([extract_snn_features(o) for o in post])
        Xn = (X - self.feat_mean) / self.feat_std
        _, _, p = self._forward(Xn)
        return float(np.mean(p >= 0.5))

    def predict_trial(self, obs_seq: list[Stage1GridObs]) -> bool:
        return self._trial_prob_rate(obs_seq) >= self.trial_frac_th


# ---------------------------------------------------------------------------
# Phase 1A-Temporal (Patch 5) — Un-Poisoned Short-Window & Stateful Baselines
# ---------------------------------------------------------------------------
class StackedMlpBaseline:
    """3-frame stacked MLP (``39 -> 16 (ReLU) -> 1``) evaluated on the occlusion tail.

    Trained strictly on 3-frame windows *inside* the tail of temporal TRAIN_SEEDS
    with clean labels (still blind to pre-tail history beyond 30 ms).
    """

    def __init__(
        self,
        window: int = 3,
        hidden_dim: int = 16,
        lr: float = 0.015,
        l2_reg: float = 1e-2,
        epochs: int = 250,
        seed: int = 2027,
    ) -> None:
        self.window = window
        self.hidden_dim = hidden_dim
        self.lr = lr
        self.l2_reg = l2_reg
        self.epochs = epochs
        self.seed = seed
        in_dim = NUM_FEATURES * window
        self.w1 = np.zeros((in_dim, hidden_dim), dtype=np.float64)
        self.b1 = np.zeros(hidden_dim, dtype=np.float64)
        self.w2 = np.zeros((hidden_dim, 1), dtype=np.float64)
        self.b2 = np.zeros(1, dtype=np.float64)
        self.feat_mean = np.zeros(NUM_FEATURES, dtype=np.float64)
        self.feat_std = np.ones(NUM_FEATURES, dtype=np.float64)

    @property
    def num_params(self) -> int:
        return int(self.w1.size + self.b1.size + self.w2.size + self.b2.size)

    @property
    def macs_per_frame(self) -> int:
        return int(self.w1.size + self.w2.size)

    @property
    def memory_bytes_int8(self) -> int:
        """INT8 weights + FP16 biases + FP16 per-feature mean/std stats."""
        return int((self.w1.size + self.w2.size) + (self.b1.size + self.b2.size) * 2 + NUM_FEATURES * 4)

    @property
    def memory_bytes_fp32(self) -> int:
        return int((self.num_params + NUM_FEATURES * 2) * 4)

    def _forward(self, Xn: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        z1 = Xn @ self.w1 + self.b1
        a1 = np.maximum(0.0, z1)
        z2 = np.clip(a1 @ self.w2 + self.b2, -20.0, 20.0)
        p = 1.0 / (1.0 + np.exp(-z2))
        return z1, a1, p

    def _stack_tail(self, feats_n: np.ndarray, tail_frames: int) -> np.ndarray:
        n = feats_n.shape[0]
        start = max(self.window - 1, n - tail_frames)
        rows = [feats_n[t - self.window + 1 : t + 1].reshape(-1) for t in range(start, n)]
        return np.vstack(rows)

    def fit(self, train_obs_seqs: list[tuple[list[Stage1GridObs], bool]], tail_frames: int = 15) -> None:
        all_f = [extract_snn_features(o) for seq, _ in train_obs_seqs for o in seq]
        F = np.vstack(all_f)
        self.feat_mean = F.mean(axis=0)
        self.feat_std = np.maximum(F.std(axis=0), 1e-6)

        xs, ys = [], []
        for seq, is_hz in train_obs_seqs:
            fn = (np.vstack([extract_snn_features(o) for o in seq]) - self.feat_mean) / self.feat_std
            st = self._stack_tail(fn, tail_frames=tail_frames)
            xs.append(st)
            ys.append(np.full((st.shape[0], 1), 1.0 if is_hz else 0.0, dtype=np.float64))
        X = np.vstack(xs)
        y = np.vstack(ys)

        rng = np.random.default_rng(self.seed)
        in_dim = NUM_FEATURES * self.window
        self.w1 = rng.normal(0.0, np.sqrt(2.0 / in_dim), size=(in_dim, self.hidden_dim))
        self.b1 = np.zeros(self.hidden_dim, dtype=np.float64)
        self.w2 = rng.normal(0.0, np.sqrt(2.0 / self.hidden_dim), size=(self.hidden_dim, 1))
        self.b2 = np.zeros(1, dtype=np.float64)

        params = [self.w1, self.b1, self.w2, self.b2]
        m = [np.zeros_like(p) for p in params]
        v = [np.zeros_like(p) for p in params]
        b1_a, b2_a, eps = 0.9, 0.999, 1e-8
        inv_n = 1.0 / y.shape[0]
        for t in range(1, self.epochs + 1):
            z1, a1, p_hat = self._forward(X)
            dz2 = (p_hat - y) * inv_n
            dw2 = a1.T @ dz2 + self.l2_reg * self.w2
            db2 = dz2.sum(axis=0)
            da1 = dz2 @ self.w2.T
            dz1 = da1 * (z1 > 0.0)
            dw1 = X.T @ dz1 + self.l2_reg * self.w1
            db1 = dz1.sum(axis=0)
            for idx, (param, grad) in enumerate(zip(params, (dw1, db1, dw2, db2))):
                m[idx] = b1_a * m[idx] + (1.0 - b1_a) * grad
                v[idx] = b2_a * v[idx] + (1.0 - b2_a) * (grad * grad)
                param -= self.lr * (m[idx] / (1.0 - b1_a**t)) / (np.sqrt(v[idx] / (1.0 - b2_a**t)) + eps)

    def predict_tail(
        self,
        obs_seq: list[Stage1GridObs],
        tail_frames: int = 15,
        drop_prob: float = 0.0,
        rng: np.random.Generator | None = None,
    ) -> bool:
        raw = np.vstack([extract_snn_features(o) for o in obs_seq])
        if drop_prob > 0.0 and rng is not None:
            raw = raw * (rng.random(raw.shape) >= drop_prob)
        fn = (raw - self.feat_mean) / self.feat_std
        st = self._stack_tail(fn, tail_frames=tail_frames)
        _, _, p = self._forward(st)
        return float(np.mean(p[:, 0])) >= 0.50


class CompactElmanRnnBaseline:
    """Compact stateful Elman RNN (``13 -> 12 (tanh) -> 1``), pure NumPy BPTT.

    Trained strictly with **un-poisoned sequence-level loss on the final tail
    window** so the recurrent hidden state learns to carry pre-occlusion hazard
    context across the identical 150 ms occlusion tail.
    """

    def __init__(
        self,
        hidden_dim: int = 12,
        lr: float = 0.02,
        l2_reg: float = 2e-3,
        epochs: int = 180,
        seed: int = 2028,
    ) -> None:
        self.hidden_dim = hidden_dim
        self.lr = lr
        self.l2_reg = l2_reg
        self.epochs = epochs
        self.seed = seed
        self.w_xh = np.zeros((NUM_FEATURES, hidden_dim), dtype=np.float64)
        self.w_hh = np.zeros((hidden_dim, hidden_dim), dtype=np.float64)
        self.b_h = np.zeros(hidden_dim, dtype=np.float64)
        self.w_hy = np.zeros((hidden_dim, 1), dtype=np.float64)
        self.b_y = np.zeros(1, dtype=np.float64)
        self.feat_mean = np.zeros(NUM_FEATURES, dtype=np.float64)
        self.feat_std = np.ones(NUM_FEATURES, dtype=np.float64)

    @property
    def num_params(self) -> int:
        return int(self.w_xh.size + self.w_hh.size + self.b_h.size + self.w_hy.size + self.b_y.size)

    @property
    def macs_per_frame(self) -> int:
        return int(self.w_xh.size + self.w_hh.size + self.w_hy.size)

    @property
    def memory_bytes_int8(self) -> int:
        """INT8 weights + FP16 biases + FP16 norm stats + INT8 hidden state."""
        w_bytes = self.w_xh.size + self.w_hh.size + self.w_hy.size
        b_bytes = (self.b_h.size + self.b_y.size) * 2
        norm_bytes = NUM_FEATURES * 4
        return int(w_bytes + b_bytes + norm_bytes + self.hidden_dim)

    @property
    def memory_bytes_fp32(self) -> int:
        return int((self.num_params + NUM_FEATURES * 2 + self.hidden_dim) * 4)

    def fit(self, train_obs_seqs: list[tuple[list[Stage1GridObs], bool]], tail_frames: int = 15) -> None:
        seqs_raw = [np.vstack([extract_snn_features(o) for o in seq]) for seq, _ in train_obs_seqs]
        F = np.vstack(seqs_raw)
        self.feat_mean = F.mean(axis=0)
        self.feat_std = np.maximum(F.std(axis=0), 1e-6)
        seqs_n = [(r - self.feat_mean) / self.feat_std for r in seqs_raw]
        labels = [1.0 if is_hz else 0.0 for _, is_hz in train_obs_seqs]

        rng = np.random.default_rng(self.seed)
        h = self.hidden_dim
        self.w_xh = rng.normal(0.0, 1.0 / np.sqrt(NUM_FEATURES), size=(NUM_FEATURES, h))
        # Canonicalize QR sign ambiguity across Windows/Linux BLAS/LAPACK builds
        q, r = np.linalg.qr(rng.normal(0.0, 1.0, size=(h, h)))
        q = q * np.where(np.diag(r) >= 0.0, 1.0, -1.0)
        self.w_hh = 0.85 * q
        self.b_h = np.zeros(h, dtype=np.float64)
        self.w_hy = rng.normal(0.0, 1.0 / np.sqrt(h), size=(h, 1))
        self.b_y = np.zeros(1, dtype=np.float64)

        params = [self.w_xh, self.w_hh, self.b_h, self.w_hy, self.b_y]
        m = [np.zeros_like(p) for p in params]
        v = [np.zeros_like(p) for p in params]
        b1_a, b2_a, eps = 0.9, 0.999, 1e-8
        inv_s = 1.0 / max(1, len(seqs_n))

        # Full-batch vectorized BPTT over [T, B, F] (exact same math, ~25x faster)
        B = len(seqs_n)
        T = seqs_n[0].shape[0]
        assert all(s.shape[0] == T for s in seqs_n), "All training sequences must share length T"
        X_batch = np.stack(seqs_n, axis=1)  # [T, B, F]
        y_vec = np.asarray(labels, dtype=np.float64)  # [B]
        tail_start = max(0, T - tail_frames)
        tail_scale = 1.0 / max(1, T - tail_start)

        for epoch in range(1, self.epochs + 1):
            hs = np.zeros((T + 1, B, h), dtype=np.float64)
            ps = np.zeros((T, B), dtype=np.float64)
            for t in range(T):
                hs[t + 1] = np.tanh(X_batch[t] @ self.w_xh + hs[t] @ self.w_hh + self.b_h)
            z_tail = np.clip(hs[tail_start + 1 :] @ self.w_hy + self.b_y, -20.0, 20.0)[..., 0]
            ps[tail_start:] = 1.0 / (1.0 + np.exp(-z_tail))

            dw_xh = np.zeros_like(self.w_xh)
            dw_hh = np.zeros_like(self.w_hh)
            db_h = np.zeros_like(self.b_h)
            dw_hy = np.zeros_like(self.w_hy)
            db_y = np.zeros_like(self.b_y)
            dh_next = np.zeros((B, h), dtype=np.float64)

            for t in range(T - 1, -1, -1):
                dh = dh_next
                if t >= tail_start:
                    dz = (ps[t] - y_vec) * tail_scale  # [B]
                    dw_hy += (hs[t + 1].T @ dz)[:, None]
                    db_y += np.sum(dz)
                    dh = dh + dz[:, None] * self.w_hy.T
                dtanh = dh * (1.0 - hs[t + 1] * hs[t + 1])  # [B, h]
                dw_xh += X_batch[t].T @ dtanh
                dw_hh += hs[t].T @ dtanh
                db_h += np.sum(dtanh, axis=0)
                dh_next = dtanh @ self.w_hh.T

            grads = [
                dw_xh * inv_s + self.l2_reg * self.w_xh,
                dw_hh * inv_s + self.l2_reg * self.w_hh,
                db_h * inv_s,
                dw_hy * inv_s + self.l2_reg * self.w_hy,
                db_y * inv_s,
            ]
            # Global gradient norm clip for BPTT stability
            gnorm = float(np.sqrt(sum(float(np.sum(g * g)) for g in grads)))
            if gnorm > 5.0:
                grads = [g * (5.0 / gnorm) for g in grads]

            for idx, (param, grad) in enumerate(zip(params, grads)):
                m[idx] = b1_a * m[idx] + (1.0 - b1_a) * grad
                v[idx] = b2_a * v[idx] + (1.0 - b2_a) * (grad * grad)
                param -= self.lr * (m[idx] / (1.0 - b1_a**epoch)) / (np.sqrt(v[idx] / (1.0 - b2_a**epoch)) + eps)

    def predict_tail(
        self,
        obs_seq: list[Stage1GridObs],
        tail_frames: int = 15,
        drop_prob: float = 0.0,
        rng: np.random.Generator | None = None,
    ) -> bool:
        raw = np.vstack([extract_snn_features(o) for o in obs_seq])
        if drop_prob > 0.0 and rng is not None:
            raw = raw * (rng.random(raw.shape) >= drop_prob)
        X = (raw - self.feat_mean) / self.feat_std
        h = np.zeros(self.hidden_dim, dtype=np.float64)
        tail_start = max(0, X.shape[0] - tail_frames)
        probs = []
        for t in range(X.shape[0]):
            h = np.tanh(X[t] @ self.w_xh + h @ self.w_hh + self.b_h)
            if t >= tail_start:
                z = float(np.clip((h @ self.w_hy + self.b_y)[0], -20.0, 20.0))
                probs.append(1.0 / (1.0 + np.exp(-z)))
        return float(np.mean(probs)) >= 0.50 if probs else False
