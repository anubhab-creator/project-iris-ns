"""Project IRIS-NS v2 — PyTorch GPU Training & INT8 Export Script (Colab / Kaggle T4).

Trains ``CausalEventSsmTorch`` (exact layer-for-layer mirror of pure-NumPy
``CausalEventSsmNumpy``) strictly on EV-IMO2v2 ``train/`` splits (hard zero-leak
assertion blocks any ``eval/`` sequence path!), using:
  - ``FocalLoss + DiceLoss`` on pixel-wise Vicon IMO masks (``16x16``)
  - Masked ``SmoothL1Loss`` on metric half-divergence ``s_hat = 1 / TTC``
  - Optional random ``dt`` sampling (``5 / 10 / 20 ms``) for Experiment E2
  - Internal validation early stopping (strictly holding out one ``train/`` clip)
  - INT8 per-tensor export to ``checkpoints/event_ssm_v2_int8.npz``

Usage (Colab / Kaggle T4):
  python scripts/train_event_ssm_colab.py --verify-parity
  python scripts/train_event_ssm_colab.py --train-root data/evimo2/left_camera --out checkpoints/event_ssm_v2_int8.npz
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Sequence

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from sim.stage1_event_ssm import (
    CausalEventSsmNumpy,
    EventSsmConfig,
    build_causal_event_voxel,
    event_ssm_budget_report,
    init_random_weights_fp32,
    save_quantized_npz,
    validate_evimo2_train_paths,
)


def _build_torch_model(cfg: EventSsmConfig):
    """Lazily define PyTorch mirror so CI stays 100% torch-free."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class DepthwiseSepBlock(nn.Module):
        def __init__(self, ci: int, co: int, ng: int) -> None:
            super().__init__()
            self.dw = nn.Conv2d(ci, ci, kernel_size=3, stride=2, padding=1, groups=ci, bias=True)
            self.pw = nn.Conv2d(ci, co, kernel_size=1, stride=1, padding=0, bias=True)
            self.gn = nn.GroupNorm(ng, co, eps=cfg.eps_norm)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return F.silu(self.gn(self.pw(self.dw(x))))

    class CausalEventSsmTorch(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.s1 = DepthwiseSepBlock(cfg.in_channels, cfg.c1, cfg.gn1_groups)
            self.s2 = DepthwiseSepBlock(cfg.c1, cfg.c2, cfg.gn2_groups)
            self.s3 = DepthwiseSepBlock(cfg.c2, cfg.d_model, cfg.gn_d_groups)

            self.mix1_c = nn.Conv2d(cfg.d_model, cfg.d_model, 3, padding=1, bias=True)
            self.mix1_gn = nn.GroupNorm(cfg.gn_d_groups, cfg.d_model, eps=cfg.eps_norm)
            self.mix2_c = nn.Conv2d(cfg.d_model, cfg.d_model, 3, padding=1, bias=True)
            self.mix2_gn = nn.GroupNorm(cfg.gn_d_groups, cfg.d_model, eps=cfg.eps_norm)

            self.log_neg_a = nn.Parameter(torch.linspace(np.log(2.0), np.log(120.0), cfg.ssm_n))
            self.ssm_B = nn.Parameter(torch.randn(cfg.ssm_n, cfg.d_model) / np.sqrt(cfg.d_model))
            self.ssm_C = nn.Parameter(torch.randn(cfg.d_model, cfg.ssm_n) / np.sqrt(cfg.ssm_n))
            self.ssm_D = nn.Parameter(torch.ones(cfg.d_model))
            self.ssm_ln = nn.LayerNorm(cfg.d_model, eps=cfg.eps_norm)
            self.ssm_proj = nn.Conv2d(cfg.d_model, cfg.d_model, 1, bias=True)

            self.ffn_1 = nn.Conv2d(cfg.d_model, cfg.ffn_hidden, 1, bias=True)
            self.ffn_2 = nn.Conv2d(cfg.ffn_hidden, cfg.d_model, 1, bias=True)
            self.ffn_ln = nn.LayerNorm(cfg.d_model, eps=cfg.eps_norm)

            self.head_c1 = nn.Conv2d(cfg.d_model, cfg.d_model, 3, padding=1, bias=True)
            self.head_gn = nn.GroupNorm(cfg.gn_d_groups, cfg.d_model, eps=cfg.eps_norm)
            self.head_out = nn.Conv2d(cfg.d_model, 6, 1, bias=True)

        def forward_step(self, voxel: torch.Tensor, state: torch.Tensor, dt_s: float, return_stages: bool = False):
            """Single causal step: voxel [B, 13, 128, 128], state [B, 16, 16, N]."""
            stages = {}
            x = self.s1(voxel)
            if return_stages:
                stages["DSConv1"] = x
            x = self.s2(x)
            if return_stages:
                stages["DSConv2"] = x
            x = self.s3(x)
            if return_stages:
                stages["DSConv3"] = x

            x = x + F.silu(self.mix1_gn(self.mix1_c(x)))
            if return_stages:
                stages["Mixer1"] = x
            x = x + F.silu(self.mix2_gn(self.mix2_c(x)))
            if return_stages:
                stages["Mixer2"] = x

            u = x.permute(0, 2, 3, 1)  # [B, 16, 16, D]
            a = -torch.exp(self.log_neg_a.double())
            dt_a = float(dt_s) * a
            a_bar = torch.exp(dt_a)
            b_bar = (torch.expm1(dt_a) / a)[:, None] * self.ssm_B.double()
            x_next = state.double() * a_bar + torch.matmul(u.double(), b_bar.T)
            y_ssm = torch.matmul(x_next, self.ssm_C.double().T) + u.double() * self.ssm_D.double()
            y_ln = self.ssm_ln(u + y_ssm.float())
            x = y_ln.permute(0, 3, 1, 2)
            x = x + self.ssm_proj(x)
            if return_stages:
                stages["S5"] = x

            f = self.ffn_2(F.silu(self.ffn_1(x)))
            x = self.ffn_ln((x + f).permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
            if return_stages:
                stages["FFN"] = x

            out = self.head_out(F.silu(self.head_gn(self.head_c1(x))))
            if return_stages:
                stages["Head"] = out
                return out, x_next, stages
            return out, x_next

        def load_numpy_weights(self, w: dict[str, np.ndarray]) -> None:
            sd = {}
            for i in (1, 2, 3):
                sd[f"s{i}.dw.weight"] = torch.from_numpy(w[f"s{i}.dw.w"])
                sd[f"s{i}.dw.bias"] = torch.from_numpy(w[f"s{i}.dw.b"])
                sd[f"s{i}.pw.weight"] = torch.from_numpy(w[f"s{i}.pw.w"])
                sd[f"s{i}.pw.bias"] = torch.from_numpy(w[f"s{i}.pw.b"])
                sd[f"s{i}.gn.weight"] = torch.from_numpy(w[f"s{i}.gn.w"])
                sd[f"s{i}.gn.bias"] = torch.from_numpy(w[f"s{i}.gn.b"])
            for i in (1, 2):
                sd[f"mix{i}_c.weight"] = torch.from_numpy(w[f"mix{i}.w"])
                sd[f"mix{i}_c.bias"] = torch.from_numpy(w[f"mix{i}.b"])
                sd[f"mix{i}_gn.weight"] = torch.from_numpy(w[f"mix{i}.gn.w"])
                sd[f"mix{i}_gn.bias"] = torch.from_numpy(w[f"mix{i}.gn.b"])
            sd["log_neg_a"] = torch.from_numpy(w["ssm.log_neg_a"])
            sd["ssm_B"] = torch.from_numpy(w["ssm.B"])
            sd["ssm_C"] = torch.from_numpy(w["ssm.C"])
            sd["ssm_D"] = torch.from_numpy(w["ssm.D"])
            sd["ssm_ln.weight"] = torch.from_numpy(w["ssm.ln.w"])
            sd["ssm_ln.bias"] = torch.from_numpy(w["ssm.ln.b"])
            sd["ssm_proj.weight"] = torch.from_numpy(w["ssm.proj.w"])
            sd["ssm_proj.bias"] = torch.from_numpy(w["ssm.proj.b"])
            sd["ffn_1.weight"] = torch.from_numpy(w["ffn.w1"])
            sd["ffn_1.bias"] = torch.from_numpy(w["ffn.b1"])
            sd["ffn_2.weight"] = torch.from_numpy(w["ffn.w2"])
            sd["ffn_2.bias"] = torch.from_numpy(w["ffn.b2"])
            sd["ffn_ln.weight"] = torch.from_numpy(w["ffn.ln.w"])
            sd["ffn_ln.bias"] = torch.from_numpy(w["ffn.ln.b"])
            sd["head_c1.weight"] = torch.from_numpy(w["head.c1.w"])
            sd["head_c1.bias"] = torch.from_numpy(w["head.c1.b"])
            sd["head_gn.weight"] = torch.from_numpy(w["head.gn.w"])
            sd["head_gn.bias"] = torch.from_numpy(w["head.gn.b"])
            sd["head_out.weight"] = torch.from_numpy(w["head.out.w"])
            sd["head_out.bias"] = torch.from_numpy(w["head.out.b"])
            self.load_state_dict(sd, strict=True)

        def export_numpy_weights(self) -> dict[str, np.ndarray]:
            sd = {k: v.detach().cpu().numpy().astype(np.float32) for k, v in self.state_dict().items()}
            w: dict[str, np.ndarray] = {}
            for i in (1, 2, 3):
                w[f"s{i}.dw.w"] = sd[f"s{i}.dw.weight"]
                w[f"s{i}.dw.b"] = sd[f"s{i}.dw.bias"]
                w[f"s{i}.pw.w"] = sd[f"s{i}.pw.weight"]
                w[f"s{i}.pw.b"] = sd[f"s{i}.pw.bias"]
                w[f"s{i}.gn.w"] = sd[f"s{i}.gn.weight"]
                w[f"s{i}.gn.b"] = sd[f"s{i}.gn.bias"]
            for i in (1, 2):
                w[f"mix{i}.w"] = sd[f"mix{i}_c.weight"]
                w[f"mix{i}.b"] = sd[f"mix{i}_c.bias"]
                w[f"mix{i}.gn.w"] = sd[f"mix{i}_gn.weight"]
                w[f"mix{i}.gn.b"] = sd[f"mix{i}_gn.bias"]
            w["ssm.log_neg_a"] = sd["log_neg_a"]
            w["ssm.B"] = sd["ssm_B"]
            w["ssm.C"] = sd["ssm_C"]
            w["ssm.D"] = sd["ssm_D"]
            w["ssm.ln.w"] = sd["ssm_ln.weight"]
            w["ssm.ln.b"] = sd["ssm_ln.bias"]
            w["ssm.proj.w"] = sd["ssm_proj.weight"]
            w["ssm.proj.b"] = sd["ssm_proj.bias"]
            w["ffn.w1"] = sd["ffn_1.weight"]
            w["ffn.b1"] = sd["ffn_1.bias"]
            w["ffn.w2"] = sd["ffn_2.weight"]
            w["ffn.b2"] = sd["ffn_2.bias"]
            w["ffn.ln.w"] = sd["ffn_ln.weight"]
            w["ffn.ln.b"] = sd["ffn_ln.bias"]
            w["head.c1.w"] = sd["head_c1.weight"]
            w["head.c1.b"] = sd["head_c1.bias"]
            w["head.gn.w"] = sd["head_gn.weight"]
            w["head.gn.b"] = sd["head_gn.bias"]
            w["head.out.w"] = sd["head_out.weight"]
            w["head.out.b"] = sd["head_out.bias"]
            return w

    return CausalEventSsmTorch()


def verify_torch_numpy_parity(cfg: EventSsmConfig | None = None) -> float:
    """Assert per-stage & physics-head max(|torch - numpy|) < 1e-4 across multi-dt steps."""
    import torch
    import torch.nn.functional as F

    c = cfg or EventSsmConfig()
    w = init_random_weights_fp32(c, seed=42)
    np_model = CausalEventSsmNumpy(weights=w, cfg=c)
    th_model = _build_torch_model(c)
    th_model.load_numpy_weights(w)
    th_model.eval()

    stage_names = ("DSConv1", "DSConv2", "DSConv3", "Mixer1", "Mixer2", "S5", "FFN", "Head")
    head_names = ("p_imo", "s_hat", "vx_comp", "vy_comp", "horiz_edge", "vert_edge", "div_map")
    stage_max = {k: 0.0 for k in stage_names}
    head_max = {k: 0.0 for k in head_names}

    rng = np.random.default_rng(123)
    state_th = torch.zeros((1, 16, 16, c.ssm_n), dtype=torch.float64)
    overall_max = 0.0
    for dt_s in (0.005, 0.010, 0.020):
        vox = rng.normal(0.0, 0.5, size=(13, 128, 128)).astype(np.float32)
        np_res = np_model.forward_voxel(vox, dt_s=dt_s, return_stages=True)
        with torch.no_grad():
            out_th, state_th, th_st = th_model.forward_step(
                torch.from_numpy(vox).unsqueeze(0), state_th, dt_s=dt_s, return_stages=True
            )
            p_imo_t = torch.sigmoid(out_th[0, 0]).numpy()
            s_hat_t = torch.clamp(F.softplus(out_th[0, 1]), 0.0, c.max_div).numpy()
            th_heads = {
                "p_imo": p_imo_t,
                "s_hat": s_hat_t,
                "vx_comp": (out_th[0, 2] * 100.0).numpy(),
                "vy_comp": (out_th[0, 3] * 100.0).numpy(),
                "horiz_edge": torch.sigmoid(out_th[0, 4]).numpy(),
                "vert_edge": torch.sigmoid(out_th[0, 5]).numpy(),
                "div_map": np.where(p_imo_t >= c.p_imo_gate, s_hat_t, np.float32(0.0)),
            }

        np_st = np_res["_stages"]
        for sn in stage_names:
            err = float(np.max(np.abs(np_st[sn] - th_st[sn][0].numpy())))
            stage_max[sn] = max(stage_max[sn], err)
            overall_max = max(overall_max, err)
        for hn in head_names:
            err = float(np.max(np.abs(np_res[hn] - th_heads[hn])))
            head_max[hn] = max(head_max[hn], err)
            overall_max = max(overall_max, err)

    print("[Per-Stage Parity Check — FP32 unquantized weights]")
    for sn in stage_names:
        print(f"  {sn:10s}: max_abs_err = {stage_max[sn]:.3e}")
        assert stage_max[sn] < 1e-4, f"Stage {sn} parity exceeded 1e-4: {stage_max[sn]:.3e}"
    print("[Physics Head Parity Check]")
    for hn in head_names:
        tol = 1e-3 if hn in ("vx_comp", "vy_comp") else 1e-4
        print(f"  {hn:10s}: max_abs_err = {head_max[hn]:.3e} (tol={tol:.0e})")
        assert head_max[hn] < tol, f"Head {hn} parity exceeded {tol:.0e}: {head_max[hn]:.3e}"
    print(f"[Parity Check PASS] overall max(|torch - numpy|) = {overall_max:.3e}")
    return overall_max


EVIMO2_ARCHIVES = {
    "imo_ll": "https://obj.umiacs.umd.edu/evimo2v2npz/npz_left_camera_imo_ll.tar.gz",
    "imo": "https://obj.umiacs.umd.edu/evimo2v2npz/npz_left_camera_imo.tar.gz",
}


def download_evimo2_left_camera(out_root: Path, include_eval: bool = False) -> None:
    """Stream EV-IMO2v2 left_camera NPZ archives from obj.umiacs.umd.edu cleanly.

    By default extracts ONLY ``train/`` sequences (never writes ``eval/`` files to
    disk during training). Pass ``include_eval=True`` to also extract ``eval/``.
    """
    import tarfile
    import urllib.request

    out_root.mkdir(parents=True, exist_ok=True)
    for regime, url in EVIMO2_ARCHIVES.items():
        regime_dir = out_root / regime
        has_train = (regime_dir / "train").exists() and any((regime_dir / "train").rglob("dataset_info.npz"))
        has_eval = (regime_dir / "eval").exists() and any((regime_dir / "eval").rglob("dataset_info.npz"))
        if has_train and (not include_eval or has_eval):
            print(f"[download-evimo2] {regime} already present under {regime_dir}; skipping.")
            continue

        print(f"[download-evimo2] Streaming {url} (include_eval={include_eval})...", flush=True)
        n_extracted = 0
        req = urllib.request.Request(url, headers={"User-Agent": "IRIS-NS-Downloader/2.0"})
        with urllib.request.urlopen(req, timeout=120) as resp:
            with tarfile.open(fileobj=resp, mode="r|gz") as tf:
                for member in tf:
                    if not member.isfile():
                        continue
                    rel = member.name.replace("\\", "/").lstrip("./")
                    # Strip optional leading left_camera/ prefix so layout is <out_root>/<regime>/{train,eval}/<seq>/
                    if rel.startswith("left_camera/"):
                        rel = rel[len("left_camera/") :]
                    parts = rel.split("/")
                    if "eval" in parts and not include_eval:
                        continue
                    if "train" not in parts and "eval" not in parts:
                        continue
                    dest = out_root / rel
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    src = tf.extractfile(member)
                    if src is None:
                        continue
                    with src, dest.open("wb") as dst:
                        while True:
                            chunk = src.read(1 << 20)
                            if not chunk:
                                break
                            dst.write(chunk)
                    n_extracted += 1
        print(f"[download-evimo2] Extracted {n_extracted} files for {regime} -> {regime_dir}", flush=True)


def _discover_train_sequences(train_root: Path) -> list[Path]:
    """Discover ONLY train/ sequences under imo/train/ + imo_ll/train/ (blocks eval/)."""
    cands: list[Path] = []
    for regime in ("imo", "imo_ll"):
        sub = train_root / regime / "train"
        if sub.exists():
            cands.extend(sorted(p for p in sub.iterdir() if p.is_dir() and (p / "dataset_info.npz").exists()))
    validate_evimo2_train_paths(cands)
    if not cands:
        raise FileNotFoundError(f"No EV-IMO2v2 train/ sequences found under {train_root}/{{imo,imo_ll}}/train/")
    return cands


def _select_train_val_split(train_dirs: list[Path]) -> tuple[list[Path], list[Path]]:
    """Hold out one imo/train/ and one imo_ll/train/ sequence for internal val.

    Strictly operates on train/ paths (zero eval/ peeking). Prefers
    ``scene15_dyn_test_03_000000`` (imo/train) and ``scene16_d_dyn_test_03_000000``
    (imo_ll/train) when present, falling back to the last sorted sequence in each
    available regime.
    """
    validate_evimo2_train_paths(train_dirs)
    imo_dirs = [p for p in train_dirs if p.parent.parent.name == "imo"]
    imo_ll_dirs = [p for p in train_dirs if p.parent.parent.name == "imo_ll"]

    val_dirs: list[Path] = []
    if imo_dirs:
        pref_imo = [p for p in imo_dirs if p.name == "scene15_dyn_test_03_000000"]
        val_dirs.append(pref_imo[0] if pref_imo else imo_dirs[-1])
    if imo_ll_dirs:
        pref_ll = [p for p in imo_ll_dirs if p.name == "scene16_d_dyn_test_03_000000"]
        val_dirs.append(pref_ll[0] if pref_ll else imo_ll_dirs[-1])
    if not val_dirs and train_dirs:
        val_dirs.append(train_dirs[-1])

    val_set = set(val_dirs)
    fit_dirs = [p for p in train_dirs if p not in val_set]
    if not fit_dirs:
        fit_dirs = list(train_dirs)
    return fit_dirs, val_dirs


def _pos_bce_dice_loss(logits, targets, pos_weight: float = 12.0):
    import torch
    import torch.nn.functional as F

    pw = logits.new_tensor(float(pos_weight))
    bce = F.binary_cross_entropy_with_logits(logits, targets, pos_weight=pw)
    probs = torch.sigmoid(logits)
    inter = (probs * targets).sum(dim=(1, 2))
    denom = probs.sum(dim=(1, 2)) + targets.sum(dim=(1, 2)) + 1e-5
    dice = (1.0 - (2.0 * inter + 1e-5) / denom).mean()
    return bce + dice


def _binary_auroc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Fast exact Mann-Whitney AUROC (pure NumPy, zero sklearn dependency)."""
    yt = np.asarray(y_true, dtype=bool)
    ys = np.asarray(y_score, dtype=np.float64)
    n_pos = int(np.sum(yt))
    n_neg = int(yt.size - n_pos)
    if n_pos == 0 or n_neg == 0:
        return 0.5
    order = np.argsort(ys, kind="mergesort")
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, ys.size + 1, dtype=np.float64)
    rank_sum_pos = float(np.sum(ranks[yt]))
    return float((rank_sum_pos - n_pos * (n_pos + 1) * 0.5) / float(n_pos * n_neg))


def _calibrate_p_imo_thr(
    val_p_max: np.ndarray,
    val_s_on_p: list[tuple[np.ndarray, np.ndarray]],
    val_hz: np.ndarray,
    val_valid: np.ndarray,
    tau_div: float,
) -> tuple[float, float]:
    """Calibrate p_imo_thr strictly on internal validation split to maximize hazard F1."""
    best_thr = 0.50
    best_f1 = -1.0
    yt = val_hz[val_valid]
    if yt.size == 0 or not np.any(yt):
        return best_thr, 0.0
    for thr in np.linspace(0.15, 0.85, 29):
        preds = np.zeros(len(val_s_on_p), dtype=bool)
        for i, (pm, sh) in enumerate(val_s_on_p):
            act = sh[pm >= thr]
            if act.size >= 4:
                pk = float(np.mean(np.partition(act, -4)[-4:]))
            else:
                pk = float(np.max(act)) if act.size > 0 else 0.0
            preds[i] = pk >= tau_div
        yp = preds[val_valid]
        tp = int(np.sum(yt & yp))
        fp = int(np.sum((~yt) & yp))
        fn = int(np.sum(yt & (~yp)))
        f1 = (2.0 * tp) / max(1, 2 * tp + fp + fn)
        if f1 > best_f1:
            best_f1 = f1
            best_thr = float(thr)
    return best_thr, float(best_f1)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train IRIS-NS v2 Causal Event-SSM on EV-IMO2v2 train/ splits (Colab/Kaggle T4).")
    parser.add_argument("--train-root", "--data-dir", dest="train_root", type=Path, default=Path("data/evimo2/left_camera"))
    parser.add_argument("--download-evimo2", action="store_true", help="Stream EV-IMO2v2 left_camera NPZ archives from obj.umiacs.umd.edu")
    parser.add_argument("--include-eval", action="store_true", help="Also extract eval/ splits when using --download-evimo2")
    parser.add_argument("--out", type=Path, default=Path("checkpoints/event_ssm_v2_int8.npz"))
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--lr", type=float, default=1.5e-3)
    parser.add_argument("--seq-len", type=int, default=16)
    parser.add_argument("--var-dt", action="store_true", help="Sample dt in {5, 10, 20} ms (Experiment E2)")
    parser.add_argument("--verify-parity", action="store_true", help="Verify PyTorch vs NumPy parity (<1e-4) and exit")
    args = parser.parse_args(argv)

    cfg = EventSsmConfig()
    print("Budget report:", event_ssm_budget_report(cfg))
    if args.download_evimo2:
        download_evimo2_left_camera(args.train_root, include_eval=args.include_eval)
    if args.verify_parity:
        verify_torch_numpy_parity(cfg)
        return 0

    import torch
    import torch.nn.functional as F
    from sim.evimo2_loader import (
        extract_imo_foreground_mask,
        interpolate_gyro_to_windows,
        load_evimo2_sequence,
        sample_window_gt_labels,
    )

    # Verify parity before burning GPU cycles
    verify_torch_numpy_parity(cfg)

    train_dirs = _discover_train_sequences(args.train_root)
    fit_dirs, val_dirs = _select_train_val_split(train_dirs)
    validate_evimo2_train_paths(fit_dirs + val_dirs)
    print(f"Train seqs ({len(fit_dirs)}): {[p.name for p in fit_dirs]} | Internal val ({len(val_dirs)}): {[p.name for p in val_dirs]}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = _build_torch_model(cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
    rng = np.random.default_rng(2027)

    # Pre-load sequences once (RAM-safe for EV-IMO2v2 train/)
    def _load_pack(p: Path):
        seq = load_evimo2_sequence(p, apply_refractory=True, dt_ref_us=600, apply_adaptive_baf=True, dt_baf_us=5000, baf_p_target=0.20, keep_gt_samples=0)
        ts = np.arange(0.010, seq.duration_s + 0.005, 0.010)
        ttc_gt, dz_dt, _lab, val = sample_window_gt_labels(seq.gt, ts)
        wx, wy, wz = interpolate_gyro_to_windows(ts, seq.imu_t_s, seq.wx, seq.wy, seq.wz)
        # Pre-extract 16x16 true IMO foreground masks (excludes static room IDs & 0)
        mask_path = p / "dataset_mask.npz"
        masks_16 = None
        if mask_path.exists():
            f_ids = seq.gt.frame_ids
            f_ts = seq.gt.frame_t_s
            m_list = []
            with np.load(str(mask_path)) as m_npz:
                for t_w in ts:
                    j = int(np.clip(np.searchsorted(f_ts, t_w, side="left"), 0, max(0, f_ts.size - 1)))
                    key = f"mask_{int(f_ids[j]):010d}" if f_ids.size > 0 else ""
                    if key in m_npz:
                        raw = extract_imo_foreground_mask(m_npz[key], seq.imo_mask_ids)
                        m16 = raw.reshape(16, 30, 16, 30).mean(axis=(1, 3)) >= 0.10
                        m_list.append(m16.astype(np.float32))
                    else:
                        m_list.append(np.zeros((16, 16), dtype=np.float32))
            masks_16 = np.stack(m_list, axis=0)
        return seq, ts, ttc_gt, dz_dt, val, wx, wy, wz, masks_16

    fit_packs = [_load_pack(p) for p in fit_dirs]
    val_packs = [_load_pack(p) for p in val_dirs]

    # Startup supervision audit: verify positive windows & pixels are genuinely non-zero
    tot_win = tot_hz_win = 0
    tot_pix = tot_pos_pix = 0
    print("\n[Train/Val Supervision Audit — zero eval/ peeking]")
    for tag_p, pk in [(p.name, pk) for p, pk in zip(fit_dirs, fit_packs)] + [(f"VAL:{p.name}", pk) for p, pk in zip(val_dirs, val_packs)]:
        seq_p, ts_p, ttc_p, dz_p, val_p, _wx, _wy, _wz, m16 = pk
        hz_w = val_p & np.isfinite(ttc_p) & (dz_p <= -0.12) & (ttc_p < 1.50)
        n_w = int(np.sum(val_p))
        n_hw = int(np.sum(hz_w))
        if m16 is not None:
            n_px = int(m16.size)
            n_ppx = int(np.sum(m16 > 0.5))
        else:
            n_px = max(1, n_w * 256)
            n_ppx = n_hw * 64
        print(f"  {tag_p:34s}: imo_ids={str(list(seq_p.imo_mask_ids)):14s} | haz_wins={n_hw:3d}/{n_w:4d} ({100*n_hw/max(1,n_w):5.2f}%) | pos_pix={n_ppx:6d}/{n_px:7d} ({100*n_ppx/max(1,n_px):5.2f}%)")
        if not tag_p.startswith("VAL:"):
            tot_win += n_w
            tot_hz_win += n_hw
            tot_pix += n_px
            tot_pos_pix += n_ppx

    raw_pw = float(max(1, tot_pix - tot_pos_pix)) / float(max(1, tot_pos_pix))
    pos_weight = float(np.clip(raw_pw, 2.0, 20.0))
    print(f"  -> Computed pos_weight = {pos_weight:.2f} (raw ratio={raw_pw:.2f}, clamped [2, 20])\n", flush=True)

    # Precompute hazard indices per fit sequence for 50/50 hazard-balanced sampling
    fit_haz_idxs = [
        np.flatnonzero(pk[4] & np.isfinite(pk[2]) & (pk[3] <= -0.12) & (pk[2] < 1.50))
        for pk in fit_packs
    ]

    best_key = (-1.0, -1.0, -float("inf"))  # (hazard_F1, AUROC, -val_loss)
    best_val = float("inf")
    best_f1 = -1.0
    best_auroc = -1.0
    best_thr = 0.50
    best_weights = None
    for ep in range(1, args.epochs + 1):
        model.train()
        tot_loss = 0.0
        n_steps = 0
        for p_idx, (seq, ts, ttc_gt, dz_dt, val, wx, wy, wz, masks_16) in enumerate(fit_packs):
            dt_s = float(rng.choice((0.005, 0.010, 0.020))) if args.var_dt else 0.010
            ev_t = seq.t_us.astype(np.float64) * 1e-6
            f_sc = 0.5 * (seq.intrinsics.fx + seq.intrinsics.fy)
            max_start = max(0, ts.size - args.seq_len)
            h_idxs = fit_haz_idxs[p_idx]
            if h_idxs.size > 0 and rng.random() < 0.50:
                anchor = int(rng.choice(h_idxs))
                off = int(rng.integers(0, args.seq_len))
                start = max(0, min(max_start, anchor - off))
            else:
                start = int(rng.integers(0, max_start + 1))

            state = torch.zeros((1, 16, 16, cfg.ssm_n), dtype=torch.float64, device=device)
            opt.zero_grad()
            ep_loss = 0.0
            for k in range(start, min(ts.size, start + args.seq_len)):
                t_now = float(ts[k])
                i0 = int(np.searchsorted(ev_t, t_now - dt_s, side="right"))
                i1 = int(np.searchsorted(ev_t, t_now, side="right"))
                vox = build_causal_event_voxel(
                    seq.x[i0:i1], seq.y[i0:i1], ev_t[i0:i1], seq.p[i0:i1],
                    t_now_s=t_now, dt_s=dt_s, wx_rad_s=float(wx[k]), wy_rad_s=float(wy[k]), wz_rad_s=float(wz[k]),
                    f_px=f_sc, cx_cam=seq.intrinsics.cx, cy_cam=seq.intrinsics.cy,
                )
                out, state = model.forward_step(torch.from_numpy(vox).unsqueeze(0).to(device), state, dt_s=dt_s)
                if masks_16 is not None:
                    tgt_imo = torch.from_numpy(masks_16[k]).unsqueeze(0).to(device)
                else:
                    tgt_imo = torch.zeros((1, 16, 16), device=device)
                    if val[k] and np.isfinite(ttc_gt[k]) and dz_dt[k] <= -0.12 and ttc_gt[k] <= 1.50:
                        tgt_imo[:, 4:12, 4:12] = 1.0
                tgt_s = torch.zeros((1, 16, 16), device=device)
                approaching = bool(val[k] and np.isfinite(ttc_gt[k]) and dz_dt[k] <= -0.12)
                if approaching:
                    tgt_s = tgt_imo * float(np.clip(1.0 / max(ttc_gt[k], 0.1), 0.0, cfg.max_div))
                l_mask = _pos_bce_dice_loss(out[:, 0], tgt_imo, pos_weight=pos_weight)
                s_hat = torch.clamp(F.softplus(out[:, 1]), 0.0, cfg.max_div)
                fg_m = tgt_imo > 0.5
                bg_m = ~fg_m
                l_s_fg = F.smooth_l1_loss(s_hat[fg_m], tgt_s[fg_m]) if (approaching and fg_m.any()) else s_hat.new_tensor(0.0)
                l_s_bg = torch.abs(s_hat[bg_m]).mean() if bg_m.any() else s_hat.new_tensor(0.0)
                l_s_nonapp_imo = torch.abs(s_hat[fg_m]).mean() if ((not approaching) and fg_m.any()) else s_hat.new_tensor(0.0)
                ep_loss = ep_loss + l_mask + 0.5 * l_s_fg + 0.25 * l_s_bg + 0.25 * l_s_nonapp_imo
            (ep_loss / float(args.seq_len)).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            tot_loss += float(ep_loss.item()) / float(args.seq_len)
            n_steps += 1

        # Full pooled internal validation pass across imo/train + imo_ll/train (never peeks at eval/)
        model.eval()
        with torch.no_grad():
            v_loss = 0.0
            n_val_frames = 0
            val_scores: list[float] = []
            val_s_on_p: list[tuple[np.ndarray, np.ndarray]] = []
            val_gt_masks: list[np.ndarray] = []
            val_hz_parts: list[np.ndarray] = []
            val_valid_parts: list[np.ndarray] = []

            for seq, ts, ttc_gt, dz_dt, val, wx, wy, wz, masks_16 in val_packs:
                ev_t = seq.t_us.astype(np.float64) * 1e-6
                f_sc = 0.5 * (seq.intrinsics.fx + seq.intrinsics.fy)
                state = torch.zeros((1, 16, 16, cfg.ssm_n), dtype=torch.float64, device=device)
                seq_hz = val & np.isfinite(ttc_gt) & (dz_dt <= -0.12) & (ttc_gt < 1.50)
                val_hz_parts.append(seq_hz)
                val_valid_parts.append(val)

                for k in range(ts.size):
                    t_now = float(ts[k])
                    i0 = int(np.searchsorted(ev_t, t_now - 0.010, side="right"))
                    i1 = int(np.searchsorted(ev_t, t_now, side="right"))
                    vox = build_causal_event_voxel(
                        seq.x[i0:i1], seq.y[i0:i1], ev_t[i0:i1], seq.p[i0:i1],
                        t_now_s=t_now, dt_s=0.010, wx_rad_s=float(wx[k]), wy_rad_s=float(wy[k]), wz_rad_s=float(wz[k]),
                        f_px=f_sc, cx_cam=seq.intrinsics.cx, cy_cam=seq.intrinsics.cy,
                    )
                    out, state = model.forward_step(torch.from_numpy(vox).unsqueeze(0).to(device), state, dt_s=0.010)
                    if masks_16 is not None:
                        tgt_imo = torch.from_numpy(masks_16[k]).unsqueeze(0).to(device)
                    else:
                        tgt_imo = torch.zeros((1, 16, 16), device=device)
                        if seq_hz[k]:
                            tgt_imo[:, 4:12, 4:12] = 1.0
                    v_loss += float(_pos_bce_dice_loss(out[:, 0], tgt_imo, pos_weight=pos_weight).item())
                    n_val_frames += 1
                    pm = torch.sigmoid(out[0, 0]).cpu().numpy()
                    sh = torch.clamp(F.softplus(out[0, 1]), 0.0, cfg.max_div).cpu().numpy()
                    val_gt_masks.append(tgt_imo[0].cpu().numpy() > 0.5)
                    val_scores.append(float(np.max(pm)))
                    val_s_on_p.append((pm, sh))

            val_hz = np.concatenate(val_hz_parts, axis=0) if val_hz_parts else np.zeros(0, dtype=bool)
            val_valid = np.concatenate(val_valid_parts, axis=0) if val_valid_parts else np.zeros(0, dtype=bool)
            v_loss /= float(max(1, n_val_frames))
            cur_thr, cur_f1 = _calibrate_p_imo_thr(np.asarray(val_scores), val_s_on_p, val_hz, val_valid, cfg.tau_div)
            iou_inter = 0.0
            iou_union = 0.0
            val_div_list: list[float] = []
            for gt_b, (pm, sh) in zip(val_gt_masks, val_s_on_p):
                pr_b = pm >= cur_thr
                iou_inter += float(np.sum(gt_b & pr_b))
                iou_union += float(np.sum(gt_b | pr_b))
                act = sh[pr_b]
                if act.size >= 4:
                    val_div_list.append(float(np.mean(np.partition(act, -4)[-4:])))
                else:
                    val_div_list.append(float(np.max(act)) if act.size > 0 else 0.0)
            val_div_p = np.asarray(val_div_list, dtype=np.float64)
            haz_m = val_valid & val_hz
            safe_m = val_valid & (~val_hz)
            val_div_hz = float(np.mean(val_div_p[haz_m])) if np.any(haz_m) else 0.0
            val_div_sf = float(np.mean(val_div_p[safe_m])) if np.any(safe_m) else 0.0
            val_auroc = _binary_auroc(val_hz[val_valid], np.asarray(val_scores)[val_valid])
            val_iou = iou_inter / max(1.0, iou_union)

        cur_key = (float(cur_f1), float(val_auroc), -float(v_loss))
        is_best = cur_key > best_key
        if is_best:
            best_key = cur_key
            best_val = v_loss
            best_f1 = cur_f1
            best_auroc = val_auroc
            best_thr = cur_thr
            best_weights = model.export_numpy_weights()

        if ep == 1 or ep % 5 == 0 or is_best:
            star = " *" if is_best else ""
            print(
                f"Epoch {ep:02d}/{args.epochs}{star} | tr={tot_loss / max(1, n_steps):.4f} | val={v_loss:.4f} "
                f"| IoU={val_iou:.3f} | div_haz={val_div_hz:.2f} div_safe={val_div_sf:.2f} "
                f"| AUROC={val_auroc:.3f} | F1={cur_f1:.3f} @ p_thr={cur_thr:.2f}",
                flush=True,
            )

    if best_weights is not None:
        sz = save_quantized_npz(best_weights, args.out, p_imo_thr=best_thr)
        print(
            f"Exported best INT8 checkpoint to {args.out} "
            f"({sz / 1024.0:.1f} KB, best_F1={best_f1:.3f}, best_AUROC={best_auroc:.3f}, "
            f"best_val={best_val:.4f}, p_imo_thr={best_thr:.2f})"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
