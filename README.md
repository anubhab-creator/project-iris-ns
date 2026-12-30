# Project IRIS-NS (Charter v2.2)

Event-Driven Neuromorphic Vision & Bounded Neuro-Symbolic Scene-Graph Parser.

## Repository Layout

- `include/iris_ns_types.h` — C99/C11 packed structs (`wfst_edge_t`, `iris_scene_token_t`), 64-symbol terminal alphabet enum, and `_Static_assert` size/offset checks.
- `rtl/iris_ns_pkg.sv` — Bit-exact SystemVerilog-2012 package mirroring the C header and Python structs.
- `rtl/token_ring_buf.sv` — `128 × 64-bit` (`1,024 B`) dual-port BRAM/EBR circular ring buffer with write-through bypass, overwrite-oldest policy, and formal symbolic FIFO data-integrity scoreboard (`*anyseq*`).
- `rtl/wfst_parser.sv` — Pipelined `K = 4` Viterbi beam WFST parser (`ST_INS_CMP → ST_INS_RANK → ST_INS_WR`, `50 ms` TTL, wildcard skip `8'hFF`, Q0.8 cost, `1,024 B` ROM ≤ `12.25 KB`, unbounded formal ranking proof `f_rem' < f_rem`).
- `rtl/iris_stage3_top.sv` — Stage 3 top-level connecting `wfst_parser` to `token_ring_buf`.
- `rtl/iris_stage3_up5k_pinwrap.sv` & `rtl/upduino_v31.pcf` — 25-pin byte-serial Lattice iCE40 UP5K `sg48` wrapper (`25 / 39` user I/O pins) with conflict-free UPduino v3.1 pin constraints.
- `rtl/tb_iris_stage3.sv` & `rtl/tb_iris_stage3_pinwrap.sv` — Self-checking testbenches verifying 100% bit-exact token parity between Python and RTL.
- `rtl/formal/` — SymbiYosys (`.sby`) unbounded k-induction (`prove`) and non-vacuity (`cover`) flows for `token_ring_buf`, `wfst_parser`, and `iris_stage3_top`.
- `rtl/synth_up5k.ys`, `rtl/synth_up5k_pinwrap.ys`, `rtl/pnr_up5k.sh` — Yosys + 5-seed `nextpnr-ice40` + `icetime` synthesis, P&R, and STA flow (`12 MHz` native UPduino gate).
- `sim/iris_types.py` — Python `dataclasses` + little-endian `struct` (`<BBBBBB` / `<BBBBHH`) pack/unpack helpers.
- `sim/event_gen.py` & `sim/tier1_divergence.py` — Synthetic `320×320` event generator and blind Tier 1 IMU-compensated divergence / TTC estimator (with causal `2×5 ms` sub-windowing and bilateral peripheral FOE forward-ego subtraction).
- `sim/relational_scenarios.py` — Randomized 4-scenario static benchmark (`TRAIN_SEEDS = 0..14`, 5 disjoint test splits `n = 200`, `80–200 deg/s` uniform rotation, `20–35%` event drop, `2–5%` clutter) + identical-tail `150 ms` occlusion Phase 1A-Temporal benchmark (`n = 120`).
- `sim/vft_encoder.py` — Stage 2 genuinely leaky ternary LIF SNN (no `*2` instant-fire shortcut) + causally coupled `8,192 B` VFT (`active_buf` `rho^0` + exact 1-step high-SNR `shadow_buf = rho^1(prev_active)` unbinding, `>= 304/512`; zero `obs` argument on `readout_symbols()`).
- `sim/wfst_parser.py` — Bit-exact Python reference matching `rtl/wfst_parser.sv` 1-for-1 (`12` states, `90` packed 6-byte edges, `796 B` active / `1,024 B` padded ROM, `0` Python-only shortcuts; `S_OCCL_HAZARD <-> S_OCCL_HOLD` persists hazard state across `150 ms+` occlusion).
- `sim/pure_snn_baseline.py` — Fair same-feature 13-input baselines trained strictly on clean splits: ternary LIF `PureSnnBaseline` (`60 B`), `CompactMlpBaseline` (`13→16→1`, `241` params, `310 B` INT8), `StackedMlpBaseline` (`39→16→1`, `726 B` INT8), and un-poisoned BPTT `CompactElmanRnnBaseline` (`13→12→1`, `402 B` INT8, `312` MACs/frame).
- `sim/run_phase1a_ablation.py` & `sim/run_phase1a_temporal.py` — 5-split static and order-dependent temporal ablation runners generating `sim/phase1a_ablation.png` and `sim/phase1a_temporal.png`.
- `sim/dsec_loader.py`, `sim/run_phase1c_dsec.py`, `sim/video_to_events.py`, `sim/run_video_demo.py` — Phase 1C DSEC-Detection loader (with RANSAC ego-motion fallback) and log-intensity video-to-DVS emulator + annotated MP4 runner.
- `sim/evimo2_loader.py`, `sim/run_phase2a_evimo2.py` — Phase 2A real EV-IMO2v2 loader (`640×480 → 320×320` ray-invariant crop+scale, `R_cam_imu = diag(-1,-1,+1)` IMU alignment, `60 Hz` Vicon depth/mask TTC GT, opt-in causal `3×3` DVS BAF) and held-out `train/ → eval/` benchmark runner.
- `tests/` — Automated `pytest` suite (`test_formal.py`, `test_phase0.py`, `test_phase1a.py`, `test_phase1b.py`, `test_phase1c.py`, `test_video_pipeline.py`, `test_evimo2.py`).
- `.github/workflows/iris_ci.yml` — Linux EDA CI running SymbiYosys unbounded `prove` + 2 negative fault-injection tests, full `pytest` (`0` skipped), Yosys UP5K synth, and 5-seed UPduino v3.1 P&R + `icetime`.

## Bit-Exact Shared Data Contracts (v2.2)

| Structure | Size | Budget | Layout |
|---|---|---|---|
| Terminal symbol (`Sigma`) | 1 B | 64 symbols | `(symbol_id << 2) \| (conf & 0x3)` |
| `wfst_edge_t` | 6 B packed | ≤ 2,048 edges = 12 KB (+ 256 B index) | `src_state`, `in_sym`, `dst_state`, `out_pred_urg`, `cost_q8`, `flags_ttl` |
| `iris_scene_token_t` | 8 B packed (LE) | 128-entry ring buffer = 1 KB | `track_subject`, `predicate_id`, `sector_obj`, `urgency_conf`, `ttc_ms` (u16), `timestamp_ms` (u16) |

## Verified Post-Audit Metrics

### Phase 0 — Tier 1 IMU-Compensated Divergence & TTC (Multi-Seed Robustness)

| Seed Set | Clutter Rejection (`≥ 85%`) | TTC MAE `[0.3, 1.2] s` (`< 15%`, `20%` drop) |
|---|---|---|
| `seeds 200..209` (before hardening) | `94.50 ± 4.20%` (min `86.0%`, `10/10`) | `14.32 ± 3.38%` (max `21.47%`, `6/10`) |
| `seeds 200..209` (after hardening) | `95.00 ± 3.63%` (min `86.0%`, `10/10`) | `10.78 ± 2.76%` (max `16.50%`, `9/10`) |
| `seeds 400..409` (unseen holdout) | `94.30 ± 2.87%` (min `90.0%`, `10/10`) | `9.97 ± 2.75%` (max `15.90%`, `9/10`) |

### Phase 1A Static — Fair 13-Feature Comparison (5 Disjoint Splits, `n = 200` Unseen Clips)

All models receive the exact same 13 Stage 1 features (`TRAIN_SEEDS = 0..14`). IRIS-NS uses the genuinely leaky ternary LIF (no `*2` shortcut), causal `8,192 B` high-SNR `rho^1` VFT (zero `obs` bypass), and 12-state bit-exact `796 B` WFST under `20–35%` event drop + `20%` symbol drop/reorder:

| Model | Recall (`mean±std`, min) | Precision | F1 (`mean±std`, min) | Trap FPR (max) | Bar / Door / Cross | Memory | Formal WCET |
|---|---:|---:|---:|---:|---:|---:|---|
| Same-Feat Pure SNN (ternary LIF) | `94.0 ± 4.9%` (`90.0`) | `77.4 ± 4.0%` | `84.7 ± 1.9%` (`81.8`) | `4.0 ± 3.7%` (`10.0`) | `8.0 / 0.0 / 20.0%` | `60 B` | None |
| Same-Feat 2L MLP (`13→16→1`) | `96.0 ± 4.9%` (`90.0`) | `94.8 ± 6.7%` | **`95.1 ± 2.9%`** (`90.9`) | **`2.0 ± 4.0%`** (`10.0`) | `4.0 / 0.0 / 2.0%` | **`310 B` INT8** | None |
| IRIS-NS (`8 KB` VFT + WFST) | `88.0 ± 14.7%` (`60.0`) | `71.7 ± 9.2%` | `78.4 ± 9.9%` (`63.2`) | `14.0 ± 4.9%` (`20.0`) | `28.0 / 0.0 / 8.0%` | `10,012 B` | `≤ 140 cyc` |

*Honest Pareto note:* On static 4-class clips, the compact `310 B INT8` 2-layer MLP outperforms IRIS-NS on F1, Trap FPR, and parameter bytes. Removing the `*2` instant-fire shortcut (Patch 4) and enabling occlusion hazard persistence (`S_OCCL_HAZARD <-> S_OCCL_HOLD`, Patch 5) raised static `OCCLUDED_BARRIER_SAFE` FPR honestly from `10.0%` (Patch 3) to `28.0%` under `20–35%` event drop.

*Causal ablations (Split 0, `n = 40`):* `VFT zeroed` and `VFT inverted` both collapse F1 from `90.9%` to **`0.0%`** (`-90.9 pp`); disabling IMU compensation drops F1 to `80.0%` (`-10.9 pp`) and spikes Crossing FPR from `0.0%` to **`20.0%`** (`+20.0 pp`).

### Phase 1A-Temporal — Identical `150 ms` Occlusion Tail (5 Disjoint Splits, `n = 120` Unseen Clips)

The final `150 ms` (`[0.45, 0.60] s`, 15 frames) use **independent pre-tail/tail drop and clutter RNG draws** (`Cohen's d = +0.0019` on raw tail event count across `n = 250 + 250`: Hazard `9,901.06` vs. Benign `9,898.64`) across `LOOM_INTO_OCCLUSION_HAZARD` and `CROSS_OR_RECEDE_INTO_OCCLUSION_SAFE`. All 4 models are **un-poisoned** and evaluated strictly on their final `150 ms` tail decision under `20–35%` event drop and matched `20%` feature/symbol dropout (`CompactElmanRnnBaseline` reported across 5 canonicalized-QR init seeds `2028..2032`):

| Model | Acc (`mean±std`) | Recall | F1 (`mean±std`, min) | FPR (`mean±std`, max) | Memory (INT8) | MACs / Formal WCET |
|---|---:|---:|---:|---:|---:|---|
| Stateless 2L MLP (static-train, tail) | `50.0 ± 0.0%` | `0.0 ± 0.0%` | `0.0 ± 0.0%` (`0.0`) | `0.0 ± 0.0%` (`0.0`) | `310 B` | `224` / None |
| 3-Frame Stacked MLP (tail, `30 ms`) | `67.5 ± 6.1%` | `66.7 ± 10.5%` | `67.0 ± 6.7%` (`58.3`) | `31.7 ± 9.7%` (`41.7`) | `726 B` | `640` / None |
| Compact Stateful Elman RNN (5-seed BPTT) | **`78.5 ± 5.7%`** | **`72.7 ± 15.4%`** | **`76.1 ± 9.2%`** (`60.5`) | **`15.7 ± 6.8%`** (`23.3`) | **`402 B`** | `312` / None |
| **IRIS-NS (`8 KB` VFT + `796 B` WFST)** | `73.3 ± 12.5%` | `63.3 ± 17.2%` | `69.8 ± 14.3%` (`45.5`) | `16.7 ± 13.9%` (`41.7`) | `10,012 B` | **`0` / `≤ 140 cyc`** |

*Honest head-to-head note:* Per-seed 5-split RNN F1 means are `[78.2, 60.5, 78.3, 88.9, 74.5]%` (worst single split F1 `44.4%`, FPR `41.7%`). With zero tail leakage, IRIS-NS and the `402 B` 5-seed Elman RNN overlap within `1σ` (`F1 69.8 ± 14.3%` vs. `76.1 ± 9.2%`, `FPR 16.7%` vs. `15.7%`): the RNN wins on memory (`24.9×` smaller) and mean accuracy (`+5.2 pp`), while IRIS-NS offers **`0` stalls**, **`0` multipliers**, formally proven unbounded `WCET ≤ 140 cyc`, and zero-retrain editable grammar rules.

### Phase 1B — Synthesizable RTL, Formal Verification & UPduino v3.1 P&R

| Check | Result | Target | Status |
|---|---|---|---|
| Memory: VFT / WFST active (padded ROM) / Ring | `8,192 B` / `796 B` (`1,024 B`) / `1,024 B` | `8 KB` / `≤ 12.25 KB` / `1 KB` | PASS |
| `iverilog`/`vvp` core + 25-pin wrapper parity | `146 / 146` bit-exact 64-bit tokens, `0` stalls | `100%`, `0` stalls | PASS |
| SymbiYosys `token_ring_buf` (`prove` + `cover`) | `fill ≤ 128`, `rd_valid`, ptr inv + **symbolic 64-bit FIFO data integrity** | unbounded k-induction | PASS |
| SymbiYosys `wfst_parser` (`prove` + `cover`) | `f_rem' < f_rem` (0 loops `∀t≥0`), **`WCET ≤ 140 cyc`** (`5.83 µs @ 24 MHz`, `11.67 µs @ 12 MHz`), `stalls = 0` | unbounded k-induction | PASS |
| Negative formal fault-injection checks | Injected `ST_SCAN_REQ` stall AND 1-bit `rd_data ^ 1` flip both rejected | must FAIL | PASS |
| UPduino v3.1 `.pcf` 5-seed P&R (`12 MHz` gate) | `icetime` `23.14 / 23.34 / 23.91 MHz` (min/med/max); worst slack **`+40.12 ns @ 12 MHz`** (`-1.54 ns @ 24 MHz`) | `≥ 12.0 MHz` (native osc.) | PASS |
| Pin-wrapped UP5K resources (`seed 1`) | `1,631` `SB_LUT4` / `2,183` `ICESTORM_LC` / `7` `SB_RAM40_4K` / `25` `SB_IO` | `5,280` / `5,280` / `30` / `39` | PASS |

*(See the latest green GitHub Actions run for exact Patch 5.1 formal runtimes and 5-seed P&R numbers.)*

## Phase 2A — Real EV-IMO2v2 Low-Light Sensor Benchmark (CC BY-SA 4.0)

Evaluates frozen **v1.0 (`v1.0-audit-clean`)** IRIS-NS (zero learned weights, zero EV-IMO2 tuning) on **5 real Prophesee Gen3 `640×480` low-light sequences** (`left_camera/imo_ll`, `6,459,883` projected `320×320` events, `1 kHz` MPU9250 IMU with empirically verified `R_cam_imu = diag(-1, -1, +1)`, and `60 Hz` Vicon depth/mask GT). Opt-in causal `3×3` DVS **BAF (`5 ms`)** and robust upper-quantile divergence pooling (**`q = 0.95`**) were calibrated **strictly on EV-IMO2 `train/` (`00, 02, 03`)** with zero peeking at held-out `eval/` (`01, 04`).

### BAF (`5 ms`) + Quantile (`q = 0.95`) Ablation (`76.5%` events kept, `23.5%` noise stripped)

| Split / Config | TTC MAE vs. Vicon GT | `div · TTC` Bias | Safe Wakeup Duty | IRIS Rec | IRIS Prec | IRIS F1 | IRIS Safe FPR | WFST Stalls |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `train/` Raw v1.0 (`top-6`) | `61.3%` | `2.75×` | `66.0%` | `67.2%` | `8.7%` | `15.4%` | `23.2%` | `0` |
| `train/` + BAF (`5 ms`, `top-6`) | `44.1%` | `1.78×` | `43.2%` | `26.9%` | `9.4%` | `13.9%` | `8.5%` | `0` |
| `train/` + BAF + `q = 0.95` | **`36.9%`** | **`1.43×`** | **`35.7%`** | `26.9%` | `9.4%` | `13.9%` | **`8.5%`** | **`0`** |
| **Held-out `eval/` Raw v1.0 (`top-6`)** | `65.5%` | `3.35×` | `76.8%` | `100.0%` | `4.2%` | `8.1%` | `31.8%` | `0` |
| **Held-out `eval/` + BAF (`5 ms`, `top-6`)** | `46.4%` | `1.72×` | `51.3%` | `50.0%` | `9.1%` | `15.4%` | `7.0%` | `0` |
| **Held-out `eval/` + BAF + `q = 0.95`** | **`42.8%`** | **`1.63×`** | **`44.3%`** | `50.0%` | **`9.3%`** | **`15.7%`** | **`6.9%`** | **`0`** |

### Held-Out EV-IMO2 `eval/` (`01 + 04`, `n = 577`: `8 HAZ / 569 SAFE`) vs. `train/`

| Model | `eval/` Rec | `eval/` Prec | `eval/` F1 | `eval/` FPR | `train/` F1 / FPR | WFST Stalls |
|---|---:|---:|---:|---:|---:|---:|
| Zero-Shot Stateless 2L MLP (`310 B` INT8) | `50.0%` | `1.1%` | `2.1%` | `64.5%` | `3.1%` / `61.4%` | n/a |
| Zero-Shot Compact Elman RNN (`402 B` INT8) | `0.0%` | `0.0%` | `0.0%` | `45.0%` | `5.4%` / `56.5%` | n/a |
| EV-IMO2 FT Elman RNN (`402 B`, 5-seed BPTT) | `0.0 ± 0.0%` | `0.0 ± 0.0%` | `0.0 ± 0.0%` | `8.9 ± 5.0%` | `92.4 ± 0.9%` / `0.5%` | n/a |
| IRIS-NS v1.0 Raw (`8 KB` VFT + `796 B` WFST) | **`100.0%`** | `4.2%` | `8.1%` | `31.8%` | `15.4%` / `23.2%` | **`0`** |
| **IRIS-NS + BAF(`5 ms`) + `q = 0.95`** | `50.0%` | **`9.3%`** | **`15.7%`** | **`6.9%`** | `13.9%` / `8.5%` | **`0`** |

*Honest note:* With only 3 training sequences (`67` positive windows), the class-balanced `402 B` Elman RNN strongly overfits `train/` (`92.4%` F1, `100.0%` recall) and collapses to `0.0%` recall / `0.0%` F1 on unseen `eval/`, while synthetic-trained zero-shot neural baselines fail with `45.0–64.5%` FPR. IRIS-NS + on-chip-style BAF & `q = 0.95` requires **zero EV-IMO2 weight updates**, **`0` MACs**, **`≤ 140 cyc` proven WCET**, and **`0` WFST stalls**, achieving the best held-out Precision (`9.3%`), F1 (`15.7%`), and lowest Safe FPR (`6.9%`). (See `sim/phase2a_evimo2.png`.)

## Phase 1C — Video-to-DVS Proxy & Real DSEC-Detection Status

> **Data availability note:** `dsec.ifi.uzh.ch` is unreachable from the development network. Phase 1C currently validates the streaming Stage 1–3 pipeline (including bilateral peripheral FOE ego-translation subtraction) on **`v2e`-style log-intensity-emulated open-license street/dashcam `.mp4` videos** as a proxy. Native DSEC HDF5 evaluation and physical **GenX320** event-camera hardware validation on UPduino v3.1 are scheduled for **Phase 2A**.

Run directly on any `.mp4` / `.avi` street, dashcam, or walking video:
```bash
pip install -r requirements-video.txt
python sim/run_video_demo.py --video path/to/street.mp4 --duration-sec 5.0
```
Or offline:
```bash
python sim/run_video_demo.py --demo-clip
python sim/run_phase1c_dsec.py --synthetic-dsec-format
```

When `dsec.ifi.uzh.ch` is accessible, install `pip install -r requirements-dsec.txt`, place `events/left/events.h5` (and optional `object_detections/left/tracks.npy`) under `zurich_city_04_a/`, and run:
```bash
python sim/run_phase1c_dsec.py --dsec-dir path/to/zurich_city_04_a --max-duration 2.0
```

## Quickstart & Verification

```bash
pip install numpy matplotlib pytest
python sim/export_rtl_vectors.py
python -m pytest -v
python sim/run_phase0_benchmark.py
python sim/run_phase1a_ablation.py
python sim/run_phase1a_temporal.py
python sim/run_phase1c_dsec.py --synthetic-dsec-format
```

Full Linux EDA CI flow (`.github/workflows/iris_ci.yml`): installs `gcc`, `iverilog`, `yosys`, `z3`, `nextpnr-ice40`, `fpga-icestorm`, and SymbiYosys, exports ROMs/vectors, runs unbounded formal proofs + negative fault-injection tests, enforces `0` skipped pytest checks, synthesizes for iCE40 UP5K, and runs 5-seed UPduino v3.1 P&R + `icetime`.
