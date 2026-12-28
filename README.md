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
- `sim/relational_scenarios.py` — Randomized 4-scenario static benchmark (`TRAIN_SEEDS = 0..14`, 5 disjoint test splits `n = 200`, `80–200 deg/s` uniform rotation, `20–35%` event drop, `2–5%` clutter) + symmetric time-order-mirrored Phase 1A-Temporal benchmark (`n = 120`).
- `sim/vft_encoder.py` — Stage 2 genuinely leaky ternary LIF SNN (no `*2` instant-fire shortcut) + causally coupled `8,192 B` temporal VFT (`active_buf` `rho^0` + `shadow_buf` `rho^1..rho^3` unbinding; zero `obs` argument on `readout_symbols()`).
- `sim/wfst_parser.py` — Bit-exact Python reference matching `rtl/wfst_parser.sv` 1-for-1 (`10` states, `70` packed 6-byte edges, `676 B` active / `1,024 B` padded ROM, `0` Python-only shortcuts).
- `sim/pure_snn_baseline.py` — Fair same-feature 13-input baselines trained strictly on `TRAIN_SEEDS`: ternary LIF `PureSnnBaseline` (`60 B`) and pure-NumPy 2-layer ReLU `CompactMlpBaseline` (`13→16→1`, `241` params, `310 B` INT8).
- `sim/run_phase1a_ablation.py` & `sim/run_phase1a_temporal.py` — 5-split static and order-dependent temporal ablation runners generating `sim/phase1a_ablation.png` and `sim/phase1a_temporal.png`.
- `sim/dsec_loader.py`, `sim/run_phase1c_dsec.py`, `sim/video_to_events.py`, `sim/run_video_demo.py` — Phase 1C DSEC-Detection loader (with RANSAC ego-motion fallback) and log-intensity video-to-DVS emulator + annotated MP4 runner.
- `tests/` — Automated `pytest` suite (`test_formal.py`, `test_phase0.py`, `test_phase1a.py`, `test_phase1b.py`, `test_phase1c.py`, `test_video_pipeline.py`).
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

All models receive the exact same 13 Stage 1 features (`TRAIN_SEEDS = 0..14`). IRIS-NS uses the genuinely leaky ternary LIF (no `*2` shortcut), causal `8,192 B` temporal VFT (zero `obs` bypass), and bit-exact `676 B` WFST under `20–35%` event drop + `20%` symbol drop/reorder:

| Model | Recall (`mean±std`, min) | Precision | F1 (`mean±std`, min) | Trap FPR (max) | Bar / Door / Cross | Memory | Formal WCET |
|---|---:|---:|---:|---:|---:|---:|---|
| Same-Feat Pure SNN (ternary LIF) | `94.0 ± 4.9%` (`90.0`) | `77.4 ± 4.0%` | `84.7 ± 1.9%` (`81.8`) | `4.0 ± 3.7%` (`10.0`) | `8.0 / 0.0 / 20.0%` | `60 B` | None |
| Same-Feat 2L MLP (`13→16→1`) | `96.0 ± 4.9%` (`90.0`) | `94.8 ± 6.7%` | **`95.1 ± 2.9%`** (`90.9`) | **`2.0 ± 4.0%`** (`10.0`) | `4.0 / 0.0 / 2.0%` | **`310 B` INT8** | None |
| IRIS-NS (`8 KB` VFT + WFST) | `92.0 ± 7.5%` (`80.0`) | `73.6 ± 7.7%` | `81.6 ± 6.9%` (`72.0`) | `12.0 ± 2.4%` (`15.0`) | `24.0 / 0.0 / 10.0%` | `9,892 B` | `≤ 140 cyc` |

*Honest Pareto note:* On static 4-class clips, the compact `310 B INT8` 2-layer MLP outperforms IRIS-NS on F1, Trap FPR, and parameter bytes. Removing the `*2` instant-fire shortcut in Patch 4 also raised IRIS-NS's static `OCCLUDED_BARRIER_SAFE` FPR honestly from `10.0%` (Patch 3) to `24.0%` under `20–35%` event drop.

*Causal ablations (Split 0, `n = 40`):* `VFT zeroed` and `VFT inverted` both collapse F1 from `90.9%` to **`0.0%`** (`-90.9 pp`); disabling IMU compensation drops F1 to `71.4%` (`-19.5 pp`) and spikes Crossing FPR from `0.0%` to **`50.0%`**.

### Phase 1A-Temporal — Order-Dependent Time-Mirrored Pairs (5 Splits, `n = 120` Unseen Clips)

Two time-order-mirrored pairs with matched `~50/50` single-frame marginal feature distributions (`OCCLUDED_THEN_EMERGED_HAZARD` vs. `EMERGED_THEN_OCCLUDED_SAFE`; `RETREAT_THEN_APPROACH_HAZARD` vs. `APPROACH_THEN_RETREAT_SAFE`), `20–35%` event drop, and matched `20%` feature/symbol dropout:

| Model | Recall (`mean±std`) | Precision | F1 (`mean±std`, min) | FPR (`mean±std`, max) |
|---|---:|---:|---:|---:|
| Same-Feat Pure SNN (`60 B`, avg) | `68.3 ± 18.6%` | `50.5 ± 11.1%` | `58.0 ± 14.0%` (`30.8`) | `65.0 ± 9.7%` (`83.3`) |
| Stateless 2L MLP (`310 B`, avg) | `81.7 ± 9.7%` | `52.7 ± 5.8%` | `64.0 ± 7.0%` (`53.3`) | `73.3 ± 9.7%` (`83.3`) |
| Stateless 2L MLP (`310 B`, tail) | `38.3 ± 18.7%` | `48.3 ± 15.5%` | `42.1 ± 18.4%` (`12.5`) | `35.0 ± 8.2%` (`41.7`) |
| **IRIS-NS (`8 KB` VFT + WFST, stream)** | **`93.3 ± 6.2%`** | **`74.9 ± 8.5%`** | **`82.5 ± 3.3%`** (`78.6`) | **`33.3 ± 13.9%`** (`50.0`) |

On order-dependent sequences, IRIS-NS outperforms the stateless `310 B` 2L MLP (`avg`) by **`+18.5 pp` F1** and **`-40.0 pp` FPR** with **`0` WFST stalls** (`OCCLUSION_RELEASE = 13`, `CONV_RECEDING = 97`).

### Phase 1B — Synthesizable RTL, Formal Verification & UPduino v3.1 P&R

| Check | Result | Target | Status |
|---|---|---|---|
| Memory: VFT / WFST active (padded ROM) / Ring | `8,192 B` / `676 B` (`1,024 B`) / `1,024 B` | `8 KB` / `≤ 12.25 KB` / `1 KB` | PASS |
| `iverilog`/`vvp` core + 25-pin wrapper parity | `133 / 133` bit-exact 64-bit tokens, `0` stalls | `100%`, `0` stalls | PASS |
| SymbiYosys `token_ring_buf` (`prove` + `cover`) | `fill ≤ 128`, `rd_valid`, ptr inv + **symbolic 64-bit FIFO data integrity** | unbounded k-induction | PASS |
| SymbiYosys `wfst_parser` (`prove` + `cover`) | `f_rem' < f_rem` (0 loops `∀t≥0`), **`WCET ≤ 140 cyc`** (`5.83 µs @ 24 MHz`, `11.67 µs @ 12 MHz`), `stalls = 0` | unbounded k-induction | PASS |
| Negative formal fault-injection checks | Injected `ST_SCAN_REQ` stall AND 1-bit `rd_data ^ 1` flip both rejected | must FAIL | PASS |
| UPduino v3.1 `.pcf` 5-seed P&R (`12 MHz` gate) | `icetime` `23.75 / 24.34 / 24.60 MHz` (min/med/max); worst slack **`+41.22 ns @ 12 MHz`** (`-0.44 ns @ 24 MHz`) | `≥ 12.0 MHz` (native osc.) | PASS |
| Pin-wrapped UP5K resources (`seed 1`) | `1,681` `SB_LUT4` / `2,234` `ICESTORM_LC` / `7` `SB_RAM40_4K` / `25` `SB_IO` | `5,280` / `5,280` / `30` / `39` | PASS |

*(See the latest green GitHub Actions run for exact live Patch 4 formal runtimes and 5-seed P&R numbers.)*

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
