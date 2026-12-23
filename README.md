# Project IRIS-NS (Charter v2.2)

Event-Driven Neuromorphic Vision & Bounded Neuro-Symbolic Scene-Graph Parser.

## Repository Layout

- `include/iris_ns_types.h` — C99/C11 packed structs (`wfst_edge_t`, `iris_scene_token_t`), 64-symbol terminal alphabet enum, and `_Static_assert` size/offset checks.
- `rtl/iris_ns_pkg.sv` — Bit-exact SystemVerilog-2012 package mirroring the C header and Python structs.
- `rtl/token_ring_buf.sv` — `128 × 64-bit` (`1,024 B`) dual-port BRAM/EBR circular ring buffer with write-through bypass and overwrite-oldest policy.
- `rtl/wfst_parser.sv` — Pipelined `K = 4` Viterbi beam WFST parser (`ST_INS_CMP → ST_INS_RANK → ST_INS_WR`, `50 ms` TTL, wildcard skip `8'hFF`, Q0.8 cost, `1,024 B` ROM ≤ `12.25 KB`).
- `rtl/iris_stage3_top.sv` — Stage 3 top-level connecting `wfst_parser` to `token_ring_buf`.
- `rtl/iris_stage3_up5k_pinwrap.sv` — 25-pin byte-serial Lattice iCE40 UP5K `sg48` wrapper (`25 / 39` user I/O pins).
- `rtl/tb_iris_stage3.sv` & `rtl/tb_iris_stage3_pinwrap.sv` — Self-checking `24 MHz` testbenches verifying 100% bit-exact 131-token parity.
- `rtl/synth_up5k.ys`, `rtl/synth_up5k_pinwrap.ys`, `rtl/pnr_up5k.sh` — Yosys + `nextpnr-ice40` + `icetime` synthesis, P&R, and STA flow.
- `sim/iris_types.py` — Python `dataclasses` + little-endian `struct` (`<BBBBBB` / `<BBBBHH`) pack/unpack helpers.
- `sim/event_gen.py` & `sim/tier1_divergence.py` — Synthetic `320×320` event generator and blind Tier 1 IMU-compensated divergence / TTC estimator.
- `sim/relational_scenarios.py` — Randomized 4-scenario Gate G1 benchmark (`TRAIN_SEEDS = 0..14`, `TEST_SEEDS = 100..124`, `80–200 deg/s` rotation, `20–35%` event drop, `2–5%` clutter).
- `sim/vft_encoder.py`, `sim/wfst_parser.py`, `sim/pure_snn_baseline.py` — Stage 2 (`8,192 B` VFT), Stage 3 (`≤ 12,544 B` WFST), and trained ternary LIF Pure-SNN baseline.
- `sim/dsec_loader.py` & `sim/run_phase1c_dsec.py` — Real **DSEC-Detection** (`640×480 → 320×320`) HDF5 loader, hot-pixel filter, bbox scale-rate TTC extractor, blind RANSAC ego-motion fallback, and street evaluation runner.
- `sim/export_rtl_vectors.py` — Exports `$readmemh` ROM hex files and golden vectors (`rtl/vectors/`).
- `tests/test_phase0.py`, `tests/test_phase1a.py`, `tests/test_phase1b.py`, `tests/test_phase1c.py` — Automated `pytest` verification suites.
- `.github/workflows/iris_ci.yml` — GitHub Actions CI running all tests (`0` skipped), `iverilog/vvp` simulation, Yosys synthesis, `nextpnr-ice40` P&R, and `icetime` STA (`Fmax ≥ 24.0 MHz`).

## Bit-Exact Shared Data Contracts (v2.2)

| Structure | Size | Budget | Layout |
|---|---|---|---|
| Terminal symbol (`Sigma`) | 1 B | 64 symbols | `(symbol_id << 2) \| (conf & 0x3)` |
| `wfst_edge_t` | 6 B packed | ≤ 2,048 edges = 12 KB (+ 256 B index) | `src_state`, `in_sym`, `dst_state`, `out_pred_urg`, `cost_q8`, `flags_ttl` |
| `iris_scene_token_t` | 8 B packed (LE) | 128-entry ring buffer = 1 KB | `track_subject`, `predicate_id`, `sector_obj`, `urgency_conf`, `ttc_ms` (u16), `timestamp_ms` (u16) |

## Verified Metrics Summary (CI-Confirmed)

| Phase | Metric | Verified Result | Target | Status |
|---|---|---:|---:|---|
| Phase 0 | `head_turn_only` clutter rejection | `93.00%` (false wakeup `7.00%`) | `≥ 85%` | PASS |
| Phase 0 | `looming_with_rotation` TTC MAE `[0.3, 1.2] s` (`20%` drop) | `13.92%` | `< 15%` | PASS |
| Phase 1A (G1, `n=100` held-out) | Pure SNN (trained) Recall / Crossing FPR / Trap FPR | `88.0%` / `0.0%` / `46.0%` | `≥ 85%` / `≤ 25%` / — | PASS |
| Phase 1A (G1, `n=100` held-out) | IRIS-NS Recall / Precision / F1 / Trap FPR | `100.0%` / `89.3%` / `94.3%` / `2.0%` | `≥ 90%` / — / `≥ 92%` / `≥ 15 pp` drop (`44.0 pp`) | PASS |
| Phase 1A / 1B | Memory: VFT / WFST ROM / Ring Buffer | `8,192 B` / `1,024 B` / `1,024 B` | `8 KB` / `≤ 12.25 KB` / `1 KB` | PASS |
| Phase 1B (`iverilog`/`vvp`) | Core + 25-pin wrapper bit-exact token parity | `131 / 131` tokens, `0` stalls | `100%`, `0` stalls | PASS |
| Phase 1B (UP5K `sg48` P&R) | `nextpnr-ice40` / `icetime` Fmax (`40.20 ns`) | **`25.42 MHz` / `24.87 MHz`** | `≥ 24.0 MHz` | PASS |
| Phase 1B (UP5K `sg48` P&R) | `SB_LUT4` / `ICESTORM_LC` / `SB_RAM40_4K` / `SB_IO` | `1,681` / `2,234` / `7` / `25` | `5,280` / `5,280` / `30` / `39` | PASS |

## Phase 1C — Video-to-DVS Demo & Real DSEC-Detection Sequences

**Run directly on any `.mp4` / `.avi` street, dashcam, or walking video** (no external dataset download needed):
```bash
pip install -r requirements-video.txt
python sim/run_video_demo.py --video path/to/street.mp4 --duration-sec 5.0
```
Outputs a 3-panel side-by-side annotated MP4 (`sim/video_demo_out.mp4`: RGB HUD | ON/OFF DVS | `16×16` divergence heatmap & WFST beam cost) and summary figure (`sim/phase1c_video_demo.png`). Run offline without a video using:
```bash
python sim/run_video_demo.py --demo-clip
```

**Or run on real DSEC-Detection sequences** (when `dsec.ifi.uzh.ch` is accessible):

1. **Install optional HDF5 dependencies** (kept out of base CI):
   ```bash
   pip install -r requirements-dsec.txt
   ```
2. **Download a DSEC-Detection sequence** (e.g., `zurich_city_04_a`) from https://dsec.ifi.uzh.ch/dsec-datasets/download/ and keep the standard layout:
   ```text
   zurich_city_04_a/
     events/left/events.h5
     object_detections/left/tracks.npy   # optional
   ```
3. **Run the blind Phase 1C pipeline** (automatically falls back to RANSAC/median ego-motion estimation if no IMU file is present):
   ```bash
   python sim/run_phase1c_dsec.py --dsec-dir path/to/zurich_city_04_a --max-duration 2.0
   ```
   For offline / CI verification without downloading multi-GB HDF5 files:
   ```bash
   python sim/run_phase1c_dsec.py --synthetic-dsec-format
   ```

## Quickstart & CI Verification

```bash
pip install numpy matplotlib pytest
python sim/export_rtl_vectors.py
python -m pytest -v
python sim/run_phase0_benchmark.py
python sim/run_phase1a_ablation.py
python sim/run_phase1c_dsec.py --synthetic-dsec-format
```

Ubuntu / GitHub Actions full flow (`.github/workflows/iris_ci.yml`):
```bash
sudo apt-get update && sudo apt-get install -y gcc iverilog yosys nextpnr-ice40 fpga-icestorm fpga-icestorm-chipdb
python sim/export_rtl_vectors.py
mkdir -p build
python -m pytest -v
bash rtl/pnr_up5k.sh
```
