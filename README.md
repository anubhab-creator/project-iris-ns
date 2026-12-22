# Project IRIS-NS (Charter v2.2)

Event-Driven Neuromorphic Vision & Bounded Neuro-Symbolic Scene-Graph Parser.

## Repository Layout

- `include/iris_ns_types.h` — C99/C11 packed structs (`wfst_edge_t`, `iris_scene_token_t`), 64-symbol terminal alphabet enum, and `_Static_assert` size/offset checks.
- `rtl/iris_ns_pkg.sv` — Bit-exact SystemVerilog-2012 package mirroring the C header and Python structs.
- `rtl/token_ring_buf.sv` — `128 × 64-bit` (`1,024 B`) dual-port BRAM/EBR circular ring buffer with write-through bypass and overwrite-oldest policy.
- `rtl/wfst_parser.sv` — Synthesizable `K = 4` Viterbi beam WFST parser (`50 ms` TTL, wildcard skip `8'hFF`, Q0.8 fixed-point cost, `≤ 12.25 KB` ROM).
- `rtl/iris_stage3_top.sv` — Stage 3 top-level connecting `wfst_parser` to `token_ring_buf`.
- `rtl/tb_iris_stage3.sv` — Self-checking `24 MHz` testbench verifying bit-exact 64-bit token parity and `< 100 µs` latency.
- `rtl/synth_up5k.ys` — Yosys synthesis script targeting Lattice iCE40 UP5K.
- `sim/iris_types.py` — Python `dataclasses` + little-endian `struct` (`<BBBBBB` / `<BBBBHH`) pack/unpack helpers.
- `sim/event_gen.py` — Synthetic `320×320` (`f = 250 px`) asynchronous event-stream generator with synchronized 1 kHz IMU gyro.
- `sim/tier1_divergence.py` — Blind Tier 1 pipeline: `16×16` decaying SAE (`tau = 10 ms`), ON/OFF event-trail optical flow, pinhole IMU rotational-flow subtraction, `3×3` median outlier filter, radial half-divergence, and TTC estimator.
- `sim/relational_scenarios.py` — Randomized 4-scenario Gate G1 benchmark (`TRAIN_SEEDS = 0..14`, `TEST_SEEDS = 100..124`, `80–200 deg/s` rotation, `20–35%` event drop, `2–5%` clutter).
- `sim/vft_encoder.py` — Stage 2 ternary LIF SNN + exact `8,192 B` Spatially Indexed VFT (`8×8 × 64 B` active + shadow).
- `sim/wfst_parser.py` — Hardware-emulated deterministic WFST parser (`K = 4`, `50 ms` TTL, wildcard skip `0xFF`, `1,024 B` ring buffer).
- `sim/pure_snn_baseline.py` — Trained matched-capacity ternary LIF SNN baseline (no VFT binding, no WFST parsing).
- `sim/export_rtl_vectors.py` — Exports `$readmemh` ROM hex files (`rtl/wfst_edges.hex`, `rtl/wfst_offsets.hex`) and golden stimulus/output vectors (`rtl/vectors/`).
- `sim/run_phase0_benchmark.py` / `sim/run_phase1a_ablation.py` — Benchmark and ablation runners producing `sim/phase0_demo.png` and `sim/phase1a_ablation.png`.
- `tests/test_phase0.py`, `tests/test_phase1a.py`, `tests/test_phase1b.py` — Automated `pytest` verification suites.
- `.github/workflows/iris_ci.yml` — GitHub Actions CI verifying all 15 tests (`0` skipped) and Lattice iCE40 UP5K synthesis on `ubuntu-latest`.

## Bit-Exact Shared Data Contracts (v2.2)

| Structure | Size | Budget | Layout |
|---|---|---|---|
| Terminal symbol (`Sigma`) | 1 B | 64 symbols | `(symbol_id << 2) \| (conf & 0x3)` |
| `wfst_edge_t` | 6 B packed | ≤ 2,048 edges = 12 KB (+ 256 B index) | `src_state`, `in_sym`, `dst_state`, `out_pred_urg`, `cost_q8`, `flags_ttl` |
| `iris_scene_token_t` | 8 B packed (LE) | 128-entry ring buffer = 1 KB | `track_subject`, `predicate_id`, `sector_obj`, `urgency_conf`, `ttc_ms` (u16), `timestamp_ms` (u16) |

## Verified Metrics Summary (Phase 0 + Phase 1A + Phase 1B)

| Phase | Metric | Verified Result | Target | Status |
|---|---|---:|---:|---|
| Phase 0 | `head_turn_only` clutter rejection | `93.00%` (false wakeup `7.00%`) | `≥ 85%` | PASS |
| Phase 0 | `looming_with_rotation` TTC MAE `[0.3, 1.2] s` (`20%` drop) | `13.92%` | `< 15%` | PASS |
| Phase 1A (G1, `n=100` held-out) | Pure SNN (trained, `W=[-1,0,1,0,1,0]`) Recall / Crossing FPR | `88.0%` / `0.0%` | `≥ 85%` / `≤ 25%` | PASS |
| Phase 1A (G1, `n=100` held-out) | Pure SNN Trap FPR (Barrier / Doorway) | `46.0%` (`92.0%` / `0.0%`) | — | Baseline |
| Phase 1A (G1, `n=100` held-out) | IRIS-NS Hazard Recall / Precision / F1 | `100.0%` / `89.3%` / `94.3%` | `≥ 90%` / — / `≥ 92%` | PASS |
| Phase 1A (G1, `n=100` held-out) | IRIS-NS Trap FPR (Barrier / Doorway) / Crossing FPR | `2.0%` (`4.0%` / `0.0%`) / `8.0%` | `≥ 15 pp` drop vs SNN (`44.0 pp` achieved) | PASS |
| Phase 1A | Memory: VFT / WFST / Ring Buffer | `8,192 B` / `646 B` / `1,024 B` | `8 KB` / `≤ 12.25 KB` / `1 KB` | PASS |
| Phase 1B | Exported WFST ROM (`65` active edges, depth `128`) | `768 B` edge + `256 B` offset = `1,024 B` | `≤ 12,544 B` | PASS |
| Phase 1B | Golden vector roundtrip (`20%` drop/reorder) | `304` sym → `131` tokens, `0` stalls | `100%` bit-exact, `0` stalls | PASS (Py ref)* |
| Phase 1B | Worst-case latency @ `24 MHz` | `31` cycles (`1.29 µs`) | `< 100 µs` (`< 2,400` cyc) | PASS (Py ref)* |

\* On the local Windows host, `gcc.exe` was blocked by Windows Application Control and `iverilog`/`yosys` were not installed, so native C `_Static_assert`, `iverilog/vvp` simulation, and `yosys` synthesis are verified automatically in GitHub Actions CI (`0` skipped tests).

## Quickstart & CI Verification

Local Python simulation & vector export:
```bash
pip install numpy matplotlib pytest
python sim/export_rtl_vectors.py
pytest -v
python sim/run_phase0_benchmark.py
python sim/run_phase1a_ablation.py
```

Full C / RTL / Synthesis verification (Ubuntu / GitHub Actions `.github/workflows/iris_ci.yml`):
```bash
sudo apt-get update && sudo apt-get install -y gcc iverilog yosys
python sim/export_rtl_vectors.py
mkdir -p build
pytest -v
yosys -s rtl/synth_up5k.ys
```

## Notes on 2D Divergence & TTC

For 2D isotropic radial expansion `v = r / TTC`, total divergence is `dv_x/dx + dv_y/dy = 2 / TTC`.
`tier1_divergence.py` computes half-divergence `0.5 * (dv_x/dx + dv_y/dy)` so that `TTC_est = 1.0 / div_half` (clamped to `[50 ms, 5000 ms]`).
