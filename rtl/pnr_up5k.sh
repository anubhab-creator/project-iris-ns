#!/usr/bin/env bash
# Project IRIS-NS (Charter v2.2) — Phase 1B
# Lattice iCE40 UP5K (sg48) synthesis, place-and-route, and static timing analysis.
set -euo pipefail

mkdir -p build

echo "=== [1/3] Yosys Synthesis (iris_stage3_up5k_pinwrap) ==="
yosys -s rtl/synth_up5k_pinwrap.ys | tee build/yosys_pinwrap.log

echo "=== [2/3] nextpnr-ice40 Place-and-Route (UP5K sg48, 24 MHz target) ==="
nextpnr-ice40 \
  --up5k \
  --package sg48 \
  --json build/iris_stage3_pinwrap.json \
  --asc build/iris_stage3_pinwrap.asc \
  --freq 24 \
  --seed 1 2>&1 | tee build/nextpnr_pinwrap.log

echo "=== [3/3] icetime Static Timing Analysis (UP5K) ==="
icetime -d up5k -mtr build/iris_stage3_pinwrap.rpt build/iris_stage3_pinwrap.asc | tee build/icetime_pinwrap.log
