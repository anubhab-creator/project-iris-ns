#!/usr/bin/env bash
# Project IRIS-NS (Charter v2.2) — Phase 1B
# Lattice iCE40 UP5K (sg48) UPduino v3.1 synthesis, 5-seed place-and-route,
# and static timing analysis (hard gate: 12 MHz native UPduino oscillator).
set -euo pipefail

mkdir -p build

echo "=== [1/3] Yosys Synthesis (iris_stage3_up5k_pinwrap) ==="
yosys -s rtl/synth_up5k_pinwrap.ys | tee build/yosys_pinwrap.log

echo "=== [2/3 & 3/3] 5-Seed nextpnr-ice40 P&R + icetime (UPduino v3.1 PCF, 12 MHz target) ==="
for SEED in 1 2 3 4 5; do
  echo "--- Seed ${SEED} ---"
  nextpnr-ice40 \
    --up5k \
    --package sg48 \
    --pcf rtl/upduino_v31.pcf \
    --json build/iris_stage3_pinwrap.json \
    --asc "build/iris_stage3_pinwrap_s${SEED}.asc" \
    --freq 12 \
    --seed "${SEED}" 2>&1 | tee "build/nextpnr_pinwrap_s${SEED}.log"

  icetime -d up5k -mtr "build/iris_stage3_pinwrap_s${SEED}.rpt" "build/iris_stage3_pinwrap_s${SEED}.asc" \
    | tee "build/icetime_pinwrap_s${SEED}.log"
done
