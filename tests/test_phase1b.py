"""Automated pytest verification suite for Project IRIS-NS Phase 1B."""

from __future__ import annotations

from pathlib import Path
import shutil
import subprocess

import pytest

from sim.export_rtl_vectors import (
    CLOCK_HZ,
    export_all,
    run_hw_reference,
    StimWord,
)
from sim.iris_types import IRIS_WFST_INDEX_BYTES, IRIS_WFST_MAX_EDGES, WFST_EDGE_SIZE

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_export_rtl_roms_and_golden_vectors() -> None:
    stats = export_all()
    assert stats["active_edges"] > 0
    assert stats["active_edges"] <= IRIS_WFST_MAX_EDGES
    assert stats["edge_rom_bytes"] <= IRIS_WFST_MAX_EDGES * WFST_EDGE_SIZE  # <= 12,288 B
    assert stats["offset_rom_bytes"] == IRIS_WFST_INDEX_BYTES == 256
    assert stats["total_rom_bytes"] <= 12544
    assert stats["stim_count"] > 0
    assert stats["expected_token_count"] > 0
    assert stats["stall_error_cnt"] == 0

    worst_us = stats["max_cycles_per_sym"] / (CLOCK_HZ / 1e6)
    assert stats["max_cycles_per_sym"] < 2400
    assert worst_us < 100.0

    # Verify generated hex files exist and line widths match SV bit widths
    edges_lines = (REPO_ROOT / "rtl" / "wfst_edges.hex").read_text(encoding="ascii").strip().splitlines()
    offsets_lines = (REPO_ROOT / "rtl" / "wfst_offsets.hex").read_text(encoding="ascii").strip().splitlines()
    stim_lines = (REPO_ROOT / "rtl" / "vectors" / "stim_in.hex").read_text(encoding="ascii").strip().splitlines()
    exp_lines = (REPO_ROOT / "rtl" / "vectors" / "expected_tokens.hex").read_text(encoding="ascii").strip().splitlines()

    assert len(edges_lines) == stats["edge_rom_depth"]
    assert all(len(ln) == 12 for ln in edges_lines)       # 48-bit hex
    assert len(offsets_lines) == 128
    assert all(len(ln) == 4 for ln in offsets_lines)      # 16-bit hex
    assert len(stim_lines) == stats["stim_count"]
    assert all(len(ln) == 14 for ln in stim_lines)        # 56-bit hex
    assert len(exp_lines) == stats["expected_token_count"]
    assert all(len(ln) == 16 for ln in exp_lines)         # 64-bit hex


def test_hw_reference_roundtrip_matches_exported_hex() -> None:
    edges_48 = [int(ln, 16) for ln in (REPO_ROOT / "rtl" / "wfst_edges.hex").read_text(encoding="ascii").splitlines() if ln.strip()]
    offsets_16 = [int(ln, 16) for ln in (REPO_ROOT / "rtl" / "wfst_offsets.hex").read_text(encoding="ascii").splitlines() if ln.strip()]
    stim_raw = [int(ln, 16) for ln in (REPO_ROOT / "rtl" / "vectors" / "stim_in.hex").read_text(encoding="ascii").splitlines() if ln.strip()]
    exp_u64 = [int(ln, 16) for ln in (REPO_ROOT / "rtl" / "vectors" / "expected_tokens.hex").read_text(encoding="ascii").splitlines() if ln.strip()]

    stim_words = [
        StimWord(
            track_subject=(w >> 48) & 0xFF,
            sector_obj=(w >> 40) & 0xFF,
            ttc_ms=(w >> 24) & 0xFFFF,
            timestamp_ms=(w >> 8) & 0xFFFF,
            sym_byte=w & 0xFF,
        )
        for w in stim_raw
    ]
    got_u64, max_cyc, stalls = run_hw_reference(edges_48, offsets_16, stim_words)
    assert stalls == 0
    assert max_cyc < 2400
    assert got_u64 == exp_u64


def test_rtl_simulation_if_tool_available() -> None:
    iverilog = shutil.which("iverilog")
    vvp = shutil.which("vvp")
    if iverilog is None or vvp is None:
        pytest.skip("RTL simulator (iverilog/vvp) not installed on this host")

    out_vvp = REPO_ROOT / "rtl" / "tb_iris_stage3.vvp"
    cmd_compile = [
        iverilog,
        "-g2012",
        "-o", str(out_vvp),
        str(REPO_ROOT / "rtl" / "iris_ns_pkg.sv"),
        str(REPO_ROOT / "rtl" / "token_ring_buf.sv"),
        str(REPO_ROOT / "rtl" / "wfst_parser.sv"),
        str(REPO_ROOT / "rtl" / "iris_stage3_top.sv"),
        str(REPO_ROOT / "rtl" / "tb_iris_stage3.sv"),
    ]
    try:
        subprocess.run(cmd_compile, cwd=REPO_ROOT, check=True)
        res = subprocess.run([vvp, str(out_vvp)], cwd=REPO_ROOT, check=True, capture_output=True, text=True)
    except OSError as exc:
        pytest.skip(f"RTL simulator blocked by OS policy: {exc}")
    assert "PASS: All Phase 1B RTL verification assertions PASSED!" in res.stdout


def test_yosys_synthesis_if_tool_available() -> None:
    yosys = shutil.which("yosys")
    if yosys is None:
        pytest.skip("Yosys synthesizer not installed on this host")

    try:
        subprocess.run([yosys, "-s", str(REPO_ROOT / "rtl" / "synth_up5k.ys")], cwd=REPO_ROOT, check=True)
    except OSError as exc:
        pytest.skip(f"Yosys blocked by OS policy: {exc}")


def test_pinwrap_rtl_simulation_if_tool_available() -> None:
    iverilog = shutil.which("iverilog")
    vvp = shutil.which("vvp")
    if iverilog is None or vvp is None:
        pytest.skip("RTL simulator (iverilog/vvp) not installed on this host")

    out_vvp = REPO_ROOT / "rtl" / "tb_iris_stage3_pinwrap.vvp"
    cmd_compile = [
        iverilog,
        "-g2012",
        "-o", str(out_vvp),
        str(REPO_ROOT / "rtl" / "iris_ns_pkg.sv"),
        str(REPO_ROOT / "rtl" / "token_ring_buf.sv"),
        str(REPO_ROOT / "rtl" / "wfst_parser.sv"),
        str(REPO_ROOT / "rtl" / "iris_stage3_top.sv"),
        str(REPO_ROOT / "rtl" / "iris_stage3_up5k_pinwrap.sv"),
        str(REPO_ROOT / "rtl" / "tb_iris_stage3_pinwrap.sv"),
    ]
    try:
        subprocess.run(cmd_compile, cwd=REPO_ROOT, check=True)
        res = subprocess.run([vvp, str(out_vvp)], cwd=REPO_ROOT, capture_output=True, text=True)
    except OSError as exc:
        pytest.skip(f"RTL simulator blocked by OS policy: {exc}")
    assert res.returncode == 0, f"vvp failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
    assert "PASS: Pinwrap bit-exact verification PASSED!" in res.stdout
