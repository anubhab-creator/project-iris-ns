"""Automated pytest verification suite for Project IRIS-NS Phase 0."""

from __future__ import annotations

from pathlib import Path
import shutil
import subprocess
import tempfile

import pytest

from sim.event_gen import generate_scenario
from sim.iris_types import (
    IRIS_TOKEN_RING_ENTRIES,
    IRIS_WFST_INDEX_BYTES,
    IRIS_WFST_MAX_EDGES,
    IRIS_WFST_WILDCARD_SYM,
    SCENE_TOKEN_SIZE,
    WFST_EDGE_SIZE,
    PredicateId,
    SceneToken,
    SigmaSymbol,
    WfstEdge,
    pack_sym,
    unpack_sym,
)
from sim.tier1_divergence import Tier1Config, run_tier1_pipeline

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_struct_sizes_and_budgets() -> None:
    assert WFST_EDGE_SIZE == 6
    assert SCENE_TOKEN_SIZE == 8
    assert IRIS_WFST_MAX_EDGES * WFST_EDGE_SIZE == 12288  # 12 KB
    assert IRIS_WFST_MAX_EDGES * WFST_EDGE_SIZE + IRIS_WFST_INDEX_BYTES == 12544  # 12.25 KB
    assert IRIS_TOKEN_RING_ENTRIES * SCENE_TOKEN_SIZE == 1024  # 1 KB


def test_sigma_symbol_pack_unpack() -> None:
    for sym_id in (0, SigmaSymbol.DIV_CRITICAL, SigmaSymbol.TTC_LT_250, 63):
        for conf in range(4):
            b = pack_sym(sym_id, conf)
            assert b == ((sym_id << 2) | conf)
            assert unpack_sym(b) == (sym_id, conf)


def test_wfst_edge_pack_unpack_parity() -> None:
    edge = WfstEdge(
        src_state=17,
        in_sym=int(SigmaSymbol.DIV_HIGH),
        dst_state=42,
        predicate_id=int(PredicateId.LOOMING_IN_LANE),
        urgency_delta=9,
        cost_q8=183,
        emit_token=True,
        ttl_ms=95,
    )
    raw = edge.pack()
    assert len(raw) == 6
    assert raw == bytes([
        17,
        int(SigmaSymbol.DIV_HIGH),
        42,
        (int(PredicateId.LOOMING_IN_LANE) << 4) | 9,
        183,
        0x80 | 95,
    ])
    assert WfstEdge.unpack(raw) == edge

    # Wildcard skip transition check
    skip = WfstEdge(0, IRIS_WFST_WILDCARD_SYM, 1, 0, 0, 255, False, 10)
    assert WfstEdge.unpack(skip.pack()).in_sym == 0xFF


def test_scene_token_pack_unpack_parity() -> None:
    tok = SceneToken(
        track_id=5,
        subject_class=3,
        predicate_id=int(PredicateId.OCCLUDED_BARRIER_SAFE),
        sector_id=11,
        anchor_class=2,
        urgency_tier=14,
        wfst_conf=13,
        ttc_ms=0x1234,
        timestamp_ms=0xABCD,
    )
    raw = tok.pack()
    assert len(raw) == 8
    # Verify exact little-endian byte layout
    assert raw == bytes([0x53, 0x04, 0xB2, 0xED, 0x34, 0x12, 0xCD, 0xAB])
    assert SceneToken.unpack(raw) == tok


def test_c_header_static_asserts_if_compiler_present() -> None:
    compiler = shutil.which("gcc") or shutil.which("clang")
    if compiler is None:
        pytest.skip("No C compiler (gcc/clang) available in PATH")

    header = REPO_ROOT / "include" / "iris_ns_types.h"
    c_src = f"""
#include <stdio.h>
#include "{header.as_posix()}"

int main(void) {{
    if (sizeof(wfst_edge_t) != 6) return 1;
    if (sizeof(iris_scene_token_t) != 8) return 2;
    wfst_edge_t e = {{17, 6, 42, (2u << 4) | 9u, 183, 0x80u | 95u}};
    iris_scene_token_t t = {{0x53u, 0x04u, 0xB2u, 0xEDu, 0x1234u, 0xABCDu}};
    const uint8_t *eb = (const uint8_t *)&e;
    const uint8_t *tb = (const uint8_t *)&t;
    for (int i = 0; i < 6; ++i) printf("%02x", eb[i]);
    printf(" ");
    for (int i = 0; i < 8; ++i) printf("%02x", tb[i]);
    printf("\\n");
    return 0;
}}
"""
    with tempfile.TemporaryDirectory() as tmp:
        src_path = Path(tmp) / "check_types.c"
        exe_path = Path(tmp) / "check_types.exe"
        src_path.write_text(c_src, encoding="utf-8")
        try:
            subprocess.run(
                [compiler, "-std=c11", "-Wall", "-Wextra", "-Werror", str(src_path), "-o", str(exe_path)],
                check=True,
            )
            out = subprocess.check_output([str(exe_path)], text=True).strip()
        except OSError as exc:
            pytest.skip(f"C compiler present at {compiler} but blocked by OS policy: {exc}")
        assert out == "11062a29b7df 5304b2ed3412cdab"


def test_head_turn_clutter_rejection() -> None:
    stream = generate_scenario("head_turn_only", duration_s=1.0, seed=42)
    res = run_tier1_pipeline(stream, Tier1Config())
    assert res.rejection_rate >= 0.85, (
        f"Expected >=85% clutter rejection on head_turn_only, got {res.rejection_rate * 100:.2f}%"
    )
    assert res.false_wakeup_rate <= 0.15


def test_looming_with_rotation_ttc_accuracy() -> None:
    stream = generate_scenario("looming_with_rotation", duration_s=1.0, seed=42)
    res = run_tier1_pipeline(stream, Tier1Config())
    assert res.ttc_mae_pct is not None, "No TTC estimates produced in [0.3 s, 1.2 s] window"
    assert res.ttc_mae_pct < 15.0, (
        f"Expected TTC MAE < 15% on looming_with_rotation, got {res.ttc_mae_pct:.2f}%"
    )
    assert len(res.tokens) > 0
    for tok in res.tokens[:5]:
        assert len(tok.pack()) == 8
        assert SceneToken.unpack(tok.pack()) == tok


def test_phase0_10seed_statistical_robustness() -> None:
    """Verify Phase 0 clears clutter rejection & TTC MAE across 10 fresh seeds."""
    cfg = Tier1Config()
    seeds = tuple(range(200, 210))
    rejs: list[float] = []
    maes: list[float] = []
    for sd in seeds:
        r_ht = run_tier1_pipeline(generate_scenario("head_turn_only", duration_s=1.0, seed=sd), cfg)
        r_lm = run_tier1_pipeline(generate_scenario("looming_with_rotation", duration_s=1.0, seed=sd), cfg)
        rejs.append(r_ht.rejection_rate)
        assert r_lm.ttc_mae_pct is not None, f"Seed {sd} produced no TTC estimates"
        maes.append(r_lm.ttc_mae_pct)

    mean_rej = sum(rejs) / len(rejs)
    mean_mae = sum(maes) / len(maes)
    rej_pass = sum(1 for r in rejs if r >= 0.85)
    mae_pass = sum(1 for m in maes if m < 15.0)

    assert mean_rej >= 0.90, f"Mean rejection {mean_rej*100:.1f}% < 90%"
    assert mean_mae < 13.0, f"Mean TTC MAE {mean_mae:.2f}% >= 13%"
    assert rej_pass >= 9, f"Expected >= 9/10 seeds >= 85% rejection, got {rej_pass}/10 ({rejs})"
    assert mae_pass >= 9, f"Expected >= 9/10 seeds < 15% TTC MAE, got {mae_pass}/10 ({maes})"
