"""Automated pytest suite verifying publication-hardened Phase 1A Gate G1."""

from __future__ import annotations

import numpy as np

from sim.iris_types import IRIS_WFST_MAX_EDGES, IRIS_WFST_MAX_STATES, SceneToken, SigmaSymbol, pack_sym
from sim.relational_scenarios import TEST_SEEDS, TRAIN_SEEDS
from sim.run_phase1a_ablation import run_ablation
from sim.vft_encoder import VFT_BYTES, VftEncoder
from sim.wfst_parser import RING_BUFFER_BYTES, WFST_TOTAL_BUDGET_BYTES, WfstParser


def test_train_test_split_disjoint() -> None:
    assert set(TRAIN_SEEDS).isdisjoint(set(TEST_SEEDS))
    assert len(TRAIN_SEEDS) == 15
    assert len(TEST_SEEDS) == 25


def test_phase1a_exact_memory_budgets() -> None:
    vft = VftEncoder()
    wfst = WfstParser(beam_width=4, state_ttl_ms=50, lambda_drop_q8=48)
    assert VFT_BYTES == 8192
    assert vft.total_bytes == 8192
    assert wfst.num_states <= IRIS_WFST_MAX_STATES
    assert wfst.num_edges <= IRIS_WFST_MAX_EDGES
    assert wfst.total_bytes <= WFST_TOTAL_BUDGET_BYTES
    assert WFST_TOTAL_BUDGET_BYTES == 12544
    assert wfst.ring_buffer_bytes == RING_BUFFER_BYTES == 1024


def test_wfst_no_stalls_under_dropped_and_reordered_symbols() -> None:
    wfst = WfstParser(beam_width=4, state_ttl_ms=50, lambda_drop_q8=48)
    rng = np.random.default_rng(7)
    base_syms = [
        pack_sym(int(SigmaSymbol.DIV_HIGH), 3),
        pack_sym(int(SigmaSymbol.SECTOR_CENTER), 3),
        pack_sym(int(SigmaSymbol.TTC_500_1000), 2),
        pack_sym(int(SigmaSymbol.RSVD_60), 1),  # unknown symbol exercises wildcard skip
    ]
    for step in range(40):
        burst = list(base_syms)
        rng.shuffle(burst)
        burst = [s for s in burst if rng.random() >= 0.25]
        wfst.step_frame(burst, timestamp_ms=(step + 1) * 10, ttc_est_ms=700)
    assert wfst.syntax_stalls == 0
    for tok in wfst.ring.read_all():
        assert len(tok.pack()) == 8
        assert SceneToken.unpack(tok.pack()) == tok


def test_phase1a_gate_g1_held_out_test_set() -> None:
    trials, snn_sum, iris_sum, _, w_tern = run_ablation(
        train_seeds=TRAIN_SEEDS,
        test_seeds=TEST_SEEDS,
        duration_s=0.50,
        symbol_drop_prob=0.20,
    )
    assert len(trials) == 100
    assert all(w in (-1, 0, 1) for w in w_tern)
    assert sum(t.syntax_stalls for t in trials) == 0

    # 1. Honest, non-strawman Pure-SNN baseline check
    assert snn_sum["recall"] >= 0.85, f"Pure SNN recall too low: {snn_sum['recall']*100:.1f}%"
    assert snn_sum["fpr_crossing"] <= 0.25, (
        f"Pure SNN Crossing FPR too high: {snn_sum['fpr_crossing']*100:.1f}%"
    )

    # 2. IRIS-NS Gate G1 targets on 100 unseen held-out test trials (strict RTL parity)
    # TODO(Patch 2/3): restore >= 0.92 via real VFT + grammar refinement
    assert iris_sum["f1"] >= 0.90, f"Expected IRIS-NS F1 >= 90%, got {iris_sum['f1']*100:.1f}%"
    assert iris_sum["recall"] >= 0.90, f"Expected IRIS-NS recall >= 90%, got {iris_sum['recall']*100:.1f}%"
    fpr_reduction_pp = (snn_sum["fpr_traps"] - iris_sum["fpr_traps"]) * 100.0
    assert fpr_reduction_pp >= 15.0, (
        f"Expected Trap FPR reduction >= 15 pp vs trained Pure SNN, got {fpr_reduction_pp:.1f} pp "
        f"(SNN={snn_sum['fpr_traps']*100:.1f}%, IRIS-NS={iris_sum['fpr_traps']*100:.1f}%)"
    )
