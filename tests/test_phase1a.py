"""Automated pytest suite verifying Patch 3 Phase 1A fair baselines & 5-split stats."""

from __future__ import annotations

import inspect
import pytest
import numpy as np

from sim.iris_types import IRIS_WFST_MAX_EDGES, IRIS_WFST_MAX_STATES, SceneToken, SigmaSymbol, pack_sym
from sim.pure_snn_baseline import NUM_FEATURES, CompactMlpBaseline, PureSnnBaseline
from sim.relational_scenarios import TRAIN_SEEDS
from sim.run_phase1a_ablation import (
    TEST_SPLITS,
    _load_split,
    aggregate_splits,
    run_ablation,
)
from sim.vft_encoder import VFT_BYTES, VftEncoder
from sim.wfst_parser import RING_BUFFER_BYTES, WFST_TOTAL_BUDGET_BYTES, WfstParser


@pytest.fixture(scope="module")
def phase1a_multisplit_bundle():
    """Load TRAIN_SEEDS + 5 disjoint unseen TEST_SPLITS (n=200) once per session."""
    train_data = _load_split(TRAIN_SEEDS, duration_s=0.50, use_imu_comp=True)
    snn = PureSnnBaseline()
    snn.fit([(obs, is_hz) for _, _, is_hz, _, _, _, obs in train_data])
    mlp = CompactMlpBaseline()
    mlp.fit([(obs, is_hz) for _, _, is_hz, _, _, _, obs in train_data])

    splits_data = []
    snn_sums, mlp_sums, iris_sums = [], [], []
    all_trials = []
    for sp_seeds in TEST_SPLITS:
        td = _load_split(sp_seeds, duration_s=0.50, use_imu_comp=True)
        splits_data.append((sp_seeds, td))
        tr, s_sum, i_sum, m_sum, _ = run_ablation(
            test_seeds=sp_seeds,
            preloaded_train=train_data,
            preloaded_test=td,
            preloaded_snn=snn,
            preloaded_mlp=mlp,
        )
        all_trials.extend(tr)
        snn_sums.append(s_sum)
        mlp_sums.append(m_sum)
        iris_sums.append(i_sum)

    sp0_seeds = TEST_SPLITS[0]
    sp0_imu_off = _load_split(sp0_seeds, duration_s=0.50, use_imu_comp=False)
    return (
        train_data,
        splits_data,
        sp0_imu_off,
        snn,
        mlp,
        all_trials,
        snn_sums,
        mlp_sums,
        iris_sums,
    )


def test_train_test_splits_all_disjoint() -> None:
    seen = set(TRAIN_SEEDS)
    assert len(TRAIN_SEEDS) == 15
    assert len(TEST_SPLITS) == 5
    for sp in TEST_SPLITS:
        assert len(sp) == 10
        assert seen.isdisjoint(set(sp)), f"Seed overlap detected in split {sp}"
        seen.update(sp)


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


def test_vft_readout_has_no_raw_obs_bypass() -> None:
    """Mechanically enforce zero raw-feature arguments on VFT symbol readout."""
    sig = inspect.signature(VftEncoder.readout_symbols)
    params = list(sig.parameters.keys())
    assert params == ["self"], f"readout_symbols() must take no obs argument, got {params}"


def test_wfst_no_stalls_under_dropped_and_reordered_symbols() -> None:
    wfst = WfstParser(beam_width=4, state_ttl_ms=50, lambda_drop_q8=48)
    rng = np.random.default_rng(7)
    base_syms = [
        pack_sym(int(SigmaSymbol.DIV_HIGH), 3),
        pack_sym(int(SigmaSymbol.SECTOR_CENTER), 3),
        pack_sym(int(SigmaSymbol.TTC_500_1000), 2),
        pack_sym(int(SigmaSymbol.RSVD_60), 1),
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


def test_phase1a_multisplit_fair_baselines(phase1a_multisplit_bundle) -> None:
    _, _, _, snn, mlp, all_trials, snn_sums, mlp_sums, iris_sums = phase1a_multisplit_bundle
    assert len(all_trials) == 200
    assert sum(t.syntax_stalls for t in all_trials) == 0
    assert len(snn.w_ternary) == NUM_FEATURES == 13
    assert all(w in (-1, 0, 1) for w in snn.w_ternary)
    assert mlp.num_params == 241

    snn_agg = aggregate_splits(snn_sums)
    mlp_agg = aggregate_splits(mlp_sums)
    iris_agg = aggregate_splits(iris_sums)

    # Confirm both same-feature baselines are genuinely strong, non-strawman competitors
    assert snn_agg["recall"][0] >= 85.0, f"Same-Feat Pure SNN recall too low: {snn_agg['recall']}"
    assert snn_agg["f1"][0] >= 75.0, f"Same-Feat Pure SNN F1 too low: {snn_agg['f1']}"
    assert mlp_agg["f1"][0] >= 85.0, f"Same-Feat 2L MLP F1 too low: {mlp_agg['f1']}"

    # Honest multi-split floors for causal 8 KB VFT + bit-exact WFST (under 20% symbol drop/reorder)
    assert iris_agg["f1"][0] >= 85.0, f"IRIS-NS mean F1 below 85%: {iris_agg['f1']}"
    assert iris_agg["f1"][2] >= 75.0, f"IRIS-NS worst-split F1 below 75%: {iris_agg['f1']}"
    assert iris_agg["recall"][0] >= 88.0, f"IRIS-NS mean recall below 88%: {iris_agg['recall']}"
    assert iris_agg["fpr_traps"][3] <= 15.0, f"IRIS-NS worst-split Trap FPR > 15%: {iris_agg['fpr_traps']}"


def test_vft_causal_ablation_collapse(phase1a_multisplit_bundle) -> None:
    """Zeroing, inverting, or permuting the 8 KB VFT must collapse IRIS-NS F1."""
    train_data, splits_data, _, snn, mlp, _, _, _, iris_sums = phase1a_multisplit_bundle
    sp0_seeds, sp0_data = splits_data[0]
    intact_f1 = iris_sums[0]["f1"]
    for mode in ("zero", "invert", "permute"):
        _, _, iris_bad, _, _ = run_ablation(
            test_seeds=sp0_seeds,
            preloaded_train=train_data,
            preloaded_test=sp0_data,
            preloaded_snn=snn,
            preloaded_mlp=mlp,
            corrupt_vft_mode=mode,
        )
        drop_pp = (intact_f1 - iris_bad["f1"]) * 100.0
        assert drop_pp >= 30.0 or iris_bad["f1"] < 0.50, (
            f"VFT causal ablation ({mode}) did not collapse F1: "
            f"intact={intact_f1*100:.1f}%, corrupted={iris_bad['f1']*100:.1f}%"
        )


def test_imu_rotation_causal_ablation(phase1a_multisplit_bundle) -> None:
    """Disabling IMU rotational-flow subtraction must noticeably degrade metrics."""
    train_data, splits_data, sp0_imu_off, snn, mlp, _, _, _, iris_sums = phase1a_multisplit_bundle
    sp0_seeds = splits_data[0][0]
    iris_on = iris_sums[0]
    _, _, iris_off, _, _ = run_ablation(
        test_seeds=sp0_seeds,
        preloaded_train=train_data,
        preloaded_test=sp0_imu_off,
        preloaded_snn=snn,
        preloaded_mlp=mlp,
        use_imu_comp=False,
    )
    f1_drop_pp = (iris_on["f1"] - iris_off["f1"]) * 100.0
    cross_rise_pp = (iris_off["fpr_crossing"] - iris_on["fpr_crossing"]) * 100.0
    assert f1_drop_pp >= 5.0 and cross_rise_pp >= 15.0, (
        f"IMU rotation ablation did not show expected degradation: "
        f"F1 ON={iris_on['f1']*100:.1f}% vs OFF={iris_off['f1']*100:.1f}%, "
        f"Crossing FPR ON={iris_on['fpr_crossing']*100:.1f}% vs OFF={iris_off['fpr_crossing']*100:.1f}%"
    )
