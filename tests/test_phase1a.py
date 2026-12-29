"""Automated pytest suite verifying Patch 3 Phase 1A fair baselines & 5-split stats."""

from __future__ import annotations

import inspect
import pytest
import numpy as np

from sim.iris_types import IRIS_WFST_MAX_EDGES, IRIS_WFST_MAX_STATES, SceneToken, SigmaSymbol, pack_sym, unpack_sym
from sim.pure_snn_baseline import (
    NUM_FEATURES,
    CompactElmanRnnBaseline,
    CompactMlpBaseline,
    PureSnnBaseline,
    StackedMlpBaseline,
)
from sim.relational_scenarios import (
    IDENTICAL_TAIL_DURATION_S,
    TEMPORAL_TEST_SPLITS,
    TEMPORAL_TRAIN_SEEDS,
    TRAIN_SEEDS,
    Stage1GridObs,
)
from sim.run_phase1a_ablation import (
    TEST_SPLITS,
    _load_split,
    aggregate_splits,
    run_ablation,
)
from sim.run_phase1a_temporal import (
    TAIL_FRAMES,
    _aggregate as _agg_temp,
    _load_temporal_split,
    run_temporal_split,
)
from sim.vft_encoder import (
    ROLE_ACTIVE_CELL,
    ROLE_DIV_HIGH,
    ROLE_HORIZ_BARRIER,
    ROLE_TTC_500_1000,
    VFT_BYTES,
    TernaryLifBank,
    VftEncoder,
)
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

    # Honest multi-split floors for genuinely leaky LIF + high-SNR rho^1 VFT + 12-state
    # bit-exact WFST with occlusion persistence (static Barrier FPR ~28%, mean F1 ~78.4%
    # under 20-35% event drop; Patch 3's *2 shortcut gave 88.8% but was removed honestly).
    assert iris_agg["f1"][0] >= 74.0, f"IRIS-NS mean F1 below 74%: {iris_agg['f1']}"
    assert iris_agg["f1"][2] >= 58.0, f"IRIS-NS worst-split F1 below 58%: {iris_agg['f1']}"
    assert iris_agg["recall"][0] >= 84.0, f"IRIS-NS mean recall below 84%: {iris_agg['recall']}"
    assert iris_agg["fpr_traps"][3] <= 22.0, f"IRIS-NS worst-split Trap FPR > 22%: {iris_agg['fpr_traps']}"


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


def test_leaky_lif_rejects_glitches_and_integrates() -> None:
    """Channels 1-3 must require multi-frame sustained input (no *2 instant-fire shortcut)."""
    lif = TernaryLifBank()
    for ch_in, ch_out in ((2, 1), (3, 2), (4, 3)):
        # 1-frame glitch must NOT fire and must decay cleanly to 0
        lif.reset()
        spks = []
        for val in (1, 0, 0, 0):
            x = np.zeros((64, 6), dtype=np.int8)
            x[:, ch_in] = val
            spks.append(int(lif.step(x)[0, ch_out]))
        assert spks == [0, 0, 0, 0], f"ch{ch_out} fired on 1-frame glitch: {spks}"
        assert int(lif.v_mem[0, ch_out]) == 0, f"ch{ch_out} failed to decay to 0"

        # Alternating glitch noise must NOT fire
        lif.reset()
        spks_alt = []
        for val in (1, 0, 1, 0, 1, 0):
            x = np.zeros((64, 6), dtype=np.int8)
            x[:, ch_in] = val
            spks_alt.append(int(lif.step(x)[0, ch_out]))
        assert sum(spks_alt) == 0, f"ch{ch_out} fired on alternating noise: {spks_alt}"

        # Sustained 2 consecutive frames must fire on frame 2
        lif.reset()
        spks_sus = []
        for val in (1, 1):
            x = np.zeros((64, 6), dtype=np.int8)
            x[:, ch_in] = val
            spks_sus.append(int(lif.step(x)[0, ch_out]))
        assert spks_sus == [0, 1], f"ch{ch_out} did not integrate across 2 frames: {spks_sus}"


def test_vft_shadow_rho_temporal_unbinding() -> None:
    """Verify high-SNR rho^1 shadow_buf unbinding (no rho^2/rho^3 decay) and causal ablation."""
    # 0. Direct SNR check: exact 1-step rho^1 copy stays >= 360/512 vs ~256 unshifted noise
    vft_snr = VftEncoder()
    for rids, min_sig in (
        ([ROLE_HORIZ_BARRIER], 512),
        ([ROLE_ACTIVE_CELL, ROLE_DIV_HIGH], 350),
        ([ROLE_ACTIVE_CELL, ROLE_DIV_HIGH, ROLE_TTC_500_1000], 350),
    ):
        vft_snr.active_buf[4, 4] = vft_snr._bundle_cell_hv(rids)
        vft_snr._update_shadow_buf(vft_snr.active_buf)
        sim1 = vft_snr._query_similarity(vft_snr.shadow_buf, vft_snr._role_hvs_rho1)[4, 4]
        sim0 = vft_snr._query_similarity(vft_snr.shadow_buf, vft_snr._role_hvs)[4, 4]
        assert min(int(sim1[r]) for r in rids) >= min_sig
        assert max(int(sim0[r]) for r in rids) <= 300

    def _make_obs(t_s: float, div_val: float, horiz_val: float) -> Stage1GridObs:
        div = np.zeros((16, 16), dtype=np.float32)
        if div_val > 0.0:
            div[4:10, 4:12] = div_val
        hor = np.zeros((16, 16), dtype=np.float32)
        if horiz_val > 0.0:
            hor[10:12, 2:14] = horiz_val
        return Stage1GridObs(
            t_s=t_s,
            div_map=div,
            vx_comp=np.zeros((16, 16), dtype=np.float32),
            vy_comp=np.zeros((16, 16), dtype=np.float32),
            sae_act=np.full((16, 16), 0.5, dtype=np.float32),
            horiz_edge=hor,
            vert_edge=np.zeros((16, 16), dtype=np.float32),
            ttc_est_ms=600 if div_val > 0.0 else 0xFFFF,
        )

    # 1. Barrier held -> dropped next frame while looming persists => OCCLUSION_RELEASE via rho^1
    vft = VftEncoder()
    saw_rel = False
    for idx, (dv, hv) in enumerate([(0.9, 0.8), (0.9, 0.8), (0.9, 0.0)]):
        syms = vft.encode_frame(_make_obs((idx + 1) * 0.01, dv, hv))
        if any(unpack_sym(s)[0] == int(SigmaSymbol.OCCLUSION_RELEASE) for s in syms):
            saw_rel = True
    assert saw_rel, "VFT failed to decode OCCLUSION_RELEASE via shadow_buf rho^1 unbinding"

    # Zeroing shadow_buf before readout must suppress OCCLUSION_RELEASE completely
    vft_no_sh = VftEncoder()
    saw_rel_zero = False
    for idx, (dv, hv) in enumerate([(0.9, 0.8), (0.9, 0.8), (0.9, 0.0)]):
        vft_no_sh.write_vft(_make_obs((idx + 1) * 0.01, dv, hv))
        vft_no_sh.shadow_buf.fill(0)
        syms = vft_no_sh.readout_symbols()
        if any(unpack_sym(s)[0] == int(SigmaSymbol.OCCLUSION_RELEASE) for s in syms):
            saw_rel_zero = True
    assert not saw_rel_zero, "OCCLUSION_RELEASE must require intact shadow_buf"

    # 2. Central looming -> drops next frame => CONV_RECEDING via rho^1
    vft2 = VftEncoder()
    saw_rec = False
    for idx, dv in enumerate([0.9, 0.0]):
        syms = vft2.encode_frame(_make_obs((idx + 1) * 0.01, dv, 0.0))
        if any(unpack_sym(s)[0] == int(SigmaSymbol.CONV_RECEDING) for s in syms):
            saw_rec = True
    assert saw_rec, "VFT failed to decode CONV_RECEDING via shadow_buf rho^1 unbinding"


def test_phase1a_temporal_identical_tail_benchmark(phase1a_multisplit_bundle) -> None:
    """On identical 150 ms occlusion tails, IRIS-NS beats stateless static-trained MLP."""
    mlp_static = phase1a_multisplit_bundle[4]

    temp_train = _load_temporal_split(TEMPORAL_TRAIN_SEEDS[:8], duration_s=IDENTICAL_TAIL_DURATION_S)
    temp_pairs = [(obs, hz) for _, _, hz, obs in temp_train]
    mlp_stack3 = StackedMlpBaseline()
    mlp_stack3.fit(temp_pairs, tail_frames=TAIL_FRAMES)
    rnn = CompactElmanRnnBaseline(epochs=140)
    rnn.fit(temp_pairs, tail_frames=TAIL_FRAMES)

    stat_sums, iris_sums = [], []
    total_stalls = 0
    # Evaluate across all 5 full disjoint unseen splits (n=120) to avoid small-sample noise
    for sp_seeds in TEMPORAL_TEST_SPLITS:
        td = _load_temporal_split(sp_seeds, duration_s=IDENTICAL_TAIL_DURATION_S)
        trials, sm = run_temporal_split(td, mlp_static, mlp_stack3, rnn, drop_prob=0.20, tail_frames=TAIL_FRAMES)
        total_stalls += sum(t.syntax_stalls for t in trials)
        stat_sums.append(sm["mlp_static"])
        iris_sums.append(sm["iris"])

    assert total_stalls == 0
    assert mlp_static.memory_bytes_int8 == 310
    assert mlp_stack3.memory_bytes_int8 == 726
    assert rnn.memory_bytes_int8 == 402
    stat_acc = _agg_temp(stat_sums)["acc"][0]
    iris_f1 = _agg_temp(iris_sums)["f1"][0]
    assert stat_acc <= 60.0, f"Identical-tail task leaked label to static MLP: acc={stat_acc:.1f}%"
    assert iris_f1 >= 65.0, f"IRIS-NS failed to persist hazard across 150 ms occlusion: F1={iris_f1:.1f}%"
