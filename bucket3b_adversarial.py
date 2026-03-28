#!/usr/bin/env python3
"""
ForestHash-256 — Bucket 3B: Adversarial & Multi-Difference Path Testing
=========================================================================

Tests whether an adversary can force path agreement, and whether
path-coupling holds across different types of input differences.

Tests
-----
1  Adversarial path-forcing hill-climb
   - 1000 restarts × 500 iterations, trying to maximise dynamic
     path agreement in tree 0
   - Reports max dynamic agreement ever achieved
2  Multi-bit difference path behavior
   - 1-bit, 8-bit, 32-bit, 128-bit random Hamming-weight diffs
   - 50K pairs each, verify first-divergence distribution is
     independent of difference weight

Requires
--------
    foresthash_numba.py

Run
---
    python bucket3b_adversarial.py
"""

from __future__ import annotations

import struct
import sys
import time

import numpy as np
from numba import njit
from scipy.special import gammaincc

sys.path.insert(0, ".")
from foresthash_numba import (
    absorb_core,
    BASE_IV,
    ROUND_CONSTANTS,
    TREE_IVS,
    NODE_CONSTANTS,
    ROTATIONS,
    _static_nav_bits,
    _dynamic_nav_bit,
    _ct_select64,
    node_mix_left,
    node_mix_right,
    warmup,
)

_U = np.uint64

_pass = 0
_fail = 0


def _header(title: str) -> None:
    print(f"\n{'=' * 72}")
    print(f"  {title}")
    print(f"{'=' * 72}")


def _check(name: str, condition: bool, detail: str = "") -> None:
    global _pass, _fail
    tag = "PASS" if condition else "FAIL"
    if not condition:
        _fail += 1
    else:
        _pass += 1
    suffix = f"  ({detail})" if detail else ""
    print(f"  [{tag}] {name}{suffix}")


# ═══════════════════════════════════════════════════════════════════════
#  Padding helper
# ═══════════════════════════════════════════════════════════════════════

def _pad_and_block(msg: bytes):
    padded = msg + b"\x06"
    pad_len = (32 - (len(padded) % 32)) % 32
    if pad_len == 0:
        pad_len = 32
    padded += b"\x00" * (pad_len - 1) + b"\x80"
    n_blocks = len(padded) // 32
    blocks = np.empty((n_blocks, 4), dtype=np.uint64)
    for i in range(n_blocks):
        chunk = padded[i * 32 : (i + 1) * 32]
        blocks[i, 0] = struct.unpack_from("<Q", chunk, 0)[0]
        blocks[i, 1] = struct.unpack_from("<Q", chunk, 8)[0]
        blocks[i, 2] = struct.unpack_from("<Q", chunk, 16)[0]
        blocks[i, 3] = struct.unpack_from("<Q", chunk, 24)[0]
    return blocks, n_blocks


# ═══════════════════════════════════════════════════════════════════════
#  Numba kernel: compute path agreement for a pair
# ═══════════════════════════════════════════════════════════════════════

@njit(cache=True)
def _path_agreement_tree0(
    blocks1, n_blocks1, len1,
    blocks2, n_blocks2, len2,
    base_iv, tree_ivs, node_consts, rots, rc,
):
    """Compute (static_agree, dynamic_agree, first_div) for tree 0.

    Returns:
        static_agree  — number of matching static bits (0..8)
        dynamic_agree — number of matching dynamic bits (0..24)
        first_div     — first divergence level (0..32)
    """
    abs1 = absorb_core(blocks1, n_blocks1, len1, base_iv, rc)
    abs2 = absorb_core(blocks2, n_blocks2, len2, base_iv, rc)

    t = 0
    snav1 = _static_nav_bits(abs1, t, tree_ivs, rc)
    snav2 = _static_nav_bits(abs2, t, tree_ivs, rc)

    state1 = np.empty(8, dtype=np.uint64)
    state2 = np.empty(8, dtype=np.uint64)
    for j in range(8):
        state1[j] = abs1[j] ^ tree_ivs[t, j]
        state2[j] = abs2[j] ^ tree_ivs[t, j]

    r1 = rots[t, 0]
    r2 = rots[t, 1]
    r3 = rots[t, 2]
    r4 = rots[t, 3]

    static_agree = np.int32(0)
    dynamic_agree = np.int32(0)
    first_div = np.int32(32)

    for depth in range(32):
        if depth < 8:
            dir1 = np.int64(snav1[depth])
            dir2 = np.int64(snav2[depth])
            if dir1 == dir2:
                static_agree += np.int32(1)
        else:
            dir1 = _dynamic_nav_bit(state1, depth, t)
            dir2 = _dynamic_nav_bit(state2, depth, t)
            if dir1 == dir2:
                dynamic_agree += np.int32(1)

        if dir1 != dir2 and first_div == np.int32(32):
            first_div = np.int32(depth)

        c_l = node_consts[t, depth, 0]
        c_r = node_consts[t, depth, 1]

        left1  = node_mix_left(state1, c_l, r1, r2, r3, r4)
        right1 = node_mix_right(state1, c_r, r1, r2, r3, r4)
        for i in range(8):
            state1[i] = _ct_select64(dir1, right1[i], left1[i])

        left2  = node_mix_left(state2, c_l, r1, r2, r3, r4)
        right2 = node_mix_right(state2, c_r, r1, r2, r3, r4)
        for i in range(8):
            state2[i] = _ct_select64(dir2, right2[i], left2[i])

    return static_agree, dynamic_agree, first_div


@njit(cache=True)
def _first_divergence_all_trees(
    blocks1, n_blocks1, len1,
    blocks2, n_blocks2, len2,
    base_iv, tree_ivs, node_consts, rots, rc,
):
    """First-divergence level in each of 8 trees.  Returns int32[8]."""
    abs1 = absorb_core(blocks1, n_blocks1, len1, base_iv, rc)
    abs2 = absorb_core(blocks2, n_blocks2, len2, base_iv, rc)

    result = np.empty(8, dtype=np.int32)

    for t in range(8):
        snav1 = _static_nav_bits(abs1, t, tree_ivs, rc)
        snav2 = _static_nav_bits(abs2, t, tree_ivs, rc)

        state1 = np.empty(8, dtype=np.uint64)
        state2 = np.empty(8, dtype=np.uint64)
        for j in range(8):
            state1[j] = abs1[j] ^ tree_ivs[t, j]
            state2[j] = abs2[j] ^ tree_ivs[t, j]

        r1 = rots[t, 0]
        r2 = rots[t, 1]
        r3 = rots[t, 2]
        r4 = rots[t, 3]

        first_div = np.int32(32)
        for depth in range(32):
            if depth < 8:
                dir1 = np.int64(snav1[depth])
                dir2 = np.int64(snav2[depth])
            else:
                dir1 = _dynamic_nav_bit(state1, depth, t)
                dir2 = _dynamic_nav_bit(state2, depth, t)

            if dir1 != dir2 and first_div == np.int32(32):
                first_div = np.int32(depth)

            c_l = node_consts[t, depth, 0]
            c_r = node_consts[t, depth, 1]
            left1  = node_mix_left(state1, c_l, r1, r2, r3, r4)
            right1 = node_mix_right(state1, c_r, r1, r2, r3, r4)
            for i in range(8):
                state1[i] = _ct_select64(dir1, right1[i], left1[i])
            left2  = node_mix_left(state2, c_l, r1, r2, r3, r4)
            right2 = node_mix_right(state2, c_r, r1, r2, r3, r4)
            for i in range(8):
                state2[i] = _ct_select64(dir2, right2[i], left2[i])

        result[t] = first_div

    return result


# ═══════════════════════════════════════════════════════════════════════
#  Test 1: Adversarial Path-Forcing Hill-Climb
# ═══════════════════════════════════════════════════════════════════════

def test_adversarial(n_restarts: int = 1000, n_iters: int = 500) -> None:
    _header(f"1. Adversarial Path-Forcing ({n_restarts} restarts × {n_iters} iters)")

    print("  Strategy: fix msg1, hill-climb msg2 byte-by-byte to maximise")
    print("  dynamic path agreement in tree 0.")
    print("  If capacity is truly hidden, attacker cannot exceed ~12/24 by luck.")
    print()

    global_best_dyn = 0
    global_best_static = 0
    global_best_total = 0
    dyn_distribution = []     # best dynamic agreement per restart

    msg_len = 32   # fixed message length

    t0 = time.perf_counter()

    for restart in range(n_restarts):
        # random base messages
        np.random.seed(restart * 7 + 42)
        msg1 = bytes(np.random.randint(0, 256, msg_len, dtype=np.uint8))
        msg2 = bytearray(np.random.randint(0, 256, msg_len, dtype=np.uint8))

        b1, nb1 = _pad_and_block(msg1)
        b2, nb2 = _pad_and_block(bytes(msg2))
        sa, da, fd = _path_agreement_tree0(
            b1, nb1, msg_len, b2, nb2, msg_len,
            BASE_IV, TREE_IVS, NODE_CONSTANTS, ROTATIONS, ROUND_CONSTANTS,
        )
        best_score = int(sa) + int(da)
        best_da = int(da)

        for it in range(n_iters):
            # mutate one random byte of msg2
            trial = bytearray(msg2)
            pos = np.random.randint(0, msg_len)
            trial[pos] = np.random.randint(0, 256)

            bt, nbt = _pad_and_block(bytes(trial))
            sa_t, da_t, fd_t = _path_agreement_tree0(
                b1, nb1, msg_len, bt, nbt, msg_len,
                BASE_IV, TREE_IVS, NODE_CONSTANTS, ROTATIONS, ROUND_CONSTANTS,
            )
            score = int(sa_t) + int(da_t)

            # accept if better
            if score > best_score or (score == best_score and int(da_t) > best_da):
                msg2 = trial
                best_score = score
                best_da = int(da_t)

        dyn_distribution.append(best_da)
        if best_da > global_best_dyn:
            global_best_dyn = best_da
        if best_score > global_best_total:
            global_best_total = best_score
            global_best_static = best_score - best_da

        if (restart + 1) % 200 == 0:
            elapsed = time.perf_counter() - t0
            rate = (restart + 1) / elapsed
            eta = (n_restarts - restart - 1) / rate
            print(f"    {restart+1:>5}/{n_restarts}  "
                  f"best_dyn={global_best_dyn}/24  "
                  f"best_total={global_best_total}/32  "
                  f"({rate:.1f}/s, ETA {eta:.0f}s)")

    elapsed = time.perf_counter() - t0
    print(f"  Completed in {elapsed:.1f}s")
    print()

    dyn_arr = np.array(dyn_distribution)
    avg_best_dyn = np.mean(dyn_arr)
    max_best_dyn = np.max(dyn_arr)

    print(f"  Results:")
    print(f"    Global best dynamic agreement:  {global_best_dyn}/24")
    print(f"    Global best total agreement:    {global_best_total}/32"
          f"  (static={global_best_static}, dynamic={global_best_dyn})")
    print(f"    Average best dynamic per restart: {avg_best_dyn:.1f}/24")
    print(f"    Max best dynamic across restarts: {max_best_dyn}/24")
    print()

    # Expected: random walk with 500 steps, each tries independent
    # Bernoulli(12/24) improvement.  Best dynamic ≈ 12 + small constant.
    # Under H₀ (no control), each iteration's dynamic agreement is
    # Binomial(24, 0.5), mean=12.  Over 500 trials, max of 500 Binom(24,0.5)
    # ≈ 12 + sqrt(6) * sqrt(2*ln(500)) ≈ 12 + 8.6 ≈ 20-21.
    # But hill-climbing doesn't get independent draws (changing msg2 changes
    # everything).  So true bound is somewhat lower.
    expected_max_random = 12 + np.sqrt(6) * np.sqrt(2 * np.log(n_iters))

    print(f"  Expected max dynamic (no capacity control):"
          f" ~{expected_max_random:.0f}/24")
    print(f"  If attacker could control capacity, they'd reach 24/24.")
    print()

    # Distribution of best-per-restart
    print("  Best-per-restart distribution:")
    for threshold in [8, 10, 12, 14, 16, 18, 20, 22, 24]:
        count = int(np.sum(dyn_arr >= threshold))
        print(f"    ≥{threshold:>2d}/24: {count:>5d}/{n_restarts}"
              f"  ({count / n_restarts * 100:.1f}%)")

    print()
    _check(f"Max dynamic ≤ 22/24 (no capacity control)",
           global_best_dyn <= 22,
           f"best={global_best_dyn}/24")
    # Expected average best-per-restart: with n_iters draws from Binom(24, 0.5),
    # the expected max ≈ 12 + sqrt(6) * sqrt(2*ln(n_iters)).
    # For n_iters=500: ≈ 12 + 2.45 * 3.52 ≈ 20.6 (but hill-climbing draws are
    # NOT independent — mutation preserves some structure, so actual is ~18-19).
    _check(f"Avg best dynamic ∈ [10, 21]",
           10 <= avg_best_dyn <= 21,
           f"avg={avg_best_dyn:.1f}")
    _check(f"No full path agreement achieved",
           global_best_total < 32,
           f"best={global_best_total}/32")


# ═══════════════════════════════════════════════════════════════════════
#  Test 2: Multi-Bit Difference Path Behavior
# ═══════════════════════════════════════════════════════════════════════

def _make_pair_with_hw(msg_len: int, hamming_weight: int, rng) -> tuple:
    """Create (msg1, msg2) differing in exactly `hamming_weight` bits."""
    msg1 = bytes(rng.randint(0, 256, msg_len, dtype=np.uint8))
    msg2 = bytearray(msg1)

    # flip exactly hamming_weight random bit positions
    total_bits = msg_len * 8
    positions = rng.choice(total_bits, size=min(hamming_weight, total_bits),
                           replace=False)
    for pos in positions:
        byte_idx = pos // 8
        bit_idx = pos % 8
        msg2[byte_idx] ^= (1 << bit_idx)

    return msg1, bytes(msg2)


def test_multi_bit(n_pairs: int = 50_000) -> None:
    _header(f"2. Multi-Bit Difference Path Behavior ({n_pairs:,} pairs each)")

    msg_len = 32
    hw_configs = [1, 8, 32, 128]

    # Store first-divergence histograms per hw per tree
    # Shape: [hw_idx, tree, level]
    all_hists = np.zeros((len(hw_configs), 8, 33), dtype=np.int64)

    t0 = time.perf_counter()

    for hw_idx, hw in enumerate(hw_configs):
        rng = np.random.RandomState(1000 + hw)

        for i in range(n_pairs):
            msg1, msg2 = _make_pair_with_hw(msg_len, hw, rng)
            b1, nb1 = _pad_and_block(msg1)
            b2, nb2 = _pad_and_block(msg2)

            divs = _first_divergence_all_trees(
                b1, nb1, msg_len, b2, nb2, msg_len,
                BASE_IV, TREE_IVS, NODE_CONSTANTS, ROTATIONS, ROUND_CONSTANTS,
            )

            for t in range(8):
                all_hists[hw_idx, t, divs[t]] += 1

        elapsed = time.perf_counter() - t0
        print(f"    HW={hw:>3d}: {n_pairs:,} pairs done  [{elapsed:.1f}s total]")

    elapsed = time.perf_counter() - t0
    print(f"  Completed in {elapsed:.1f}s")
    print()

    # ── Summary table: avg first-div per (hw, tree) ──
    print(f"  Average first-divergence level:")
    print(f"  {'HW':>5s}", end="")
    for t in range(8):
        print(f"  {'T'+str(t):>6s}", end="")
    print(f"  {'Mean':>6s}")
    print(f"  {'-----':>5s}", end="")
    for _ in range(9):
        print(f"  {'------':>6s}", end="")
    print()

    hw_means = []
    for hw_idx, hw in enumerate(hw_configs):
        row_means = []
        print(f"  {hw:>5d}", end="")
        for t in range(8):
            hist = all_hists[hw_idx, t, :33]
            total = int(np.sum(hist))
            avg = sum(d * int(hist[d]) for d in range(33)) / total
            row_means.append(avg)
            print(f"  {avg:>6.2f}", end="")
        overall_mean = np.mean(row_means)
        hw_means.append(overall_mean)
        print(f"  {overall_mean:>6.2f}")

    print()

    # ── Check independence from difference weight ──
    # All hw configs should give ~1.0 average first-divergence
    max_deviation = max(abs(m - 1.0) for m in hw_means)
    _check("Avg first-div within ±0.1 of 1.0 for all HW",
           max_deviation < 0.1,
           f"max deviation={max_deviation:.4f}")

    # ── Chi-squared: are the histograms the same across HW? ──
    # For each tree, test homogeneity across HW configs
    print("  Homogeneity test (are distributions identical across HW?):")
    print(f"  {'Tree':>4s}  {'χ²':>8s}  {'dof':>4s}  {'p-value':>10s}")
    print(f"  {'----':>4s}  {'--------':>8s}  {'----':>4s}  {'----------':>10s}")

    for t in range(8):
        # Bin: levels 0,1,2,3,4,5,6,7,8+ (9 bins)
        n_bins = 9
        obs_table = np.zeros((len(hw_configs), n_bins), dtype=np.float64)
        for hw_idx in range(len(hw_configs)):
            for d in range(8):
                obs_table[hw_idx, d] = all_hists[hw_idx, t, d]
            obs_table[hw_idx, 8] = np.sum(all_hists[hw_idx, t, 8:33])

        # expected under homogeneity: row_total * col_total / grand_total
        row_totals = obs_table.sum(axis=1, keepdims=True)
        col_totals = obs_table.sum(axis=0, keepdims=True)
        grand_total = obs_table.sum()
        expected = row_totals * col_totals / grand_total

        # merge bins with expected < 5 (from the right)
        # In practice all bins should be fine with 50K pairs
        mask = expected.min(axis=0) >= 5
        obs_m = obs_table[:, mask]
        exp_m = expected[:, mask]

        chi2 = float(np.sum((obs_m - exp_m) ** 2 / exp_m))
        dof = (obs_m.shape[0] - 1) * (obs_m.shape[1] - 1)
        if dof > 0:
            p_val = float(gammaincc(dof / 2.0, chi2 / 2.0))
        else:
            p_val = 1.0

        tag = "PASS" if p_val >= 0.001 else "FAIL"  # Bonferroni: 0.01/8
        print(f"  {t:>4d}  {chi2:>8.2f}  {dof:>4d}  {p_val:>10.6f}  [{tag}]")

    print()

    # Aggregate check: at least 7/8 trees pass
    n_tree_pass = 0
    for t in range(8):
        n_bins = 9
        obs_table = np.zeros((len(hw_configs), n_bins), dtype=np.float64)
        for hw_idx in range(len(hw_configs)):
            for d in range(8):
                obs_table[hw_idx, d] = all_hists[hw_idx, t, d]
            obs_table[hw_idx, 8] = np.sum(all_hists[hw_idx, t, 8:33])
        row_totals = obs_table.sum(axis=1, keepdims=True)
        col_totals = obs_table.sum(axis=0, keepdims=True)
        grand_total = obs_table.sum()
        expected = row_totals * col_totals / grand_total
        mask = expected.min(axis=0) >= 5
        obs_m = obs_table[:, mask]
        exp_m = expected[:, mask]
        chi2 = float(np.sum((obs_m - exp_m) ** 2 / exp_m))
        dof = (obs_m.shape[0] - 1) * (obs_m.shape[1] - 1)
        if dof > 0:
            p_val = float(gammaincc(dof / 2.0, chi2 / 2.0))
        else:
            p_val = 1.0
        if p_val >= 0.001:
            n_tree_pass += 1

    _check(f"≥7/8 trees: path distribution independent of HW",
           n_tree_pass >= 7,
           f"{n_tree_pass}/8 pass")

    # ── No full-path agreements ──
    total_full = 0
    for hw_idx in range(len(hw_configs)):
        for t in range(8):
            total_full += int(all_hists[hw_idx, t, 32])
    _check("Zero full-path agreements across all HW×trees",
           total_full == 0,
           f"{total_full}")

    # ── Fraction diverging in static phase ──
    for hw_idx, hw in enumerate(hw_configs):
        static_count = 0
        total_count = 0
        for t in range(8):
            static_count += int(np.sum(all_hists[hw_idx, t, :8]))
            total_count += int(np.sum(all_hists[hw_idx, t, :33]))
        frac = static_count / total_count * 100
        _check(f"HW={hw}: ≥99% static-phase divergence",
               frac >= 99.0, f"{frac:.2f}%")


# ═══════════════════════════════════════════════════════════════════════
#  Runner
# ═══════════════════════════════════════════════════════════════════════

def run_all() -> None:
    global _pass, _fail

    print("ForestHash-256 — Bucket 3B: Adversarial & Multi-Difference Paths")
    print("=" * 72)
    print("Warming up JIT...")
    t0_total = time.perf_counter()
    warmup()

    # warmup kernels
    b1, nb1 = _pad_and_block(b"\x00\x00\x00\x00")
    b2, nb2 = _pad_and_block(b"\x01\x00\x00\x00")
    _ = _path_agreement_tree0(
        b1, nb1, 4, b2, nb2, 4,
        BASE_IV, TREE_IVS, NODE_CONSTANTS, ROTATIONS, ROUND_CONSTANTS,
    )
    _ = _first_divergence_all_trees(
        b1, nb1, 4, b2, nb2, 4,
        BASE_IV, TREE_IVS, NODE_CONSTANTS, ROTATIONS, ROUND_CONSTANTS,
    )
    warmup_time = time.perf_counter() - t0_total
    print(f"Ready. (JIT: {warmup_time:.1f}s)\n")

    test_adversarial(n_restarts=1000, n_iters=500)
    test_multi_bit(n_pairs=50_000)

    total = time.perf_counter() - t0_total
    print(f"\n{'=' * 72}")
    print(f"  BUCKET 3B SUMMARY")
    print(f"  {_pass} passed,  {_fail} failed")
    print(f"  Total time: {total:.0f}s ({total/60:.1f} min)")
    print(f"{'=' * 72}")


if __name__ == "__main__":
    run_all()
    sys.exit(1 if _fail else 0)
