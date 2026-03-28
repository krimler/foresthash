#!/usr/bin/env python3
"""
ForestHash-256 — Bucket 3A: Path-Coupling Core Validation
===========================================================

Tests the central novel claim: distinct messages traverse different
paths through the forest, and the first-divergence level follows
a Geometric(1/2) distribution.

Tests
-----
1  Large-scale path agreement (500K pairs × 8 trees)
   - First-divergence level histogram per tree
   - Full-path agreement count
   - Static vs dynamic phase divergence breakdown
2  Geometric(1/2) distribution fit
   - Chi-squared goodness-of-fit per tree
   - Aggregate chi-squared across all trees
   - KS test on empirical CDF

Requires
--------
    foresthash_numba.py

Run
---
    python bucket3a_path_coupling.py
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
    foresthash,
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
#  Numba kernel: compute first-divergence level for a pair of messages
# ═══════════════════════════════════════════════════════════════════════

@njit(cache=True)
def _first_divergence_all_trees(
    blocks1, n_blocks1, len1,
    blocks2, n_blocks2, len2,
    base_iv, tree_ivs, node_consts, rots, rc,
):
    """For two messages (pre-padded), compute first-divergence level
    in each of 8 trees.

    Returns int32[8] where result[t] = first level where paths differ
    in tree t (0..31), or 32 if paths are identical (should never happen).
    """
    abs1 = absorb_core(blocks1, n_blocks1, len1, base_iv, rc)
    abs2 = absorb_core(blocks2, n_blocks2, len2, base_iv, rc)

    result = np.empty(8, dtype=np.int32)

    for t in range(8):
        # static nav bits
        snav1 = _static_nav_bits(abs1, t, tree_ivs, rc)
        snav2 = _static_nav_bits(abs2, t, tree_ivs, rc)

        # init tree states
        state1 = np.empty(8, dtype=np.uint64)
        state2 = np.empty(8, dtype=np.uint64)
        for j in range(8):
            state1[j] = abs1[j] ^ tree_ivs[t, j]
            state2[j] = abs2[j] ^ tree_ivs[t, j]

        r1 = rots[t, 0]
        r2 = rots[t, 1]
        r3 = rots[t, 2]
        r4 = rots[t, 3]

        first_div = np.int32(32)  # sentinel: never diverged

        for depth in range(32):
            # navigation bit
            if depth < 8:
                dir1 = np.int64(snav1[depth])
                dir2 = np.int64(snav2[depth])
            else:
                dir1 = _dynamic_nav_bit(state1, depth, t)
                dir2 = _dynamic_nav_bit(state2, depth, t)

            if dir1 != dir2 and first_div == 32:
                first_div = np.int32(depth)

            # advance both states (constant-time)
            c_l = node_consts[t, depth, 0]
            c_r = node_consts[t, depth, 1]

            left1  = node_mix_left(state1,  c_l, r1, r2, r3, r4)
            right1 = node_mix_right(state1, c_r, r1, r2, r3, r4)
            for i in range(8):
                state1[i] = _ct_select64(dir1, right1[i], left1[i])

            left2  = node_mix_left(state2,  c_l, r1, r2, r3, r4)
            right2 = node_mix_right(state2, c_r, r1, r2, r3, r4)
            for i in range(8):
                state2[i] = _ct_select64(dir2, right2[i], left2[i])

        result[t] = first_div

    return result


# ═══════════════════════════════════════════════════════════════════════
#  Padding helper (same as foresthash_numba._pad_and_block)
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
#  Test 1: Large-scale path agreement
# ═══════════════════════════════════════════════════════════════════════

def test_path_agreement(n_pairs: int = 500_000) -> np.ndarray:
    _header(f"1. Large-Scale Path Agreement ({n_pairs:,} pairs × 8 trees)")

    # divergence_hist[t, d] = count of pairs whose first divergence in tree t
    # is at level d.  d=32 means never diverged (full agreement).
    divergence_hist = np.zeros((8, 33), dtype=np.int64)
    n_full_agreement = 0    # pairs where ALL 8 trees agree fully

    t0 = time.perf_counter()

    for i in range(n_pairs):
        # message pair: consecutive integers (1-bit or few-bit diff)
        msg1 = struct.pack("<I", 2 * i)
        msg2 = struct.pack("<I", 2 * i + 1)
        b1, nb1 = _pad_and_block(msg1)
        b2, nb2 = _pad_and_block(msg2)

        divs = _first_divergence_all_trees(
            b1, nb1, len(msg1),
            b2, nb2, len(msg2),
            BASE_IV, TREE_IVS, NODE_CONSTANTS, ROTATIONS, ROUND_CONSTANTS,
        )

        all_full = True
        for t in range(8):
            d = divs[t]
            divergence_hist[t, d] += 1
            if d < 32:
                all_full = False

        if all_full:
            n_full_agreement += 1

        if (i + 1) % 100_000 == 0:
            elapsed = time.perf_counter() - t0
            rate = (i + 1) / elapsed
            eta = (n_pairs - i - 1) / rate
            print(f"    {i+1:>7,}/{n_pairs:,}  "
                  f"({rate:.0f} pairs/s, ETA {eta:.0f}s)")

    elapsed = time.perf_counter() - t0
    print(f"  Completed in {elapsed:.1f}s ({n_pairs / elapsed:.0f} pairs/s)")
    print()

    # ── Full-path agreement ──
    print(f"  Full-path agreement (all 8 trees identical): {n_full_agreement}")
    _check("Zero full-path agreements", n_full_agreement == 0,
           f"{n_full_agreement}/{n_pairs:,}")

    # ── Per-tree summary ──
    print()
    print(f"  {'Tree':>4s}  {'Div@Static':>10s}  {'Div@Dynamic':>11s}"
          f"  {'Never':>6s}  {'AvgDiv':>7s}  {'MaxDiv':>6s}")
    print(f"  {'----':>4s}  {'----------':>10s}  {'-----------':>11s}"
          f"  {'------':>6s}  {'-------':>7s}  {'------':>6s}")

    for t in range(8):
        div_static  = int(np.sum(divergence_hist[t, :8]))
        div_dynamic = int(np.sum(divergence_hist[t, 8:32]))
        never       = int(divergence_hist[t, 32])
        total_div   = sum(d * int(divergence_hist[t, d]) for d in range(33))
        avg_div     = total_div / n_pairs
        max_div_level = 32
        for d in range(32, -1, -1):
            if divergence_hist[t, d] > 0:
                max_div_level = d
                break
        print(f"  {t:>4d}  {div_static:>10,}  {div_dynamic:>11,}"
              f"  {never:>6d}  {avg_div:>7.2f}  {max_div_level:>6d}")

    # ── Checks ──
    print()
    total_per_tree_full = sum(int(divergence_hist[t, 32]) for t in range(8))
    _check("Zero per-tree full agreements (any tree)",
           total_per_tree_full == 0,
           f"{total_per_tree_full} across 8 trees")

    # Most pairs should diverge in static phase (levels 0-7)
    static_frac = sum(int(np.sum(divergence_hist[t, :8]))
                      for t in range(8)) / (n_pairs * 8) * 100
    _check(f"≥99% diverge in static phase (levels 0-7)",
           static_frac >= 99.0,
           f"{static_frac:.2f}%")

    # ── Detailed histogram for tree 0 ──
    print()
    print("  Detailed histogram (tree 0):")
    print(f"    {'Level':>5s}  {'Count':>8s}  {'Fraction':>10s}"
          f"  {'Expected':>10s}  {'Ratio':>8s}")
    print(f"    {'-----':>5s}  {'--------':>8s}  {'----------':>10s}"
          f"  {'----------':>10s}  {'--------':>8s}")

    for d in range(min(20, 33)):
        count = int(divergence_hist[0, d])
        frac = count / n_pairs
        # Geometric(1/2): Pr[first_div = d] = (1/2)^{d+1}
        expected = (0.5) ** (d + 1)
        if d == 32:
            expected = (0.5) ** 32   # tail probability
        ratio = frac / expected if expected > 0 else 0
        if count > 0 or d < 10:
            print(f"    {d:>5d}  {count:>8,}  {frac:>10.6f}"
                  f"  {expected:>10.6f}  {ratio:>7.3f}×")

    return divergence_hist


# ═══════════════════════════════════════════════════════════════════════
#  Test 2: Geometric(1/2) distribution fit
# ═══════════════════════════════════════════════════════════════════════

def test_geometric_fit(divergence_hist: np.ndarray, n_pairs: int) -> None:
    _header("2. Geometric(1/2) Distribution Fit")

    print("  Under H₀: first-divergence level follows Geometric(p=1/2).")
    print("  Pr[div at level d] = (1/2)^(d+1) for d = 0, 1, 2, ...")
    print()

    for t in range(8):
        hist = divergence_hist[t, :32]  # levels 0..31
        total = int(np.sum(hist))
        if total == 0:
            continue

        # ── Chi-squared test ──
        # Bin levels 0..31.  Merge bins with expected < 5.
        observed = []
        expected = []
        current_obs = 0
        current_exp = 0.0

        for d in range(32):
            exp_count = total * (0.5 ** (d + 1))
            current_obs += int(hist[d])
            current_exp += exp_count
            if current_exp >= 5.0:
                observed.append(current_obs)
                expected.append(current_exp)
                current_obs = 0
                current_exp = 0.0

        # add any remainder to last bin
        if current_obs > 0 or current_exp > 0:
            if len(observed) > 0:
                observed[-1] += current_obs
                expected[-1] += current_exp
            else:
                observed.append(current_obs)
                expected.append(current_exp)

        obs_arr = np.array(observed, dtype=np.float64)
        exp_arr = np.array(expected, dtype=np.float64)

        chi2_stat = float(np.sum((obs_arr - exp_arr) ** 2 / exp_arr))
        dof = len(observed) - 1
        if dof <= 0:
            p_val = 1.0
        else:
            p_val = float(gammaincc(dof / 2.0, chi2_stat / 2.0))

        # Bonferroni correction: 8 trees tested → per-tree α = 0.01/8 = 0.00125
        bonferroni_alpha = 0.01 / 8.0

        tag = "PASS" if p_val >= bonferroni_alpha else "FAIL"
        print(f"  Tree {t}: χ²={chi2_stat:>7.2f}, dof={dof:>2d},"
              f" p={p_val:.6f}  [{tag}]")

        _check(f"Tree {t}: Geometric fit p ≥ {bonferroni_alpha:.4f} (Bonferroni)",
               p_val >= bonferroni_alpha,
               f"p={p_val:.6f}")

    # ── Aggregate test across all trees ──
    print()
    print("  Aggregate (all 8 trees combined):")
    total_hist = np.sum(divergence_hist[:, :32], axis=0)
    total_n = int(np.sum(total_hist))

    observed = []
    expected = []
    current_obs = 0
    current_exp = 0.0

    for d in range(32):
        exp_count = total_n * (0.5 ** (d + 1))
        current_obs += int(total_hist[d])
        current_exp += exp_count
        if current_exp >= 5.0:
            observed.append(current_obs)
            expected.append(current_exp)
            current_obs = 0
            current_exp = 0.0

    if current_obs > 0 or current_exp > 0:
        if len(observed) > 0:
            observed[-1] += current_obs
            expected[-1] += current_exp
        else:
            observed.append(current_obs)
            expected.append(current_exp)

    obs_arr = np.array(observed, dtype=np.float64)
    exp_arr = np.array(expected, dtype=np.float64)
    chi2_agg = float(np.sum((obs_arr - exp_arr) ** 2 / exp_arr))
    dof_agg = len(observed) - 1
    if dof_agg <= 0:
        p_agg = 1.0
    else:
        p_agg = float(gammaincc(dof_agg / 2.0, chi2_agg / 2.0))

    print(f"  χ²={chi2_agg:.2f}, dof={dof_agg}, p={p_agg:.6f}")
    _check(f"Aggregate Geometric fit p ≥ 0.01", p_agg >= 0.01,
           f"p={p_agg:.6f}")

    # ── Empirical CDF check ──
    # CDF of Geometric(1/2) at level d = 1 - (1/2)^(d+1)
    print()
    print("  Empirical CDF vs Geometric (tree 0, selected levels):")
    print(f"    {'Level':>5s}  {'Emp CDF':>10s}  {'Theo CDF':>10s}  {'Δ':>10s}")
    hist0 = divergence_hist[0, :32]
    n0 = int(np.sum(hist0))
    cum = 0
    for d in [0, 1, 2, 3, 5, 7, 10, 15, 20]:
        if d < 32:
            cum += int(hist0[d])
            emp_cdf = cum / n0
            theo_cdf = 1.0 - 0.5 ** (d + 1)
            delta = emp_cdf - theo_cdf
            print(f"    {d:>5d}  {emp_cdf:>10.6f}  {theo_cdf:>10.6f}"
                  f"  {delta:>+10.6f}")

    # Max CDF deviation
    cum = 0
    max_delta = 0.0
    for d in range(32):
        cum += int(hist0[d])
        emp = cum / n0
        theo = 1.0 - 0.5 ** (d + 1)
        if abs(emp - theo) > max_delta:
            max_delta = abs(emp - theo)
    print(f"    Max |Δ| = {max_delta:.6f}")
    _check(f"Tree 0: Max CDF deviation < 0.005", max_delta < 0.005,
           f"{max_delta:.6f}")


# ═══════════════════════════════════════════════════════════════════════
#  Runner
# ═══════════════════════════════════════════════════════════════════════

def run_all() -> None:
    global _pass, _fail

    print("ForestHash-256 — Bucket 3A: Path-Coupling Core Validation")
    print("=" * 72)
    print("Warming up JIT...")
    t0_total = time.perf_counter()
    warmup()

    # Warmup the divergence kernel
    b1, nb1 = _pad_and_block(b"\x00\x00\x00\x00")
    b2, nb2 = _pad_and_block(b"\x01\x00\x00\x00")
    _ = _first_divergence_all_trees(
        b1, nb1, 4, b2, nb2, 4,
        BASE_IV, TREE_IVS, NODE_CONSTANTS, ROTATIONS, ROUND_CONSTANTS,
    )
    warmup_time = time.perf_counter() - t0_total
    print(f"Ready. (JIT: {warmup_time:.1f}s)\n")

    N_PAIRS = 500_000

    divergence_hist = test_path_agreement(N_PAIRS)
    test_geometric_fit(divergence_hist, N_PAIRS)

    total = time.perf_counter() - t0_total
    print(f"\n{'=' * 72}")
    print(f"  BUCKET 3A SUMMARY")
    print(f"  {_pass} passed,  {_fail} failed")
    print(f"  Total time: {total:.0f}s ({total/60:.1f} min)")
    print(f"{'=' * 72}")


if __name__ == "__main__":
    run_all()
    sys.exit(1 if _fail else 0)
