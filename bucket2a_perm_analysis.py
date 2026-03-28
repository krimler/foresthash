#!/usr/bin/env python3
"""
ForestHash-256 — Bucket 2A: Permutation Differential & Linear Analysis
========================================================================

Opens the box and tests the 512-bit ARX permutation directly.

Tests
-----
1  Empirical differential probability of permute_512 (1–4 DR, 2^20 samples)
2  Quarter-round differential distribution (per rotation-constant set)
3  Linear bias of permute_512 (1–4 DR, 1000 random masks, 2^20 samples)
4  Reduced-round preimage search (1 DR and 2 DR, 2^20 attempts)

Requires
--------
    foresthash_numba.py   (in same directory or on PYTHONPATH)
    numpy, scipy

Run
---
    python bucket2a_perm_analysis.py
"""

from __future__ import annotations

import sys
import time

import numpy as np
from numba import njit

sys.path.insert(0, ".")
from foresthash import (
    permute_512,
    ROUND_CONSTANTS,
    BASE_IV,
    _rotl64,
    _quarter_round,
    warmup,
)

_U = np.uint64

# ── Globals ──────────────────────────────────────────────────────────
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
#  Numba kernels for experiments
# ═══════════════════════════════════════════════════════════════════════

@njit(cache=True)
def _rotl64_n(x, n):
    return (x << _U(n)) | (x >> _U(64 - n))


# ──────────────────────────────────────────────────────────────────────
#  Test 1: Permutation empirical differential
# ──────────────────────────────────────────────────────────────────────

@njit(cache=True)
def _perm_diff_experiment(n_samples, n_dr, rc):
    """For each sample: random state, random single-word difference.

    Returns (max_count, total_distinct, output_diffs_hash_counts).

    Strategy: we hash each 512-bit output difference into a 64-bit key
    and count frequencies via a simple approach — record if any output
    difference repeats.
    """
    # We can't use a dict in Numba, so we use a different approach:
    # Check all-pairs for collision among output diffs.
    # For 2^20 samples that's too expensive.
    # Instead: XOR-fold the 512-bit diff into 64 bits and use a sort.
    rounds = n_dr * 2

    # Collect folded output diffs
    diffs = np.empty(n_samples, dtype=np.uint64)

    for i in range(n_samples):
        # random state
        state = np.empty(8, dtype=np.uint64)
        for w in range(8):
            state[w] = np.uint64(np.random.randint(0, 2**62)) ^ \
                       (_U(np.random.randint(0, 2**62)) << _U(1))

        # random single-word difference
        diff_word = np.random.randint(0, 8)
        diff_val = _U(1) << _U(np.random.randint(0, 64))

        state2 = state.copy()
        state2[diff_word] ^= diff_val

        out1 = permute_512(state, rounds, rc)
        out2 = permute_512(state2, rounds, rc)

        # compute output XOR-diff, fold to 64 bits
        folded = _U(0)
        for w in range(8):
            folded ^= out1[w] ^ out2[w]
            folded ^= _rotl64_n(out1[w] ^ out2[w], 32)
        diffs[i] = folded

    # sort and count max frequency
    diffs.sort()
    max_count = 1
    current_count = 1
    n_distinct = 1
    for i in range(1, n_samples):
        if diffs[i] == diffs[i - 1]:
            current_count += 1
            if current_count > max_count:
                max_count = current_count
        else:
            current_count = 1
            n_distinct += 1

    return max_count, n_distinct


@njit(cache=True)
def _perm_diff_full_check(n_samples, n_dr, rc):
    """Track full 512-bit output differences via word-by-word hashing.

    Returns (max_repeat_count, n_zero_output_diffs).
    """
    rounds = n_dr * 2
    n_zero = 0

    # Use two folding schemes to reduce false collision rate
    diffs_a = np.empty(n_samples, dtype=np.uint64)
    diffs_b = np.empty(n_samples, dtype=np.uint64)

    for i in range(n_samples):
        state = np.empty(8, dtype=np.uint64)
        for w in range(8):
            state[w] = _U(np.random.randint(0, 2**62)) ^ \
                       (_U(np.random.randint(0, 2**62)) << _U(1))

        diff_word = np.random.randint(0, 8)
        diff_val = _U(1) << _U(np.random.randint(0, 64))

        state2 = state.copy()
        state2[diff_word] ^= diff_val

        out1 = permute_512(state, rounds, rc)
        out2 = permute_512(state2, rounds, rc)

        fold_a = _U(0)
        fold_b = _U(0)
        all_zero = True
        for w in range(8):
            d = out1[w] ^ out2[w]
            if d != _U(0):
                all_zero = False
            fold_a ^= d ^ _rotl64_n(d, 17)
            fold_b ^= _rotl64_n(d, w * 8) ^ _rotl64_n(d, 48 - w * 5)

        if all_zero:
            n_zero += 1

        diffs_a[i] = fold_a
        diffs_b[i] = fold_b

    # sort by (fold_a, fold_b) — concatenated sort via fold_a primary
    # simple: sort fold_a, then among equal fold_a check fold_b
    idx = np.argsort(diffs_a)
    diffs_a = diffs_a[idx]
    diffs_b = diffs_b[idx]

    max_count = 1
    cur = 1
    for i in range(1, n_samples):
        if diffs_a[i] == diffs_a[i - 1] and diffs_b[i] == diffs_b[i - 1]:
            cur += 1
            if cur > max_count:
                max_count = cur
        else:
            cur = 1

    return max_count, n_zero


def test_perm_differential(log2_n: int = 20) -> None:
    n = 1 << log2_n
    _header(f"1. Permutation Empirical Differential (2^{log2_n} = {n:,} samples)")

    print(f"  {'DR':>3s}  {'Rounds':>6s}  {'MaxRepeat':>9s}  {'Distinct':>10s}"
          f"  {'ZeroDiff':>8s}  {'EmpBound':>12s}  {'vs 2^-k':>8s}")
    print(f"  {'---':>3s}  {'------':>6s}  {'---------':>9s}  {'----------':>10s}"
          f"  {'--------':>8s}  {'------------':>12s}  {'--------':>8s}")

    for n_dr in range(1, 5):
        np.random.seed(2024 + n_dr)
        t0 = time.perf_counter()
        max_rep, n_zero = _perm_diff_full_check(n, n_dr, ROUND_CONSTANTS)
        elapsed = time.perf_counter() - t0

        # Also get distinct count from fold-a only
        np.random.seed(2024 + n_dr)
        max_rep2, n_distinct = _perm_diff_experiment(n, n_dr, ROUND_CONSTANTS)

        emp_prob = max_rep / n
        # -log2(emp_prob)
        if emp_prob > 0:
            log2_bound = -np.log2(emp_prob)
        else:
            log2_bound = log2_n

        print(f"  {n_dr:>3d}  {n_dr*2:>6d}  {max_rep:>9d}  {n_distinct:>10,d}"
              f"  {n_zero:>8d}  {emp_prob:>12.2e}  2^-{log2_bound:.1f}"
              f"  [{elapsed:.1f}s]")

    print()
    print("  Interpretation:")
    print("    MaxRepeat = most frequent output-diff (via 128-bit folded hash).")
    print("    If MaxRepeat = 1, every observed output diff was unique →")
    print(f"    empirical bound < 2^-{log2_n}.")
    print("    ZeroDiff = pairs with identical outputs (permutation collision).")
    print("    Expected: 0 for all rounds (permutation is a bijection,")
    print("    so identical outputs require identical inputs after diff).")
    print()

    # checks
    np.random.seed(2024 + 4)
    max_rep_full, n_zero_full = _perm_diff_full_check(n, 4, ROUND_CONSTANTS)
    _check("Full 4-DR: no zero output diffs", n_zero_full == 0,
           f"{n_zero_full} found")
    _check(f"Full 4-DR: max repeat ≤ 3 (no clustering)", max_rep_full <= 3,
           f"max={max_rep_full}")


# ──────────────────────────────────────────────────────────────────────
#  Test 2: Quarter-round differential
# ──────────────────────────────────────────────────────────────────────

@njit(cache=True)
def _qr_diff_experiment(n_samples, r1, r2, r3, r4):
    """Sample random inputs + single-word diffs through one QR.

    Returns (max_repeat, n_distinct, n_zero) via fold of 4-word output diff.
    """
    diffs = np.empty(n_samples, dtype=np.uint64)
    n_zero = 0

    for i in range(n_samples):
        s1 = np.empty(8, dtype=np.uint64)
        for w in range(8):
            s1[w] = _U(np.random.randint(0, 2**62)) ^ \
                    (_U(np.random.randint(0, 2**62)) << _U(1))
        s2 = s1.copy()

        # random single-word diff in the 4 QR words (indices 0,1,2,3)
        dw = np.random.randint(0, 4)
        db = np.random.randint(0, 64)
        s2[dw] ^= _U(1) << _U(db)

        # apply one QR to words 0,1,2,3
        _quarter_round(s1, 0, 1, 2, 3, r1, r2, r3, r4)
        _quarter_round(s2, 0, 1, 2, 3, r1, r2, r3, r4)

        fold = _U(0)
        all_zero = True
        for w in range(4):
            d = s1[w] ^ s2[w]
            if d != _U(0):
                all_zero = False
            fold ^= d ^ _rotl64_n(d, 17 + w * 7)
        if all_zero:
            n_zero += 1
        diffs[i] = fold

    diffs.sort()
    max_count = 1
    cur = 1
    n_distinct = 1
    for i in range(1, n_samples):
        if diffs[i] == diffs[i - 1]:
            cur += 1
            if cur > max_count:
                max_count = cur
        else:
            cur = 1
            n_distinct += 1

    return max_count, n_distinct, n_zero


def test_qr_differential(log2_n: int = 20) -> None:
    n = 1 << log2_n
    _header(f"2. Quarter-Round Differential ({n:,} samples per config)")

    # Test the two column-round QR configs and two diagonal-round configs
    configs = [
        ("Column QR1 (16,32,24,48)", 16, 32, 24, 48),
        ("Column QR2 (7,41,19,37)",   7, 41, 19, 37),
        ("Diag QR1 (12,25,33,43)",   12, 25, 33, 43),
        ("Diag QR2 (11,29,20,35)",   11, 29, 20, 35),
    ]

    print(f"  {'Config':<30s}  {'MaxRep':>6s}  {'Distinct':>10s}"
          f"  {'Zero':>5s}  {'Bound':>10s}")
    print(f"  {'-'*30:<30s}  {'------':>6s}  {'----------':>10s}"
          f"  {'-----':>5s}  {'----------':>10s}")

    for label, r1, r2, r3, r4 in configs:
        np.random.seed(42)
        t0 = time.perf_counter()
        mr, nd, nz = _qr_diff_experiment(n, r1, r2, r3, r4)
        elapsed = time.perf_counter() - t0

        emp = mr / n
        lb = -np.log2(emp) if emp > 0 else log2_n
        print(f"  {label:<30s}  {mr:>6d}  {nd:>10,d}"
              f"  {nz:>5d}  2^-{lb:.1f}  [{elapsed:.1f}s]")

    print()
    print("  Note: A single QR has 4 additions over 64-bit words.")
    print("  Max differential probability per addition = 2^-1.")
    print("  Theoretical word-level bound: 2^-4 (4 active additions).")
    print("  MaxRep > 1 indicates some output-diff clustering, which is")
    print("  expected for a single QR (limited diffusion).")
    print()

    # Check: column QR with our rotations
    np.random.seed(42)
    mr, _, nz = _qr_diff_experiment(n, 16, 32, 24, 48)
    emp = mr / n
    _check(f"Column QR1: no zero-diff outputs", nz == 0, f"{nz}")
    _check(f"Column QR1: empirical prob < 2^-6", emp < 2**-6,
           f"2^-{-np.log2(emp):.1f}")


# ──────────────────────────────────────────────────────────────────────
#  Test 3: Linear bias of permute_512
# ──────────────────────────────────────────────────────────────────────

@njit(cache=True)
def _parity64(x):
    """Compute parity (XOR of all bits) of a 64-bit word."""
    x ^= x >> _U(32)
    x ^= x >> _U(16)
    x ^= x >> _U(8)
    x ^= x >> _U(4)
    x ^= x >> _U(2)
    x ^= x >> _U(1)
    return np.int64(x & _U(1))


@njit(cache=True)
def _linear_bias_perm(n_samples, n_masks, n_dr, rc):
    """Estimate max linear bias of permute_512 at n_dr double-rounds.

    For each of n_masks random (input_mask, output_mask) pairs,
    compute the correlation:
        bias = |2 * Pr[<α,x> = <β,π(x)>] - 1|
    over n_samples random x.

    Returns (max_bias, avg_bias, biases_array).
    """
    rounds = n_dr * 2
    biases = np.empty(n_masks, dtype=np.float64)

    for m in range(n_masks):
        # random 512-bit input and output masks (as 8 words each)
        alpha = np.empty(8, dtype=np.uint64)
        beta = np.empty(8, dtype=np.uint64)
        for w in range(8):
            alpha[w] = _U(np.random.randint(0, 2**62)) ^ \
                       (_U(np.random.randint(0, 2**62)) << _U(1))
            beta[w] = _U(np.random.randint(0, 2**62)) ^ \
                      (_U(np.random.randint(0, 2**62)) << _U(1))

        count_equal = 0
        for i in range(n_samples):
            x = np.empty(8, dtype=np.uint64)
            for w in range(8):
                x[w] = _U(np.random.randint(0, 2**62)) ^ \
                       (_U(np.random.randint(0, 2**62)) << _U(1))

            y = permute_512(x, rounds, rc)

            # <alpha, x> = parity of (alpha AND x) across all words
            in_par = np.int64(0)
            out_par = np.int64(0)
            for w in range(8):
                in_par ^= _parity64(alpha[w] & x[w])
                out_par ^= _parity64(beta[w] & y[w])

            if in_par == out_par:
                count_equal += 1

        bias = abs(2.0 * count_equal / n_samples - 1.0)
        biases[m] = bias

    return np.max(biases), np.mean(biases), biases


def test_linear_bias(log2_n: int = 18, n_masks: int = 500) -> None:
    n = 1 << log2_n
    _header(f"3. Linear Bias of permute_512 "
            f"({n_masks} masks × 2^{log2_n} samples)")

    print(f"  {'DR':>3s}  {'Rounds':>6s}  {'MaxBias':>10s}  {'AvgBias':>10s}"
          f"  {'-log2(max)':>10s}  {'Time':>6s}")
    print(f"  {'---':>3s}  {'------':>6s}  {'----------':>10s}  {'----------':>10s}"
          f"  {'----------':>10s}  {'------':>6s}")

    # Expected bias under H₀: each measurement ~ N(0, 1/sqrt(n)) in bias.
    # Max of n_masks such values ≈ sqrt(2 ln(n_masks)) / sqrt(n)
    expected_max = np.sqrt(2.0 * np.log(n_masks)) / np.sqrt(n)
    expected_avg = np.sqrt(2.0 / (np.pi * n))  # avg |N(0,1/sqrt(n))|

    for n_dr in range(1, 5):
        np.random.seed(7777 + n_dr)
        t0 = time.perf_counter()
        max_b, avg_b, _ = _linear_bias_perm(n, n_masks, n_dr, ROUND_CONSTANTS)
        elapsed = time.perf_counter() - t0

        log2_max = -np.log2(max_b) if max_b > 0 else 99.0
        print(f"  {n_dr:>3d}  {n_dr*2:>6d}  {max_b:>10.6f}  {avg_b:>10.6f}"
              f"  {log2_max:>10.1f}  {elapsed:>5.1f}s")

    print()
    print(f"  Expected under random (H₀):")
    print(f"    Max bias ≈ {expected_max:.6f}  (sqrt(2 ln {n_masks}) / sqrt(2^{log2_n}))")
    print(f"    Avg bias ≈ {expected_avg:.6f}  (E[|N(0, 1/sqrt(n))|])")
    print()
    print("  If observed max is close to expected → no linear structure.")
    print("  If observed max >> expected → linear approximation exists.")
    print()

    # Checks on full 4-DR
    np.random.seed(7777 + 4)
    max_b4, avg_b4, _ = _linear_bias_perm(n, n_masks, 4, ROUND_CONSTANTS)
    ratio = max_b4 / expected_max
    _check(f"4-DR: max bias within 3× of random noise",
           ratio < 3.0,
           f"ratio={ratio:.2f}, max={max_b4:.6f}")
    _check(f"4-DR: avg bias within 3× of random noise",
           avg_b4 < 3.0 * expected_avg,
           f"avg={avg_b4:.6f}")


# ──────────────────────────────────────────────────────────────────────
#  Test 4: Reduced-round preimage search
# ──────────────────────────────────────────────────────────────────────

@njit(cache=True)
def _preimage_search(n_attempts, n_dr, rc, target_rate):
    """Try to find x such that permute(x)[:4] matches target_rate.

    target_rate: uint64[4] — the target rate-portion output.
    Returns number of (partial) matches at various bit thresholds.
    """
    rounds = n_dr * 2

    best_match_bits = np.int64(0)
    match_16 = np.int64(0)   # ≥ 16 bits of rate[0] match
    match_32 = np.int64(0)   # ≥ 32 bits of rate[0] match
    full_rate_match = np.int64(0)  # all 256 rate bits match

    for i in range(n_attempts):
        x = np.empty(8, dtype=np.uint64)
        for w in range(8):
            x[w] = _U(np.random.randint(0, 2**62)) ^ \
                   (_U(np.random.randint(0, 2**62)) << _U(1))

        y = permute_512(x, rounds, rc)

        # count matching bits in rate portion
        total_match = 0
        for w in range(4):
            d = y[w] ^ target_rate[w]
            total_match += 64 - _parity_popcount(d)

        if total_match > best_match_bits:
            best_match_bits = total_match

        # check first word partial matches
        d0 = y[0] ^ target_rate[0]
        low16 = d0 & _U(0xFFFF)
        if low16 == _U(0):
            match_16 += 1
            low32 = d0 & _U(0xFFFFFFFF)
            if low32 == _U(0):
                match_32 += 1

        if total_match == 256:
            full_rate_match += 1

    return best_match_bits, match_16, match_32, full_rate_match


@njit(cache=True)
def _parity_popcount(x):
    """Count set bits in a uint64."""
    count = np.int64(0)
    val = x
    while val != _U(0):
        count += np.int64(1)
        val &= val - _U(1)
    return count


def test_preimage(log2_n: int = 20) -> None:
    n = 1 << log2_n
    _header(f"4. Reduced-Round Preimage Search (2^{log2_n} = {n:,} attempts)")

    # random target
    np.random.seed(9999)
    target = np.array([np.uint64(np.random.randint(0, 2**62))
                       for _ in range(4)], dtype=np.uint64)
    print(f"  Target rate: [{', '.join(f'0x{t:016X}' for t in target)}]")
    print()

    print(f"  {'DR':>3s}  {'Rounds':>6s}  {'BestBits':>8s}  {'Match16':>8s}"
          f"  {'Match32':>8s}  {'FullMatch':>9s}  {'Time':>6s}")
    print(f"  {'---':>3s}  {'------':>6s}  {'--------':>8s}  {'--------':>8s}"
          f"  {'--------':>8s}  {'---------':>9s}  {'------':>6s}")

    for n_dr in range(1, 5):
        np.random.seed(5555 + n_dr)
        t0 = time.perf_counter()
        best, m16, m32, full = _preimage_search(n, n_dr, ROUND_CONSTANTS, target)
        elapsed = time.perf_counter() - t0

        print(f"  {n_dr:>3d}  {n_dr*2:>6d}  {best:>5d}/256"
              f"  {m16:>8d}  {m32:>8d}  {full:>9d}  {elapsed:>5.1f}s")

    print()
    exp_16 = n / (2**16)
    exp_32 = n / (2**32)
    # Expected max matching bits over n trials of Binomial(256, 0.5):
    # ≈ 128 + 8 × sqrt(2 × ln(n))
    expected_best = 128 + 8 * np.sqrt(2 * np.log(n))
    print(f"  Expected Match16 (random): {exp_16:.1f}")
    print(f"  Expected Match32 (random): {exp_32:.6f}")
    print(f"  Expected BestBits (random): ~{expected_best:.0f}"
          f"  (128 + 8·sqrt(2·ln(2^{log2_n})))")
    print()
    print("  If BestBits or Match counts are significantly above expected,")
    print("  it indicates algebraic shortcuts for preimage at that round count.")
    print()

    # Checks on 1 DR and 4 DR
    np.random.seed(5555 + 1)
    best1, m16_1, _, _ = _preimage_search(n, 1, ROUND_CONSTANTS, target)
    np.random.seed(5555 + 4)
    best4, m16_4, _, _ = _preimage_search(n, 4, ROUND_CONSTANTS, target)

    expected_best = 128 + 8 * np.sqrt(2 * np.log(n))
    _check(f"1 DR: Match16 within 5× of expected ({exp_16:.0f})",
           m16_1 < 5 * exp_16 + 10,
           f"{m16_1}")
    _check(f"4 DR: BestBits < expected+15 ({expected_best + 15:.0f})",
           best4 < expected_best + 15,
           f"best={best4}/256, expected_max≈{expected_best:.0f}")
    _check(f"4 DR: Match16 within 5× of expected",
           m16_4 < 5 * exp_16 + 10,
           f"{m16_4}")


# ═══════════════════════════════════════════════════════════════════════
#  Runner
# ═══════════════════════════════════════════════════════════════════════

def run_all() -> None:
    global _pass, _fail

    print("ForestHash-256 — Bucket 2A: Permutation Differential & Linear")
    print("=" * 72)
    print("Warming up JIT...")
    t0 = time.perf_counter()
    warmup()

    # Also warmup the experiment kernels
    dummy = np.zeros(8, dtype=np.uint64)
    dummy_rc = ROUND_CONSTANTS
    _ = _perm_diff_experiment(10, 1, dummy_rc)
    _ = _perm_diff_full_check(10, 1, dummy_rc)
    _ = _qr_diff_experiment(10, 16, 32, 24, 48)
    _ = _linear_bias_perm(10, 2, 1, dummy_rc)
    target_d = np.ones(4, dtype=np.uint64)
    _ = _preimage_search(10, 1, dummy_rc, target_d)
    warmup_time = time.perf_counter() - t0
    print(f"Ready. (JIT: {warmup_time:.1f}s)\n")

    test_perm_differential(log2_n=20)
    test_qr_differential(log2_n=20)
    test_linear_bias(log2_n=18, n_masks=500)
    test_preimage(log2_n=20)

    total = time.perf_counter() - t0
    print(f"\n{'=' * 72}")
    print(f"  BUCKET 2A SUMMARY")
    print(f"  {_pass} passed,  {_fail} failed")
    print(f"  Total time: {total:.0f}s ({total/60:.1f} min)")
    print(f"{'=' * 72}")


if __name__ == "__main__":
    run_all()
    sys.exit(1 if _fail else 0)
