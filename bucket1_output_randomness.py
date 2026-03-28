#!/usr/bin/env python3
"""
ForestHash-256 — Bucket 1: Output Randomness (Black-Box Statistical Tests)
===========================================================================

Treats ForestHash as an opaque  bytes → 256 bits  function and tests
whether the output is statistically indistinguishable from a random oracle.

Tests
-----
1A  NIST SP 800-22 — Frequency (monobit)
1B  NIST SP 800-22 — Block Frequency
1C  NIST SP 800-22 — Runs
1D  NIST SP 800-22 — Serial
1E  NIST SP 800-22 — Approximate Entropy
2   Strict Avalanche Criterion (SAC) — full 256×256 matrix
3   Bit Independence Criterion (BIC) — pairwise output-bit correlations
4   Near-Collision Distribution — Hamming distances vs Binomial(256, 0.5)
5   Edge-Case Robustness — lengths, patterns, length-extension

Requires
--------
    foresthash_numba.py   (in same directory or on PYTHONPATH)
    numpy, scipy

Run
---
    python bucket1_output_randomness.py
"""

from __future__ import annotations

import struct
import sys
import time
from typing import List, Tuple

import numpy as np
from scipy.special import erfc, gammaincc
from scipy.stats import kstest, binom, norm

# ── Import ForestHash ────────────────────────────────────────────────
sys.path.insert(0, ".")
from foresthash_numba import foresthash, foresthash_hex, warmup

# ── Globals ──────────────────────────────────────────────────────────
_pass = 0
_fail = 0
_warn = 0
ALPHA = 0.01          # significance level for all tests
MSG_LEN = 32          # fixed input length for SAC/BIC (bytes)
SAC_SAMPLES = 1000    # base messages per input-bit position (SAC/BIC)

# ── Helpers ──────────────────────────────────────────────────────────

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


def _warn_check(name: str, condition: bool, detail: str = "") -> None:
    """Soft check — WARN instead of FAIL."""
    global _pass, _warn
    tag = "PASS" if condition else "WARN"
    if not condition:
        _warn += 1
    else:
        _pass += 1
    suffix = f"  ({detail})" if detail else ""
    print(f"  [{tag}] {name}{suffix}")


def _hash_to_bits(h: bytes) -> np.ndarray:
    """Convert 32-byte hash to 256-element uint8 bit array (LSB first per byte)."""
    bits = np.unpackbits(np.frombuffer(h, dtype=np.uint8), bitorder="little")
    return bits[:256]


def _generate_bitstream(n_hashes: int) -> np.ndarray:
    """Hash integers 0..n_hashes-1, concatenate into a single bitstream.

    Returns uint8 array of length n_hashes × 256.
    """
    stream = np.empty(n_hashes * 256, dtype=np.uint8)
    for i in range(n_hashes):
        h = foresthash(struct.pack("<I", i))
        stream[i * 256 : (i + 1) * 256] = _hash_to_bits(h)
    return stream


def _popcount64(x: int) -> int:
    return bin(x).count("1")


# ═══════════════════════════════════════════════════════════════════════
#  1A. NIST Frequency (Monobit) Test
# ═══════════════════════════════════════════════════════════════════════
#
#  H₀: the proportion of 1s and 0s is approximately equal.
#  Statistic: S_obs = |sum(2·bᵢ − 1)| / √n
#  P-value: erfc(S_obs / √2)

def nist_frequency(bits: np.ndarray) -> float:
    """Return p-value for the NIST monobit frequency test."""
    n = len(bits)
    s = np.sum(bits.astype(np.int64) * 2 - 1)
    s_obs = abs(s) / np.sqrt(n)
    return float(erfc(s_obs / np.sqrt(2)))


# ═══════════════════════════════════════════════════════════════════════
#  1B. NIST Block Frequency Test
# ═══════════════════════════════════════════════════════════════════════
#
#  Partition into N blocks of M bits.  For each block, compute the
#  proportion πᵢ of 1s.  Chi-squared statistic:
#    χ² = 4M · Σ(πᵢ − 0.5)²
#  P-value: gammaincc(N/2, χ²/2)

def nist_block_frequency(bits: np.ndarray, block_size: int = 128) -> float:
    """Return p-value for NIST block frequency test."""
    n = len(bits)
    n_blocks = n // block_size
    if n_blocks == 0:
        return 0.0
    trimmed = bits[: n_blocks * block_size].reshape(n_blocks, block_size)
    proportions = trimmed.astype(np.float64).mean(axis=1)
    chi_sq = 4.0 * block_size * np.sum((proportions - 0.5) ** 2)
    return float(gammaincc(n_blocks / 2.0, chi_sq / 2.0))


# ═══════════════════════════════════════════════════════════════════════
#  1C. NIST Runs Test
# ═══════════════════════════════════════════════════════════════════════
#
#  A "run" is a maximal sequence of identical bits.
#  Pre-test: if |π − 0.5| ≥ τ = 2/√n, return 0 (fail monobit first).
#  V_obs = number of runs.
#  P-value: erfc(|V_obs − 2nπ(1−π)| / (2√(2n)·π(1−π)))

def nist_runs(bits: np.ndarray) -> float:
    """Return p-value for NIST runs test."""
    n = len(bits)
    pi = np.mean(bits.astype(np.float64))
    tau = 2.0 / np.sqrt(n)
    if abs(pi - 0.5) >= tau:
        return 0.0   # monobit prerequisite fails
    # count runs: number of positions where bit changes + 1
    v_obs = 1 + np.sum(bits[1:] != bits[:-1])
    denom = 2.0 * np.sqrt(2.0 * n) * pi * (1.0 - pi)
    if denom == 0:
        return 0.0
    numer = abs(v_obs - 2.0 * n * pi * (1.0 - pi))
    return float(erfc(numer / denom))


# ═══════════════════════════════════════════════════════════════════════
#  1D. NIST Serial Test
# ═══════════════════════════════════════════════════════════════════════
#
#  Count overlapping m-bit patterns.  Compute ψ²_m and the differences
#  ∇ψ²_m = ψ²_m − ψ²_{m−1},  ∇²ψ²_m = ψ²_m − 2ψ²_{m−1} + ψ²_{m−2}.
#  P-values from incomplete gamma function.

def _psi_sq(bits: np.ndarray, m: int) -> float:
    """Compute ψ²_m for the serial test."""
    n = len(bits)
    if m == 0:
        return 0.0
    # extend bits cyclically
    extended = np.concatenate([bits, bits[:m - 1]])
    # count all m-bit patterns
    counts = np.zeros(1 << m, dtype=np.int64)
    # build integer representation of each m-bit window
    for i in range(n):
        val = 0
        for j in range(m):
            val = (val << 1) | int(extended[i + j])
        counts[val] += 1
    return float((1 << m) / n * np.sum(counts.astype(np.float64) ** 2) - n)


def nist_serial(bits: np.ndarray, m: int = 8) -> Tuple[float, float]:
    """Return (p_value1, p_value2) for the NIST serial test.

    Uses pattern length *m* (default 8).  n should be ≥ 2^m.
    """
    n = len(bits)
    psi_m   = _psi_sq(bits, m)
    psi_m1  = _psi_sq(bits, m - 1)
    psi_m2  = _psi_sq(bits, m - 2) if m >= 2 else 0.0
    del1 = psi_m - psi_m1
    del2 = psi_m - 2.0 * psi_m1 + psi_m2
    p1 = float(gammaincc(2 ** (m - 2), del1 / 2.0))
    p2 = float(gammaincc(2 ** (m - 3), del2 / 2.0))
    return p1, p2


# ═══════════════════════════════════════════════════════════════════════
#  1E. NIST Approximate Entropy Test
# ═══════════════════════════════════════════════════════════════════════
#
#  ApEn = φ_m − φ_{m+1}  where φ_m = (1/n) Σ log(count_i / n).
#  Statistic: 2n [ln 2 − ApEn].  P-value from chi-squared.

def _phi(bits: np.ndarray, m: int) -> float:
    """Compute φ_m for approximate entropy."""
    n = len(bits)
    if m == 0:
        return 0.0
    extended = np.concatenate([bits, bits[:m - 1]])
    counts = np.zeros(1 << m, dtype=np.int64)
    for i in range(n):
        val = 0
        for j in range(m):
            val = (val << 1) | int(extended[i + j])
        counts[val] += 1
    c = counts.astype(np.float64) / n
    # avoid log(0)
    c = c[c > 0]
    return float(np.sum(c * np.log(c)))


def nist_approximate_entropy(bits: np.ndarray, m: int = 5) -> float:
    """Return p-value for NIST approximate entropy test."""
    n = len(bits)
    phi_m   = _phi(bits, m)
    phi_m1  = _phi(bits, m + 1)
    apen    = phi_m - phi_m1
    chi_sq  = 2.0 * n * (np.log(2) - apen)
    return float(gammaincc(2 ** (m - 1), chi_sq / 2.0))


# ═══════════════════════════════════════════════════════════════════════
#  Test 1: NIST Runner
# ═══════════════════════════════════════════════════════════════════════

def test_nist(n_hashes: int = 40_000) -> None:
    _header(f"1. NIST SP 800-22 Core Tests ({n_hashes:,} hashes → "
            f"{n_hashes * 256 / 1e6:.1f} Mbit)")

    print("  Generating bitstream...")
    t0 = time.perf_counter()
    bits = _generate_bitstream(n_hashes)
    gen_time = time.perf_counter() - t0
    n = len(bits)
    print(f"  {n:,} bits generated in {gen_time:.1f}s")
    print(f"  Proportion of 1s: {np.mean(bits):.6f}")
    print()

    # 1A — Frequency
    p = nist_frequency(bits)
    _check(f"1A Frequency (monobit):  p = {p:.6f}", p >= ALPHA)

    # 1B — Block Frequency (M=128)
    p = nist_block_frequency(bits, block_size=128)
    _check(f"1B Block Frequency (M=128): p = {p:.6f}", p >= ALPHA)

    # 1C — Runs
    p = nist_runs(bits)
    _check(f"1C Runs:                 p = {p:.6f}", p >= ALPHA)

    # 1D — Serial (m=8)
    # For n=10M and m=8, the _psi_sq function does n iterations with
    # m-bit window — that's expensive in pure Python.  Use m=4 for speed.
    print("  Computing serial test (m=4)...")
    p1, p2 = nist_serial(bits[:2_000_000], m=4)  # use first 2M bits for speed
    _check(f"1D Serial (m=4) p₁ = {p1:.6f}", p1 >= ALPHA)
    _check(f"1D Serial (m=4) p₂ = {p2:.6f}", p2 >= ALPHA)

    # 1E — Approximate Entropy (m=5)
    print("  Computing approximate entropy (m=5)...")
    p = nist_approximate_entropy(bits[:2_000_000], m=5)
    _check(f"1E Approx Entropy (m=5): p = {p:.6f}", p >= ALPHA)


# ═══════════════════════════════════════════════════════════════════════
#  Test 2: Strict Avalanche Criterion (SAC)
# ═══════════════════════════════════════════════════════════════════════
#
#  For each input bit i ∈ [256] and output bit j ∈ [256]:
#    SAC[i,j] = Pr[flipping input bit i flips output bit j]
#  Target: SAC[i,j] ≈ 0.5 for all (i,j).

def test_sac(n_samples: int = SAC_SAMPLES) -> np.ndarray:
    _header(f"2. Strict Avalanche Criterion ({n_samples} samples × 256 flips)")

    n_input_bits = MSG_LEN * 8    # 256
    n_output_bits = 256

    # sac_matrix[i, j] = count of times flipping input bit i flipped output bit j
    sac_counts = np.zeros((n_input_bits, n_output_bits), dtype=np.int64)

    t0 = time.perf_counter()
    for trial in range(n_samples):
        # random 32-byte base message
        base_msg = struct.pack("<4Q",
                               np.random.randint(0, 2**63),
                               np.random.randint(0, 2**63),
                               np.random.randint(0, 2**63),
                               np.random.randint(0, 2**63))
        base_hash = foresthash(base_msg)
        base_bits = _hash_to_bits(base_hash)

        for bit_i in range(n_input_bits):
            byte_idx = bit_i // 8
            bit_idx = bit_i % 8
            mod_msg = bytearray(base_msg)
            mod_msg[byte_idx] ^= (1 << bit_idx)
            mod_hash = foresthash(bytes(mod_msg))
            mod_bits = _hash_to_bits(mod_hash)
            diff = base_bits ^ mod_bits      # 1 where bits flipped
            sac_counts[bit_i] += diff

        if (trial + 1) % 200 == 0:
            elapsed = time.perf_counter() - t0
            rate = (trial + 1) / elapsed
            eta = (n_samples - trial - 1) / rate
            print(f"    {trial+1}/{n_samples}  ({rate:.1f} samples/s, "
                  f"ETA {eta:.0f}s)")

    elapsed = time.perf_counter() - t0
    print(f"  Completed in {elapsed:.1f}s "
          f"({n_samples * 256 * 2:,} hashes)")

    sac_matrix = sac_counts.astype(np.float64) / n_samples

    # statistics
    overall_mean = np.mean(sac_matrix)
    overall_std = np.std(sac_matrix)
    cell_min = np.min(sac_matrix)
    cell_max = np.max(sac_matrix)

    print(f"  SAC matrix stats:")
    print(f"    Mean:  {overall_mean:.6f}  (target: 0.500000)")
    print(f"    Std:   {overall_std:.6f}")
    print(f"    Min:   {cell_min:.6f}")
    print(f"    Max:   {cell_max:.6f}")

    # Under H₀ (ideal SAC), each cell is Binomial(n_samples, 0.5)/n_samples.
    # Expected std = sqrt(0.25/n_samples) ≈ 0.5/sqrt(n_samples)
    expected_std = 0.5 / np.sqrt(n_samples)
    print(f"    Expected std (ideal): {expected_std:.6f}")

    # Check: all cells within [0.35, 0.65] (very conservative)
    in_range = np.all((sac_matrix > 0.35) & (sac_matrix < 0.65))
    _check("All SAC cells in [0.35, 0.65]", in_range,
           f"min={cell_min:.4f} max={cell_max:.4f}")

    # Tighter: mean within ±0.01 of 0.5
    _check(f"SAC mean ∈ [0.49, 0.51]",
           0.49 < overall_mean < 0.51, f"{overall_mean:.6f}")

    # Std close to expected
    std_ratio = overall_std / expected_std
    _check(f"SAC std within 2× of ideal",
           std_ratio < 2.0, f"ratio={std_ratio:.2f}")

    # Report worst rows (input bits) and worst columns (output bits)
    row_means = np.mean(sac_matrix, axis=1)
    col_means = np.mean(sac_matrix, axis=0)
    worst_row = np.argmax(np.abs(row_means - 0.5))
    worst_col = np.argmax(np.abs(col_means - 0.5))
    print(f"    Worst input bit:  {worst_row} (mean={row_means[worst_row]:.6f})")
    print(f"    Worst output bit: {worst_col} (mean={col_means[worst_col]:.6f})")

    return sac_matrix


# ═══════════════════════════════════════════════════════════════════════
#  Test 3: Bit Independence Criterion (BIC)
# ═══════════════════════════════════════════════════════════════════════
#
#  For each input bit i, let X_j^(k) = 1 if flipping input bit i in
#  trial k flips output bit j.  BIC requires:
#    Corr(X_j, X_k) ≈ 0  for all j ≠ k.
#
#  We compute this from the SAC data.

def test_bic(n_samples: int = SAC_SAMPLES) -> None:
    _header(f"3. Bit Independence Criterion ({n_samples} samples)")

    n_input_bits = MSG_LEN * 8
    n_output_bits = 256

    # We need per-trial flip vectors.  Collect them.
    # flip_data[input_bit, trial, output_bit] = 0/1
    # That's 256 × n_samples × 256 bytes ≈ 62 MB for n=1000.  Fine.
    print("  Collecting per-trial flip data...")

    flip_data = np.zeros((n_input_bits, n_samples, n_output_bits),
                         dtype=np.uint8)

    t0 = time.perf_counter()
    for trial in range(n_samples):
        base_msg = struct.pack("<4Q",
                               np.random.randint(0, 2**63),
                               np.random.randint(0, 2**63),
                               np.random.randint(0, 2**63),
                               np.random.randint(0, 2**63))
        base_hash = foresthash(base_msg)
        base_bits = _hash_to_bits(base_hash)

        for bit_i in range(n_input_bits):
            byte_idx = bit_i // 8
            bit_idx = bit_i % 8
            mod_msg = bytearray(base_msg)
            mod_msg[byte_idx] ^= (1 << bit_idx)
            mod_hash = foresthash(bytes(mod_msg))
            mod_bits = _hash_to_bits(mod_hash)
            flip_data[bit_i, trial] = base_bits ^ mod_bits

        if (trial + 1) % 200 == 0:
            elapsed = time.perf_counter() - t0
            rate = (trial + 1) / elapsed
            print(f"    {trial+1}/{n_samples}  ({rate:.1f}/s)")

    elapsed = time.perf_counter() - t0
    print(f"  Data collected in {elapsed:.1f}s")

    # Compute max absolute correlation for each input bit
    print("  Computing pairwise correlations...")
    max_corr_per_input = np.zeros(n_input_bits)
    global_max_corr = 0.0
    global_max_triple = (0, 0, 0)

    # Sample input bits to keep runtime reasonable (all 256 is fine with numpy)
    for i in range(n_input_bits):
        # flip_data[i] is (n_samples, 256) binary matrix
        X = flip_data[i].astype(np.float64)   # (n_samples, 256)
        # center
        X_centered = X - X.mean(axis=0, keepdims=True)
        # covariance matrix (unnormalised)
        stds = X.std(axis=0)
        # avoid division by zero for constant columns (unlikely)
        stds[stds == 0] = 1.0
        # correlation via normalised dot product
        X_norm = X_centered / stds[np.newaxis, :]
        corr = (X_norm.T @ X_norm) / n_samples   # (256, 256)
        # zero diagonal
        np.fill_diagonal(corr, 0.0)
        mc = np.max(np.abs(corr))
        max_corr_per_input[i] = mc
        if mc > global_max_corr:
            global_max_corr = mc
            idx = np.unravel_index(np.argmax(np.abs(corr)), corr.shape)
            global_max_triple = (i, idx[0], idx[1])

    avg_max = np.mean(max_corr_per_input)
    print(f"  Results:")
    print(f"    Global max |corr|: {global_max_corr:.6f} "
          f"at input={global_max_triple[0]}, "
          f"outputs=({global_max_triple[1]},{global_max_triple[2]})")
    print(f"    Average per-input max |corr|: {avg_max:.6f}")

    # Expected max |corr| under H₀:
    # Each corr ~ N(0, 1/sqrt(n_samples)).  Per input bit: K=256*255/2 = 32640
    # pairs.  Globally: 256 × 32640 ≈ 8.4M values.
    # Expected max of K standard normals ≈ σ × sqrt(2 ln K).
    sigma = 1.0 / np.sqrt(n_samples)
    n_pairs_per_input = n_output_bits * (n_output_bits - 1) // 2
    n_pairs_global = n_input_bits * n_pairs_per_input
    expected_max_per = sigma * np.sqrt(2.0 * np.log(n_pairs_per_input))
    expected_max_global = sigma * np.sqrt(2.0 * np.log(n_pairs_global))
    print(f"    Expected per-input max under H₀: {expected_max_per:.4f}")
    print(f"    Expected global max under H₀:    {expected_max_global:.4f}")

    # Pass if within 1.5× of expected (generous margin for randomness)
    _check(f"BIC: global max |corr| < 1.5× expected ({1.5*expected_max_global:.4f})",
           global_max_corr < 1.5 * expected_max_global,
           f"{global_max_corr:.4f}")
    _check(f"BIC: avg per-input max |corr| < 1.5× expected ({1.5*expected_max_per:.4f})",
           avg_max < 1.5 * expected_max_per,
           f"{avg_max:.4f}")


# ═══════════════════════════════════════════════════════════════════════
#  Test 4: Near-Collision Distribution
# ═══════════════════════════════════════════════════════════════════════
#
#  For consecutive hashes H(i), H(i+1), compute Hamming distance.
#  Should follow Binomial(256, 0.5).  Test with KS.

def test_near_collision(n: int = 100_000) -> None:
    _header(f"4. Near-Collision Distribution ({n:,} consecutive pairs)")

    t0 = time.perf_counter()
    prev = foresthash(b"\x00\x00\x00\x00")
    distances = np.empty(n, dtype=np.int32)

    for i in range(n):
        curr = foresthash(struct.pack("<I", i + 1))
        # Hamming distance via XOR + popcount
        xor_val = int.from_bytes(prev, "big") ^ int.from_bytes(curr, "big")
        distances[i] = bin(xor_val).count("1")
        prev = curr

    elapsed = time.perf_counter() - t0
    print(f"  {n:,} hashes in {elapsed:.1f}s")

    mean_d = np.mean(distances)
    std_d = np.std(distances)
    min_d = np.min(distances)
    max_d = np.max(distances)

    # Binomial(256, 0.5): mean=128, std=8.0
    print(f"  Hamming distance statistics:")
    print(f"    Mean:  {mean_d:.2f}  (expected: 128.00)")
    print(f"    Std:   {std_d:.2f}  (expected: 8.00)")
    print(f"    Min:   {min_d}    Max: {max_d}")

    _check("Mean ∈ [127, 129]", 127 < mean_d < 129, f"{mean_d:.2f}")
    _check("Std ∈ [7.0, 9.0]", 7.0 < std_d < 9.0, f"{std_d:.2f}")

    # No dangerously close near-collisions
    _check(f"Min distance ≥ 70", min_d >= 70, f"min={min_d}")

    # Chi-squared goodness-of-fit test against Binomial(256, 0.5)
    # Bin into intervals of width 5 for adequate expected counts
    bin_edges = list(range(80, 180, 5)) + [256]
    observed_counts = np.histogram(distances, bins=bin_edges)[0]
    expected_counts = np.array([
        n * (binom.cdf(min(hi - 1, 255), 256, 0.5)
             - binom.cdf(max(lo - 1, -1), 256, 0.5))
        for lo, hi in zip(bin_edges[:-1], bin_edges[1:])
    ])
    # merge bins with expected < 5 (standard chi-squared requirement)
    mask = expected_counts >= 5
    obs_m = observed_counts[mask]
    exp_m = expected_counts[mask]
    chi2_stat = np.sum((obs_m - exp_m) ** 2 / exp_m)
    dof = len(obs_m) - 1
    chi2_p = float(gammaincc(dof / 2.0, chi2_stat / 2.0))
    print(f"    Chi-squared GoF: stat={chi2_stat:.2f}, dof={dof}, p={chi2_p:.6f}")
    _check(f"Chi-squared GoF p ≥ {ALPHA}", chi2_p >= ALPHA, f"p={chi2_p:.6f}")

    # Histogram summary (key bins)
    for lo, hi in [(90, 100), (100, 110), (110, 120), (120, 130),
                   (130, 140), (140, 150), (150, 160), (160, 170)]:
        count = np.sum((distances >= lo) & (distances < hi))
        expected = n * (binom.cdf(hi - 1, 256, 0.5) - binom.cdf(lo - 1, 256, 0.5))
        ratio = count / max(expected, 1)
        print(f"    [{lo:3d},{hi:3d}): {count:6d} / expected {expected:8.0f}"
              f"  (ratio {ratio:.3f})")


# ═══════════════════════════════════════════════════════════════════════
#  Test 5: Edge-Case Robustness
# ═══════════════════════════════════════════════════════════════════════

def test_edge_cases() -> None:
    _header("5. Edge-Case Robustness")

    # 5A — All lengths 0 to 128 (zero-filled)
    print("  5A: Distinct outputs for all lengths 0..128")
    length_hashes: set[bytes] = set()
    for length in range(129):
        h = foresthash(b"\x00" * length)
        length_hashes.add(h)
    _check("129 lengths → 129 unique hashes",
           len(length_hashes) == 129, f"{len(length_hashes)}/129")

    # 5B — Repeated patterns
    print("  5B: Repeated-pattern inputs")
    patterns = [
        (b"\x00", "0x00"),
        (b"\xFF", "0xFF"),
        (b"\xAA", "0xAA"),
        (b"\x55", "0x55"),
        (b"\xDE\xAD", "0xDEAD"),
    ]
    for pat, label in patterns:
        hashes: set[bytes] = set()
        near_collision = False
        prev_int = 0
        for n in range(1, 513):
            msg = pat * n
            h = foresthash(msg)
            h_int = int.from_bytes(h, "big")
            hashes.add(h)
            if n > 1:
                dist = bin(h_int ^ prev_int).count("1")
                if dist < 50:
                    near_collision = True
            prev_int = h_int
        _check(f"Pattern {label} × 1..512: {len(hashes)} unique, no near-coll",
               len(hashes) == 512 and not near_collision)

    # 5C — Length extension resistance
    print("  5C: Length-extension resistance")
    # H(m) should give no advantage for computing H(m || suffix)
    base_msgs = [b"secret_message_" + bytes([i]) for i in range(100)]
    suffix = b"_appended_data"

    diffs = []
    for m in base_msgs:
        h1 = foresthash(m)
        h2 = foresthash(m + suffix)
        xor_val = int.from_bytes(h1, "big") ^ int.from_bytes(h2, "big")
        diffs.append(bin(xor_val).count("1"))

    avg_diff = np.mean(diffs)
    min_diff = min(diffs)
    print(f"    H(m) vs H(m||suffix): avg distance = {avg_diff:.1f}/256, "
          f"min = {min_diff}")
    _check("Length-extension: avg diff ∈ [120, 136]",
           120 < avg_diff < 136, f"{avg_diff:.1f}")
    _check("Length-extension: min diff ≥ 80", min_diff >= 80, f"{min_diff}")

    # 5D — Consistency: same input always gives same output
    print("  5D: Determinism")
    msg = b"determinism_check_input"
    results = {foresthash(msg) for _ in range(100)}
    _check("100 calls with same input → same hash", len(results) == 1)

    # 5E — Adjacent-byte messages
    print("  5E: Adjacent-byte single-byte messages")
    # Hash every single byte 0x00..0xFF
    byte_hashes: set[bytes] = set()
    for b_val in range(256):
        byte_hashes.add(foresthash(bytes([b_val])))
    _check("256 single-byte inputs → 256 unique hashes",
           len(byte_hashes) == 256)


# ═══════════════════════════════════════════════════════════════════════
#  Runner
# ═══════════════════════════════════════════════════════════════════════

def run_all() -> None:
    global _pass, _fail, _warn

    print("ForestHash-256 — Bucket 1: Output Randomness")
    print("=" * 72)
    print("Warming up JIT...")
    t0_total = time.perf_counter()
    warmup()
    np.random.seed(2024)
    print("Ready.\n")

    # ── Tests ──
    test_nist(n_hashes=40_000)
    sac_matrix = test_sac(n_samples=SAC_SAMPLES)
    test_bic(n_samples=SAC_SAMPLES)
    test_near_collision(n=100_000)
    test_edge_cases()

    # ── Save SAC matrix for later analysis / heatmap ──
    np.save("sac_matrix.npy", sac_matrix)
    print(f"\n  SAC matrix saved to sac_matrix.npy  ({sac_matrix.shape})")

    # ── Summary ──
    total = time.perf_counter() - t0_total
    print(f"\n{'=' * 72}")
    print(f"  BUCKET 1 SUMMARY")
    print(f"  {_pass} passed,  {_fail} failed,  {_warn} warnings")
    print(f"  Total time: {total:.0f}s ({total/60:.1f} min)")
    print(f"{'=' * 72}")


if __name__ == "__main__":
    run_all()
    sys.exit(1 if _fail else 0)
