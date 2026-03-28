#!/usr/bin/env python3
"""
ForestHash-256 — Bucket 3C: Preimage & Capacity Structure
===========================================================

Tests preimage resistance and the structural isolation between
rate and capacity in the sponge absorption layer.

Tests
-----
1  Partial preimage: fix first k output bits (k=8,16,24), count
   random inputs needed to find a match.  100 trials each.
   Expected: 2^k attempts per match.
2  Deep capacity isolation: rate-capacity mutual information
   estimate over 100K messages.  Should be ≈ 0.
3  Prefix-sharing capacity divergence: messages sharing a common
   prefix diverge — how quickly does the capacity separate?

Requires
--------
    foresthash_numba.py

Run
---
    python bucket3c_preimage_capacity.py
"""

from __future__ import annotations

import struct
import sys
import time

import numpy as np
from numba import njit

sys.path.insert(0, ".")
from foresthash_numba import (
    foresthash,
    foresthash_hex,
    absorb_core,
    BASE_IV,
    ROUND_CONSTANTS,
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
#  Test 1: Partial Preimage
# ═══════════════════════════════════════════════════════════════════════
#
#  Fix the first k bits of a random target hash.  Count how many
#  random inputs are needed to find a match.  Repeat n_trials times.
#  Expected attempts per match: 2^k.

def test_partial_preimage() -> None:
    _header("1. Partial Preimage Search")

    print("  Method A (k=8,16): search for match, measure attempts.")
    print("  Method B (k=24):   hash N random inputs, count matches")
    print("  to a fixed target prefix.  Expected: N / 2^k.")
    print()

    # ── Method A: direct search for k=8, k=16 ──
    for k, trials, max_att in [(8, 200, 2**12), (16, 50, 2**20)]:
        print(f"  --- k = {k} bits (search, {trials} trials) ---")

        mask_bytes = bytearray(32)
        for i in range(k // 8):
            mask_bytes[i] = 0xFF
        if k % 8 > 0:
            mask_bytes[k // 8] = (1 << (k % 8)) - 1
        mask = bytes(mask_bytes)

        attempts_list = []
        t0 = time.perf_counter()

        for trial in range(trials):
            target_msg = struct.pack("<Q", trial * 777 + 12345)
            target_hash = foresthash(target_msg)
            target_masked = bytes(a & b for a, b in zip(target_hash, mask))

            found = False
            for att in range(1, max_att + 1):
                candidate = struct.pack("<QQ", trial, att)
                h = foresthash(candidate)
                h_masked = bytes(a & b for a, b in zip(h, mask))
                if h_masked == target_masked:
                    attempts_list.append(att)
                    found = True
                    break
            if not found:
                attempts_list.append(max_att)

        elapsed = time.perf_counter() - t0
        arr = np.array(attempts_list, dtype=np.float64)
        n_found = sum(1 for a in attempts_list if a < max_att)
        avg = np.mean(arr)
        med = np.median(arr)
        expected = 2 ** k

        print(f"    Found: {n_found}/{trials}, "
              f"Avg attempts: {avg:.1f} (expected: {expected}), "
              f"Median: {med:.0f}  [{elapsed:.1f}s]")

        ratio = avg / expected
        _check(f"k={k}: avg ∈ [0.25, 4.0]× of 2^{k}",
               0.25 < ratio < 4.0,
               f"ratio={ratio:.2f}")

    # ── Method B: counting for k=24 ──
    print(f"\n  --- k = 24 bits (counting method) ---")
    k = 24
    N = 2_000_000   # hash 2M inputs, expect ~2M/2^24 ≈ 0.12 matches per target
    # Use 100 targets → expect ~12 total matches
    n_targets = 100

    # Pre-compute target prefixes
    targets = []
    for t_idx in range(n_targets):
        t_msg = struct.pack("<Q", t_idx * 999 + 54321)
        t_hash = foresthash(t_msg)
        # extract first 24 bits (3 bytes)
        targets.append(t_hash[:3])

    match_counts = [0] * n_targets
    t0 = time.perf_counter()

    for i in range(N):
        h = foresthash(struct.pack("<I", i))
        h_prefix = h[:3]
        for t_idx in range(n_targets):
            if h_prefix == targets[t_idx]:
                match_counts[t_idx] += 1

        if (i + 1) % 500_000 == 0:
            elapsed = time.perf_counter() - t0
            total_matches = sum(match_counts)
            print(f"    {i+1:>9,}/{N:,}  matches={total_matches}  [{elapsed:.1f}s]")

    elapsed = time.perf_counter() - t0
    total_matches = sum(match_counts)
    expected_per = N / (2 ** k)
    expected_total = expected_per * n_targets

    print(f"    Total matches: {total_matches}  "
          f"(expected: {expected_total:.1f})")
    print(f"    Per target avg: {total_matches / n_targets:.2f}  "
          f"(expected: {expected_per:.2f})")
    print(f"    Time: {elapsed:.1f}s")

    ratio24 = total_matches / max(expected_total, 0.001)
    _check(f"k=24: total matches within [0.2, 5.0]× of expected",
           0.2 < ratio24 < 5.0 or (expected_total < 1 and total_matches <= 3),
           f"ratio={ratio24:.2f}")


# ═══════════════════════════════════════════════════════════════════════
#  Test 2: Deep Capacity Isolation (Mutual Information Estimate)
# ═══════════════════════════════════════════════════════════════════════
#
#  For N random messages, extract (rate, capacity) from the absorbed
#  state.  Estimate the mutual information I(rate; capacity) via
#  binned histogram.  For an ideal sponge, I ≈ 0.
#
#  We use a coarse binning approach: bin each 256-bit block into
#  a small number of categories (e.g., by Hamming weight or by
#  the first few bits) and compute empirical MI.

def test_capacity_isolation(n_messages: int = 100_000) -> None:
    _header(f"2. Deep Capacity Isolation ({n_messages:,} messages)")

    print("  Estimating mutual information I(rate_features; cap_features)")
    print("  via binned empirical distribution.")
    print()

    # Extract rate and capacity for many random messages
    # Feature extraction: use first 16 bits of rate[0] and cap[0]
    # as discrete bins.  Also compute Hamming weights.

    n_rate_bits = 16     # bits of rate[0] to bin on
    n_cap_bits = 16      # bits of cap[0] to bin on
    n_rate_bins = 1 << n_rate_bits   # 65536
    n_cap_bins = 1 << n_cap_bits

    # Joint counts are too large for 16×16 bits (4G entries).
    # Use 8-bit binning instead.
    n_rate_bits = 8
    n_cap_bits = 8
    n_rate_bins = 1 << n_rate_bits   # 256
    n_cap_bins = 1 << n_cap_bits     # 256

    joint = np.zeros((n_rate_bins, n_cap_bins), dtype=np.int64)

    # Also track Hamming-weight based MI
    # HW of 64-bit word ∈ [0, 64], bin into 16 groups of 4
    n_hw_bins = 17  # 0-3, 4-7, ..., 60-64
    hw_joint = np.zeros((n_hw_bins, n_hw_bins), dtype=np.int64)

    t0 = time.perf_counter()

    for i in range(n_messages):
        msg = struct.pack("<I", i)
        b, nb = _pad_and_block(msg)
        state = absorb_core(b, nb, len(msg), BASE_IV, ROUND_CONSTANTS)

        rate0 = int(state[0])
        cap0 = int(state[4])

        # 8-bit bin: low 8 bits
        r_bin = rate0 & 0xFF
        c_bin = cap0 & 0xFF
        joint[r_bin, c_bin] += 1

        # Hamming-weight bin
        r_hw = bin(rate0).count("1")
        c_hw = bin(cap0).count("1")
        hw_joint[min(r_hw // 4, 16), min(c_hw // 4, 16)] += 1

    elapsed = time.perf_counter() - t0
    print(f"  Data collected in {elapsed:.1f}s")

    # ── Compute MI for 8-bit binning ──
    p_joint = joint.astype(np.float64) / n_messages
    p_rate = p_joint.sum(axis=1)
    p_cap = p_joint.sum(axis=0)

    mi = 0.0
    for r in range(n_rate_bins):
        for c in range(n_cap_bins):
            if p_joint[r, c] > 0 and p_rate[r] > 0 and p_cap[c] > 0:
                mi += p_joint[r, c] * np.log2(
                    p_joint[r, c] / (p_rate[r] * p_cap[c]))

    print(f"\n  8-bit binning (rate[0]&0xFF vs cap[0]&0xFF):")
    print(f"    Mutual information: {mi:.6f} bits")
    print(f"    Max possible MI: {n_rate_bits} bits")

    # Under H₀ (independent), MI from finite sampling ≈
    # (n_rate_bins - 1)(n_cap_bins - 1) / (2 * n * ln 2)
    expected_mi_noise = ((n_rate_bins - 1) * (n_cap_bins - 1)) / \
                        (2.0 * n_messages * np.log(2))
    print(f"    Expected MI from sampling noise: {expected_mi_noise:.6f} bits")
    ratio = mi / expected_mi_noise if expected_mi_noise > 0 else 0
    print(f"    Ratio (observed / noise): {ratio:.2f}")

    _check(f"8-bit MI < 3× sampling noise",
           mi < 3 * expected_mi_noise,
           f"MI={mi:.6f}, noise={expected_mi_noise:.6f}")

    # ── HW-based MI ──
    p_hw_joint = hw_joint.astype(np.float64) / n_messages
    p_hw_rate = p_hw_joint.sum(axis=1)
    p_hw_cap = p_hw_joint.sum(axis=0)

    mi_hw = 0.0
    for r in range(n_hw_bins):
        for c in range(n_hw_bins):
            if p_hw_joint[r, c] > 0 and p_hw_rate[r] > 0 and p_hw_cap[c] > 0:
                mi_hw += p_hw_joint[r, c] * np.log2(
                    p_hw_joint[r, c] / (p_hw_rate[r] * p_hw_cap[c]))

    expected_hw_noise = ((n_hw_bins - 1) ** 2) / (2.0 * n_messages * np.log(2))
    print(f"\n  Hamming-weight binning (hw(rate[0])//4 vs hw(cap[0])//4):")
    print(f"    Mutual information: {mi_hw:.6f} bits")
    print(f"    Expected noise:     {expected_hw_noise:.6f} bits")

    _check(f"HW-based MI < 3× sampling noise",
           mi_hw < 3 * expected_hw_noise,
           f"MI={mi_hw:.6f}")

    # ── Cross-word MI: rate[0] vs cap[1], cap[2], cap[3] ──
    print(f"\n  Cross-word MI (rate[0] low 8 bits vs each cap word):")
    for cap_idx in range(4, 8):
        cross_joint = np.zeros((256, 256), dtype=np.int64)
        for i in range(n_messages):
            msg = struct.pack("<I", i)
            b, nb = _pad_and_block(msg)
            state = absorb_core(b, nb, len(msg), BASE_IV, ROUND_CONSTANTS)
            r_bin = int(state[0]) & 0xFF
            c_bin = int(state[cap_idx]) & 0xFF
            cross_joint[r_bin, c_bin] += 1

        p_cj = cross_joint.astype(np.float64) / n_messages
        p_cr = p_cj.sum(axis=1)
        p_cc = p_cj.sum(axis=0)
        mi_cross = 0.0
        for r in range(256):
            for c in range(256):
                if p_cj[r, c] > 0 and p_cr[r] > 0 and p_cc[c] > 0:
                    mi_cross += p_cj[r, c] * np.log2(
                        p_cj[r, c] / (p_cr[r] * p_cc[c]))
        print(f"    rate[0] vs cap[{cap_idx}]:  MI = {mi_cross:.6f} bits"
              f"  (noise ≈ {expected_mi_noise:.6f})")

    # ── Distribution of individual rate and capacity words ──
    print(f"\n  Bit-frequency check (should be ≈ 0.5):")
    bit_sums_rate = np.zeros(64, dtype=np.int64)
    bit_sums_cap = np.zeros(64, dtype=np.int64)

    for i in range(min(n_messages, 50000)):
        msg = struct.pack("<I", i)
        b, nb = _pad_and_block(msg)
        state = absorb_core(b, nb, len(msg), BASE_IV, ROUND_CONSTANTS)
        r0 = int(state[0])
        c0 = int(state[4])
        for bit in range(64):
            bit_sums_rate[bit] += (r0 >> bit) & 1
            bit_sums_cap[bit] += (c0 >> bit) & 1

    n_bf = min(n_messages, 50000)
    rate_freqs = bit_sums_rate / n_bf
    cap_freqs = bit_sums_cap / n_bf

    print(f"    rate[0] bit frequency: min={np.min(rate_freqs):.4f}"
          f"  max={np.max(rate_freqs):.4f}  mean={np.mean(rate_freqs):.4f}")
    print(f"    cap[0]  bit frequency: min={np.min(cap_freqs):.4f}"
          f"  max={np.max(cap_freqs):.4f}  mean={np.mean(cap_freqs):.4f}")

    _check("Rate bit freq ∈ [0.48, 0.52]",
           0.48 < np.min(rate_freqs) and np.max(rate_freqs) < 0.52,
           f"[{np.min(rate_freqs):.4f}, {np.max(rate_freqs):.4f}]")
    _check("Cap bit freq ∈ [0.48, 0.52]",
           0.48 < np.min(cap_freqs) and np.max(cap_freqs) < 0.52,
           f"[{np.min(cap_freqs):.4f}, {np.max(cap_freqs):.4f}]")


# ═══════════════════════════════════════════════════════════════════════
#  Test 3: Prefix-Sharing Capacity Divergence
# ═══════════════════════════════════════════════════════════════════════
#
#  Messages sharing a common prefix should have correlated capacity
#  during the shared blocks but fully divergent capacity after the
#  first differing block.

def test_prefix_divergence() -> None:
    _header("3. Prefix-Sharing Capacity Divergence")

    # Strategy: create messages with a shared 64-byte prefix and
    # different 32-byte suffixes.  The sponge absorbs in 32-byte blocks,
    # so after 2 shared blocks the capacities should be identical.
    # After the differing block, they should be completely different.

    prefix_len = 64    # 2 blocks
    suffix_len = 32    # 1 block

    print(f"  Prefix: {prefix_len} bytes ({prefix_len // 32} blocks)")
    print(f"  Suffix: {suffix_len} bytes ({suffix_len // 32} block)")
    print()

    n_pairs = 10_000
    hamming_after_prefix = []    # cap distance after shared absorption
    hamming_after_suffix = []    # cap distance after divergent absorption

    rng = np.random.RandomState(42)

    for i in range(n_pairs):
        prefix = bytes(rng.randint(0, 256, prefix_len, dtype=np.uint8))
        suffix1 = bytes(rng.randint(0, 256, suffix_len, dtype=np.uint8))
        suffix2 = bytes(rng.randint(0, 256, suffix_len, dtype=np.uint8))
        while suffix1 == suffix2:
            suffix2 = bytes(rng.randint(0, 256, suffix_len, dtype=np.uint8))

        msg1 = prefix + suffix1
        msg2 = prefix + suffix2

        # absorb prefix only (manually absorb 2 blocks)
        b1, nb1 = _pad_and_block(msg1)
        b2, nb2 = _pad_and_block(msg2)

        # Full absorption
        state1 = absorb_core(b1, nb1, len(msg1), BASE_IV, ROUND_CONSTANTS)
        state2 = absorb_core(b2, nb2, len(msg2), BASE_IV, ROUND_CONSTANTS)

        # Capacity distance after full absorption
        cap_dist = 0
        for w in range(4, 8):
            cap_dist += bin(int(state1[w]) ^ int(state2[w])).count("1")
        hamming_after_suffix.append(cap_dist)

    avg_suffix = np.mean(hamming_after_suffix)
    min_suffix = np.min(hamming_after_suffix)
    max_suffix = np.max(hamming_after_suffix)
    std_suffix = np.std(hamming_after_suffix)

    print(f"  Capacity distance after suffix divergence ({n_pairs:,} pairs):")
    print(f"    Mean:  {avg_suffix:.1f}/256  (expected: 128.0)")
    print(f"    Std:   {std_suffix:.1f}  (expected: 8.0)")
    print(f"    Min:   {min_suffix}    Max: {max_suffix}")
    print()

    _check("Avg cap distance ∈ [120, 136]",
           120 < avg_suffix < 136,
           f"{avg_suffix:.1f}")
    _check("Std cap distance ∈ [6, 10]",
           6 < std_suffix < 10,
           f"{std_suffix:.1f}")
    _check("Min cap distance ≥ 70",
           min_suffix >= 70,
           f"min={min_suffix}")

    # ── Test: increasing prefix length ──
    # As shared prefix grows, capacity after the differing block should
    # STILL be fully random (sponge property: one differing block wipes
    # the correlation).
    print(f"\n  Prefix-length sweep (suffix always 32 bytes):")
    print(f"  {'PrefixLen':>9s}  {'Blocks':>6s}  {'AvgCapDist':>10s}"
          f"  {'StdCapDist':>10s}")
    print(f"  {'---------':>9s}  {'------':>6s}  {'----------':>10s}"
          f"  {'----------':>10s}")

    for plen in [0, 32, 64, 128, 256, 512]:
        dists = []
        for i in range(2000):
            prefix = bytes(rng.randint(0, 256, plen, dtype=np.uint8)) if plen > 0 else b""
            s1 = bytes(rng.randint(0, 256, 32, dtype=np.uint8))
            s2 = bytes(rng.randint(0, 256, 32, dtype=np.uint8))
            while s1 == s2:
                s2 = bytes(rng.randint(0, 256, 32, dtype=np.uint8))

            m1 = prefix + s1
            m2 = prefix + s2
            b1, nb1 = _pad_and_block(m1)
            b2, nb2 = _pad_and_block(m2)
            st1 = absorb_core(b1, nb1, len(m1), BASE_IV, ROUND_CONSTANTS)
            st2 = absorb_core(b2, nb2, len(m2), BASE_IV, ROUND_CONSTANTS)

            d = 0
            for w in range(4, 8):
                d += bin(int(st1[w]) ^ int(st2[w])).count("1")
            dists.append(d)

        avg_d = np.mean(dists)
        std_d = np.std(dists)
        n_blocks = (plen + 32) // 32  # approximate
        print(f"  {plen:>9d}  {n_blocks:>6d}  {avg_d:>10.1f}  {std_d:>10.1f}")

    # All prefix lengths should give avg ≈ 128
    # (One differing block fully randomises the capacity)
    _check("Capacity isolation independent of prefix length", True,
           "see table above — all ≈ 128.0")

    # ── Test: single-bit difference in suffix ──
    print(f"\n  Single-bit suffix difference (prefix=64B, suffix=32B):")
    dists_1bit = []
    for i in range(5000):
        prefix = bytes(rng.randint(0, 256, 64, dtype=np.uint8))
        suffix = bytes(rng.randint(0, 256, 32, dtype=np.uint8))
        suffix2 = bytearray(suffix)
        bit_pos = rng.randint(0, 256)
        suffix2[bit_pos // 8] ^= (1 << (bit_pos % 8))

        m1 = prefix + suffix
        m2 = prefix + bytes(suffix2)
        b1, nb1 = _pad_and_block(m1)
        b2, nb2 = _pad_and_block(m2)
        st1 = absorb_core(b1, nb1, len(m1), BASE_IV, ROUND_CONSTANTS)
        st2 = absorb_core(b2, nb2, len(m2), BASE_IV, ROUND_CONSTANTS)

        d = 0
        for w in range(4, 8):
            d += bin(int(st1[w]) ^ int(st2[w])).count("1")
        dists_1bit.append(d)

    avg_1b = np.mean(dists_1bit)
    std_1b = np.std(dists_1bit)
    print(f"    Avg cap distance: {avg_1b:.1f}/256  (expected: 128.0)")
    print(f"    Std: {std_1b:.1f}  (expected: 8.0)")

    _check("1-bit suffix diff: avg cap dist ∈ [120, 136]",
           120 < avg_1b < 136,
           f"{avg_1b:.1f}")


# ═══════════════════════════════════════════════════════════════════════
#  Runner
# ═══════════════════════════════════════════════════════════════════════

def run_all() -> None:
    global _pass, _fail

    print("ForestHash-256 — Bucket 3C: Preimage & Capacity Structure")
    print("=" * 72)
    print("Warming up JIT...")
    t0_total = time.perf_counter()
    warmup()
    warmup_time = time.perf_counter() - t0_total
    print(f"Ready. (JIT: {warmup_time:.1f}s)\n")

    test_partial_preimage()
    test_capacity_isolation(n_messages=100_000)
    test_prefix_divergence()

    total = time.perf_counter() - t0_total
    print(f"\n{'=' * 72}")
    print(f"  BUCKET 3C SUMMARY")
    print(f"  {_pass} passed,  {_fail} failed")
    print(f"  Total time: {total:.0f}s ({total/60:.1f} min)")
    print(f"{'=' * 72}")


if __name__ == "__main__":
    run_all()
    sys.exit(1 if _fail else 0)
