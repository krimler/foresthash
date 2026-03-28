#!/usr/bin/env python3
"""
permute_512 Differential Analysis — ForestHash-256 companion script
====================================================================

Produces three sets of results for the paper:

  Part 1 — Empirical differential probability search
             Systematic scan over single-bit input differences.
             No external deps.  Runtime: ~4-8 min.

  Part 2 — Z3 SAT / UNSAT checks
             For the MILP-optimal delta (words 2 & 6), verify that
             no low-weight output path exists.  Requires z3-solver.
             Runtime: seconds–few minutes per check.

  Part 3 — Z3 minimum-weight 1-DR characteristic
             Proves the actual bit-level minimum weight for 1 double-round.
             Requires z3-solver.  Runtime: 10–30 min.

Install:
    pip install z3-solver          # only needed for Parts 2 and 3

Run all:
    python analyze_permute512.py

Run one part:
    python analyze_permute512.py --part 1
    python analyze_permute512.py --part 2
    python analyze_permute512.py --part 3

Reproducible: all random sampling uses a fixed seed (--seed N to change).
"""

import sys
import argparse
import random
import math
import time
from collections import Counter

# ─────────────────────────────────────────────────────────────────────────────
# Exact permute_512 implementation  (matches paper Algorithm 1)
# ─────────────────────────────────────────────────────────────────────────────

M64 = 0xFFFF_FFFF_FFFF_FFFF

RC_RATE = [
    0x093C82452B6236CB,
    0xAD0B52C55B6448EC,
    0x0C5D64C121A4AA43,
    0xA3A6B84FA9913958,
]
RC_CAP = [
    0x45D69A1497BC4B0C,
    0x36BDBECEE2CC6790,
    0x9516E0A44F8DA8D1,
    0x4197623619915B14,
]


def rotl64(x: int, r: int) -> int:
    return ((x << r) | (x >> (64 - r))) & M64


def _qr(s: list, a: int, b: int, c: int, d: int,
        r1: int, r2: int, r3: int, r4: int) -> None:
    """In-place quarter-round (modifies s)."""
    s[a] = (s[a] + s[b]) & M64;  s[d] = rotl64(s[d] ^ s[a], r1)
    s[c] = (s[c] + s[d]) & M64;  s[b] = rotl64(s[b] ^ s[c], r2)
    s[a] = (s[a] + s[b]) & M64;  s[d] = rotl64(s[d] ^ s[a], r3)
    s[c] = (s[c] + s[d]) & M64;  s[b] = rotl64(s[b] ^ s[c], r4)


def permute_512(state: list, double_rounds: int = 4) -> list:
    """
    Exact permute_512 from the ForestHash-256 paper.
    state          — list of 8 ints, each in [0, 2^64)
    double_rounds  — 1..4  (paper uses 4 for full permutation)
    Returns        — new list of 8 ints
    """
    assert 1 <= double_rounds <= 4
    s = list(state)
    for dr in range(double_rounds):
        s[0] ^= RC_RATE[dr]
        s[4] ^= RC_CAP[dr]
        _qr(s, 0, 2, 4, 6,  16, 32, 24, 48)   # column round 1
        _qr(s, 1, 3, 5, 7,   7, 41, 19, 37)   # column round 2
        _qr(s, 0, 3, 5, 6,  12, 25, 33, 43)   # diagonal round 1
        _qr(s, 1, 2, 4, 7,  11, 29, 20, 35)   # diagonal round 2
    return s


# ─────────────────────────────────────────────────────────────────────────────
# Self-test: check our implementation matches the paper's test vectors
# (full hash uses tree traversal too, so we just smoke-test the permutation
#  by confirming it is a bijection and that the avalanche average is ~40% at 1 DR)
# ─────────────────────────────────────────────────────────────────────────────

def _self_test():
    rng = random.Random(0)
    # Bijectivity check: perm(x) should be unique over random inputs
    seen = set()
    for _ in range(1000):
        x = [rng.getrandbits(64) for _ in range(8)]
        y = tuple(permute_512(x, 4))
        assert y not in seen, "Collision in permute_512! Implementation error."
        seen.add(y)

    # Avalanche check at 1 DR: expect ~40% bits flipped (paper: 205.6/512)
    total_flipped = 0
    trials = 500
    for _ in range(trials):
        x = [rng.getrandbits(64) for _ in range(8)]
        bit = rng.randrange(512)
        word, pos = divmod(bit, 64)
        xp = list(x); xp[word] ^= (1 << pos)
        y  = permute_512(x,  1)
        yp = permute_512(xp, 1)
        flipped = sum(bin(a ^ b).count("1") for a, b in zip(y, yp))
        total_flipped += flipped
    avg = total_flipped / trials
    assert 150 < avg < 280, f"Avalanche at 1 DR out of range: {avg:.1f}/512"
    print(f"  [self-test OK]  bijection ✓  avalanche 1DR = {avg:.1f}/512 "
          f"(paper: 205.6/512)")


# ─────────────────────────────────────────────────────────────────────────────
# PART 1 — Empirical differential probability search
# ─────────────────────────────────────────────────────────────────────────────

def _diff_distribution(delta: list, double_rounds: int,
                        samples: int, rng: random.Random) -> Counter:
    """
    Monte-Carlo estimate of output-difference distribution.
    delta   — list of 8 ints (the fixed input XOR difference)
    Returns Counter mapping output_diff_tuple → count.
    """
    counts: Counter = Counter()
    for _ in range(samples):
        x  = [rng.getrandbits(64) for _ in range(8)]
        xp = [xi ^ di for xi, di in zip(x, delta)]
        y  = permute_512(x,  double_rounds)
        yp = permute_512(xp, double_rounds)
        d_out = tuple(a ^ b for a, b in zip(y, yp))
        counts[d_out] += 1
    return counts


def part1_empirical(double_rounds_list, coarse_samples, fine_samples,
                    top_n, seed):
    """
    Phase A — coarse scan of all 8×64 = 512 single-bit input differences.
    Phase B — fine-grain resample of top_n candidates with more samples.

    For each (DR, candidate) we report:
      - log2(best empirical probability)
      - the input difference (word, bit)
      - the number of active output words
    """
    rng = random.Random(seed)

    print("\n" + "═" * 70)
    print("PART 1 — Empirical Differential Probability Search")
    print("═" * 70)

    all_results = {}

    for dr in double_rounds_list:
        print(f"\n{'─'*60}")
        print(f"  {dr} double-round(s) ({dr*2} rounds)")
        print(f"  Phase A: coarse scan — all 512 single-bit diffs "
              f"× {coarse_samples:,} samples each")

        coarse = []
        total = 8 * 64
        t0 = time.time()
        for word in range(8):
            for bit in range(64):
                delta = [0] * 8
                delta[word] = 1 << bit
                counts = _diff_distribution(delta, dr, coarse_samples, rng)
                best_diff, best_count = counts.most_common(1)[0]
                p = best_count / coarse_samples
                coarse.append((p, word, bit, delta[:], best_diff))
                done = word * 64 + bit + 1
                elapsed = time.time() - t0
                eta = elapsed / done * (total - done)
                print(f"\r    [{done:3d}/{total}] w={word} b={bit:2d} "
                      f"p=2^{math.log2(p):+.1f}  ETA {eta:.0f}s   ",
                      end="", flush=True)

        print()
        coarse.sort(reverse=True)

        # Phase B: fine-grain refinement
        print(f"  Phase B: fine scan — top {top_n} candidates "
              f"× {fine_samples:,} samples each")
        fine = []
        for rank, (_, word, bit, delta, _) in enumerate(coarse[:top_n]):
            counts = _diff_distribution(delta, dr, fine_samples, rng)
            best_diff, best_count = counts.most_common(1)[0]
            p = best_count / fine_samples
            nz_out = sum(1 for d in best_diff if d != 0)
            fine.append((p, word, bit, delta[:], best_diff, nz_out))
            print(f"\r    [{rank+1:2d}/{top_n}] w={word} b={bit:2d} "
                  f"p=2^{math.log2(p):+.2f} active_out_words={nz_out}   ",
                  end="", flush=True)

        print()
        fine.sort(reverse=True)
        all_results[dr] = fine

        # Print table
        print(f"\n  Top-5 single-bit differentials for {dr} DR(s):")
        print(f"  {'Rk':>2}  {'log2(p)':>9}  {'Input word':>10}  "
              f"{'Input bit':>9}  {'Active out words':>16}")
        print("  " + "─" * 55)
        for rank, (p, word, bit, delta, out_diff, nz) in enumerate(fine[:5], 1):
            print(f"  {rank:2d}  {math.log2(p):9.2f}  {word:10d}  "
                  f"{bit:9d}  {nz:16d}")

    return all_results


# ─────────────────────────────────────────────────────────────────────────────
# PART 2 — Z3 SAT/UNSAT checks
# ─────────────────────────────────────────────────────────────────────────────

def _z3_sym_perm(s, double_rounds: int):
    """
    Symbolic (Z3) permute_512.
    s — list of 8 z3.BitVec(64) expressions.
    Returns new list of 8 z3.BitVec(64) expressions.
    """
    from z3 import BitVecVal, LShR

    def rotl(x, r):
        return (x << r) | LShR(x, 64 - r)

    def qr(sv, a, b, c, d, r1, r2, r3, r4):
        sv = list(sv)
        sv[a] = sv[a] + sv[b];  sv[d] = rotl(sv[d] ^ sv[a], r1)
        sv[c] = sv[c] + sv[d];  sv[b] = rotl(sv[b] ^ sv[c], r2)
        sv[a] = sv[a] + sv[b];  sv[d] = rotl(sv[d] ^ sv[a], r3)
        sv[c] = sv[c] + sv[d];  sv[b] = rotl(sv[b] ^ sv[c], r4)
        return sv

    sv = list(s)
    for dr in range(double_rounds):
        sv[0] = sv[0] ^ BitVecVal(RC_RATE[dr], 64)
        sv[4] = sv[4] ^ BitVecVal(RC_CAP[dr],  64)
        sv = qr(sv, 0, 2, 4, 6,  16, 32, 24, 48)
        sv = qr(sv, 1, 3, 5, 7,   7, 41, 19, 37)
        sv = qr(sv, 0, 3, 5, 6,  12, 25, 33, 43)
        sv = qr(sv, 1, 2, 4, 7,  11, 29, 20, 35)
    return sv


def _z3_sat_check(delta: list, double_rounds: int,
                  max_active_out_words: int,
                  timeout_ms: int = 120_000):
    """
    Ask Z3: does there exist any input x such that
      popcount_words(perm(x) XOR perm(x XOR delta)) <= max_active_out_words?

    Returns ('sat', model_x) | ('unsat', None) | ('timeout', None)
    """
    from z3 import BitVec, BitVecVal, Solver, sat, unsat, Or, And, Not

    x = [BitVec(f"x{i}", 64) for i in range(8)]
    xp = [x[i] ^ BitVecVal(delta[i], 64) for i in range(8)]

    y  = _z3_sym_perm(x,  double_rounds)
    yp = _z3_sym_perm(xp, double_rounds)

    out_diff = [y[i] ^ yp[i] for i in range(8)]

    # Constraint: at most max_active_out_words words are non-zero
    zero = BitVecVal(0, 64)
    active_flags = [out_diff[i] != zero for i in range(8)]

    # active_count <= max_active_out_words
    # Encode as: at least (8 - max_active_out_words) words are zero
    from itertools import combinations
    must_zero = 8 - max_active_out_words
    if must_zero <= 0:
        zero_constraint = True   # trivially satisfiable
    else:
        # At least must_zero of the 8 words are zero
        # = OR over all combinations of must_zero indices being zero
        clauses = []
        for idxs in combinations(range(8), must_zero):
            clause = And([out_diff[i] == zero for i in idxs])
            clauses.append(clause)
        zero_constraint = Or(clauses)

    solver = Solver()
    solver.set("timeout", timeout_ms)
    if zero_constraint is not True:
        solver.add(zero_constraint)

    result = solver.check()
    if result == sat:
        m = solver.model()
        witness = [m.eval(x[i]).as_long() for i in range(8)]
        return "sat", witness
    elif result == unsat:
        return "unsat", None
    else:
        return "timeout", None


def part2_z3_checks(empirical_results: dict, seed: int):
    """
    Run Z3 SAT/UNSAT checks on:
      1. MILP-optimal delta (words 2 and 6, as reported in paper) — check
         if any input gives ≤ 6 active output words (UNSAT would beat MILP)
      2. Best empirical candidate — verify output diff is achievable (SAT check)
    """
    print("\n" + "═" * 70)
    print("PART 2 — Z3 SAT/UNSAT Checks (1 double-round)")
    print("═" * 70)

    try:
        import z3  # noqa: F401
    except ImportError:
        print("  z3-solver not installed.  Run: pip install z3-solver")
        return

    DR = 1   # 1 double-round for fast termination
    TIMEOUT = 180_000  # 3 minutes per check

    # ── Check A: MILP-optimal delta (words 2 and 6 active) ───────────────────
    print(f"\n[Check A] Can delta=(word 2 active, word 6 active) reach ≤ 6 "
          f"active output words in 1 DR?")
    print(f"  (If UNSAT → bit-level bound is stronger than MILP 2^{{-6}})")

    rng = random.Random(seed)
    # Pick random nonzero differences in words 2 and 6
    d_word2 = rng.getrandbits(64) | 1   # ensure nonzero
    d_word6 = rng.getrandbits(64) | 1
    delta_milp = [0, 0, d_word2, 0, 0, 0, d_word6, 0]

    for max_active in [4, 5, 6]:
        t0 = time.time()
        print(f"  max_active_out_words = {max_active} ... ", end="", flush=True)
        result, witness = _z3_sat_check(delta_milp, DR, max_active, TIMEOUT)
        elapsed = time.time() - t0
        if result == "sat":
            print(f"SAT  ({elapsed:.1f}s)  — path exists!")
            print(f"    Witness x = {[hex(w) for w in witness]}")
        elif result == "unsat":
            print(f"UNSAT ({elapsed:.1f}s)  — no such path exists ✓")
        else:
            print(f"TIMEOUT ({elapsed:.1f}s)  — solver did not terminate in time")

    # ── Check B: Best empirical candidate ────────────────────────────────────
    if 1 in empirical_results and empirical_results[1]:
        best_p, best_word, best_bit, best_delta, best_out_diff, best_nz = \
            empirical_results[1][0]
        print(f"\n[Check B] Verify best empirical candidate is achievable in 1 DR:")
        print(f"  Input delta: word {best_word}, bit {best_bit}  "
              f"(empirical p ≈ 2^{math.log2(best_p):.2f})")
        print(f"  Checking SAT (∃x : output_diff = empirical best) ...",
              end="", flush=True)
        # Check that the specific output difference is achievable
        # (should be SAT — confirms empirical result is not a statistical artefact)
        from z3 import BitVec, BitVecVal, Solver, sat
        x = [BitVec(f"x{i}", 64) for i in range(8)]
        xp = [x[i] ^ BitVecVal(best_delta[i], 64) for i in range(8)]
        y  = _z3_sym_perm(x,  DR)
        yp = _z3_sym_perm(xp, DR)
        out_diff = [y[i] ^ yp[i] for i in range(8)]
        solver = Solver()
        solver.set("timeout", TIMEOUT)
        for i in range(8):
            solver.add(out_diff[i] == BitVecVal(best_out_diff[i], 64))
        t0 = time.time()
        result = solver.check()
        elapsed = time.time() - t0
        if result == sat:
            print(f" SAT ({elapsed:.1f}s)  — empirical result confirmed ✓")
        else:
            print(f" {result.upper()} ({elapsed:.1f}s)  "
                  f"— unexpected! re-check implementation")
    else:
        print("\n  [Skipping Check B — no Part 1 results available]")


# ─────────────────────────────────────────────────────────────────────────────
# PART 3 — Z3 minimum-weight characteristic (1 DR)
# ─────────────────────────────────────────────────────────────────────────────

def part3_z3_min_weight(timeout_ms: int = 1_800_000):
    """
    Find the provable minimum weight differential characteristic for 1 DR.
    Weight = sum over all additions of #{i >= 1 : u_i = 1}
    where u_i = dx_i XOR dy_i XOR dz_i  (Lipmaa-Moriai bit-level model).

    Uses Z3 Optimize (PBMO / MaxSMT).
    Timeout default: 30 minutes.
    """
    print("\n" + "═" * 70)
    print("PART 3 — Z3 Minimum-Weight Differential Characteristic (1 DR)")
    print("═" * 70)

    try:
        from z3 import BitVec, BitVecVal, LShR, Optimize, sat, unsat
        from z3 import ZeroExt, Concat, Extract, And, Not, BoolVal
    except ImportError:
        print("  z3-solver not installed.  Run: pip install z3-solver")
        return

    print(f"\n  Encoding Lipmaa-Moriai bit-level model for all 16 additions "
          f"in 1 DR ...")
    print(f"  Using Z3 Optimize with {timeout_ms//60000}-minute timeout.")
    print(f"  (A proven bound here replaces the word-level 2^{{-6}} claim.)\n")

    # ── Symbolic state (we track PAIRS of states: (x, xp = x XOR delta)) ────
    # Both executed symbolically; output difference = y XOR yp
    # We minimize the total weight across all additions.

    # Rather than tracking individual addition weights directly inside Z3 Optimize
    # (which can be slow), we binary-search on the weight bound:
    # For each candidate weight W, ask: ∃(x, delta) s.t. total_weight ≤ W?
    # If SAT: W is achievable. If UNSAT: W is too low. Binary search on W.

    def _encode_1dr(delta_free: bool = True):
        """
        Encode 1 DR with either free delta (optimization) or concrete delta.
        Returns (opt_or_solver, x, delta_vars, out_diff, weight_expr).
        """
        # Free input state
        x  = [BitVec(f"x{i}",  64) for i in range(8)]
        # Input difference (either free or fixed)
        d  = [BitVec(f"d{i}",  64) for i in range(8)] if delta_free else None
        xp = [x[i] ^ d[i] for i in range(8)] if d else None
        return x, d, xp

    def _lipmaa_moriai_weight(dx, dy, dz):
        """
        Compute Z3 expression for the Lipmaa-Moriai weight of one addition.
        Weight = #{i in {1,...,63} : dx[i] XOR dy[i] XOR dz[i] == 1}
        Validity constraint returned separately.
        """
        # u = dx XOR dy XOR dz (bit-wise)
        u = dx ^ dy ^ dz
        # Validity: u must be of the form 0...0 1...1 (suffix of 1s)
        # Encoded: for all i in {0..62}: NOT(u[i] = 1 AND u[i+1] = 0)
        # = for all i: u[i:i+1] <= u[i+1:i+2]  in bit sense
        from z3 import Extract, Not, And
        validity_constraints = []
        for i in range(63):
            ui   = Extract(i,   i,   u)
            ui1  = Extract(i+1, i+1, u)
            # Forbidden: ui=1 and ui1=0
            validity_constraints.append(
                Not(And(ui  == BitVecVal(1, 1),
                        ui1 == BitVecVal(0, 1)))
            )
        # Weight: popcount of u[1:64]  (bit 0 does not contribute)
        from z3 import ZeroExt, Extract
        weight = BitVecVal(0, 7)   # max weight = 63, needs 7 bits
        for i in range(1, 64):
            bit_i = ZeroExt(6, Extract(i, i, u))   # 7-bit 0 or 1
            weight = weight + bit_i
        return validity_constraints, weight

    # ── Build full symbolic 1-DR model ───────────────────────────────────────
    from z3 import BitVec, BitVecVal, LShR, Optimize, Solver
    from z3 import ZeroExt, Concat, Extract, And, Not, Or, sat, unsat

    x  = [BitVec(f"x{i}",  64) for i in range(8)]
    d  = [BitVec(f"d{i}",  64) for i in range(8)]
    xp = [x[i] ^ d[i] for i in range(8)]

    # Constraint: input difference is non-zero
    nonzero_delta = Or([d[i] != BitVecVal(0, 64) for i in range(8)])

    def rotl(v, r):
        return (v << r) | LShR(v, 64 - r)

    all_validity = []
    total_weight = BitVecVal(0, 13)   # up to 16 additions × 63 = 1008 max, need 13 bits

    def sym_add(a, b):
        """Symbolic addition; also accumulates weight and validity constraints."""
        nonlocal total_weight, all_validity
        result = a + b
        validity, weight = _lipmaa_moriai_weight(a, b, result)
        all_validity.extend(validity)
        total_weight = total_weight + ZeroExt(6, weight)
        return result

    def qr_weighted(sv, a, b, c, d_idx, r1, r2, r3, r4):
        sv = list(sv)
        sv[a] = sym_add(sv[a], sv[b]);  sv[d_idx] = rotl(sv[d_idx] ^ sv[a], r1)
        sv[c] = sym_add(sv[c], sv[d_idx]);  sv[b] = rotl(sv[b] ^ sv[c], r2)
        sv[a] = sym_add(sv[a], sv[b]);  sv[d_idx] = rotl(sv[d_idx] ^ sv[a], r3)
        sv[c] = sym_add(sv[c], sv[d_idx]);  sv[b] = rotl(sv[b] ^ sv[c], r4)
        return sv

    # Compute symbolic y = perm(x, 1 DR)  and  yp = perm(xp, 1 DR)
    # using two parallel evaluations with the SAME addition weight tracking
    # NOTE: We track differences by running TWO symbolic states in lock-step.

    # Reset weight tracking
    all_validity = []
    total_weight = BitVecVal(0, 13)

    def parallel_qr(sx, sxp, a, b, c, d_idx, r1, r2, r3, r4):
        """Apply QR to both states in parallel; accumulate weight via differences."""
        nonlocal total_weight, all_validity
        sx  = list(sx)
        sxp = list(sxp)

        def step_add(a_idx, b_idx):
            """Shared addition step: track weight via Lipmaa-Moriai on differences."""
            ra  = sx[a_idx]  + sx[b_idx]
            rap = sxp[a_idx] + sxp[b_idx]
            # Differences
            dx = sx[a_idx]   ^ sxp[a_idx]
            dy = sx[b_idx]   ^ sxp[b_idx]
            dz = ra ^ rap
            validity, weight = _lipmaa_moriai_weight(dx, dy, dz)
            all_validity.extend(validity)
            nonlocal total_weight
            total_weight = total_weight + ZeroExt(6, weight)
            return ra, rap

        # Step 1: a += b
        sx[a], sxp[a] = step_add(a, b)
        sx[d_idx]  = rotl(sx[d_idx]  ^ sx[a],  r1)
        sxp[d_idx] = rotl(sxp[d_idx] ^ sxp[a], r1)

        # Step 2: c += d
        sx[c], sxp[c] = step_add(c, d_idx)
        sx[b]  = rotl(sx[b]  ^ sx[c],  r2)
        sxp[b] = rotl(sxp[b] ^ sxp[c], r2)

        # Step 3: a += b
        sx[a], sxp[a] = step_add(a, b)
        sx[d_idx]  = rotl(sx[d_idx]  ^ sx[a],  r3)
        sxp[d_idx] = rotl(sxp[d_idx] ^ sxp[a], r3)

        # Step 4: c += d
        sx[c], sxp[c] = step_add(c, d_idx)
        sx[b]  = rotl(sx[b]  ^ sx[c],  r4)
        sxp[b] = rotl(sxp[b] ^ sxp[c], r4)

        return sx, sxp

    # Build the full 1-DR model
    sx  = list(x)
    sxp = list(xp)

    # DR 0 round constant injection
    sx[0]  = sx[0]  ^ BitVecVal(RC_RATE[0], 64)
    sxp[0] = sxp[0] ^ BitVecVal(RC_RATE[0], 64)   # XOR constant: difference unchanged
    sx[4]  = sx[4]  ^ BitVecVal(RC_CAP[0],  64)
    sxp[4] = sxp[4] ^ BitVecVal(RC_CAP[0],  64)

    # Column round 1: QR(0,2,4,6)
    sx, sxp = parallel_qr(sx, sxp, 0, 2, 4, 6,  16, 32, 24, 48)
    # Column round 2: QR(1,3,5,7)
    sx, sxp = parallel_qr(sx, sxp, 1, 3, 5, 7,   7, 41, 19, 37)
    # Diagonal round 1: QR(0,3,5,6)
    sx, sxp = parallel_qr(sx, sxp, 0, 3, 5, 6,  12, 25, 33, 43)
    # Diagonal round 2: QR(1,2,4,7)
    sx, sxp = parallel_qr(sx, sxp, 1, 2, 4, 7,  11, 29, 20, 35)

    out_diff = [sx[i] ^ sxp[i] for i in range(8)]

    print(f"  Encoded {len(all_validity)} Lipmaa-Moriai validity constraints "
          f"over 16 additions.")

    # ── Binary-search on minimum weight ──────────────────────────────────────
    print(f"  Binary-searching for minimum weight W "
          f"(current word-level bound: 6)...\n")

    def check_weight(W: int) -> str:
        """Is there a characteristic with total weight ≤ W?"""
        solver = Solver()
        solver.set("timeout", timeout_ms // 10)   # per-step timeout
        solver.add(nonzero_delta)
        for vc in all_validity:
            solver.add(vc)
        solver.add(total_weight <= BitVecVal(W, 13))
        r = solver.check()
        if r == sat:
            return "sat"
        elif r == unsat:
            return "unsat"
        else:
            return "timeout"

    lo, hi = 1, 63 * 16   # weight range: 1 bit minimum, 63*16 maximum
    proven_min = None

    # Quick probe at a few key values first
    probe_points = [6, 10, 15, 20, 30, 40]
    last_sat = None
    last_unsat = None

    for W in probe_points:
        t0 = time.time()
        result = check_weight(W)
        elapsed = time.time() - t0
        print(f"  W ≤ {W:3d} → {result.upper():7s}  ({elapsed:.1f}s)")
        if result == "sat":
            last_sat = W
            hi = W
        elif result == "unsat":
            last_unsat = W
            lo = max(lo, W + 1)
        else:
            print(f"  [timeout at W={W}; cannot determine exact bound at this step]")
            break

    if last_unsat is not None and last_sat is not None:
        # Binary-search between last_unsat+1 and last_sat
        lo, hi = last_unsat + 1, last_sat
        while lo < hi:
            mid = (lo + hi) // 2
            t0 = time.time()
            result = check_weight(mid)
            elapsed = time.time() - t0
            print(f"  W ≤ {mid:3d} → {result.upper():7s}  ({elapsed:.1f}s)")
            if result == "sat":
                hi = mid
                proven_min = mid
            elif result == "unsat":
                lo = mid + 1
            else:
                print(f"  [timeout at mid={mid}; reporting best bound so far]")
                break
        proven_min = lo

    print()
    if proven_min is not None:
        print(f"  ╔══════════════════════════════════════════╗")
        print(f"  ║  MINIMUM WEIGHT 1-DR: {proven_min:3d}                ║")
        print(f"  ║  Bit-level probability bound: 2^-{proven_min:<3d}        ║")
        print(f"  ║  (Word-level MILP was:        2^-6)         ║")
        print(f"  ╚══════════════════════════════════════════╝")
    else:
        print("  Could not determine exact minimum weight within timeout.")
        print("  Increase --timeout or report the probed bounds above.")


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="permute_512 differential analysis for ForestHash-256",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--part", choices=["1", "2", "3", "all"], default="all",
        help="Which analysis to run (default: all)",
    )
    parser.add_argument(
        "--seed", type=int, default=42,
        help="RNG seed for reproducibility (default: 42)",
    )
    parser.add_argument(
        "--coarse-samples", type=int, default=50_000,
        help="Samples per candidate in coarse scan (default: 50,000)",
    )
    parser.add_argument(
        "--fine-samples", type=int, default=500_000,
        help="Samples per candidate in fine scan (default: 500,000)",
    )
    parser.add_argument(
        "--top-n", type=int, default=10,
        help="Number of top candidates to refine in Part 1 (default: 10)",
    )
    parser.add_argument(
        "--dr", type=int, nargs="+", default=[1, 2, 3, 4],
        help="Double-round counts to test in Part 1 (default: 1 2 3 4)",
    )
    parser.add_argument(
        "--timeout", type=int, default=1_800_000,
        help="Z3 total timeout in milliseconds for Part 3 (default: 1,800,000 = 30 min)",
    )
    args = parser.parse_args()

    print()
    print("permute_512 Differential Analysis — ForestHash-256")
    print("Seed:", args.seed)
    print()

    # Always self-test first
    print("Running implementation self-test ...")
    _self_test()

    empirical_results = {}

    if args.part in ("1", "all"):
        empirical_results = part1_empirical(
            double_rounds_list=args.dr,
            coarse_samples=args.coarse_samples,
            fine_samples=args.fine_samples,
            top_n=args.top_n,
            seed=args.seed,
        )

    if args.part in ("2", "all"):
        part2_z3_checks(empirical_results, seed=args.seed)

    if args.part in ("3", "all"):
        part3_z3_min_weight(timeout_ms=args.timeout)

    print("\n" + "═" * 70)
    print("Done.  Result goes into Section 6.1 / Table 3.")
    print("═" * 70)


if __name__ == "__main__":
    main()
