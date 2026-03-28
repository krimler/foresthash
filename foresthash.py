#!/usr/bin/env python3
"""
ForestHash-256 v0.1  —  Reference Implementation
==================================================

A cryptographic hash function whose computational graph is a
deterministic function of the message being hashed.

Architecture
------------
1. **Sponge absorption** (512-bit state = 256-bit rate + 256-bit capacity)
   absorbs the padded message via an 8-round ARX permutation.
2. **Forest traversal** routes the absorbed state through T=8 binary
   trees of depth D=32.  The first K=8 levels use *static* navigation
   bits (derived from the absorbed state); the remaining L=24 levels
   use *dynamic* bits extracted from the evolving capacity.
3. **Combination** merges the eight tree outputs via alternating XOR /
   addition / rotated-XOR, followed by a final permutation call.
4. **Squeezing** extracts the 256-bit hash from the rate portion.

Security claim
--------------
128-bit collision resistance via three independent mechanisms:
  (i)   sponge capacity  → 2^128  (BDPA birthday bound)
  (ii)  path coupling    → 2^192  (distinct messages diverge)
  (iii) permutation diff → word-level 2^-30 (conservative; bit-level far
        tighter; compensated by path coupling)

Usage
-----
    from foresthash import foresthash, foresthash_hex

    h = foresthash(b"hello world")          # bytes
    h = foresthash_hex(b"hello world")      # hex string

WARNING — Research prototype.  Not for production use without formal
external cryptanalysis.

Paper reference
---------------
"ForestHash-256: Collision-Resistant Hashing via Adaptive Computational
 Graphs", v0.1, February 2026.
"""

from __future__ import annotations

import hashlib
import struct
from typing import List, Tuple

__all__ = [
    "foresthash",
    "foresthash_hex",
    "permute_512",
    "absorb",
    "node_mix_left",
    "node_mix_right",
    "get_full_path",
    # constants
    "BASE_IV",
    "TREE_IVS",
    "NODE_CONSTANTS",
    "ROUND_CONSTANTS",
    "ROTATIONS",
    # parameters
    "NUM_TREES",
    "TREE_DEPTH",
    "STATIC_DEPTH",
    "DYNAMIC_DEPTH",
    "RATE_WORDS",
    "CAPACITY_WORDS",
    "STATE_WORDS",
    "PERM_ROUNDS",
]

__version__ = "0.1.0"


# ═══════════════════════════════════════════════════════════════════════
#  Parameters
# ═══════════════════════════════════════════════════════════════════════

MASK64: int = 0xFFFF_FFFF_FFFF_FFFF

NUM_TREES: int      = 8       # T — parallel trees in the forest
TREE_DEPTH: int     = 32      # D — binary-tree depth (levels)
STATIC_DEPTH: int   = 8       # K — first K levels: static nav bits
DYNAMIC_DEPTH: int  = TREE_DEPTH - STATIC_DEPTH  # L = 24

RATE_WORDS: int     = 4       # r — rate portion (words 0-3)
CAPACITY_WORDS: int = 4       # c — capacity portion (words 4-7)
STATE_WORDS: int    = RATE_WORDS + CAPACITY_WORDS  # w = 8

PERM_ROUNDS: int    = 8       # 4 double-rounds


# ═══════════════════════════════════════════════════════════════════════
#  Nothing-Up-My-Sleeve Constants
# ═══════════════════════════════════════════════════════════════════════

# --- Base IV: fractional parts of sqrt(primes 2..19) ----------------

BASE_IV: List[int] = [
    0x6A09E667F3BCC908,   # sqrt(2)
    0xBB67AE8584CAA73B,   # sqrt(3)
    0x3C6EF372FE94F82B,   # sqrt(5)
    0xA54FF53A5F1D36F1,   # sqrt(7)
    0x510E527FADE682D1,   # sqrt(11)
    0x9B05688C2B3E6C1F,   # sqrt(13)
    0x1F83D9ABFB41BD6B,   # sqrt(17)
    0x5BE0CD19137E2179,   # sqrt(19)
]

# --- Tree IVs: domain-separated per tree ---------------------------

def _derive_tree_iv(tree_id: int) -> List[int]:
    """TreeIV[t][j] = trunc64(SHA-256(t || j || IV_j))."""
    iv: List[int] = []
    for j in range(STATE_WORDS):
        seed = struct.pack("<IIQ", tree_id, j, BASE_IV[j])
        h = hashlib.sha256(seed).digest()
        iv.append(struct.unpack("<Q", h[:8])[0])
    return iv

TREE_IVS: List[List[int]] = [_derive_tree_iv(t) for t in range(NUM_TREES)]

# --- Node constants: unique per (tree, depth, direction) ------------

def _derive_node_constant(tree_id: int, depth: int, direction: int) -> int:
    """c_{t,d,b} = trunc64(SHA-256(t || d || b))."""
    seed = struct.pack("<III", tree_id, depth, direction)
    return struct.unpack("<Q", hashlib.sha256(seed).digest()[:8])[0]

NODE_CONSTANTS: List[List[List[int]]] = [
    [
        [_derive_node_constant(t, d, 0), _derive_node_constant(t, d, 1)]
        for d in range(TREE_DEPTH)
    ]
    for t in range(NUM_TREES)
]

# --- Per-tree rotation tuples --------------------------------------

ROTATIONS: List[Tuple[int, int, int, int]] = [
    (7,  13, 19, 31),   # tree 0
    (11, 17, 23, 37),   # tree 1
    (5,  14, 21, 29),   # tree 2
    (9,  16, 25, 33),   # tree 3
    (6,  12, 20, 41),   # tree 4
    (8,  15, 22, 35),   # tree 5
    (10, 18, 27, 39),   # tree 6
    (13, 19, 24, 43),   # tree 7
]

# --- Permutation round constants -----------------------------------

def _derive_round_constants(num_dr: int) -> List[Tuple[int, int]]:
    """
    rc_rate[dr] = trunc64(SHA-256("FH256_RC" || dr || 0))
    rc_cap [dr] = trunc64(SHA-256("FH256_RC" || dr || 1))
    """
    out: List[Tuple[int, int]] = []
    for dr in range(num_dr):
        sr = struct.pack("<8sII", b"FH256_RC", dr, 0)
        sc = struct.pack("<8sII", b"FH256_RC", dr, 1)
        rc_r = struct.unpack("<Q", hashlib.sha256(sr).digest()[:8])[0]
        rc_c = struct.unpack("<Q", hashlib.sha256(sc).digest()[:8])[0]
        out.append((rc_r, rc_c))
    return out

ROUND_CONSTANTS: List[Tuple[int, int]] = _derive_round_constants(
    PERM_ROUNDS // 2
)


# ═══════════════════════════════════════════════════════════════════════
#  Primitives
# ═══════════════════════════════════════════════════════════════════════

def rotl64(x: int, n: int) -> int:
    """Left-rotate a 64-bit word by *n* positions."""
    return ((x << n) | (x >> (64 - n))) & MASK64


def ct_select64(cond: int, val_one: int, val_zero: int) -> int:
    """Constant-time select: return *val_one* if cond=1, else *val_zero*.

    Operates via arithmetic masking so the branch is never data-dependent.
    """
    mask = (-(cond & 1)) & MASK64
    return ((val_one & mask) | (val_zero & (~mask & MASK64))) & MASK64


# ═══════════════════════════════════════════════════════════════════════
#  512-bit ARX Permutation
# ═══════════════════════════════════════════════════════════════════════

def _quarter_round(
    s: List[int], a: int, b: int, c: int, d: int,
    r1: int, r2: int, r3: int, r4: int,
) -> None:
    """In-place ChaCha-style quarter-round on state indices a,b,c,d.

    Four additions (nonlinear), four XORs, four rotations.
    """
    s[a] = (s[a] + s[b]) & MASK64
    s[d] = rotl64(s[d] ^ s[a], r1)
    s[c] = (s[c] + s[d]) & MASK64
    s[b] = rotl64(s[b] ^ s[c], r2)
    s[a] = (s[a] + s[b]) & MASK64
    s[d] = rotl64(s[d] ^ s[a], r3)
    s[c] = (s[c] + s[d]) & MASK64
    s[b] = rotl64(s[b] ^ s[c], r4)


def permute_512(state: List[int], rounds: int = PERM_ROUNDS) -> List[int]:
    """512-bit ARX permutation with round-constant injection.

    Structure per double-round:
        1. XOR round constants into words 0 (rate) and 4 (capacity).
        2. Two column quarter-rounds  (0,2,4,6) and (1,3,5,7).
        3. Two diagonal quarter-rounds (0,3,5,6) and (1,2,4,7).

    Parameters
    ----------
    state : list of 8 ints
        The 512-bit input state.
    rounds : int
        Total number of rounds (must be even; default 8 = 4 double-rounds).

    Returns
    -------
    list of 8 ints
        The permuted state.  The function is a bijection on {0,1}^512.
    """
    s = list(state)
    for dr in range(rounds // 2):
        # --- round-constant injection ---
        if dr < len(ROUND_CONSTANTS):
            rc_rate, rc_cap = ROUND_CONSTANTS[dr]
            s[0] ^= rc_rate
            s[4] ^= rc_cap
        # --- column rounds (within halves) ---
        _quarter_round(s, 0, 2, 4, 6, 16, 32, 24, 48)
        _quarter_round(s, 1, 3, 5, 7,  7, 41, 19, 37)
        # --- diagonal rounds (across halves) ---
        _quarter_round(s, 0, 3, 5, 6, 12, 25, 33, 43)
        _quarter_round(s, 1, 2, 4, 7, 11, 29, 20, 35)
    return s


# ═══════════════════════════════════════════════════════════════════════
#  Sponge Absorption
# ═══════════════════════════════════════════════════════════════════════

def _pad(msg: bytes) -> bytes:
    """Multi-rate padding (SHA-3-style): 0x06 || 0x00* || 0x80.

    The padded result is always a positive multiple of 32 bytes
    (= RATE_WORDS × 8).
    """
    padded = msg + b"\x06"
    # number of zero bytes so that total ≡ 0 (mod 32)
    pad_len = (32 - (len(padded) % 32)) % 32
    if pad_len == 0:
        pad_len = 32
    return padded + b"\x00" * (pad_len - 1) + b"\x80"


def absorb(data: bytes) -> List[int]:
    """Sponge absorption phase.

    Pads *data*, then iteratively XORs 32-byte blocks into the rate
    portion and applies ``permute_512``.

    Returns the full 8-word absorbed state (rate + capacity).
    """
    padded = _pad(data)

    # personalised IV  (capacity words encode construction params)
    state = list(BASE_IV)
    state[4] ^= NUM_TREES
    state[5] ^= TREE_DEPTH
    state[6] ^= STATIC_DEPTH
    state[7] ^= len(data) & MASK64

    for i in range(0, len(padded), 32):
        block = padded[i : i + 32]
        if len(block) < 32:                     # shouldn't happen after padding
            block += b"\x00" * (32 - len(block))
        words = struct.unpack("<4Q", block)
        for j in range(RATE_WORDS):
            state[j] ^= words[j]
        state = permute_512(state)

    return state


# ═══════════════════════════════════════════════════════════════════════
#  Node Mixing
# ═══════════════════════════════════════════════════════════════════════

def node_mix_left(
    state: List[int], constant: int, rots: Tuple[int, int, int, int],
) -> List[int]:
    """Left-child node mixing: forward cascade s0→s1→s2→s3.

    The constant is XORed into the first rate word after the first
    addition, providing domain separation and rotational-symmetry
    breaking.  The rate computation feeds back into capacity words
    via XOR and addition.
    """
    s = list(state)
    r1, r2, r3, r4 = rots
    # forward cascade
    s[0] = rotl64(((s[0] + s[1]) & MASK64) ^ constant, r1)
    s[1] = rotl64(((s[1] ^ s[2]) + s[0]) & MASK64, r2)
    s[2] = rotl64(((s[2] + s[3]) & MASK64) ^ s[1], r3)
    s[3] = rotl64(((s[3] ^ s[0]) + s[2]) & MASK64, r4)
    # capacity feedback
    s[4] ^= s[0]
    s[5] = (s[5] + s[1]) & MASK64
    s[6] ^= s[2]
    s[7] = (s[7] + s[3]) & MASK64
    return s


def node_mix_right(
    state: List[int], constant: int, rots: Tuple[int, int, int, int],
) -> List[int]:
    """Right-child node mixing: reverse cascade s3→s2→s1→s0.

    Structurally distinct from ``node_mix_left`` to ensure that left
    and right children apply different transformations even when given
    the same input state.
    """
    s = list(state)
    r1, r2, r3, r4 = rots
    # reverse cascade
    s[3] = rotl64(((s[3] + s[0]) & MASK64) ^ constant, r4)
    s[2] = rotl64(((s[2] ^ s[3]) + s[1]) & MASK64, r3)
    s[1] = rotl64(((s[1] + s[2]) & MASK64) ^ s[0], r2)
    s[0] = rotl64(((s[0] ^ s[3]) + s[1]) & MASK64, r1)
    # capacity feedback (reversed)
    s[7] ^= s[3]
    s[6] = (s[6] + s[2]) & MASK64
    s[5] ^= s[1]
    s[4] = (s[4] + s[0]) & MASK64
    return s


# ═══════════════════════════════════════════════════════════════════════
#  Navigation Bit Extraction
# ═══════════════════════════════════════════════════════════════════════

def _static_nav_bits(absorbed: List[int], tree_id: int) -> List[int]:
    """Compute the K static navigation bits for *tree_id*.

    Domain-separates the absorbed state with TreeIV, applies a
    reduced-round permutation (4 rounds), then extracts one bit per
    level from the mixed state.
    """
    mixed = [
        (absorbed[j] ^ TREE_IVS[tree_id][j]) & MASK64
        for j in range(STATE_WORDS)
    ]
    mixed = permute_512(mixed, rounds=4)

    bits: List[int] = []
    for d in range(STATIC_DEPTH):
        word_idx = d % STATE_WORDS
        bit_idx = (d * 7 + tree_id * 3) % 64
        bits.append((mixed[word_idx] >> bit_idx) & 1)
    return bits


def _dynamic_nav_bit(state: List[int], depth: int, tree_id: int) -> int:
    """Extract one dynamic navigation bit from the capacity.

    Uses a different capacity word and bit position at each depth to
    ensure the bits are drawn from independently evolving state.
    """
    word = 4 + (depth % CAPACITY_WORDS)
    bit = (depth * 13 + tree_id * 7) % 64
    return (state[word] >> bit) & 1


# ═══════════════════════════════════════════════════════════════════════
#  Tree Traversal
# ═══════════════════════════════════════════════════════════════════════

def _traverse_tree(
    tree_id: int, static_nav: List[int], initial_state: List[int],
) -> List[int]:
    """Traverse one tree from root to leaf, returning the leaf state.

    Levels 0..K-1 use *static_nav* bits (pre-computed).
    Levels K..D-1 use dynamic bits extracted on-the-fly from the
    evolving capacity.

    At every node, **both** left and right mixing are computed and the
    result is selected via ``ct_select64`` so that the execution time
    does not leak the navigation bit.
    """
    state = list(initial_state)
    rots = ROTATIONS[tree_id]

    for depth in range(TREE_DEPTH):
        # choose navigation bit
        if depth < STATIC_DEPTH:
            direction = static_nav[depth]
        else:
            direction = _dynamic_nav_bit(state, depth, tree_id)

        # compute both children (constant-time)
        c_left  = NODE_CONSTANTS[tree_id][depth][0]
        c_right = NODE_CONSTANTS[tree_id][depth][1]
        left  = node_mix_left(list(state),  c_left,  rots)
        right = node_mix_right(list(state), c_right, rots)

        # constant-time select
        state = [
            ct_select64(direction, right[i], left[i])
            for i in range(STATE_WORDS)
        ]

    return state


# ═══════════════════════════════════════════════════════════════════════
#  Forest Combination
# ═══════════════════════════════════════════════════════════════════════

def _combine_forest(tree_outputs: List[List[int]]) -> List[int]:
    """Merge T tree outputs into a single state.

    Uses alternating XOR / addition / rotated-XOR (cycle of 3) to
    prevent systematic cancellation, followed by a final full
    permutation.
    """
    combined = list(tree_outputs[0])

    for t in range(1, NUM_TREES):
        out = tree_outputs[t]
        for i in range(STATE_WORDS):
            if t % 3 == 0:
                combined[i] ^= out[i]
            elif t % 3 == 1:
                combined[i] = (combined[i] + out[i]) & MASK64
            else:
                combined[i] ^= rotl64(out[i], (t * 11) % 64)
            combined[i] = rotl64(combined[i], (t * 7 + i * 5) % 64)

    return permute_512(combined, rounds=PERM_ROUNDS)


# ═══════════════════════════════════════════════════════════════════════
#  Public API
# ═══════════════════════════════════════════════════════════════════════

def foresthash(data: bytes) -> bytes:
    """Compute the ForestHash-256 digest of *data*.

    Parameters
    ----------
    data : bytes
        Arbitrary-length input message.

    Returns
    -------
    bytes
        32-byte (256-bit) hash digest.

    Examples
    --------
    >>> foresthash(b"hello").hex()
    '393718e772bbbe8de0b3ecd5a47e02927c4f5117fb683b903f69d4ca59a37d9f'
    """
    absorbed = absorb(data)

    tree_outputs: List[List[int]] = []
    for tree_id in range(NUM_TREES):
        static_nav = _static_nav_bits(absorbed, tree_id)
        tree_state = [
            (absorbed[j] ^ TREE_IVS[tree_id][j]) & MASK64
            for j in range(STATE_WORDS)
        ]
        tree_outputs.append(_traverse_tree(tree_id, static_nav, tree_state))

    final = _combine_forest(tree_outputs)
    return struct.pack("<4Q", *(final[i] & MASK64 for i in range(RATE_WORDS)))


def foresthash_hex(data: bytes) -> str:
    """Compute the ForestHash-256 digest and return it as a hex string.

    Convenience wrapper around :func:`foresthash`.
    """
    return foresthash(data).hex()


# ═══════════════════════════════════════════════════════════════════════
#  Analysis Helper
# ═══════════════════════════════════════════════════════════════════════

def get_full_path(
    data: bytes, tree_id: int,
) -> Tuple[List[int], List[int]]:
    """Return ``(static_bits, dynamic_bits)`` for *data* in *tree_id*.

    Useful for analysing path diversity and path-coupling properties.
    """
    absorbed = absorb(data)
    static_nav = _static_nav_bits(absorbed, tree_id)

    state = [
        (absorbed[j] ^ TREE_IVS[tree_id][j]) & MASK64
        for j in range(STATE_WORDS)
    ]
    rots = ROTATIONS[tree_id]
    dynamic_nav: List[int] = []

    # replay static phase
    for depth in range(STATIC_DEPTH):
        direction = static_nav[depth]
        c_l = NODE_CONSTANTS[tree_id][depth][0]
        c_r = NODE_CONSTANTS[tree_id][depth][1]
        left  = node_mix_left(list(state),  c_l, rots)
        right = node_mix_right(list(state), c_r, rots)
        state = [ct_select64(direction, right[i], left[i])
                 for i in range(STATE_WORDS)]

    # replay dynamic phase
    for depth in range(STATIC_DEPTH, TREE_DEPTH):
        direction = _dynamic_nav_bit(state, depth, tree_id)
        dynamic_nav.append(direction)
        c_l = NODE_CONSTANTS[tree_id][depth][0]
        c_r = NODE_CONSTANTS[tree_id][depth][1]
        left  = node_mix_left(list(state),  c_l, rots)
        right = node_mix_right(list(state), c_r, rots)
        state = [ct_select64(direction, right[i], left[i])
                 for i in range(STATE_WORDS)]

    return static_nav, dynamic_nav


# ═══════════════════════════════════════════════════════════════════════
#  Quick Self-Test  (python -m foresthash  or  python foresthash.py)
# ═══════════════════════════════════════════════════════════════════════

_TEST_VECTORS = {
    b"":            "49325a6986d22f83fedad6ccb3a3026f5e248aec386bf8208ae4da248e721d1f",
    b"hello":       "393718e772bbbe8de0b3ecd5a47e02927c4f5117fb683b903f69d4ca59a37d9f",
    b"Hello":       "bd7dca7cdd3b9a081bc0dea5e599559912a2576d67c297cf9870619d5132fca7",
    b"hello world": "89e6d0772c1fe1f5d2bcf4481543744ebc910549d822d723e4e9701be317cfbe",
}


def _self_test() -> bool:
    """Verify test vectors.  Returns True if all pass."""
    ok = True
    for msg, expected_hex in _TEST_VECTORS.items():
        got = foresthash_hex(msg)
        status = "OK" if got == expected_hex else "FAIL"
        if status == "FAIL":
            ok = False
        print(f"  {status}  {msg!r:30s} → {got[:32]}...")
    return ok


if __name__ == "__main__":
    import sys

    print(f"ForestHash-256 v{__version__}  —  reference implementation")
    print("=" * 60)

    if len(sys.argv) > 1 and sys.argv[1] == "--test":
        print("\nTest vectors:")
        passed = _self_test()
        sys.exit(0 if passed else 1)

    if len(sys.argv) > 1 and sys.argv[1] != "--test":
        # hash the argument
        data = sys.argv[1].encode()
        print(f"  Input : {data!r}")
        print(f"  Hash  : {foresthash_hex(data)}")
        sys.exit(0)

    # default: print all test vectors
    print("\nTest vectors:")
    _self_test()
