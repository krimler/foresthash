#!/usr/bin/env python3
"""
ForestHash-256 v0.1  —  Numba-Accelerated Reference Implementation
====================================================================

Numerically identical to the pure-Python ``foresthash.py``.  All hot
paths are compiled to machine code via Numba ``@njit``, giving
~50-100× speedup over the interpreter.

Architecture (unchanged from pure-Python version)
--------------------------------------------------
1. Sponge absorption  (512-bit state = 256-bit rate + 256-bit capacity)
2. Forest traversal   (T=8 trees, D=32 depth, K=8 static + L=24 dynamic)
3. Combination        (alternating XOR / add / rotated-XOR + final perm)
4. Squeezing          (extract 256-bit rate)

Usage
-----
    from foresthash_numba import foresthash, foresthash_hex

    h = foresthash(b"hello world")          # bytes  (32 B)
    s = foresthash_hex(b"hello world")      # hex string (64 chars)

First call triggers JIT compilation (~2-5 s).  Subsequent calls are fast.

    from foresthash_numba import foresthash_batch
    hashes = foresthash_batch([b"msg1", b"msg2", ...])   # list[bytes]

WARNING — Research prototype.  Not for production use.
"""

from __future__ import annotations

import hashlib
import struct
from typing import List, Tuple

import numpy as np
from numba import njit, types
from numba.extending import overload

__all__ = [
    "foresthash",
    "foresthash_hex",
    "foresthash_batch",
    "foresthash_core",
    "absorb_core",
    "permute_512",
    "node_mix_left",
    "node_mix_right",
    "get_full_path",
    "warmup",
    # constants (numpy arrays)
    "BASE_IV",
    "TREE_IVS",
    "NODE_CONSTANTS",
    "ROUND_CONSTANTS",
    "ROTATIONS",
]

__version__ = "0.1.0-numba"

# ═══════════════════════════════════════════════════════════════════════
#  Parameters
# ═══════════════════════════════════════════════════════════════════════

NUM_TREES:      int = 8
TREE_DEPTH:     int = 32
STATIC_DEPTH:   int = 8
DYNAMIC_DEPTH:  int = 24   # TREE_DEPTH - STATIC_DEPTH
RATE_WORDS:     int = 4
CAPACITY_WORDS: int = 4
STATE_WORDS:    int = 8
PERM_ROUNDS:    int = 8

_U = np.uint64          # shorthand for casting


# ═══════════════════════════════════════════════════════════════════════
#  Constant Derivation  (runs once at import time — pure Python + hashlib)
# ═══════════════════════════════════════════════════════════════════════

_BASE_IV_LIST: List[int] = [
    0x6A09E667F3BCC908, 0xBB67AE8584CAA73B,
    0x3C6EF372FE94F82B, 0xA54FF53A5F1D36F1,
    0x510E527FADE682D1, 0x9B05688C2B3E6C1F,
    0x1F83D9ABFB41BD6B, 0x5BE0CD19137E2179,
]

BASE_IV = np.array(_BASE_IV_LIST, dtype=np.uint64)


def _derive_tree_ivs() -> np.ndarray:
    """Shape (8, 8) uint64."""
    out = np.empty((NUM_TREES, STATE_WORDS), dtype=np.uint64)
    for t in range(NUM_TREES):
        for j in range(STATE_WORDS):
            seed = struct.pack("<IIQ", t, j, _BASE_IV_LIST[j])
            h = hashlib.sha256(seed).digest()
            out[t, j] = struct.unpack("<Q", h[:8])[0]
    return out

TREE_IVS = _derive_tree_ivs()


def _derive_node_constants() -> np.ndarray:
    """Shape (8, 32, 2) uint64."""
    out = np.empty((NUM_TREES, TREE_DEPTH, 2), dtype=np.uint64)
    for t in range(NUM_TREES):
        for d in range(TREE_DEPTH):
            for b in range(2):
                seed = struct.pack("<III", t, d, b)
                h = hashlib.sha256(seed).digest()
                out[t, d, b] = struct.unpack("<Q", h[:8])[0]
    return out

NODE_CONSTANTS = _derive_node_constants()


def _derive_round_constants() -> np.ndarray:
    """Shape (4, 2) uint64 — [dr][0]=rate, [dr][1]=cap."""
    n_dr = PERM_ROUNDS // 2
    out = np.empty((n_dr, 2), dtype=np.uint64)
    for dr in range(n_dr):
        sr = struct.pack("<8sII", b"FH256_RC", dr, 0)
        sc = struct.pack("<8sII", b"FH256_RC", dr, 1)
        out[dr, 0] = struct.unpack("<Q", hashlib.sha256(sr).digest()[:8])[0]
        out[dr, 1] = struct.unpack("<Q", hashlib.sha256(sc).digest()[:8])[0]
    return out

ROUND_CONSTANTS = _derive_round_constants()


_ROTATIONS_LIST = [
    (7,  13, 19, 31),
    (11, 17, 23, 37),
    (5,  14, 21, 29),
    (9,  16, 25, 33),
    (6,  12, 20, 41),
    (8,  15, 22, 35),
    (10, 18, 27, 39),
    (13, 19, 24, 43),
]

ROTATIONS = np.array(_ROTATIONS_LIST, dtype=np.int64)  # int for shift amounts


# ═══════════════════════════════════════════════════════════════════════
#  Core Numba Functions
# ═══════════════════════════════════════════════════════════════════════

@njit(cache=True)
def _rotl64(x, n):
    """Left-rotate uint64 x by n bits."""
    return (x << _U(n)) | (x >> _U(64 - n))


@njit(cache=True)
def _ct_select64(cond, v1, v0):
    """Constant-time select: v1 if cond=1, v0 if cond=0."""
    mask = _U(0) - _U(cond & 1)   # 0xFFF...F if cond=1, else 0
    return (v1 & mask) | (v0 & ~mask)


# ──────────────────────────────────────────────────────────────────────
#  Permutation
# ──────────────────────────────────────────────────────────────────────

@njit(cache=True)
def _quarter_round(s, a, b, c, d, r1, r2, r3, r4):
    """In-place quarter-round on state array s."""
    s[a] = s[a] + s[b]
    s[d] = _rotl64(s[d] ^ s[a], r1)
    s[c] = s[c] + s[d]
    s[b] = _rotl64(s[b] ^ s[c], r2)
    s[a] = s[a] + s[b]
    s[d] = _rotl64(s[d] ^ s[a], r3)
    s[c] = s[c] + s[d]
    s[b] = _rotl64(s[b] ^ s[c], r4)


@njit(cache=True)
def permute_512(state, rounds, rc):
    """512-bit ARX permutation with round constants.

    Parameters
    ----------
    state  : uint64[8]  — input (copied internally)
    rounds : int         — total rounds (must be even)
    rc     : uint64[N,2] — round constants (N ≥ rounds//2)

    Returns
    -------
    uint64[8] — permuted state
    """
    s = state.copy()
    n_dr = rounds // 2
    for dr in range(n_dr):
        # round constant injection
        if dr < rc.shape[0]:
            s[0] ^= rc[dr, 0]
            s[4] ^= rc[dr, 1]
        # column rounds
        _quarter_round(s, 0, 2, 4, 6, 16, 32, 24, 48)
        _quarter_round(s, 1, 3, 5, 7,  7, 41, 19, 37)
        # diagonal rounds
        _quarter_round(s, 0, 3, 5, 6, 12, 25, 33, 43)
        _quarter_round(s, 1, 2, 4, 7, 11, 29, 20, 35)
    return s


# ──────────────────────────────────────────────────────────────────────
#  Sponge Absorption
# ──────────────────────────────────────────────────────────────────────

@njit(cache=True)
def absorb_core(blocks, n_blocks, msg_len, base_iv, rc):
    """Absorb pre-padded message blocks.

    Parameters
    ----------
    blocks   : uint64[N, 4] — padded message as rate-sized blocks
    n_blocks : int
    msg_len  : int           — original message length in bytes
    base_iv  : uint64[8]
    rc       : uint64[4, 2]  — round constants

    Returns
    -------
    uint64[8] — absorbed state
    """
    state = base_iv.copy()
    # personalise capacity
    state[4] ^= _U(8)    # NUM_TREES
    state[5] ^= _U(32)   # TREE_DEPTH
    state[6] ^= _U(8)    # STATIC_DEPTH
    state[7] ^= _U(msg_len)

    for i in range(n_blocks):
        for j in range(4):
            state[j] ^= blocks[i, j]
        state = permute_512(state, 8, rc)

    return state


# ──────────────────────────────────────────────────────────────────────
#  Node Mixing
# ──────────────────────────────────────────────────────────────────────

@njit(cache=True)
def node_mix_left(state, constant, r1, r2, r3, r4):
    """Left-child: forward cascade s0→s1→s2→s3 + capacity feedback.

    Returns new state (does not modify input).
    """
    s = state.copy()
    s[0] = _rotl64((s[0] + s[1]) ^ constant, r1)
    s[1] = _rotl64((s[1] ^ s[2]) + s[0], r2)
    s[2] = _rotl64((s[2] + s[3]) ^ s[1], r3)
    s[3] = _rotl64((s[3] ^ s[0]) + s[2], r4)
    s[4] ^= s[0]
    s[5]  = s[5] + s[1]
    s[6] ^= s[2]
    s[7]  = s[7] + s[3]
    return s


@njit(cache=True)
def node_mix_right(state, constant, r1, r2, r3, r4):
    """Right-child: reverse cascade s3→s2→s1→s0 + capacity feedback.

    Returns new state (does not modify input).
    """
    s = state.copy()
    s[3] = _rotl64((s[3] + s[0]) ^ constant, r4)
    s[2] = _rotl64((s[2] ^ s[3]) + s[1], r3)
    s[1] = _rotl64((s[1] + s[2]) ^ s[0], r2)
    s[0] = _rotl64((s[0] ^ s[3]) + s[1], r1)
    s[7] ^= s[3]
    s[6]  = s[6] + s[2]
    s[5] ^= s[1]
    s[4]  = s[4] + s[0]
    return s


# ──────────────────────────────────────────────────────────────────────
#  Navigation Bits
# ──────────────────────────────────────────────────────────────────────

@njit(cache=True)
def _static_nav_bits(absorbed, tree_id, tree_ivs, rc):
    """Compute K=8 static navigation bits for one tree.

    Returns int8[8] array of bits.
    """
    mixed = np.empty(8, dtype=np.uint64)
    for j in range(8):
        mixed[j] = absorbed[j] ^ tree_ivs[tree_id, j]
    mixed = permute_512(mixed, 4, rc)  # half-round mixing

    bits = np.empty(8, dtype=np.int8)
    for d in range(8):
        word_idx = d % 8
        bit_idx = (d * 7 + tree_id * 3) % 64
        bits[d] = np.int8((mixed[word_idx] >> _U(bit_idx)) & _U(1))
    return bits


@njit(cache=True)
def _dynamic_nav_bit(state, depth, tree_id):
    """Extract one dynamic navigation bit from capacity."""
    word = 4 + (depth % 4)
    bit = (depth * 13 + tree_id * 7) % 64
    return np.int64((state[word] >> _U(bit)) & _U(1))


# ──────────────────────────────────────────────────────────────────────
#  Tree Traversal
# ──────────────────────────────────────────────────────────────────────

@njit(cache=True)
def _traverse_tree(tree_id, static_nav, initial_state,
                   node_consts, rots, rc):
    """Traverse one tree root-to-leaf, returning the leaf state.

    Constant-time: both children computed at every node.
    """
    state = initial_state.copy()
    r1 = rots[tree_id, 0]
    r2 = rots[tree_id, 1]
    r3 = rots[tree_id, 2]
    r4 = rots[tree_id, 3]

    for depth in range(32):
        if depth < 8:
            direction = np.int64(static_nav[depth])
        else:
            direction = _dynamic_nav_bit(state, depth, tree_id)

        c_left  = node_consts[tree_id, depth, 0]
        c_right = node_consts[tree_id, depth, 1]

        left  = node_mix_left(state,  c_left,  r1, r2, r3, r4)
        right = node_mix_right(state, c_right, r1, r2, r3, r4)

        for i in range(8):
            state[i] = _ct_select64(direction, right[i], left[i])

    return state


# ──────────────────────────────────────────────────────────────────────
#  Forest Combination
# ──────────────────────────────────────────────────────────────────────

@njit(cache=True)
def _combine_forest(tree_outputs, rc):
    """Merge 8 tree outputs → single state via alternating ops + final perm.

    tree_outputs : uint64[8, 8]  — tree_outputs[t] is the 8-word output of tree t
    """
    combined = tree_outputs[0].copy()

    for t in range(1, 8):
        for i in range(8):
            if t % 3 == 0:
                combined[i] ^= tree_outputs[t, i]
            elif t % 3 == 1:
                combined[i] = combined[i] + tree_outputs[t, i]
            else:
                combined[i] ^= _rotl64(tree_outputs[t, i], (t * 11) % 64)
            combined[i] = _rotl64(combined[i], (t * 7 + i * 5) % 64)

    return permute_512(combined, 8, rc)


# ──────────────────────────────────────────────────────────────────────
#  Complete Hash  (Numba core)
# ──────────────────────────────────────────────────────────────────────

@njit(cache=True)
def foresthash_core(blocks, n_blocks, msg_len,
                    base_iv, tree_ivs, node_consts, rots, rc):
    """Full ForestHash-256 on pre-padded blocks.

    Returns uint64[4] — the 256-bit hash as four rate words.
    """
    absorbed = absorb_core(blocks, n_blocks, msg_len, base_iv, rc)

    tree_outputs = np.empty((8, 8), dtype=np.uint64)

    for tree_id in range(8):
        static_nav = _static_nav_bits(absorbed, tree_id, tree_ivs, rc)
        tree_state = np.empty(8, dtype=np.uint64)
        for j in range(8):
            tree_state[j] = absorbed[j] ^ tree_ivs[tree_id, j]
        tree_outputs[tree_id] = _traverse_tree(
            tree_id, static_nav, tree_state,
            node_consts, rots, rc,
        )

    final = _combine_forest(tree_outputs, rc)
    return final[:4].copy()


# ──────────────────────────────────────────────────────────────────────
#  Path Analysis Helper (Numba core)
# ──────────────────────────────────────────────────────────────────────

@njit(cache=True)
def _get_full_path_core(absorbed, tree_id,
                        tree_ivs, node_consts, rots, rc):
    """Return (static_bits[8], dynamic_bits[24]) for one tree.

    Both returned as int8 arrays.
    """
    static_nav = _static_nav_bits(absorbed, tree_id, tree_ivs, rc)

    state = np.empty(8, dtype=np.uint64)
    for j in range(8):
        state[j] = absorbed[j] ^ tree_ivs[tree_id, j]

    r1 = rots[tree_id, 0]
    r2 = rots[tree_id, 1]
    r3 = rots[tree_id, 2]
    r4 = rots[tree_id, 3]

    dynamic_nav = np.empty(24, dtype=np.int8)

    for depth in range(32):
        if depth < 8:
            direction = np.int64(static_nav[depth])
        else:
            direction = _dynamic_nav_bit(state, depth, tree_id)
            dynamic_nav[depth - 8] = np.int8(direction)

        c_left  = node_consts[tree_id, depth, 0]
        c_right = node_consts[tree_id, depth, 1]
        left  = node_mix_left(state,  c_left,  r1, r2, r3, r4)
        right = node_mix_right(state, c_right, r1, r2, r3, r4)
        for i in range(8):
            state[i] = _ct_select64(direction, right[i], left[i])

    return static_nav, dynamic_nav


# ═══════════════════════════════════════════════════════════════════════
#  Python Wrappers (byte I/O, padding)
# ═══════════════════════════════════════════════════════════════════════

def _pad_and_block(msg: bytes) -> Tuple[np.ndarray, int]:
    """Pad message and return (blocks[N,4] uint64, n_blocks)."""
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


def foresthash(data: bytes) -> bytes:
    """Compute the ForestHash-256 digest of *data*.

    Parameters
    ----------
    data : bytes
        Arbitrary-length message.

    Returns
    -------
    bytes
        32-byte (256-bit) hash.

    Examples
    --------
    >>> foresthash(b"hello").hex()
    '393718e772bbbe8de0b3ecd5a47e02927c4f5117fb683b903f69d4ca59a37d9f'
    """
    blocks, n_blocks = _pad_and_block(data)
    result = foresthash_core(
        blocks, n_blocks, len(data),
        BASE_IV, TREE_IVS, NODE_CONSTANTS, ROTATIONS, ROUND_CONSTANTS,
    )
    return struct.pack("<4Q", result[0], result[1], result[2], result[3])


def foresthash_hex(data: bytes) -> str:
    """Return ForestHash-256 digest as a 64-character hex string."""
    return foresthash(data).hex()


def foresthash_batch(messages: List[bytes]) -> List[bytes]:
    """Hash multiple messages.  Useful for experiments.

    Amortises the JIT warmup across many calls.
    """
    return [foresthash(m) for m in messages]


def get_full_path(
    data: bytes, tree_id: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return ``(static_bits[8], dynamic_bits[24])`` for analysis.

    Both are int8 numpy arrays with values 0 or 1.
    """
    blocks, n_blocks = _pad_and_block(data)
    absorbed = absorb_core(
        blocks, n_blocks, len(data), BASE_IV, ROUND_CONSTANTS,
    )
    return _get_full_path_core(
        absorbed, tree_id,
        TREE_IVS, NODE_CONSTANTS, ROTATIONS, ROUND_CONSTANTS,
    )


def absorb(data: bytes) -> np.ndarray:
    """Absorb *data* and return the 8-word state as uint64[8].

    Convenience wrapper for analysis code.
    """
    blocks, n_blocks = _pad_and_block(data)
    return absorb_core(blocks, n_blocks, len(data), BASE_IV, ROUND_CONSTANTS)


# ═══════════════════════════════════════════════════════════════════════
#  JIT Warmup
# ═══════════════════════════════════════════════════════════════════════

def warmup() -> None:
    """Trigger JIT compilation on a dummy input.

    Call this once before timing experiments.  Takes ~2-5 s.
    """
    _ = foresthash(b"warmup")
    _ = get_full_path(b"warmup", 0)


# ═══════════════════════════════════════════════════════════════════════
#  Self-Test & CLI
# ═══════════════════════════════════════════════════════════════════════

_TEST_VECTORS = {
    b"":            "49325a6986d22f83fedad6ccb3a3026f5e248aec386bf8208ae4da248e721d1f",
    b"hello":       "393718e772bbbe8de0b3ecd5a47e02927c4f5117fb683b903f69d4ca59a37d9f",
    b"Hello":       "bd7dca7cdd3b9a081bc0dea5e599559912a2576d67c297cf9870619d5132fca7",
    b"hello world": "89e6d0772c1fe1f5d2bcf4481543744ebc910549d822d723e4e9701be317cfbe",
}


def _self_test() -> bool:
    """Verify test vectors; returns True on success."""
    import time
    print(f"ForestHash-256 v{__version__}")
    print("=" * 60)
    print("Compiling (first call)...")
    t0 = time.perf_counter()
    warmup()
    print(f"  JIT warmup: {time.perf_counter() - t0:.2f}s\n")

    ok = True
    for msg, expected in _TEST_VECTORS.items():
        got = foresthash_hex(msg)
        status = "OK" if got == expected else "FAIL"
        if status == "FAIL":
            ok = False
        print(f"  {status}  {msg!r:30s} → {got[:32]}...")

    # quick speed check
    print()
    t0 = time.perf_counter()
    n = 1000
    for i in range(n):
        foresthash(str(i).encode())
    elapsed = time.perf_counter() - t0
    us_per = elapsed / n * 1e6
    print(f"  Speed: {us_per:.1f} µs/hash ({n} hashes in {elapsed:.2f}s)")
    print(f"  Speedup vs pure Python (~1400 µs): ~{1400/us_per:.0f}×")

    return ok


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "--test":
        ok = _self_test()
        sys.exit(0 if ok else 1)
    elif len(sys.argv) > 1:
        data = sys.argv[1].encode()
        warmup()
        print(foresthash_hex(data))
    else:
        _self_test()
