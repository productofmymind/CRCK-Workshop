"""A deflate packer that spends time to save bytes: the output is ordinary deflate, which any zlib unpacks to the same bytes.

zlib takes the longest match it comes across and starts a new block every fixed number of symbols. Here, as in zopfli:
  * for every position the nearest match of each length is known (`_matches`);
  * the cheapest sequence of literals and matches is found from what the symbols really cost (`_parse`), which depends on that sequence, so it
    is repeated a few times;
  * the blocks, each with its own Huffman codes, are cut where that makes the total smallest (`_split`).
Everything runs in numpy: the search for the cheapest sequence steps through many stretches of the data side by side.
"""
import heapq
import zlib
from concurrent.futures import ThreadPoolExecutor

import numpy as np

WINDOW = 32768
LENGTHS = (3, 4, 5, 6, 7, 8, 9, 11, 13, 17, 24, 33, 65, 129, 258)  # match lengths looked up; lengths in between come from extending those
CHUNK = 1 << 19      # searched on its own (with the 32 KB before it); a few at a time
POS_BITS = 21        # enough for a position in a chunk; three such numbers fit in 63 bits
LANE = 1024          # bytes per stretch of the side-by-side search
AHEAD = 320          # how far a stretch looks past its end, so that its last choices are as good as the others
UNIT = 2048          # blocks start at multiples of this
MAX_UNITS = 128      # and are at most this many units long
HEADER_BITS = 480    # about what a block's code tables take
PASSES = 3
PART = 1 << 23       # this much is held in memory at a time (about 45 bytes per byte)

_LEN_BASE = np.array([3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258])
_LEN_EXTRA = np.array([0] * 8 + [1] * 4 + [2] * 4 + [3] * 4 + [4] * 4 + [5] * 4 + [0])
_DIST_BASE = np.array([1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537, 2049, 3073, 4097, 6145,
                       8193, 12289, 16385, 24577])
_DIST_EXTRA = np.array([0, 0] + [i // 2 for i in range(28)])
_LEN_SYM = np.searchsorted(_LEN_BASE, np.arange(259), side="right") - 1          # length -> index into the tables above
_DIST_SYM = (np.searchsorted(_DIST_BASE, np.arange(WINDOW + 1), side="right") - 1).astype(np.uint8)
_DIST_SYM[0] = 30                                                                # distance 0: no match
_CL_ORDER = (16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15)
SYMBOLS = 286 + 30                                                               # literals, end, lengths, then distances


def _matches(buf, start):
    """(distances, lengths - 3), both (positions from `start`, len(LENGTHS)): the nearest earlier occurrence of the next L bytes, 0 for none
    within the window, and how far that match really goes (short of the next entry of LENGTHS)."""
    n = len(buf)
    dist = np.zeros((n - start, len(LENGTHS)), np.uint16)
    length = np.zeros((n - start, len(LENGTHS)), np.uint8)
    wide = np.concatenate([buf, np.zeros(4, np.uint8)]).astype(np.int64)
    four = wide[:n] | wide[1:n + 1] << 8 | wide[2:n + 2] << 16 | wide[3:n + 3] << 24
    ids = {}   # length -> a number per position, the same for equal strings
    for j, L in enumerate(LENGTHS):
        m = n - L + 1
        if m <= start:
            break
        if L == 3:
            key = four[:m] & 0xFFFFFF
        elif L == 4:
            key = four[:m]
        else:  # two overlapping shorter strings make a longer one
            half = max(k for k in ids if k < L and 2 * k >= L)
            key = ids[half][:m] << POS_BITS | ids[half][L - half:L - half + m]
        packed = np.sort(key << POS_BITS | np.arange(m))   # equal strings next to each other, in the order they come (one sort of plain numbers)
        order = packed & (1 << POS_BITS) - 1
        packed >>= POS_BITS
        same = packed[1:] == packed[:-1]
        prev = np.zeros(m, np.int64)
        prev[order[1:]] = np.where(same, order[1:] - order[:-1], 0)
        prev[prev >= WINDOW] = 0
        if L in (4, 5, 9, 17, 33, 65, 129):  # number the strings, for the longer ones (each at most twice as long)
            num = np.zeros(m, np.int64)
            num[order[1:]] = np.cumsum(~same)
            ids[L] = num
        d = prev[start:]
        dist[:m - start, j] = d
        live = np.flatnonzero(d)
        at, off, far = live + start, d[live], np.full(len(live), L, np.int64)
        gap = (LENGTHS[j + 1] - 1 if j + 1 < len(LENGTHS) else L) - L
        step = 1 << gap.bit_length() >> 1
        while step:   # binary search for the end of the match: equal numbers mean equal strings
            size = min(k for k in ids if k >= step)
            tail = at + far + step - size
            ok = np.flatnonzero((far + step <= L + gap) & (tail + size <= n))
            ok = ok[ids[size][tail[ok]] == ids[size][tail[ok] - off[ok]]]
            far[ok] += step
            step >>= 1
        ext = np.zeros(m - start, np.int64)
        ext[live] = far - 3
        length[:m - start, j] = ext
    return dist, length


def _parse(data, dist, length, lane_cost):
    """The cheapest token sequence of one chunk: (positions, lengths (1 = literal), distances). lane_cost: (lanes, SYMBOLS) bits per symbol."""
    n = len(data)
    lanes, columns = (n + LANE - 1) // LANE, dist.shape[1]
    whole = lanes * LANE
    lane = np.repeat(np.arange(lanes), LANE)[:n]
    lcost = np.full((lanes, 259), np.inf, np.float32)
    lcost[:, 3:] = lane_cost[:, 257:286][:, _LEN_SYM[3:]] + _LEN_EXTRA[_LEN_SYM[3:]]
    dcost = np.full((lanes, 31), np.inf, np.float32)
    dcost[:, :30] = lane_cost[:, 286:] + _DIST_EXTRA
    # Bits of every literal and match, and where each match leads, laid out as (place in the stretch, stretch): one step reads one row.
    lit = np.zeros(whole, np.float32)                 # past the end of the data everything is free
    lit[:n] = lane_cost[lane, data]
    lit = lit.reshape(lanes, LANE).T.copy()
    bits = np.full((whole, columns), np.inf, np.float32)
    bits[:n] = lcost.ravel().take(lane[:, None] * 259 + 3 + length) + dcost.ravel().take(lane[:, None] * 31 + _DIST_SYM.take(dist))
    bits = bits.reshape(lanes, LANE, columns).transpose(1, 0, 2).copy()
    leads = np.zeros((whole, columns), np.int64)
    leads[:n] = length
    leads += 3
    leads = leads.reshape(lanes, LANE, columns).transpose(1, 0, 2) * lanes + np.arange(lanes)[:, None]
    cost = np.zeros((LANE + AHEAD + 259, lanes), np.float32)   # bits from this place to the end of the stretch
    choice = np.full((LANE, lanes), -1, np.int8)
    flat, row = cost.ravel(), np.arange(lanes) * columns
    for i in range(LANE + AHEAD - 1, -1, -1):
        k, over = (i, 0) if i < LANE else (i - LANE, 1)        # past its end, a stretch reads the start of the next one
        m = lanes - over
        c = flat[i * lanes:].take(leads[k, over:] - over)
        c += bits[k, over:]
        best = c.argmin(1)
        bc = c.take(row[:m] + best)
        l1 = lit[k, over:] + cost[i + 1, :m]
        np.minimum(bc, l1, out=cost[i, :m])
        if not over:
            choice[i] = np.where(bc < l1, best, -1)
    pick = choice.T.ravel()[:n]
    step = np.where(pick < 0, 1, length[np.arange(n), pick].astype(np.int64) + 3).tolist()
    at, i = [], 0
    while i < n:
        at.append(i)
        i += step[i]
    at = np.array(at, np.int64)
    j = pick[at]
    return at, np.where(j < 0, 1, length[at, j].astype(np.int64) + 3), np.where(j < 0, 0, dist[at, j]).astype(np.int64)


def _entropy(h):
    """Bits to write the symbols counted in the last axis with ideal codes."""
    total = h.sum(-1)
    return total * np.log2(np.maximum(total, 1)) - (h * np.log2(np.maximum(h, 1))).sum(-1)


def _split(hist):
    """Units at which the blocks start (and the number of units at the end), for the smallest total. hist: (units, SYMBOLS) counts."""
    n = len(hist)
    acc = np.concatenate([np.zeros((1, SYMBOLS)), np.cumsum(hist, 0)])
    best, back = np.zeros(n + 1), np.zeros(n + 1, np.int64)
    for e in range(1, n + 1):
        s = max(0, e - MAX_UNITS)
        h = acc[e] - acc[s:e]
        h[:, 256] = 1
        used = (h > 0).sum(1)
        c = best[s:e] + _entropy(h[:, :286]) + _entropy(h[:, 286:]) + HEADER_BITS * 0.4 + 2.2 * used
        k = int(c.argmin())
        best[e], back[e] = c[k], s + k
    cuts = [n]
    while cuts[-1]:
        cuts.append(int(back[cuts[-1]]))
    return cuts[::-1]


def _code_lengths(freq, limit):
    """Huffman code lengths, none longer than `limit`."""
    freq = [int(f) for f in freq]
    out = [0] * len(freq)
    used = [i for i, f in enumerate(freq) if f]
    if len(used) < 2:
        for i in (used or [0]):
            out[i] = 1
        return out
    while True:
        heap = [(freq[i], i, (i,)) for i in used]
        heapq.heapify(heap)
        depth = dict.fromkeys(used, 0)
        while len(heap) > 1:
            a, b = heapq.heappop(heap), heapq.heappop(heap)
            for i in a[2] + b[2]:
                depth[i] += 1
            heapq.heappush(heap, (a[0] + b[0], a[1], a[2] + b[2]))
        if max(depth.values()) <= limit:
            break
        freq = [(f + 1) // 2 if f else 0 for f in freq]  # flatter counts give shorter codes
    for i, d in depth.items():
        out[i] = d
    return out


def _codes(lengths):
    """Canonical codes, bit-reversed as deflate writes them."""
    out, code = np.zeros(len(lengths), np.uint64), 0
    for bits in range(1, max(lengths) + 1):
        for i, n in enumerate(lengths):
            if n == bits:
                out[i] = int(format(code, f"0{bits}b")[::-1], 2)
                code += 1
        code <<= 1
    return out


def _header(ll, dl, last):
    """[(value, bits)] of a dynamic block's header."""
    nl = max(257, max(i for i, x in enumerate(ll) if x) + 1)
    nd = max(1, max((i for i, x in enumerate(dl) if x), default=0) + 1)
    seq, runs, i = ll[:nl] + dl[:nd], [], 0
    while i < len(seq):
        x, r = seq[i], 1
        while i + r < len(seq) and seq[i + r] == x:
            r += 1
        i += r
        if x:
            runs.append((x, 0, 0))
            r -= 1
        while r >= 3:
            if x:
                k = min(r, 6)
                k -= (r - k in (1, 2) and k > 5)
                runs.append((16, k - 3, 2))
            elif r >= 11:
                k = min(r, 138)
                runs.append((18, k - 11, 7))
            else:
                k = r
                runs.append((17, k - 3, 3))
            r -= k
        runs += [(x, 0, 0)] * r
    freq = [0] * 19
    for s, _, _ in runs:
        freq[s] += 1
    cl = _code_lengths(freq, 7)
    if sum(1 for x in cl if x) < 2:  # an incomplete code is not allowed here
        cl[1 if cl[0] else 0] = 1
    code = _codes(cl)
    nc = max(4, max(k for k, s in enumerate(_CL_ORDER) if cl[s]) + 1)
    out = [(int(last), 1), (2, 2), (nl - 257, 5), (nd - 1, 5), (nc - 4, 4)] + [(cl[s], 3) for s in _CL_ORDER[:nc]]
    for s, extra, bits in runs:
        out += [(int(code[s]), cl[s])] + ([(extra, bits)] if bits else [])
    return out


def _write(values, bits):
    """The values, each in its number of bits, lowest bit first."""
    parts, carry = [], np.zeros(0, np.uint8)
    for s in range(0, len(values), 1 << 18):  # in pieces: one entry per bit takes room
        v, b = values[s:s + (1 << 18)], bits[s:s + (1 << 18)]
        ends = np.cumsum(b)
        k = np.arange(ends[-1]) - np.repeat(ends - b, b)
        one = np.concatenate([carry, (np.repeat(v, b) >> k.astype(np.uint64) & np.uint64(1)).astype(np.uint8)])
        cut = len(one) // 8 * 8
        parts.append(np.packbits(one[:cut], bitorder="little").tobytes())
        carry = one[cut:]
    return b"".join(parts) + np.packbits(carry, bitorder="little").tobytes()


def _encode(data, at, ln, ds, cuts):
    lit = ln == 1
    ls = np.where(lit, data[at], 257 + _LEN_SYM[ln])
    dsym = _DIST_SYM[ds].astype(np.int64)
    values, bits = [], []
    for a, b in zip(cuts, cuts[1:]):
        s, e = np.searchsorted(at, (a * UNIT, b * UNIT))
        if s == e and b != cuts[-1]:
            continue
        m = ~lit[s:e]
        lf = np.bincount(ls[s:e], minlength=286)
        lf[256] = 1
        ll, dl = _code_lengths(lf, 15), _code_lengths(np.bincount(dsym[s:e][m], minlength=30), 15)
        head = _header(ll, dl, b == cuts[-1])
        lc, dc = _codes(ll), _codes(dl)
        ll, dl = np.array(ll), np.array(dl)
        v, n = lc[ls[s:e]].copy(), ll[ls[s:e]].copy()
        k, d, q = _LEN_SYM[ln[s:e][m]], ds[s:e][m], dsym[s:e][m]
        x, w = v[m], n[m]
        for val, size in ((ln[s:e][m] - _LEN_BASE[k], _LEN_EXTRA[k]), (dc[q], dl[q]), (d - _DIST_BASE[q], _DIST_EXTRA[q])):
            x |= val.astype(np.uint64) << w.astype(np.uint64)
            w = w + size
        v[m], n[m] = x, w
        values += [np.array([h[0] for h in head], np.uint64), v, lc[256:257]]
        bits += [np.array([h[1] for h in head], np.int64), n, ll[256:257]]
    return _write(np.concatenate(values), np.concatenate(bits))


def _count(data, at, ln, ds, units):
    """(units, SYMBOLS): how often each unit uses each symbol."""
    m = ln > 1
    unit = at // UNIT * SYMBOLS
    sym = np.concatenate([unit + np.where(m, 257 + _LEN_SYM[ln], data[at]), unit[m] + 286 + _DIST_SYM[ds[m]]])
    return np.bincount(sym, minlength=units * SYMBOLS).reshape(units, SYMBOLS).astype(np.float64)


def _symbol_bits(hist, cuts):
    """Bits per symbol for every unit, from the counts of the block it is in."""
    h = np.stack([hist[a:b].sum(0) for a, b in zip(cuts, cuts[1:])])
    h[:, 256] = 1
    bits = np.empty_like(h)
    for a, b in ((0, 286), (286, SYMBOLS)):   # a symbol the block does not use costs as if it came up half a time
        total = np.maximum(h[:, a:b].sum(1, keepdims=True), 1)
        bits[:, a:b] = np.log2(total) - np.log2(np.maximum(h[:, a:b], 0.5))
    return np.repeat(np.maximum(bits, 0.3), np.diff(cuts), axis=0)


def _tokens(pool, data, start, end):
    """The token sequence of data[start:end]: (positions, lengths, distances)."""
    chunks = [(s, min(end, s + CHUNK)) for s in range(start, end, CHUNK)]
    found = list(pool.map(lambda c: _matches(data[max(0, c[0] - WINDOW):c[1]], min(c[0], WINDOW)), chunks))
    units = (end - start + UNIT - 1) // UNIT
    bits = np.full((units, SYMBOLS), 7.0)     # before anything is known: literals 7 bits, lengths 6, distances 5
    bits[:, 257:286], bits[:, 286:] = 6.0, 5.0
    for i in range(PASSES):
        lanes = np.repeat(bits, UNIT // LANE, axis=0).astype(np.float32)
        got = list(pool.map(lambda c, f: _parse(data[c[0]:c[1]], *f, lanes[(c[0] - start) // LANE:(c[1] - start + LANE - 1) // LANE]),
                            chunks, found))
        at = np.concatenate([g[0] + c[0] for g, c in zip(got, chunks)])
        ln, ds = np.concatenate([g[1] for g in got]), np.concatenate([g[2] for g in got])
        if i < PASSES - 1:
            hist = _count(data[start:end], at - start, ln, ds, units)
            bits = _symbol_bits(hist, _split(hist))
    return at, ln, ds


def pack(raw):
    """`raw` as a deflate stream, or None when it does not unpack to the same bytes (never seen; the caller then keeps what it has)."""
    if not raw:
        return None
    data = np.frombuffer(raw, np.uint8)
    with ThreadPoolExecutor(3) as pool:
        parts = [_tokens(pool, data, s, min(len(data), s + PART)) for s in range(0, len(data), PART)]
    at, ln, ds = (np.concatenate(x) for x in zip(*parts))
    out = _encode(data, at, ln, ds, _split(_count(data, at, ln, ds, (len(data) + UNIT - 1) // UNIT)))
    try:
        return out if zlib.decompress(out, -15) == raw else None
    except zlib.error:
        return None
