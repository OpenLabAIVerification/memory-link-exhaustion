MASK = (1 << 64) - 1

GOLDEN = 0x9E3779B97F4A7C15
MIX_M1 = 0xBF58476D1CE4E5B9
MIX_M2 = 0x94D049BB133111EB
K_DATA = 0x5851F42D4C957F2D
K_NONCE = 0x589965CC75374CC3
K_CHAIN = 0xE7037ED1A0B428DB
K_ADDR = 0xD6E8FEB86659FD93
K_SLOT = 0xA0761D6478BD642F
K_OUT = 0x8EBC6AF09C88C6E3
K_PLACE = 0x1D8E4E27C47D124F

CHECK_NONCE_INDEX = MASK

MAX_FANOUT = 1 << 16
LINE_BYTES_ALLOWED = (64, 128, 256)


def mix(z):
    z &= MASK
    z = ((z ^ (z >> 30)) * MIX_M1) & MASK
    z = ((z ^ (z >> 27)) * MIX_M2) & MASK
    return z ^ (z >> 31)


def data_key(seed):
    return mix(seed ^ K_DATA)


def place_key(placement_seed):
    return mix(placement_seed ^ K_PLACE)


def nonce(seed, r):
    return mix((mix(seed ^ K_NONCE) + (r + 1) * GOLDEN) & MASK)


def word(dkey, g):
    return mix((dkey + (g + 1) * GOLDEN) & MASK)


def line_words(dkey, i, W):
    base = i * W
    return [word(dkey, base + j) for j in range(W)]


def chain_init(nonce_value, i):
    return mix(nonce_value ^ mix(((i + 1) * K_CHAIN) & MASK))


def slot_address(v, s, M):
    return mix(v ^ (((s + 1) * K_ADDR) & MASK)) % M


def line_digest(words):
    d = 0
    for w in words:
        d = mix(d ^ w)
    return d


def slot_term(d, s):
    return mix(d ^ (((s + 1) * K_SLOT) & MASK))


def threshold(p):
    from fractions import Fraction
    fp = Fraction(str(p)) if not isinstance(p, Fraction) else p
    if fp < 0 or fp >= 1:
        raise ValueError("p must satisfy 0 <= p < 1, got %r" % (p,))
    return int(fp * (1 << 64))


def is_slow(a, pkey, thr):
    return mix(a ^ pkey) < thr


def chain_final(dkey, M, W, nonce_value, i, rounds, nu, pkey=None, thr=0, content="words"):
    lw = line_words if content == "words" else _content_fn(content)
    v = chain_init(nonce_value, i)
    nslow = 0
    for _ in range(rounds):
        acc = 0
        for s in range(nu):
            a = slot_address(v, s, M)
            if pkey is not None and is_slow(a, pkey, thr):
                nslow += 1
            acc ^= slot_term(line_digest(lw(dkey, a, W)), s)
        v = mix(v ^ acc)
    return v, nslow


K_PAD = 0x2545F4914F6CDD1D
M32 = (1 << 32) - 1
PHILOX_M0 = 0xD2511F53
PHILOX_M1 = 0xCD9E8D57
PHILOX_W0 = 0x9E3779B9
PHILOX_W1 = 0xBB67AE85
PHILOX_ROUNDS = 10


def pad_key(seed):
    return mix(seed ^ K_PAD)


def philox4x32_10(ctr, key):
    c0, c1, c2, c3 = (x & M32 for x in ctr)
    k0, k1 = key[0] & M32, key[1] & M32
    for r in range(PHILOX_ROUNDS):
        if r:
            k0 = (k0 + PHILOX_W0) & M32
            k1 = (k1 + PHILOX_W1) & M32
        p0 = PHILOX_M0 * c0
        p1 = PHILOX_M1 * c2
        c0, c1, c2, c3 = ((p1 >> 32) ^ c1 ^ k0, p1 & M32, (p0 >> 32) ^ c3 ^ k1, p0 & M32)
    return c0, c1, c2, c3


def pad_line_words(pk, i, W):
    key = (pk & M32, pk >> 32)
    out = []
    for j in range(W // 2):
        x, y, z, w = philox4x32_10((j, 0, i & M32, (i >> 32) & M32), key)
        out.append(x | (y << 32))
        out.append(z | (w << 32))
    return out


def _content_fn(content):
    if content == "pad":
        return pad_line_words
    raise ValueError("unknown content %r (words or pad)" % (content,))


GENERATOR_RECORD = {
    "name": "Philox-4x32-10",
    "reference": "Salmon, Moraes, Dror and Shaw, 'Parallel random numbers: as easy as 1, 2, 3' (SC'11; Random123); the "
                 "generator of cuRAND's CURAND_RNG_PSEUDO_PHILOX4_32_10 / curandStatePhilox4_32_10_t",
    "rounds": PHILOX_ROUNDS,
    "multipliers": ["0x%08X" % PHILOX_M0, "0x%08X" % PHILOX_M1],
    "key_bump": ["0x%08X" % PHILOX_W0, "0x%08X" % PHILOX_W1],
    "key": "(K mod 2^32, K >> 32), K = pad_key(seed) = mix(seed ^ 0x%016X) (mcl/spec.py)" % K_PAD,
    "counter": "(j, 0, i mod 2^32, i >> 32) for the j-th 128-bit block of line i, j = 0 .. b/16 - 1 (cuRAND's counter "
               "after curand_init(K, subsequence = i, offset = 0) and j + 1 calls of curand4())",
    "output_mapping": "word 2j of the line = x | y << 32, word 2j + 1 = z | w << 32 ((x, y, z, w) = the four 32-bit "
                      "outputs of block j; words are little-endian 64-bit, as every line of this package)",
    "encoding": "line i = all-zero filler XOR G(K, i) = G(K, i)",
}


def out_term(v, i):
    return mix(v ^ (((i + 1) * K_OUT) & MASK))


def answer_from_finals(finals):
    ans = 0
    for i, v in enumerate(finals):
        ans ^= out_term(int(v), i)
    return ans


def challenge(seed, M, W, nonce_value, c, rounds, nu):
    dkey = data_key(seed)
    finals = [chain_final(dkey, M, W, nonce_value, i, rounds, nu)[0] for i in range(c)]
    return answer_from_finals(finals), finals


def validate(M, W, c, rounds, nu):
    if M < 1:
        raise ValueError("region must hold at least one line")
    if W * 8 not in LINE_BYTES_ALLOWED:
        raise ValueError("line size must be one of %s bytes" % (LINE_BYTES_ALLOWED,))
    if not (1 <= c < (1 << 32)):
        raise ValueError("chains must be in [1, 2^32)")
    if not (1 <= rounds < (1 << 32)):
        raise ValueError("rounds must be in [1, 2^32)")
    if not (1 <= nu <= MAX_FANOUT):
        raise ValueError("fan-out must be in [1, %d]" % MAX_FANOUT)
