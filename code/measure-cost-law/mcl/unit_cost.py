import math

LINK_BPS = 2e9
HBM_BPS = 1.3e11
PER_WORKER_LINES_S = 3.3e6
GATHER_CAP_LINES_S = 7.7e7
R_ZC_LINES_S = 2.7e7
ALL_WORKERS = 31
MIN_PIECE = 64
FIXED_S = 2e-3
T_PLACE_S = 0.05
O_C_S = 0.109
H_PER_LINE_S = 5e-11
H_FIXED_S = 5e-5


def link_estimate(key):
    if key[0] == "bulk":
        _, d, z, _s = key
        return (3 * z / HBM_BPS + z / LINK_BPS) if d == "h2d" else (z / HBM_BPS + 3 * z / LINK_BPS + z / LINK_BPS)
    _, b, n, t, _c, _s = key
    w = 1 if n <= MIN_PIECE else (ALL_WORKERS if t == 0 else min(t, ALL_WORKERS))
    rate = min(w * PER_WORKER_LINES_S, GATHER_CAP_LINES_S)
    return n / rate + n * b / LINK_BPS + n * b / HBM_BPS + (n / 64.0) * b / LINK_BPS + FIXED_S


def detect_estimate(mode, ps, timing, chains, rounds, fanout, line_bytes):
    K = chains * rounds * fanout
    H = H_FIXED_S + H_PER_LINE_S * K
    p = float(ps)
    G = H + K * p / R_ZC_LINES_S
    scale = chains / 131072.0
    host = O_C_S * scale + FIXED_S
    if mode == "honest":
        return 2 * H + host + T_PLACE_S
    if mode in ("batched", "hybrid"):
        n = chains * fanout * p
        w = 1 if n <= MIN_PIECE else min(ALL_WORKERS, int(math.ceil(n / float(MIN_PIECE))))
        per_line = max(1.0 / min(w * PER_WORKER_LINES_S, GATHER_CAP_LINES_S), 1.0 / R_ZC_LINES_S) + line_bytes / LINK_BPS
        timed = H + (rounds + 1) * 200e-6 + K * p * per_line
    else:
        timed = G
    return timed + G + host + T_PLACE_S
