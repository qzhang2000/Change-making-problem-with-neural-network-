# change_making_utils.py
from math import ceil
from typing import List, Tuple, Dict
import numpy as np

def greedy_coin_count(C: List[int], v: int) -> int:
    cnt = 0; rem = v
    for c in reversed(C):
        if c <= rem:
            k = rem // c
            cnt += k
            rem -= k * c
        if rem == 0: break
    return cnt

def optimal_coin_count(C: List[int], v: int) -> int:
    INF = 10**9
    dp = [0] + [INF]*v
    for i in range(1, v+1):
        best = INF
        for c in C:
            if c <= i and dp[i-c] + 1 < best:
                best = dp[i-c] + 1
        dp[i] = best
    return dp[v]

def smallest_counterexample(C: List[int]) -> int:
    n = len(C)
    assert n >= 3 and C[0] == 1 and all(C[i] < C[i+1] for i in range(n-1)), "C must be sorted, start with 1"
    low = C[2] + 1
    high = C[-1] + C[-2] - 1
    if low > high:
        return 0
    for v in range(low, high+1):
        if greedy_coin_count(C, v) != optimal_coin_count(C, v):
            return v
    return 0

def is_orderly(C: List[int]) -> bool:
    return smallest_counterexample(C) == 0

def prefix_pattern(C: List[int]):
    patt = []
    for i in range(1, len(C)+1):
        Ci = C[:i]
        if len(Ci) <= 2:
            patt.append(True)
        else:
            patt.append(is_orderly(Ci))
    return patt

def coin_features(C: List[int]) -> Dict[str, float]:
    n = len(C)
    c = C
    f = {}
    denom = float(c[-1])
    for i,ci in enumerate(c):
        f[f'c{i+1}_norm'] = ci/denom
    gaps = [c[i]-c[i-1] for i in range(1,n)]
    for i,g in enumerate(gaps, start=2):
        f[f'd{i}_gap_norm'] = g/denom
        f[f'r{i}_ratio'] = c[i-1]/c[i-2] if i>2 else c[1]/c[0]
    f['m_c6_over_c5'] = (c[-1] + c[-2] - 1) / c[-2]
    f['c5_le_2c4'] = 1.0 if c[-2] <= 2*c[-3] else 0.0
    f['c4_big_jump'] = (c[-3] - c[-4]) / denom
    f['c2_min'] = float(c[1])
    f['sum_last_two_norm'] = (c[-1] + c[-2]) / denom
    f['c3_over_c2'] = c[2]/c[1]
    return f

def random_coin_system_6(rng, c2_max=15, c6_max=120):
    c1 = 1
    c2 = rng.integers(2, c2_max+1)
    c3 = rng.integers(c2+1, min(c2+25, c6_max-3)+1)
    c4 = rng.integers(c3+1, min(c3+35, c6_max-2)+1)
    c5 = rng.integers(c4+1, min(c4+45, c6_max-1)+1)
    c6 = rng.integers(c5+1, min(c5+60, c6_max)+1)
    return [int(c1), int(c2), int(c3), int(c4), int(c5), int(c6)]

def make_dataset_6(seed=0, n_samples=2000, c2_max=15, c6_max=120):
    rng = np.random.default_rng(seed)
    rows = []
    for _ in range(n_samples):
        C = random_coin_system_6(rng, c2_max=c2_max, c6_max=c6_max)
        v_bad = smallest_counterexample(C)
        orderly = 1 if v_bad == 0 else 0
        patt = prefix_pattern(C)
        feat = coin_features(C)
        row = {
            **{f'c{i+1}': C[i] for i in range(len(C))},
            **feat,
            'orderly': orderly,
            'v_bad': v_bad,
            'pattern_str': ''.join('+' if b else '-' for b in patt)
        }
        rows.append(row)
    import pandas as pd
    df = pd.DataFrame(rows)
    return df
