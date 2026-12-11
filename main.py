"""0/1 knapsack solver for the make.fun bounty (Python 3.13, stdlib only).

Reads the batch from /input/<id>.in, writes answers to /output/<id>.out.
Local testing: `python3 main.py <input-file> <output-file>`.

Per case, picks the cheapest exact method the case's bounds allow:
  * all usable items fit -> sum of values
  * capacity DP  (n * W small)       -- list-comprehension loops (C speed)
  * value DP     (n * total value small)
  * meet-in-the-middle (n <= 30)
  * Pareto frontier (safety fallback; the bounty guarantees one bound above)
Items heavier than W or worth 0 can never help and are dropped first.
"""
import os
import sys
from bisect import bisect_right


def _capacity_dp(items, W):
    dp = [0] * (W + 1)
    for wi, vi in items:
        if wi > W:
            continue
        # RHS is evaluated from the old dp (slices are copies), so this
        # stays 0/1: each item is used at most once.
        dp[wi:] = [a if a >= b + vi else b + vi
                   for a, b in zip(dp[wi:], dp[:W + 1 - wi])]
    return dp[W]


def _value_dp(items, total_v, W):
    INF = 1 << 62
    dp = [INF] * (total_v + 1)
    dp[0] = 0
    for wi, vi in items:
        dp[vi:] = [a if a <= b + wi else b + wi
                   for a, b in zip(dp[vi:], dp[:total_v + 1 - vi])]
    # Largest value whose minimum weight fits.
    for v in range(total_v, -1, -1):
        if dp[v] <= W:
            return v
    return 0


def _meet_in_middle(items, W):
    n = len(items)
    half = n // 2
    left, right = items[:half], items[half:]

    def subsets(part):
        sums = [(0, 0)]
        for wi, vi in part:
            sums += [(w + wi, v + vi) for w, v in sums if w + wi <= W]
        sums.sort()
        pruned = []
        best = -1
        for w, v in sums:
            if v > best:
                pruned.append((w, v))
                best = v
        return pruned

    L = subsets(left)
    R = subsets(right)
    r_weights = [w for w, _ in R]
    r_values = [v for _, v in R]
    best = 0
    for w, v in L:
        i = bisect_right(r_weights, W - w) - 1
        if i >= 0 and v + r_values[i] > best:
            best = v + r_values[i]
    return best


def _pareto(items, W):
    # Frontier of (weight, value) pairs, sorted by weight, values strictly
    # increasing: no pair is beaten or tied by another on both axes.
    frontier = [(0, 0)]
    for wi, vi in items:
        new = [(w + wi, v + vi) for w, v in frontier if w + wi <= W]
        merged = []
        i = j = 0
        while i < len(frontier) or j < len(new):
            if j >= len(new) or (i < len(frontier) and frontier[i][0] <= new[j][0]):
                merged.append(frontier[i]); i += 1
            else:
                merged.append(new[j]); j += 1
        pruned = []
        best = -1
        for w, v in merged:
            if v > best:
                pruned.append((w, v))
                best = v
        frontier = pruned
    return frontier[-1][1] if frontier else 0


def solve_case(items, W):
    usable = [(w, v) for w, v in items if w <= W and v > 0]
    if not usable or W <= 0:
        return 0
    total_w = sum(w for w, _ in usable)
    if total_w <= W:
        return sum(v for _, v in usable)
    n = len(usable)
    total_v = sum(v for _, v in usable)
    cost_cap = n * W
    cost_val = n * total_v
    # Meet-in-the-middle cost ~ 2**(n/2); only consider it for small n,
    # and only when it beats both DPs.
    if n <= 30:
        mitm_cost = 1 << (n // 2 + 1)
        if mitm_cost < cost_cap and mitm_cost < cost_val:
            return _meet_in_middle(usable, W)
    if cost_cap <= cost_val and cost_cap <= 2_000_000:
        return _capacity_dp(usable, W)
    if cost_val <= 2_000_000:
        return _value_dp(usable, total_v, W)
    if cost_cap <= 2_000_000:
        return _capacity_dp(usable, W)
    if n <= 34:
        return _meet_in_middle(usable, W)
    return _pareto(usable, W)


def solve_all(nums):
    it = iter(nums)
    t = next(it, 0)
    answers = []
    for _ in range(t):
        try:
            n = next(it); W = next(it)
        except StopIteration:
            break
        items = []
        for _ in range(n):
            try:
                w = next(it); v = next(it)
            except StopIteration:
                break
            items.append((w, v))
        answers.append(solve_case(items, W))
    return answers


def main(argv):
    if len(argv) >= 3:
        in_path, out_path = argv[1], argv[2]
    else:
        in_dir = "/input"
        names = sorted(os.listdir(in_dir))
        in_path = os.path.join(in_dir, names[0])
        base = os.path.splitext(names[0])[0]
        out_path = os.path.join("/output", base + ".out")
        os.makedirs("/output", exist_ok=True)
    with open(in_path, "rb") as f:
        nums = list(map(int, f.read().split()))
    answers = solve_all(nums)
    with open(out_path, "w") as f:
        f.write("\n".join(map(str, answers)))
        if answers:
            f.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
