"""Dynamic Programming for Beginners: full solutions from the video.

Each problem is solved step by step:
  brute force, then memoization, then tabulation, then less space.

Run this file to test every version:  python dp_solutions.py
"""
from functools import cache
from math import inf


# ---------------------------------------------------------------
# 1. CLIMBING STAIRS (LeetCode 70, Easy)
# State:       ways(n) = number of ways to reach step n
# Recurrence:  ways(n) = ways(n - 1) + ways(n - 2)
# Base cases:  ways(0) = ways(1) = 1
# ---------------------------------------------------------------

def climb_brute(n):
    """Time O(2^n) upper bound (about 1.618^n), space O(n)."""
    if n <= 1:
        return 1
    return climb_brute(n - 1) + climb_brute(n - 2)


def climb_memo(n):
    """Time O(n), space O(n)."""
    saved = {}

    def ways(n):
        if n <= 1:
            return 1
        if n in saved:
            return saved[n]
        saved[n] = ways(n - 1) + ways(n - 2)
        return saved[n]

    return ways(n)


def climb_table(n):
    """Time O(n), space O(n)."""
    dp = [1] * (n + 1)
    for i in range(2, n + 1):
        dp[i] = dp[i - 1] + dp[i - 2]
    return dp[n]


def climb_best(n):
    """Time O(n), space O(1)."""
    a, b = 1, 1
    for _ in range(2, n + 1):
        a, b = b, a + b
    return b


# ---------------------------------------------------------------
# 2. COIN CHANGE (LeetCode 322, Medium)
# State:       fewest(a) = fewest coins that make amount a
# Recurrence:  fewest(a) = 1 + min(fewest(a - c) for each coin c)
# Base case:   fewest(0) = 0
# Below, A = amount, k = number of coins.
# ---------------------------------------------------------------

def coins_brute(coins, amount):
    """Exponential time: O(k^A) when the smallest coin is 1. Space O(A)."""
    def fewest(a):
        if a == 0:
            return 0
        best = inf
        for c in coins:
            if c <= a:
                best = min(best, 1 + fewest(a - c))
        return best

    ans = fewest(amount)
    return -1 if ans == inf else ans


def coins_memo(coins, amount):
    """Time O(A * k), space O(A).

    Python's default recursion limit is about 1000 calls, so a large
    amount with a coin of 1 raises RecursionError. Prefer coins_best.
    """
    @cache
    def fewest(a):
        if a == 0:
            return 0
        best = inf
        for c in coins:
            if c <= a:
                best = min(best, 1 + fewest(a - c))
        return best

    ans = fewest(amount)
    return -1 if ans == inf else ans


def coins_best(coins, amount):
    """Tabulation. Time O(A * k), space O(A). The practical answer."""
    dp = [0] + [inf] * amount
    for a in range(1, amount + 1):
        for c in coins:
            if c <= a:
                dp[a] = min(dp[a], dp[a - c] + 1)
    return -1 if dp[amount] == inf else dp[amount]


# ---------------------------------------------------------------
# 3. EDIT DISTANCE (LeetCode 72, Hard)
# State:       dist(i, j) = fewest edits that turn the first i letters
#              of word1 into the first j letters of word2
# Recurrence:  last letters match:  dist(i-1, j-1)
#              otherwise:           1 + min(dist(i-1, j),     delete
#                                           dist(i, j-1),     insert
#                                           dist(i-1, j-1))   replace
# Base cases:  dist(i, 0) = i,  dist(0, j) = j
# Below, m = len(word1), n = len(word2).
# ---------------------------------------------------------------

def edit_brute(w1, w2):
    """Time O(3^(m + n)) upper bound, space O(m + n)."""
    def dist(i, j):
        if i == 0:
            return j
        if j == 0:
            return i
        if w1[i - 1] == w2[j - 1]:
            return dist(i - 1, j - 1)
        return 1 + min(dist(i - 1, j), dist(i, j - 1), dist(i - 1, j - 1))

    return dist(len(w1), len(w2))


def edit_memo(w1, w2):
    """Time O(m * n), space O(m * n)."""
    @cache
    def dist(i, j):
        if i == 0:
            return j
        if j == 0:
            return i
        if w1[i - 1] == w2[j - 1]:
            return dist(i - 1, j - 1)
        return 1 + min(dist(i - 1, j), dist(i, j - 1), dist(i - 1, j - 1))

    return dist(len(w1), len(w2))


def edit_table(w1, w2):
    """Time O(m * n), space O(m * n)."""
    m, n = len(w1), len(w2)
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(m + 1):
        dp[i][0] = i
    for j in range(n + 1):
        dp[0][j] = j
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            if w1[i - 1] == w2[j - 1]:
                dp[i][j] = dp[i - 1][j - 1]
            else:
                dp[i][j] = 1 + min(
                    dp[i - 1][j],      # delete
                    dp[i][j - 1],      # insert
                    dp[i - 1][j - 1])  # replace
    return dp[m][n]


def edit_best(w1, w2):
    """Two rows. Time O(m * n), space O(min(m, n))."""
    if len(w2) > len(w1):
        w1, w2 = w2, w1        # distance is symmetric: keep rows short
    prev = list(range(len(w2) + 1))
    for i, a in enumerate(w1, 1):
        cur = [i]
        for j, b in enumerate(w2, 1):
            if a == b:
                cur.append(prev[j - 1])
            else:
                cur.append(1 + min(prev[j], cur[j - 1], prev[j - 1]))
        prev = cur
    return prev[-1]


# ---------------------------------------------------------------
# Tests
# ---------------------------------------------------------------

def run_tests():
    import random

    for f in (climb_brute, climb_memo, climb_table, climb_best):
        assert [f(n) for n in range(1, 8)] == [1, 2, 3, 5, 8, 13, 21]
    assert climb_best(50) == climb_table(50) == climb_memo(50) == 20365011074

    for f in (coins_brute, coins_memo, coins_best):
        assert f([1, 3, 4], 6) == 2       # the example in the video
        assert f([1, 3, 4], 7) == 2       # the practice question: 3 + 4
        assert f([1, 2, 5], 11) == 3
        assert f([2], 3) == -1
        assert f([1], 0) == 0
    assert coins_best([1, 2, 5], 10_000) == 2000

    for f in (edit_brute, edit_memo, edit_table, edit_best):
        assert f("cats", "cut") == 2      # the example in the video
        assert f("horse", "ros") == 3
        assert f("", "abc") == 3 and f("abc", "") == 3 and f("", "") == 0
    assert edit_table("intention", "execution") == 5

    rng = random.Random(0)
    for _ in range(300):
        coins = rng.sample(range(1, 9), rng.randint(1, 3))
        amount = rng.randint(0, 14)
        assert (coins_brute(coins, amount) == coins_memo(coins, amount)
                == coins_best(coins, amount))
        x = "".join(rng.choices("abc", k=rng.randint(0, 5)))
        y = "".join(rng.choices("abc", k=rng.randint(0, 5)))
        assert (edit_brute(x, y) == edit_memo(x, y)
                == edit_table(x, y) == edit_best(x, y))
    print("All tests passed.")


if __name__ == "__main__":
    run_tests()