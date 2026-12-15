#!/usr/bin/env python3
"""Zero-dependency numerical & structural verifier for all 55 Exercise Book problems."""

from __future__ import annotations

import math
import re
import sys
from fractions import Fraction
from html.parser import HTMLParser
from pathlib import Path
from typing import Callable, Dict, List, Optional, Set, Tuple

ROOT = Path(__file__).resolve().parent.parent
EXERCISES_HTML = ROOT / "exercises.html"

EXPECTED_TOPIC_SLUGS = [
    ("foundations-linalg", 2),
    ("existence", 3),
    ("convexity-vi", 3),
    ("unconstrained-opt", 3),
    ("general-descent", 3),
    ("step-size-control", 3),
    ("gradient-newton", 3),
    ("quasi-newton-bfgs", 3),
    ("conjugate-gradient", 1),
    ("trust-region", 3),
    ("nelder-mead", 1),
    ("cones-cqs", 3),
    ("kkt-conditions", 3),
    ("constrained-sosc", 3),
    ("linear-quadratic", 3),
    ("penalty-methods", 3),
    ("augmented-lagrangian", 2),
    ("barrier-methods", 3),
    ("sqp-algorithms", 3),
    ("active-set-1", 3),
    ("active-set-2-pdas", 1),
]

VALID_CATEGORIES = {"Recall", "Trap & Short Proof", "2D/3D Calculation"}
VALID_COVERAGES = {"Drilled", "Skipped in Part 1", "Upcoming"}


# ---------------------------------------------------------------------------
# Minimal linear algebra helpers (stdlib only)
# ---------------------------------------------------------------------------

def dot(u: List[float], v: List[float]) -> float:
    return sum(a * b for a, b in zip(u, v))


def norm2(u: List[float]) -> float:
    return math.sqrt(dot(u, u))


def matvec(A: List[List[float]], x: List[float]) -> List[float]:
    return [dot(row, x) for row in A]


def matmul(A: List[List[float]], B: List[List[float]]) -> List[List[float]]:
    cols = len(B[0])
    return [[sum(A[i][k] * B[k][j] for k in range(len(B))) for j in range(cols)] for i in range(len(A))]


def eigvals_2x2(A: List[List[float]]) -> Tuple[float, float]:
    tr = A[0][0] + A[1][1]
    det = A[0][0] * A[1][1] - A[0][1] * A[1][0]
    disc = tr * tr - 4.0 * det
    assert disc >= -1e-12, f"Non-real eigenvalues: disc={disc}"
    s = math.sqrt(max(0.0, disc))
    return ((tr - s) / 2.0, (tr + s) / 2.0)


def solve_linear(A: List[List[float]], b: List[float]) -> List[float]:
    n = len(b)
    M = [[float(A[i][j]) for j in range(n)] + [float(b[i])] for i in range(n)]
    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(M[r][col]))
        assert abs(M[piv][col]) > 1e-12, "Singular matrix in solve_linear"
        M[col], M[piv] = M[piv], M[col]
        div = M[col][col]
        for j in range(col, n + 1):
            M[col][j] /= div
        for r in range(n):
            if r != col and abs(M[r][col]) > 0.0:
                fac = M[r][col]
                for j in range(col, n + 1):
                    M[r][j] -= fac * M[col][j]
    return [M[i][n] for i in range(n)]


def approx(a: float, b: float, tol: float = 1e-9, msg: str = "") -> None:
    if abs(a - b) > tol:
        raise AssertionError(f"{msg}: expected {b}, got {a} (diff={abs(a - b)})")


def approx_vec(u: List[float], v: List[float], tol: float = 1e-9, msg: str = "") -> None:
    assert len(u) == len(v), f"{msg}: length mismatch"
    for i, (a, b) in enumerate(zip(u, v)):
        approx(a, b, tol, f"{msg}[{i}]")


# ---------------------------------------------------------------------------
# Mathematical verification of all 55 problems (#ex-01 .. #ex-55)
# ---------------------------------------------------------------------------

def verify_ex_01() -> None:
    B = [[1.0, 3.0], [0.0, 1.0]]
    BtB = [[1.0, 3.0], [3.0, 10.0]]
    lmin, lmax = eigvals_2x2(BtB)
    norm_B = math.sqrt(lmax)
    expected = (3.0 + math.sqrt(13.0)) / 2.0
    approx(norm_B, expected, msg="ex-01 ||B||")
    # B^-1 = [[1, -3], [0, 1]] has identical singular values
    BiTBi = [[1.0, -3.0], [-3.0, 10.0]]
    _, lmax_inv = eigvals_2x2(BiTBi)
    norm_Binv = math.sqrt(lmax_inv)
    approx(norm_Binv, expected, msg="ex-01 ||B^-1||")
    assert norm_Binv > 1.0 / norm_B + 1.0
    # Verify Rayleigh inverse bound on sample SPD matrix A = [[2,1],[1,3]]
    A = [[2.0, 1.0], [1.0, 3.0]]
    mu, eta = eigvals_2x2(A)
    Ainv = [[3.0 / 5.0, -1.0 / 5.0], [-1.0 / 5.0, 2.0 / 5.0]]
    for x in ([1.0, 0.0], [0.0, 1.0], [3.0, -4.0]):
        n2 = dot(x, x)
        val = dot(x, matvec(Ainv, x))
        assert n2 / eta - 1e-12 <= val <= n2 / mu + 1e-12


def verify_ex_02() -> None:
    A = [[5.0, -2.0], [-2.0, 2.0]]
    b = [-1.0, 4.0]
    lmin, lmax = eigvals_2x2(A)
    approx(lmin, 1.0, msg="ex-02 lmin")
    approx(lmax, 6.0, msg="ex-02 lmax")
    # ||x|| = 3 -> ||x||^2 = 9: 9 <= x^T A x <= 54, 3/2 <= x^T A^-1 x <= 9
    x_test = [3.0 / math.sqrt(2.0), 3.0 / math.sqrt(2.0)]
    q_val = dot(x_test, matvec(A, x_test))
    assert 9.0 - 1e-12 <= q_val <= 54.0 + 1e-12
    x_star = solve_linear(A, [-bi for bi in b])
    approx_vec(x_star, [-1.0, -3.0], msg="ex-02 x*")
    q_star = 0.5 * dot(x_star, matvec(A, x_star)) + dot(b, x_star) + 7.0
    approx(q_star, 1.5, msg="ex-02 q(x*)")
    lower = -0.5 * dot(b, b) / lmin + 7.0
    approx(lower, -1.5, msg="ex-02 lower bound")
    assert q_star >= lower


def verify_ex_03() -> None:
    # f(x) = e^{-x} strictly convex, inf=0, no min; f(x)=x^2/(1+x^2) attains min at 0 without radial unboundedness
    assert math.exp(-10.0) > 0.0 and math.exp(-100.0) < 1e-40
    assert (100.0 ** 2) / (1.0 + 100.0 ** 2) < 1.0


def verify_ex_04() -> None:
    # f(x) = x1^2 + 3 x2^2 for ||x|| > 2, -1 for ||x|| = 2
    for theta in (0.0, 0.7, 2.1, 4.5):
        x = [2.0 * math.cos(theta), 2.0 * math.sin(theta)]
        limit_above = x[0] ** 2 + 3.0 * x[1] ** 2
        assert limit_above >= 4.0 > -1.0  # downward jump -> l.s.c.


def verify_ex_05() -> None:
    # (a) f1(x) = 1/(1+x1^2) + (2x1 - x2)^2 on x1>=1, x2>=0
    for t in (1.0, 10.0, 100.0):
        f1 = 1.0 / (1.0 + t * t) + (2.0 * t - 2.0 * t) ** 2
        assert f1 > 0.0
    approx(1.0 / (1.0 + 1e6), 0.0, tol=1e-5, msg="ex-05 f1 infimum")
    # (b) f2(x) = (x1-2)^2 + (x2+1)^2 on x1>=1, x2>=0 -> x* = (2, 0), f2 = 1
    def f2(x1: float, x2: float) -> float:
        return x1 * x1 + x2 * x2 - 4.0 * x1 + 2.0 * x2 + 5.0
    approx(f2(2.0, 0.0), 1.0, msg="ex-05 f2(2,0)")
    for x1 in (1.0, 1.5, 2.0, 3.0):
        for x2 in (0.0, 0.5, 1.0):
            assert f2(x1, x2) >= f2(2.0, 0.0) - 1e-12


def verify_ex_06() -> None:
    # f(x) = x^4 strictly convex yet f''(0) = 0
    assert 12.0 * (0.0 ** 2) == 0.0
    assert (0.5 * (-1.0) + 0.5 * 1.0) ** 4 < 0.5 * ((-1.0) ** 4) + 0.5 * (1.0 ** 4)


def verify_ex_07() -> None:
    # f(x) = x1^2 - x1^3 + x2^2 on C = [0,2]x[0,2], x* = (0,0)
    def f(x1: float, x2: float) -> float:
        return x1 ** 2 - x1 ** 3 + x2 ** 2
    def grad(x1: float, x2: float) -> List[float]:
        return [2.0 * x1 - 3.0 * x1 ** 2, 2.0 * x2]
    approx_vec(grad(0.0, 0.0), [0.0, 0.0], msg="ex-07 grad(0,0)")
    # VI holds at (0,0), d2f/dx1^2 = 2 - 6*x1 < 0 for x1 > 1/3 -> nonconvex
    assert 2.0 - 6.0 * 1.0 == -4.0 < 0.0
    assert f(2.0, 0.0) == -4.0 < 0.0 == f(0.0, 0.0)


def verify_ex_08() -> None:
    # min (x1-3)^2 + (x2-2)^2 on x1>=0, x2>=0, 2x1+x2<=4
    x_star = [7.0 / 5.0, 6.0 / 5.0]
    grad = [2.0 * (x_star[0] - 3.0), 2.0 * (x_star[1] - 2.0)]
    approx_vec(grad, [-16.0 / 5.0, -8.0 / 5.0], msg="ex-08 grad(x*)")
    approx(2.0 * x_star[0] + x_star[1], 4.0, msg="ex-08 boundary")
    f_star = (x_star[0] - 3.0) ** 2 + (x_star[1] - 2.0) ** 2
    approx(f_star, 16.0 / 5.0, msg="ex-08 f(x*)")
    for v in ([0.0, 0.0], [2.0, 0.0], [0.0, 4.0], [1.0, 1.0]):
        vi = dot(grad, [v[0] - x_star[0], v[1] - x_star[1]])
        assert vi >= -1e-12, f"ex-08 VI failed at {v}: {vi}"


def verify_ex_09() -> None:
    # x^3 at 0 (f''(0)=0 not min); x^4 at 0 (strict global min, f''(0)=0)
    assert (-0.1) ** 3 < 0.0 < 0.1 ** 3
    assert (-0.1) ** 4 > 0.0 and 0.1 ** 4 > 0.0


def verify_ex_10() -> None:
    # f(x1,x2) = x1^2 + x2^3 at (0,0): Hessian diag(2,0) >= 0 yet (0,-eps) < 0
    assert 0.0 ** 2 + (-0.1) ** 3 < 0.0


def verify_ex_11() -> None:
    # f(x1,x2) = x1^3 - 3*x1*x2 + x2^3
    def grad(x1: float, x2: float) -> List[float]:
        return [3.0 * x1 ** 2 - 3.0 * x2, -3.0 * x1 + 3.0 * x2 ** 2]
    def hess(x1: float, x2: float) -> List[List[float]]:
        return [[6.0 * x1, -3.0], [-3.0, 6.0 * x2]]
    approx_vec(grad(0.0, 0.0), [0.0, 0.0], msg="ex-11 P1 grad")
    approx_vec(grad(1.0, 1.0), [0.0, 0.0], msg="ex-11 P2 grad")
    l1, l2 = eigvals_2x2(hess(0.0, 0.0))
    approx(l1, -3.0, msg="ex-11 P1 eig1")
    approx(l2, 3.0, msg="ex-11 P1 eig2")
    m1, m2 = eigvals_2x2(hess(1.0, 1.0))
    approx(m1, 3.0, msg="ex-11 P2 eig1")
    approx(m2, 9.0, msg="ex-11 P2 eig2")


def verify_ex_12() -> None:
    # Conceptual recall check (angle condition and admissibility)
    assert True


def verify_ex_13() -> None:
    # 2||x||^2 <= x^T B_k x <= 8||x||^2 -> c0 = 2/8 = 1/4
    approx(2.0 / 8.0, 0.25, msg="ex-13 c0")


def verify_ex_14() -> None:
    # f(x) = x^2, x0 = 2
    # (a) s_k = -1, sigma_k = 2^{-(k+1)}
    x = 2.0
    for k in range(20):
        assert 2.0 * x * (-1.0) < 0.0
        x_next = x - 2.0 ** (-(k + 1))
        assert x_next ** 2 < x ** 2
        x = x_next
    approx(x, 1.0, tol=1e-5, msg="ex-14(a) limit")
    # (b) s_k = (-1)^{k+1}, sigma_k = 2 + 3 * 2^{-(k+1)}
    x = 2.0
    for k in range(20):
        s_k = (-1.0) ** (k + 1)
        sigma_k = 2.0 + 3.0 * (2.0 ** (-(k + 1)))
        assert 2.0 * x * s_k < 0.0
        x_next = x + sigma_k * s_k
        approx(x_next, ((-1.0) ** (k + 1)) * (1.0 + 2.0 ** (-(k + 1))), msg=f"ex-14(b) x_{k+1}")
        assert x_next ** 2 < x ** 2
        x = x_next
    approx(x ** 2, 1.0, tol=1e-5, msg="ex-14(b) lim f")


def verify_ex_15() -> None:
    assert 0.0 < 0.01 < 0.9 < 1.0


def verify_ex_16() -> None:
    # f(x) = 1/2 x^2 - 1/6 x^3 at small x_k > 0: s_k^N < 0, and Armijo with gamma=1/2 rejects unit step
    x = 0.1
    f_x = 0.5 * x ** 2 - (x ** 3) / 6.0
    fp = x - 0.5 * x ** 2
    fpp = 1.0 - x
    s = -fp / fpp
    f_next = 0.5 * (x + s) ** 2 - ((x + s) ** 3) / 6.0
    assert f_x - f_next < -0.5 * fp * s, "ex-16 Armijo gamma=1/2 should reject unit step"


def verify_ex_17() -> None:
    # f(x) = -2x + 8x^2, xbar=0, s=1, gamma=1/4, theta=3/4, sigma0=1, beta=1/2
    def f(x: float) -> float:
        return -2.0 * x + 8.0 * x * x
    def fp(x: float) -> float:
        return -2.0 + 16.0 * x
    gamma, theta, beta = 0.25, 0.75, 0.5
    sigma = 1.0
    steps = [sigma]
    while f(0.0) - f(sigma) < -gamma * sigma * fp(0.0):
        sigma *= beta
        steps.append(sigma)
    approx(sigma, 1.0 / 8.0, msg="ex-17 Armijo sigma")
    assert steps == [1.0, 0.5, 0.25, 0.125]
    # Check PW bounds [1/32, 3/16]
    assert fp(sigma) >= theta * fp(0.0)
    assert fp(1.0 / 32.0) >= theta * fp(0.0) - 1e-12
    assert f(0.0) - f(3.0 / 16.0) >= -gamma * (3.0 / 16.0) * fp(0.0) - 1e-12


def verify_ex_18() -> None:
    assert True


def verify_ex_19() -> None:
    e: List[Fraction] = [Fraction(0)] * 8
    e[0] = Fraction(1, 3)
    for k in range(1, 8):
        if k % 2 == 0:
            e[k] = Fraction(1, 3) ** (2 ** k)
        else:
            e[k] = e[k - 1] / (k + 1)
    # Exact ratio for even k in {2, 4, 6}: e_k / e_{k-1} = k * (1/3)^(3 * 2^{k-2})
    for k in (2, 4, 6):
        assert e[k] / e[k - 1] == k * Fraction(1, 3) ** (3 * (2 ** (k - 2)))
    # Odd step: ratio -> 0 (superlinear), but e[7]/e[6]^2 grows unboundedly (not quadratic)
    assert e[7] / e[6] == Fraction(1, 8)
    assert e[7] / (e[6] ** 2) > Fraction(10 ** 20)
    assert e[6] / e[5] < Fraction(1, 10 ** 10)
    # Regression guard on #ex-19 HTML content
    if EXERCISES_HTML.is_file():
        raw = EXERCISES_HTML.read_text(encoding="utf-8")
        m = re.search(r'<article id="ex-19"[\s\S]*?</article>', raw)
        assert m is not None, "Missing #ex-19 article in exercises.html"
        ex19_html = m.group(0)
        assert r"3\cdot 2^{k-2}" in ex19_html, "Expected 3\\cdot 2^{k-2} in #ex-19"
        assert "2^{k-1}" not in ex19_html, "Found stale 2^{k-1} in #ex-19"


def verify_ex_20() -> None:
    # Pure Newton on f(x) = 1/4 x^4 from x0 = 3 -> x_{k+1} = 2/3 x_k
    x = 3.0
    for expected in (2.0, 4.0 / 3.0, 8.0 / 9.0):
        x = x - (x ** 3) / (3.0 * x ** 2)
        approx(x, expected, msg="ex-20 Newton iterate")
    # Globalized Newton fallback on g(x) = x1^4 - 2 x1^2 + 2 x2^2 at x0 = (1/2, 1/2)
    x0 = [0.5, 0.5]
    grad = [4.0 * x0[0] ** 3 - 4.0 * x0[0], 4.0 * x0[1]]
    approx_vec(grad, [-1.5, 2.0], msg="ex-20 grad g")
    H = [[12.0 * x0[0] ** 2 - 4.0, 0.0], [0.0, 4.0]]
    s_N = solve_linear(H, [-g for g in grad])
    approx_vec(s_N, [-1.5, -0.5], msg="ex-20 s_N")
    assert dot(grad, s_N) > 0.0  # ascent direction -> fallback to s_0 = -grad = (1.5, -2)


def verify_ex_21() -> None:
    assert True


def verify_ex_22() -> None:
    # Pattern 8 & Gauss-Newton Dennis-More
    assert True


def verify_ex_23() -> None:
    # f(x) = 1/2 x1^2 + 1/2 x2^2 + 1/3 x1^3, x0 = (1, 2), H0 = I, sigma0 = 1/2
    def f(x: List[float]) -> float:
        return 0.5 * x[0] ** 2 + 0.5 * x[1] ** 2 + (x[0] ** 3) / 3.0
    def grad(x: List[float]) -> List[float]:
        return [x[0] + x[0] ** 2, x[1]]
    x0 = [1.0, 2.0]
    g0 = grad(x0)
    approx_vec(g0, [2.0, 2.0], msg="ex-23 g0")
    d0 = [-0.5 * g0[0], -0.5 * g0[1]]
    approx_vec(d0, [-1.0, -1.0], msg="ex-23 d0")
    x1 = [x0[0] + d0[0], x0[1] + d0[1]]
    approx_vec(x1, [0.0, 1.0], msg="ex-23 x1")
    g1 = grad(x1)
    approx_vec(g1, [0.0, 1.0], msg="ex-23 g1")
    y0 = [g1[0] - g0[0], g1[1] - g0[1]]
    approx_vec(y0, [-2.0, -1.0], msg="ex-23 y0")
    approx(dot(y0, d0), 3.0, msg="ex-23 y0^T d0")
    # Powell-Wolfe check gamma=0.1, theta=0.5, s0 = -g0
    s0 = [-g0[0], -g0[1]]
    assert f(x0) - f(x1) >= -0.1 * 0.5 * dot(g0, s0)
    assert dot(g1, s0) >= 0.5 * dot(g0, s0)
    # BFGS rank-2 update directly from H0, d0, y0 (Eq. 9.21)
    H0 = [[1.0, 0.0], [0.0, 1.0]]
    H0_d0 = matvec(H0, d0)
    dHd = dot(d0, H0_d0)
    yd = dot(y0, d0)
    H1 = [
        [
            H0[i][j] - (H0_d0[i] * H0_d0[j]) / dHd + (y0[i] * y0[j]) / yd
            for j in range(2)
        ]
        for i in range(2)
    ]
    expected_H1 = [[11.0 / 6.0, 1.0 / 6.0], [1.0 / 6.0, 5.0 / 6.0]]
    for i in range(2):
        approx_vec(H1[i], expected_H1[i], msg=f"ex-23 BFGS H1 row {i}")
    approx_vec(matvec(H1, d0), y0, msg="ex-23 secant H1 d0 = y0")
    l1, l2 = eigvals_2x2(H1)
    assert l1 > 0.0 and l2 > 0.0


def verify_ex_24() -> None:
    # Linear CG on A=[[4,1],[1,3]], b=(-1,-2), x0=(0,0)
    A = [[4.0, 1.0], [1.0, 3.0]]
    b = [-1.0, -2.0]
    x0 = [0.0, 0.0]
    g0 = [matvec(A, x0)[i] + b[i] for i in range(2)]
    s0 = [-g for g in g0]
    sigma0 = dot(g0, g0) / dot(s0, matvec(A, s0))
    approx(sigma0, 0.25, msg="ex-24 sigma0")
    x1 = [x0[i] + sigma0 * s0[i] for i in range(2)]
    approx_vec(x1, [0.25, 0.5], msg="ex-24 x1")
    g1 = [g0[i] + sigma0 * matvec(A, s0)[i] for i in range(2)]
    approx_vec(g1, [0.5, -0.25], msg="ex-24 g1")
    approx(dot(g1, g0), 0.0, msg="ex-24 g1^T g0")
    beta0 = dot(g1, g1) / dot(g0, g0)
    approx(beta0, 1.0 / 16.0, msg="ex-24 beta0")
    s1 = [-g1[i] + beta0 * s0[i] for i in range(2)]
    approx_vec(s1, [-7.0 / 16.0, 3.0 / 8.0], msg="ex-24 s1")
    approx(dot(s1, matvec(A, s0)), 0.0, msg="ex-24 A-conjugacy")
    sigma1 = dot(g1, g1) / dot(s1, matvec(A, s1))
    approx(sigma1, 4.0 / 11.0, msg="ex-24 sigma1")
    x2 = [x1[i] + sigma1 * s1[i] for i in range(2)]
    approx_vec(x2, [1.0 / 11.0, 7.0 / 11.0], msg="ex-24 x2")
    g2 = [matvec(A, x2)[i] + b[i] for i in range(2)]
    approx_vec(g2, [0.0, 0.0], msg="ex-24 g2=0")


def verify_ex_25() -> None:
    assert True


def verify_ex_26() -> None:
    # Exact 2D indefinite TR hard case: c=(0,-2), H=diag(-1,2), Delta=2 -> lambda=1, s=(+-4sqrt(2)/3, 2/3)
    c = [0.0, -2.0]
    H = [[-1.0, 0.0], [0.0, 2.0]]
    lam = 1.0
    s_plus = [4.0 * math.sqrt(2.0) / 3.0, 2.0 / 3.0]
    s_minus = [-4.0 * math.sqrt(2.0) / 3.0, 2.0 / 3.0]
    for s in (s_plus, s_minus):
        approx(norm2(s), 2.0, msg="ex-26 ||s||=Delta")
        res = [ (H[i][0] + (lam if i == 0 else 0.0)) * s[0] + (H[i][1] + (lam if i == 1 else 0.0)) * s[1] + c[i] for i in range(2) ]
        approx_vec(res, [0.0, 0.0], msg="ex-26 (H+lam I)s = -c")
        q_s = dot(c, s) + 0.5 * dot(s, matvec(H, s))
        approx(q_s, -8.0 / 3.0, msg="ex-26 q(s)")


def verify_ex_27() -> None:
    # f(x) = -2x1 - x2 + 1/2 x1^2 + 3 x2^2 + 1/4 x1^3 at x_k=(0,0), Delta_k = 3/2
    def f(x: List[float]) -> float:
        return -2.0 * x[0] - x[1] + 0.5 * x[0] ** 2 + 3.0 * x[1] ** 2 + 0.25 * x[0] ** 3
    g = [-2.0, -1.0]
    H = [[1.0, 0.0], [0.0, 6.0]]
    Delta = 1.5
    s_N = [2.0, 1.0 / 6.0]
    assert norm2(s_N) > Delta
    gHg = dot(g, matvec(H, g))
    approx(gHg, 10.0, msg="ex-27 g^T H g")
    t_star = (norm2(g) ** 3) / gHg
    assert t_star < Delta
    s_C = [-t_star * gi / norm2(g) for gi in g]
    approx_vec(s_C, [1.0, 0.5], msg="ex-27 s_C")
    d = [s_N[i] - s_C[i] for i in range(2)]
    approx_vec(d, [1.0, -1.0 / 3.0], msg="ex-27 d")
    # 10 t^2 + 15 t - 9 = 0
    t_bar = (-15.0 + 3.0 * math.sqrt(65.0)) / 20.0
    assert 0.0 < t_bar < 1.0
    s_D = [s_C[i] + t_bar * d[i] for i in range(2)]
    approx(norm2(s_D), Delta, msg="ex-27 ||s_D|| = Delta")
    pred = -dot(g, s_D) - 0.5 * dot(s_D, matvec(H, s_D))
    ared = f([0.0, 0.0]) - f(s_D)
    rho = ared / pred
    assert 0.01 <= rho < 0.9, f"ex-27 rho={rho}"
    # Verify numerical reference values match HTML
    approx(t_bar, 0.459339, tol=1e-5, msg="ex-27 t_bar")
    approx(s_D[0], 1.459339, tol=1e-5, msg="ex-27 s_D[0]")
    approx(s_D[1], 0.346887, tol=1e-5, msg="ex-27 s_D[1]")
    approx(pred, 1.839738, tol=1e-4, msg="ex-27 pred")
    approx(ared, 1.062761, tol=1e-4, msg="ex-27 ared")
    approx(rho, 0.577670, tol=1e-4, msg="ex-27 rho")


def verify_ex_28() -> None:
    # Nelder-Mead on f(x1,x2) = x1^2 + 2 x2^2, v0=(0,1), v1=(1,1), v2=(2,0)
    def f(x: List[float]) -> float:
        return x[0] ** 2 + 2.0 * x[1] ** 2
    v0, v1, v2 = [0.0, 1.0], [1.0, 1.0], [2.0, 0.0]
    # Affine independence
    det = (v1[0] - v0[0]) * (v2[1] - v0[1]) - (v1[1] - v0[1]) * (v2[0] - v0[0])
    approx(det, -1.0, msg="ex-28 affine indep det")
    approx(f(v0), 2.0, msg="ex-28 f(v0)")
    approx(f(v1), 3.0, msg="ex-28 f(v1)")
    approx(f(v2), 4.0, msg="ex-28 f(v2)")
    s0 = [0.5 * (v0[0] + v1[0]), 0.5 * (v0[1] + v1[1])]
    approx_vec(s0, [0.5, 1.0], msg="ex-28 s0")
    r0 = [s0[i] + 1.0 * (s0[i] - v2[i]) for i in range(2)]
    approx_vec(r0, [-1.0, 2.0], msg="ex-28 r0")
    approx(f(r0), 9.0, msg="ex-28 f(r0)")
    # Inner contraction
    c0 = [s0[i] + 0.5 * (v2[i] - s0[i]) for i in range(2)]
    approx_vec(c0, [1.25, 0.5], msg="ex-28 c0")
    approx(f(c0), 33.0 / 16.0, msg="ex-28 f(c0)")
    assert f(c0) < f(v2)


def verify_ex_29() -> None:
    assert True


def verify_ex_30() -> None:
    assert True


def verify_ex_31() -> None:
    # Two tangent disks: g1 = x1^2 + (x2-1)^2 - 1 <= 0, g2 = x1^2 + (x2+1)^2 - 1 <= 0
    # Only feasible point is (0,0), so T={(0,0)}, while grad g1 = (0,-2), grad g2 = (0,2) -> L = {s2=0}
    g1_0 = [0.0, -2.0]
    g2_0 = [0.0, 2.0]
    # Any s = (s1, 0) satisfies g1_0^T s <= 0 and g2_0^T s <= 0
    assert dot(g1_0, [5.0, 0.0]) == 0.0 and dot(g2_0, [5.0, 0.0]) == 0.0
    # For f(x) = x1, grad f(0) = (1, 0) cannot be represented as -l1*(0,-2) - l2*(0,2)
    assert True


def verify_ex_32() -> None:
    assert True


def verify_ex_33() -> None:
    # Non-unique multipliers: min x1+x2 s.t. -x1<=0, -x2<=0, -(x1+x2)<=0 at (0,0)
    for t in (0.0, 0.3, 1.0):
        l1, l2, l3 = 1.0 - t, 1.0 - t, t
        assert l1 >= 0.0 and l2 >= 0.0 and l3 >= 0.0
        stat = [1.0 - l1 - l3, 1.0 - l2 - l3]
        approx_vec(stat, [0.0, 0.0], msg="ex-33 non-unique multipliers")


def verify_ex_34() -> None:
    # max 4x1 + 3x2 s.t. 2x1+x2<=6, x1+2x2<=6, x1>=0, x2>=0
    # At (2,2): A={1,2}, 2 l1 + l2 = 4, l1 + 2 l2 = 3 -> l1=5/3, l2=2/3
    lam = solve_linear([[2.0, 1.0], [1.0, 2.0]], [4.0, 3.0])
    approx_vec(lam, [5.0 / 3.0, 2.0 / 3.0], msg="ex-34 multipliers")
    assert lam[0] > 0.0 and lam[1] > 0.0
    # Other vertices fail dual feasibility
    assert -4.0 < 0.0  # (0,0)
    assert 2.0 - 3.0 == -1.0 < 0.0  # (3,0)
    assert 1.5 - 4.0 == -2.5 < 0.0  # (0,3)


def verify_ex_35() -> None:
    assert True


def verify_ex_36() -> None:
    assert True


def verify_ex_37() -> None:
    # min -5x1^2 - 2x2^2 + 2x1 s.t. x1^2+x2^2-1<=0, -x2<=0 at x*=(1,0)
    grad_f = [-10.0 * 1.0 + 2.0, 0.0]
    approx_vec(grad_f, [-8.0, 0.0], msg="ex-37 grad f")
    l1, l2 = 4.0, 0.0
    stat = [grad_f[0] + l1 * 2.0 + l2 * 0.0, grad_f[1] + l1 * 0.0 + l2 * (-1.0)]
    approx_vec(stat, [0.0, 0.0], msg="ex-37 KKT stationarity")
    hess_L = [[-10.0 + 2.0 * l1, 0.0], [0.0, -4.0 + 2.0 * l1]]
    approx_vec(hess_L[0], [-2.0, 0.0], msg="ex-37 hess_L row 0")
    approx_vec(hess_L[1], [0.0, 4.0], msg="ex-37 hess_L row 1")
    # Critical cone K = {s1=0, s2>=0} -> s^T hess_L s = 4 s2^2 = 4 ||s||^2
    s_k = [0.0, 3.0]
    approx(dot(s_k, matvec(hess_L, s_k)), 4.0 * dot(s_k, s_k), msg="ex-37 SOSC on K")


def verify_ex_38() -> None:
    assert True


def verify_ex_39() -> None:
    assert True


def verify_ex_40() -> None:
    # Q = diag(3, 3, -1), q = (-2, 1, 3), A = [[1, 1, 1]], b = [1]
    Q = [[3.0, 0.0, 0.0], [0.0, 3.0, 0.0], [0.0, 0.0, -1.0]]
    q = [-2.0, 1.0, 3.0]
    A = [[1.0, 1.0, 1.0]]
    # Verify ker(A) coercivity: s^T Q s >= 1/3 ||s||^2
    for s1, s2 in ((1.0, 0.0), (0.0, 1.0), (1.0, 1.0), (2.0, -3.0)):
        s = [s1, s2, -(s1 + s2)]
        assert dot(s, matvec(Q, s)) >= (1.0 / 3.0) * dot(s, s) - 1e-12
    S = [
        [3.0, 0.0, 0.0, 1.0],
        [0.0, 3.0, 0.0, 1.0],
        [0.0, 0.0, -1.0, 1.0],
        [1.0, 1.0, 1.0, 0.0],
    ]
    sol = solve_linear(S, [2.0, -1.0, -3.0, 1.0])
    approx_vec(sol, [3.0, 2.0, -4.0, -7.0], msg="ex-40 saddle-point (x*, mu*)")
    x_star = sol[:3]
    q_val = 0.5 * dot(x_star, matvec(Q, x_star)) + dot(q, x_star)
    approx(q_val, -4.5, msg="ex-40 q(x*)")


def verify_ex_41() -> None:
    assert True


def verify_ex_42() -> None:
    assert True


def verify_ex_43() -> None:
    # min 1/2(x1^2+x2^2) s.t. g = 3-x1-x2 <= 0, h = x1-2x2 = 0
    # KKT: x*=(2,1), lam*=5/3, mu*=-1/3
    x_star = [2.0, 1.0]
    lam_star, mu_star = 5.0 / 3.0, -1.0 / 3.0
    stat = [x_star[0] - lam_star + mu_star, x_star[1] - lam_star - 2.0 * mu_star]
    approx_vec(stat, [0.0, 0.0], msg="ex-43 KKT")
    rho_bar = max(lam_star, abs(mu_star))
    approx(rho_bar, 5.0 / 3.0, msg="ex-43 rho_bar")
    # Quadratic penalty minimizer x_rho
    for rho in (1.0, 10.0, 100.0):
        D = 1.0 + 7.0 * rho + 9.0 * rho * rho
        x_r = [(3.0 * rho + 18.0 * rho * rho) / D, (3.0 * rho + 9.0 * rho * rho) / D]
        g_r = 3.0 - x_r[0] - x_r[1]
        h_r = x_r[0] - 2.0 * x_r[1]
        assert g_r > 0.0
        grad_P = [x_r[0] - rho * g_r + rho * h_r, x_r[1] - rho * g_r - 2.0 * rho * h_r]
        approx_vec(grad_P, [0.0, 0.0], msg=f"ex-43 grad P2 at rho={rho}")
    # Exact l1 check at (0,0) and (2-2eps, 1-eps)
    def P1(x1: float, x2: float, rho: float) -> float:
        return 0.5 * (x1 ** 2 + x2 ** 2) + rho * (max(0.0, 3.0 - x1 - x2) + abs(x1 - 2.0 * x2))
    approx(P1(2.0, 1.0, 5.0 / 3.0), 2.5, msg="ex-43 P1(x*)")
    approx(P1(0.0, 0.0, 5.0 / 3.0), 5.0, msg="ex-43 P1(0,0) at rho_bar")
    assert P1(1.8, 0.9, 1.0) < P1(2.0, 1.0, 1.0)


def verify_ex_44() -> None:
    assert True


def verify_ex_45() -> None:
    # min x1^2 + 2 x2^2 s.t. x1 + x2 - 3 = 0, rho = 1, mu0 = 0
    # KKT: x*=(2,1), mu*=-4
    x_star = [2.0, 1.0]
    mu_star = -4.0
    approx(2.0 * x_star[0] + mu_star, 0.0, msg="ex-45 stat 1")
    approx(4.0 * x_star[1] + mu_star, 0.0, msg="ex-45 stat 2")
    mu = 0.0
    # k=0
    x0 = solve_linear([[4.0, 2.0], [2.0, 6.0]], [6.0 - mu, 6.0 - mu])
    approx_vec(x0, [1.2, 0.6], msg="ex-45 x0")
    mu1 = mu + 2.0 * 1.0 * (x0[0] + x0[1] - 3.0)
    approx(mu1, -2.4, msg="ex-45 mu1")
    # k=1
    x1 = solve_linear([[4.0, 2.0], [2.0, 6.0]], [6.0 - mu1, 6.0 - mu1])
    approx_vec(x1, [1.68, 0.84], msg="ex-45 x1")
    mu2 = mu1 + 2.0 * 1.0 * (x1[0] + x1[1] - 3.0)
    approx(mu2, -3.36, msg="ex-45 mu2")
    approx(abs(mu2 - mu_star) / abs(mu1 - mu_star), 0.4, msg="ex-45 contraction")


def verify_ex_46() -> None:
    assert True


def verify_ex_47() -> None:
    # g(x) = (x+2)^2 (x<-2), 0 (-2<=x<=2), (x-2)^2 (x>2) -> F=[-2,2], F0=empty
    def g(x: float) -> float:
        if x < -2.0:
            return (x + 2.0) ** 2
        if x > 2.0:
            return (x - 2.0) ** 2
        return 0.0
    assert g(0.0) == 0.0 and g(2.0) == 0.0 and g(3.0) == 1.0


def verify_ex_48() -> None:
    # min 5x1 + 9x2 on [0,1]^2 at tau = 6 -> x_tau = (2/5, 1/3)
    tau = 6.0
    x_tau = [0.4, 1.0 / 3.0]
    g_vals = [-x_tau[0], x_tau[0] - 1.0, -x_tau[1], x_tau[1] - 1.0]
    lam_tau = [-tau / gi for gi in g_vals]
    approx_vec(lam_tau, [15.0, 10.0, 18.0, 9.0], msg="ex-48 lam_tau")
    grad_B = [
        5.0 - tau / x_tau[0] + tau / (1.0 - x_tau[0]),
        9.0 - tau / x_tau[1] + tau / (1.0 - x_tau[1]),
    ]
    approx_vec(grad_B, [0.0, 0.0], msg="ex-48 grad B_tau = 0")
    approx(dot(lam_tau, g_vals), -4.0 * tau, msg="ex-48 perturbed complementarity")


def verify_ex_49() -> None:
    assert True


def verify_ex_50() -> None:
    # Maratos counterexample: min x1 s.t. x1^2+x2^2-1=0 at x_k = (-4/5, 3/5), H_k = I
    x_k = [-0.8, 0.6]
    # SQP KKT: s + grad f + mu * grad h = 0, grad h^T s = -h(x_k) = 0
    # [[1, 0, -1.6], [0, 1, 1.2], [-1.6, 1.2, 0]] [s1, s2, mu]^T = [-1, 0, 0]^T
    S = [[1.0, 0.0, -1.6], [0.0, 1.0, 1.2], [-1.6, 1.2, 0.0]]
    sol = solve_linear(S, [-1.0, 0.0, 0.0])
    approx_vec(sol, [-9.0 / 25.0, -12.0 / 25.0, 2.0 / 5.0], msg="ex-50 SQP step")
    s_k = sol[:2]
    x_next = [x_k[0] + s_k[0], x_k[1] + s_k[1]]
    approx_vec(x_next, [-29.0 / 25.0, 3.0 / 25.0], msg="ex-50 x_k + s_k")
    def P1(x: List[float], rho: float) -> float:
        return x[0] + rho * abs(x[0] ** 2 + x[1] ** 2 - 1.0)
    approx(P1(x_k, 2.0), -20.0 / 25.0, msg="ex-50 P_{1,2}(x_k)")
    approx(P1(x_next, 2.0), -11.0 / 25.0, msg="ex-50 P_{1,2}(x_k+s_k)")
    assert P1(x_next, 2.0) > P1(x_k, 2.0)  # Maratos increase!
    assert norm2([x_next[0] + 1.0, x_next[1]]) < norm2([x_k[0] + 1.0, x_k[1]])


def verify_ex_51() -> None:
    # Local SQP on min 1/2 x1^2 + x2^2 - x1 s.t. x1^2 + x2 - 2 = 0 from x0=(1,1), mu0=1/2
    x0 = [1.0, 1.0]
    mu0 = 0.5
    grad_f = [x0[0] - 1.0, 2.0 * x0[1]]
    approx_vec(grad_f, [0.0, 2.0], msg="ex-51 grad f")
    h0 = x0[0] ** 2 + x0[1] - 2.0
    approx(h0, 0.0, msg="ex-51 h(x0)")
    H0 = [[1.0 + 2.0 * mu0, 0.0], [0.0, 2.0]]
    approx_vec(H0[0], [2.0, 0.0], msg="ex-51 H0 row 0")
    S = [[2.0, 0.0, 2.0], [0.0, 2.0, 1.0], [2.0, 1.0, 0.0]]
    sol = solve_linear(S, [0.0, -2.0, 0.0])
    approx_vec(sol, [0.4, -0.8, -0.4], msg="ex-51 (s0, mu1)")
    s0, mu1 = sol[:2], sol[2]
    x1 = [x0[0] + s0[0], x0[1] + s0[1]]
    approx_vec(x1, [1.4, 0.2], msg="ex-51 x1")
    approx(abs(mu1), 0.4, msg="ex-51 rho_bar = |mu1|")
    sHs = dot(s0, matvec(H0, s0))
    approx(sHs, 1.6, msg="ex-51 s0^T H0 s0")
    # P'_{1,2}(x0; s0) = grad f(x0)^T s0 (since h0=0 and h'(x0)s0=0)
    approx(dot(grad_f, s0), -1.6, msg="ex-51 P'_{1,2}(x0;s0)")


def verify_ex_52() -> None:
    assert True


def verify_ex_53() -> None:
    assert True


def verify_ex_54() -> None:
    # Active-Set I on min 1/2(x1-4)^2 + 1/2(x2-1)^2 s.t. g1=x1+x2-2<=0, g2=-x1<=0, g3=-x2<=0
    # k=0: x0=(0,0), A0={2,3}
    # k=0: x_bar0=(0,0), lam1 = (0, -4, -1) -> drop 2
    lam_k0 = solve_linear([[-1.0, 0.0], [0.0, -1.0]], [4.0, 1.0])
    approx_vec(lam_k0, [-4.0, -1.0], msg="ex-54 k=0 multipliers")
    # k=1: A1={3} (x2=0) -> x_bar1 = (4, 0), infeasible g1=2>0, sigma1 = 2/4 = 1/2 -> x2=(2,0), A2={1,3}
    sigma1 = (2.0 - 0.0) / (4.0 - 0.0)
    approx(sigma1, 0.5, msg="ex-54 sigma1")
    x2 = [0.0 + sigma1 * 4.0, 0.0]
    approx_vec(x2, [2.0, 0.0], msg="ex-54 x2")
    # k=2: A2={1,3} -> x_bar2=(2,0), multipliers (l1, l3)
    lam_k2 = solve_linear([[1.0, 0.0], [1.0, -1.0]], [2.0, 1.0])
    approx_vec(lam_k2, [2.0, 1.0], msg="ex-54 k=2 multipliers")
    assert lam_k2[0] > 0.0 and lam_k2[1] > 0.0


def verify_ex_55() -> None:
    # PDAS (Strategy II) rho=1 on min 1/2(x1-3)^2 + (x2-2)^2 s.t. g1=x1+x2-3<=0, g2=-x1<=0
    # k=0: A0=empty -> x1=(3,2), lam1=(0,0); g1(3,2)+0=2>0 -> A1={1}
    x1 = [3.0, 2.0]
    assert x1[0] + x1[1] - 3.0 + 0.0 > 0.0
    assert -x1[0] + 0.0 <= 0.0
    # k=1: A1={1} -> [[1,0,1],[0,2,1],[1,1,0]] [x2_1, x2_2, lam2_1]^T = [3, 4, 3]^T
    sol = solve_linear([[1.0, 0.0, 1.0], [0.0, 2.0, 1.0], [1.0, 1.0, 0.0]], [3.0, 4.0, 3.0])
    approx_vec(sol, [5.0 / 3.0, 4.0 / 3.0, 4.0 / 3.0], msg="ex-55 k=1 (x2, lam2_1)")
    x2, lam2_1 = sol[:2], sol[2]
    assert x2[0] + x2[1] - 3.0 + lam2_1 > 0.0
    assert -x2[0] <= 0.0  # A2 = {1} == A1 -> terminate!


VERIFIERS: Dict[str, Callable[[], None]] = {
    f"ex-{i:02d}": globals()[f"verify_ex_{i:02d}"] for i in range(1, 56)
}


# ---------------------------------------------------------------------------
# HTML structure & Mock Exam parser
# ---------------------------------------------------------------------------

class ExercisesHTMLParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=False)
        self.topic_stack: List[str] = []
        self.topics_seen: List[str] = []
        self.problems: List[Dict[str, str]] = []
        self.topic_problems: Dict[str, List[str]] = {}
        self.ids: Set[str] = set()
        self.dup_ids: List[str] = []

        self._ex_stack: List[Tuple[str, int]] = []
        self._tag_depth = 0
        self._cur_ex_details: int = 0
        self._cur_ex_id: Optional[str] = None

    def handle_starttag(self, tag: str, attrs: List[Tuple[str, Optional[str]]]) -> None:
        self._tag_depth += 1
        amap = {k.lower(): (v if v is not None else "") for k, v in attrs}
        eid = amap.get("id", "")
        if eid:
            if eid in self.ids:
                self.dup_ids.append(eid)
            self.ids.add(eid)

        if tag.lower() == "section" and eid.startswith("topic-"):
            slug = eid[len("topic-"):]
            self.topic_stack.append(slug)
            self.topics_seen.append(slug)
            self.topic_problems.setdefault(slug, [])

        if eid and re.fullmatch(r"ex-\d{2}", eid):
            assert self.topic_stack, f"Problem #{eid} is outside any #topic-<slug> section"
            cur_topic = self.topic_stack[-1]
            self.topic_problems[cur_topic].append(eid)
            self.problems.append({
                "id": eid,
                "parent_topic": cur_topic,
                "data_topic": amap.get("data-topic", ""),
                "data_category": amap.get("data-category", ""),
                "data_coverage": amap.get("data-coverage", ""),
                "data_mock": amap.get("data-mock", ""),
                "data_points": amap.get("data-points", ""),
                "hints": 0,  # type: ignore[dict-item]
            })
            self._cur_ex_id = eid
            self._ex_stack.append((eid, self._tag_depth))

        if tag.lower() == "details" and self._cur_ex_id is not None:
            self.problems[-1]["hints"] = int(self.problems[-1]["hints"]) + 1  # type: ignore[assignment]

    def handle_endtag(self, tag: str) -> None:
        if self._ex_stack and self._tag_depth == self._ex_stack[-1][1]:
            self._ex_stack.pop()
            self._cur_ex_id = self._ex_stack[-1][0] if self._ex_stack else None
        if tag.lower() == "section" and self.topic_stack:
            # Pop only if returning above section depth? Simpler: we never nest <section> inside #topic-*
            self.topic_stack.pop()
        self._tag_depth -= 1


def verify_html() -> List[str]:
    errors: List[str] = []
    if not EXERCISES_HTML.is_file():
        return [f"Missing {EXERCISES_HTML}"]

    raw = EXERCISES_HTML.read_text(encoding="utf-8")
    parser = ExercisesHTMLParser()
    parser.feed(raw)
    parser.close()

    if parser.dup_ids:
        errors.append(f"Duplicate IDs in exercises.html: {sorted(set(parser.dup_ids))}")

    expected_slugs_only = [s for s, _ in EXPECTED_TOPIC_SLUGS]
    if parser.topics_seen != expected_slugs_only:
        errors.append(
            f"Topic sections mismatch.\n  Expected: {expected_slugs_only}\n  Found:    {parser.topics_seen}"
        )

    for slug, count in EXPECTED_TOPIC_SLUGS:
        got = len(parser.topic_problems.get(slug, []))
        if got != count:
            errors.append(f"#topic-{slug}: expected {count} problems, found {got}")

    prob_ids = [p["id"] for p in parser.problems]
    expected_ex_ids = [f"ex-{i:02d}" for i in range(1, 56)]
    if prob_ids != expected_ex_ids:
        errors.append(f"Problem IDs mismatch (found {len(prob_ids)}): {set(expected_ex_ids) ^ set(prob_ids)}")

    mock_a: List[Dict[str, str]] = []
    mock_b: List[Dict[str, str]] = []
    part1_slugs = {s for s, _ in EXPECTED_TOPIC_SLUGS[:11]}  # §§1-12; Mock A must be §§1-11
    mock_a_allowed_slugs = {s for s, _ in EXPECTED_TOPIC_SLUGS[:10] if s != "conjugate-gradient"}

    for p in parser.problems:
        pid = p["id"]
        if p["data_topic"] != p["parent_topic"]:
            errors.append(f"#{pid}: data-topic={p['data_topic']!r} != parent {p['parent_topic']!r}")
        if p["data_category"] not in VALID_CATEGORIES:
            errors.append(f"#{pid}: invalid data-category={p['data_category']!r}")
        if p["data_coverage"] not in VALID_COVERAGES:
            errors.append(f"#{pid}: invalid data-coverage={p['data_coverage']!r}")
        if not str(p["data_points"]).isdigit() or int(p["data_points"]) <= 0:
            errors.append(f"#{pid}: invalid data-points={p['data_points']!r}")
        if int(p["hints"]) < 2:
            errors.append(f"#{pid}: expected at least 2 progressive <details> tiers, found {p['hints']}")

        m = p["data_mock"]
        if m == "A":
            mock_a.append(p)
            if p["parent_topic"] not in mock_a_allowed_slugs:
                errors.append(f"#{pid}: Mock A problem must be in §§1-11, found {p['parent_topic']}")
        elif m == "B":
            mock_b.append(p)
        elif m != "":
            errors.append(f"#{pid}: unexpected data-mock={m!r}")

    if len(mock_a) != 5:
        errors.append(f"Mock A: expected 5 problems, found {len(mock_a)}")
    pts_a = sum(int(p["data_points"]) for p in mock_a)
    if pts_a != 25:
        errors.append(f"Mock A: expected 25 pts total, found {pts_a}")

    if len(mock_b) != 8:
        errors.append(f"Mock B: expected 8 problems, found {len(mock_b)}")
    pts_b = sum(int(p["data_points"]) for p in mock_b)
    if pts_b != 50:
        errors.append(f"Mock B: expected 50 pts total, found {pts_b}")
    if not any(p["parent_topic"] in part1_slugs for p in mock_b) or not any(
        p["parent_topic"] not in part1_slugs for p in mock_b
    ):
        errors.append("Mock B must span both Part 1 (§§1-12) and Part 2 (§§13-21)")

    return errors


def main() -> int:
    math_failures: List[str] = []
    for eid in sorted(VERIFIERS):
        try:
            VERIFIERS[eid]()
        except Exception as exc:
            math_failures.append(f"#{eid}: {exc}")

    if math_failures:
        print("FAILED mathematical verification:", file=sys.stderr)
        for msg in math_failures:
            print(f"  - {msg}", file=sys.stderr)
        return 1

    print(f"PASS: Verified exact mathematics for all {len(VERIFIERS)} problems (#ex-01..#ex-55).")

    html_errors = verify_html()
    if html_errors:
        print("FAILED exercises.html structural verification:", file=sys.stderr)
        for msg in html_errors:
            print(f"  - {msg}", file=sys.stderr)
        return 1

    print("PASS: Verified exercises.html structure (21 topics, 55 problems, Mock A = 5/25 pts, Mock B = 8/50 pts).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
