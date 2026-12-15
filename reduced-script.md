# Reduced Script: Nonlinear Optimization (§§1–21)

> [!INFO] About This Reduced Script
> Canonical numbering, theorem statements, and page numbers strictly follow the **January 26, 2026 English edition** of `01 Lecture/lecture_notes_nlopt.pdf` (Prof. Dr. Paul Manns & Christian Meyer, TU Dortmund, WS 2026/27). Earlier German-edition sheet citations are flagged with sheet-drift badges, and minor script typos are silently corrected with `[Script note]` callouts. Calibrated for a closed-book, handwritten written exam (`midterm1.md` & Midterm 2). Jump straight to the [Master Index: 18 Recurring Proof Techniques](#proof-patterns-index).

---

# Chapter 1: Introduction and Motivation

## <a id="sec-1"></a>§1 Definitions, Notation & Motivation
<!-- meta: sec=§1–§2 | tier=Core (compact) | coverage=Drilled | coverageLabel=Drilled (Implicit Foundation, Sheets 00–08) | topic=topics/foundations-linalg.html -->

> [!INFO] <a id="sec-2"></a>§2 Motivating Examples (Folded Summary, pp. 9–10)
> Two canonical problem classes motivate the entire course:
> 1. **Nonlinear Regression / Least Squares (Example 2.1, p. 9):** $\min_{x\in\mathbb{R}^n} \sum_{i=1}^N \|y_i - \sigma(u_i; x)\|^2$ — unconstrained smooth optimization (even when linear in parameters, models $\sigma$ are often nonlinear in $x$), later solved by Gauss–Newton (§9).
> 2. **Markowitz Portfolio Optimization (Example 2.2, pp. 9–10):** $\min_{x\in\mathbb{R}^n} x^\top \Sigma x$ s.t. $\sum_{i=1}^n x_i = 1$, $x \ge 0$, $\mu^\top x \ge \rho$ — a convex Quadratic Program (QP) because $x^\top \Sigma x = \mathbb{E}(\|(r-\mu)^\top x\|^2) \ge 0$ makes covariance $\Sigma$ positive semidefinite (§4, §15).

> [!NOTE] [Script note on Ex 2.2]
> On p. 10, the script writes that $x^\top \Sigma x \ge 0$ "ensures the positive definiteness of the covariance $\Sigma$." Mathematically, $x^\top \Sigma x \ge 0$ guarantees **positive semidefiniteness** (not strict positive definiteness, e.g., when two assets are perfectly correlated), which is still sufficient for convexity of the QP via [Theorem 4.4(1)](#thm-4-4).

### <a id="rem-1-2"></a>Remark 1.2 & Core Problem Notation (pp. 5–8)

- **General Optimization Problem (P):** $\min_{x \in F} f(x)$ with objective $f : \mathbb{R}^n \to \mathbb{R}$ and feasible set $F \subseteq \mathbb{R}^n$ (unconstrained if $F = \mathbb{R}^n$).
- **Standard Nonlinear Program (NLP):** $\min_{x \in \mathbb{R}^n} f(x)$ s.t. $h(x) = 0$, $g(x) \le 0$ with $h : \mathbb{R}^n \to \mathbb{R}^p$, $g : \mathbb{R}^n \to \mathbb{R}^m$.
- **LP & QP:** Linear Program if $f, g, h$ are affine; Quadratic Program (QP) if $f(x) = \frac{1}{2}x^\top A x + b^\top x + c$ ($A = A^\top$) and $g, h$ are affine.
- **Maximization to Minimization (Remark 1.2, p. 5):** Minimization is WLOG because $\arg\max_{x \in F} f(x) = \arg\min_{x \in F} (-f(x))$ (remember to flip signs before writing KKT conditions!).
- **Calculus & Norms:** Gradient $\nabla f(x) = f'(x)^\top \in \mathbb{R}^n$; Hessian $\nabla^2 f(x) \in \mathbb{R}^{n\times n}$ (symmetric for $C^2$ $f$ by Schwarz's theorem); Euclidean norm $\|x\| = \sqrt{x^\top x}$; spectral matrix norm $\|A\| := \sup_{x\ne 0} \frac{\|Ax\|}{\|x\|}$ satisfying submultiplicativity $\|Ax\| \le \|A\|\|x\|$ and, for any invertible $A \in \mathbb{R}^{n\times n}$,
  $$\frac{\|A^{-1} x\|}{\|x\|} \ge \frac{1}{\|A\|} \qquad \forall x \neq 0. \tag{1.4}$$

> [!TRAP] Exam Trap — Inverse Norm Equality (Eq. 1.4)
> Inequality (1.4) gives $\|A^{-1}\| \ge 1/\|A\|$ for any invertible matrix, **not** equality! Equality fails whenever $\kappa(A) := \|A\|\|A^{-1}\| > 1$.

### <a id="lem-1-3"></a>Lemma 1.3 — Spectral Norm of a Symmetric Matrix (p. 7)

Let $A \in \mathbb{R}^{n\times n}$ be **symmetric** ($A = A^\top$). Then its spectral norm equals its spectral radius:
$$\|A\| = \max_{1 \le i \le n} |\lambda_i(A)|.$$

> [!TRAP] Exam Trap — Symmetry Requirement in Lemma 1.3
> For non-symmetric matrices, $\|A\| = \sqrt{\lambda_{\max}(A^\top A)}$, **not** $\max_i |\lambda_i(A)|$.

### <a id="lem-1-4"></a>Lemma 1.4 — Spectral Norm & Inverse Norm for SPD Matrices (pp. 7–8)

Let $A \in \mathbb{R}^{n\times n}$ be **symmetric positive definite (SPD)**. Then:
$$\|A\| = \lambda_{\max}(A), \qquad \|A^{-1}\| = \frac{1}{\lambda_{\min}(A)}.$$

### <a id="lem-1-5"></a>Lemma 1.5 — Rayleigh Quotient Bounds (p. 8)

1. If $A \in \mathbb{R}^{n\times n}$ is symmetric, then for all $x \in \mathbb{R}^n$:
   $$\lambda_{\min}(A)\|x\|^2 \le x^\top A x \le \lambda_{\max}(A)\|x\|^2.$$
2. If $A \in \mathbb{R}^{n\times n}$ is SPD, then $A^{-1}$ is SPD and for all $x \in \mathbb{R}^n$:
   $$\frac{1}{\lambda_{\max}(A)}\|x\|^2 \le x^\top A^{-1} x \le \frac{1}{\lambda_{\min}(A)}\|x\|^2.$$

> [!NOTE] [Script note on Lem 1.5]
> In the proof on p. 8, the script writes "follows from $\lambda_{\max}(A) \ge 0$"; because $A$ is SPD, the exact bounds are $\lambda_{\max}(A) \ge \lambda_{\min}(A) > 0$.

> [!PROOF] <a id="pattern-spectral-rayleigh"></a>Proof Pattern 1 (3 steps) — Spectral Diagonalization & Rayleigh Bounds (`Lem 1.3–1.5`, Sheet 01 Ex 2)
> 1. **Diagonalize:** By the spectral theorem, write $A = Q^\top D Q$ with orthogonal $Q$ ($Q^\top Q = I$, $\|Qx\| = \|x\|$) and $D = \operatorname{diag}(\lambda_1, \dots, \lambda_n)$.
> 2. **Substitute:** Set $y = Qx$, so $x^\top A x = y^\top D y = \sum_{i=1}^n \lambda_i y_i^2$ and $\|Ax\|^2 = y^\top D^2 y = \sum_{i=1}^n \lambda_i^2 y_i^2$.
> 3. **Sandwich & Invert:** Bound $\lambda_{\min} \sum y_i^2 \le \sum \lambda_i y_i^2 \le \lambda_{\max} \sum y_i^2$ (and use eigenvalues $1/\lambda_i$ for $A^{-1} = Q^\top D^{-1} Q$).

### <a id="lem-1-6"></a>Lemma 1.6 — Mean Value Theorems (p. 8)

For $x, s \in \mathbb{R}^n$:
1. **1st-order scalar MVT ($f \in C^1(\mathbb{R}^n)$):** $\exists t \in [0,1]$ s.t. $f(x+s) - f(x) = \nabla f(x+ts)^\top s$.
2. **2nd-order scalar Taylor/MVT ($f \in C^2(\mathbb{R}^n)$):** $\exists t \in [0,1]$ s.t. $f(x+s) - f(x) = \nabla f(x)^\top s + \frac{1}{2} s^\top \nabla^2 f(x+ts) s$.
3. **Vector integral MVT ($F \in C^1(\mathbb{R}^n, \mathbb{R}^m)$):** $F(x+s) - F(x) = \int_0^1 F'(x+ts)s\,dt$.
4. **Gradient integral MVT ($f \in C^2(\mathbb{R}^n)$):** $\nabla f(x+s) - \nabla f(x) = \int_0^1 \nabla^2 f(x+ts)s\,dt$.

---

## <a id="sec-3"></a>§3 Existence of Optimal Solution
<!-- meta: sec=§3 | tier=Core | coverage=Drilled | coverageLabel=Drilled (Sheet 00, Sheet 06 & Midterm 1C) | topic=topics/existence.html -->

### <a id="def-3-1"></a>Definition 3.1 — Feasible Point (p. 10)
A point $x \in \mathbb{R}^n$ is **feasible** for (P) if $x \in F$.

### <a id="def-3-2"></a>Definition 3.2 — Global, Local & Isolated Minimizers (p. 10)
Let $\emptyset \neq F \subset \mathbb{R}^n$ and $f : \mathbb{R}^n \to \mathbb{R}$. A point $x^* \in F$ is:
- a **global minimizer** if $f(x^*) \le f(x)$ for all $x \in F$ (**strict / isolated global** if $<$ for $x \neq x^*$);
- a **local minimizer** if $\exists r > 0$ s.t. $f(x^*) \le f(x)$ for all $x \in F \cap B_r(x^*)$ (**isolated local** if $<$ for $x \in F \cap B_r(x^*) \setminus \{x^*\}$).

> [!TRAP] Exam Trap — "Isolated Local Minimizer" Terminology
> In this script, "isolated local minimizer" means **strict** local minimizer ($f(x^*) < f(x)$ on $F \cap B_r(x^*) \setminus \{x^*\}$). It does **not** by itself mean $x^*$ is an isolated *stationary* point (that requires e.g. SOSC via Lemma 8.14).

### <a id="def-3-3"></a>Definition 3.3 — Sublevel Set (p. 10)
The **sublevel set** of $f$ at $z \in F$ is $N_f(z) := \{x \in F : f(x) \le f(z)\}$.

### <a id="def-3-4"></a>Definition 3.4 — Lower Semi-Continuity (l.s.c.) (p. 11)
A function $f : \mathbb{R}^n \to \mathbb{R}$ is **lower semi-continuous (l.s.c.)** at $z \in \mathbb{R}^n$ if
$$\liminf_{x \to z} f(x) := \lim_{\rho \searrow 0} \inf_{\|x-z\| \le \rho} f(x) \ge f(z).$$
It is l.s.c. on $\mathbb{R}^n$ if this holds for every $z \in \mathbb{R}^n$ (sequentially: $x_k \to z \implies \liminf_{k\to\infty} f(x_k) \ge f(z)$).

### <a id="ex-3-6"></a>Example 3.6 — Downward vs. Upward Jump (p. 11)
The piecewise function $f(x) = -x$ ($x \le 0$) and $f(x) = x + 1$ ($x > 0$) jumps **downward** at $0$ ($f(0) = 0 < 1$) and **is l.s.c.**, attaining its minimum at $x=0$. Changing $f(0) = 1$ creates an **upward** jump, destroying l.s.c. and leaving $\inf f = 0$ unattained.

### <a id="rem-3-8"></a>Remark 3.8 — Continuity Implies l.s.c. (p. 11)
Every continuous function on $\mathbb{R}^n$ is lower semi-continuous.

### <a id="thm-3-9"></a>Theorem 3.9 — Generalized Weierstraß Existence Theorem (pp. 11–12)
**Hypotheses:** $f : \mathbb{R}^n \to \mathbb{R}$ is l.s.c. on $F$, and there exists $z \in F$ such that the sublevel set $N_f(z)$ is **compact** (closed and bounded in $\mathbb{R}^n$).  
**Conclusion:** Problem (P) $\min_{x\in F} f(x)$ has at least one **global minimizer** $x^* \in N_f(z) \subseteq F$.

### <a id="rem-3-10"></a>Remark 3.10 — Compact Feasible Set (p. 12)
If $\emptyset \neq F \subset \mathbb{R}^n$ is itself **compact** and $f$ is l.s.c. on $F$, Theorem 3.9 yields a global minimizer directly without checking a sublevel set.

### <a id="def-3-11"></a>Definition 3.11 — Radial Unboundedness (Coercivity) (p. 12)
A function $f : \mathbb{R}^n \to \mathbb{R}$ is **radially unbounded** on an unbounded set $M \subseteq \mathbb{R}^n$ if
$$\forall M_0 \in \mathbb{R}\;\exists R > 0:\quad f(x) \ge M_0 \quad \forall x \in M \text{ with } \|x\| \ge R \qquad \text{(i.e., } f(x) \to \infty \text{ as } \|x\| \to \infty \text{ in } M\text{)}.$$

### <a id="thm-3-12"></a>Theorem 3.12 — Existence on Unbounded Closed Sets (pp. 12–13)
**Hypotheses:** $\emptyset \neq F \subset \mathbb{R}^n$ is **closed** (and unbounded), and $f$ is **l.s.c.** and **radially unbounded** on $F$.  
**Conclusion:** Problem (P) has at least one global minimizer.

> [!PROOF] <a id="pattern-radial-existence"></a>Proof Pattern 2 (4 steps) — Existence via Radial Unboundedness & Compact Sublevel Set (`Thm 3.12`, Sheet 00 Ex 2)
> 1. **Pick anchor:** Choose any $x_0 \in F$ and consider $N_f(x_0) = \{x \in F : f(x) \le f(x_0)\}$.
> 2. **Boundedness:** By radial unboundedness with $M_0 := f(x_0) + 1$, $\exists R > 0$ s.t. $f(x) \ge M_0 > f(x_0)$ for $\|x\| \ge R$, so $N_f(x_0) \subset B_R(0)$ is bounded.
> 3. **Closedness:** If $x_k \in N_f(x_0)$ converges to $\bar x$, closedness of $F$ gives $\bar x \in F$ and l.s.c. gives $f(\bar x) \le \liminf f(x_k) \le f(x_0)$, so $\bar x \in N_f(x_0)$.
> 4. **Conclude:** $N_f(x_0)$ is compact $\implies$ apply [Theorem 3.9](#thm-3-9). *(For quadratics, lower-bound via [Lemma 1.5](#lem-1-5): $q(x) \ge \frac{1}{2}\lambda_{\min}(A)\|x\|^2 - \|b\|\|x\| - |c| \to \infty$.)*

### <a id="ex-3-13"></a>Example 3.13 — Existence Counterexamples & Non-Necessity (p. 13)
- Applying Theorem 3.12 to Example 3.6 on $F = \mathbb{R}$ gives global minimizer $x^* = 0$.
- **Radial unboundedness is sufficient, NOT necessary:** $f(x) = \sin(x)$ on $\mathbb{R}$ has infinitely many global minimizers despite failing radial unboundedness.
- **Classic counterexamples (Midterm 1C Ex 1b, Sheet 00 Ex 2.2–2.3):** $f(x) = e^x$ on $\mathbb{R}$ (strictly convex, bounded below by $0$, unattained); $f(x) = -x^2$ or $f(x)=x$ on $\mathbb{R}$ ($\inf = -\infty$, no minimum); $f(x) = \frac{x_1^2+x_2^2}{1+x_1^2+x_2^2} + (x_1-x_2)^2$ (bounded along $x_1=x_2$!).

---

# Chapter 2: Theory of Unconstrained Optimization

## <a id="sec-4"></a>§4 Convex Optimization
<!-- meta: sec=§4 | tier=Core | coverage=Drilled | coverageLabel=Drilled (Sheets 00, 01, 04 & Midterm 1C) | topic=topics/convexity-vi.html -->

### <a id="def-4-1"></a>Definition 4.1 — Convex Set (p. 17)
A set $C \subset \mathbb{R}^n$ is **convex** if $(1-\lambda)x + \lambda y \in C$ for all $x, y \in C$ and all $\lambda \in [0,1]$.

### <a id="def-4-2"></a>Definition 4.2 — Convex & Strictly Convex Functions (p. 17)
Let $C \subset \mathbb{R}^n$ be convex and $f : C \to \mathbb{R}$.
1. $f$ is **convex** on $C$ if $f((1-\lambda)x + \lambda y) \le (1-\lambda)f(x) + \lambda f(y)$ for all $x, y \in C$ and $\lambda \in [0,1]$.
2. $f$ is **strictly convex** on $C$ if $f((1-\lambda)x + \lambda y) < (1-\lambda)f(x) + \lambda f(y)$ for all $x \neq y \in C$ and $\lambda \in (0,1)$.

> [!NOTE] [Script note on Def 4.2(2)]
> The script prints $\lambda \in [0,1]$ in the strict convexity clause; the mathematically exact range is $\lambda \in (0,1)$ since $\lambda = 0, 1$ always give equality.

### <a id="thm-4-3"></a>Theorem 4.3 — First-Order Characterization of Convexity (pp. 18–19)
**Hypotheses:** $C \subset \mathbb{R}^n$ convex, $f \in C^1(\mathbb{R}^n)$.  
**Conclusion:**
1. $f$ is **convex** on $C$ $\iff$ $f(y) - f(x) \ge \nabla f(x)^\top (y - x)$ for all $x, y \in C$.
2. $f$ is **strictly convex** on $C$ $\iff$ $f(y) - f(x) > \nabla f(x)^\top (y - x)$ for all $x, y \in C$ with $x \neq y$.

### <a id="thm-4-4"></a>Theorem 4.4 — Second-Order Characterization of Convexity (pp. 19–20)
**Hypotheses:** $C \subset \mathbb{R}^n$ open and convex, $f \in C^2(\mathbb{R}^n)$.  
**Conclusion:**
1. $f$ is **convex** on $C$ $\iff$ $\nabla^2 f(x) \succeq 0$ (positive semidefinite) for all $x \in C$.
2. If $\nabla^2 f(x) \succ 0$ (positive definite) for all $x \in C$, then $f$ is **strictly convex** on $C$.

### <a id="rem-4-5"></a>Remark 4.5 — Openness & Converse Trap (p. 20)
1. Openness of $C$ is **not** needed for Theorem 4.4(2) or for the $(\Leftarrow)$ direction of Theorem 4.4(1).
2. **The converse of Theorem 4.4(2) is FALSE:** $f(x) = x^4$ is strictly convex on $\mathbb{R}$, yet $f''(0) = 0$ (not positive definite at $0$).

### <a id="def-4-6"></a>Definition 4.6 — Uniform (Strong) Convexity (p. 20)
A $C^2$ function $f$ is **uniformly convex** on convex $C$ if $\exists \mu > 0$ such that
$$s^\top \nabla^2 f(x) s \ge \mu \|s\|^2 \qquad \forall s \in \mathbb{R}^n,\; \forall x \in C.$$
Uniform convexity $\implies$ strict convexity, whereas the converse fails ($f(x) = x^4$).

### <a id="thm-4-7"></a>Theorem 4.7 — Local = Global, Solution Set & Uniqueness (p. 20)
Let $C \subset \mathbb{R}^n$ be convex and $f : C \to \mathbb{R}$ be convex:
1. Every **local minimizer** of $\min_{x\in C} f(x)$ is a **global minimizer**.
2. The set of global minimizers is **convex**.
3. If $f$ is **strictly convex**, there is **at most one** global minimizer. *(Does not guarantee existence: $e^x$ on $\mathbb{R}$.)*

### <a id="thm-4-8"></a>Theorem 4.8 — Necessary Variational Inequality (VI) (p. 21)
**Hypotheses:** $C \subset \mathbb{R}^n$ is **convex**, $x^* \in C$ is a **local minimizer** of $\min_{x\in C} f(x)$, and $f$ is differentiable at $x^*$. *(Does NOT require $f$ to be convex!)*  
**Conclusion:**
$$\nabla f(x^*)^\top (x - x^*) \ge 0 \qquad \forall x \in C. \tag{VI}$$

> [!TRAP] Exam Trap — VI Necessity vs. Sufficiency (Midterm 1C Ex 2a)
> - **Theorem 4.8** requires **$C$ convex**, **not** $f$ convex! If (VI) fails at $x^* \in C$, then $x^*$ is **not** even a local minimizer.
> - **Conversely**, if $f$ is **non-convex**, satisfying (VI) does **not** imply $x^*$ is a local minimizer (e.g., local maximizer or saddle point on the boundary).

### <a id="rem-4-9"></a>Remark 4.9 — Directional Derivative Weakening (p. 21)
Differentiability at $x^*$ in Theorem 4.8 can be weakened to existence of directional derivatives in all feasible directions $x - x^*$ ($x \in C$).

### <a id="thm-4-11"></a>Theorem 4.11 — Sufficiency of (VI) Under Convexity (p. 22)
**Hypotheses:** $C \subset \mathbb{R}^n$ convex, $f$ differentiable and **convex** on $C$.  
**Conclusion:** Every $x^* \in C$ satisfying (VI) is a **global minimizer** of $f$ on $C$.  
*(Note: Lemma 4.10, p. 21, bridges (VI) to arbitrary sets with $x^* \in \operatorname{int}(F)$, yielding $\nabla f(x^*) = 0$.)*

> [!PROOF] <a id="pattern-convex-vi"></a>Proof Pattern 3 (2–4 steps) — Convexity & (VI) $\implies$ Global Min (`Thms 4.3, 4.4, 4.8, 4.11`, Sheet 01 Ex 1.3)
> - **Necessity of (VI) (`Thm 4.8`):** For $x \in C$ and small $t \in (0,1)$, convexity gives $x^* + t(x-x^*) \in C \cap B_r(x^*)$, so $0 \le \frac{f(x^*+t(x-x^*))-f(x^*)}{t} \xrightarrow{t\searrow 0} \nabla f(x^*)^\top(x-x^*)$.
> - **Sufficiency of (VI) (`Thm 4.11`):** For any $x \in C$, combine [Theorem 4.3(1)](#thm-4-3) and (VI):
>   $$f(x) - f(x^*) \stackrel{\text{Thm 4.3}}{\ge} \nabla f(x^*)^\top (x - x^*) \stackrel{\text{(VI)}}{\ge} 0 \implies f(x^*) \le f(x).$$
> - **Convexity $\Leftarrow$ Tangent Inequality (`Thm 4.3` $\Leftarrow$):** Set $z = (1-\lambda)x + \lambda y$ and sum $(1-\lambda)(f(x)-f(z)) + \lambda(f(y)-f(z)) \ge \nabla f(z)^\top((1-\lambda)x + \lambda y - z) = 0$.

---

## <a id="sec-5"></a>§5 Unconstrained Optimality Conditions
<!-- meta: sec=§5 | tier=Core | coverage=Drilled | coverageLabel=Drilled (Sheets 01–02) | topic=topics/unconstrained-opt.html -->

### <a id="lem-5-1"></a>Lemma 5.1 — Subspace Variational Equality (p. 22)
If $U \subseteq \mathbb{R}^n$ is a linear subspace, $x^* \in U$ is a local minimizer of $f$ on $U$, and $f$ is differentiable at $x^*$, then $\nabla f(x^*)^\top h = 0$ for all $h \in U$ (test [Theorem 4.8](#thm-4-8) with $x = x^* \pm h$).

### <a id="thm-5-2"></a>Theorem 5.2 — First-Order Necessary Optimality Condition (FONC) (p. 22)
**Hypotheses:** $x^* \in \mathbb{R}^n$ is a local minimizer of $\min_{x\in\mathbb{R}^n} f(x)$ and $f$ is differentiable at $x^*$.  
**Conclusion:** $\nabla f(x^*) = 0$.

### <a id="def-5-3"></a>Definition 5.3 — Stationary Point (p. 22)
Any point $x^* \in \mathbb{R}^n$ with $\nabla f(x^*) = 0$ is a **stationary point** of $f$.

### <a id="prop-5-4"></a>Proposition 5.4 — Second-Order Necessary Optimality Condition (SONC) (p. 23)
**Hypotheses:** $x^*$ is a local minimizer on $\mathbb{R}^n$ and $f \in C^2(B_\rho(x^*))$ for some $\rho > 0$.  
**Conclusion:** $\nabla f(x^*) = 0$ and $\nabla^2 f(x^*) \succeq 0$ (positive semidefinite).

### <a id="thm-5-5"></a>Theorem 5.5 — Second-Order Sufficient Optimality Condition (SOSC) (pp. 23–24)
**Hypotheses:** $f \in C^2(U)$ ($U \subseteq \mathbb{R}^n$ open), $\nabla f(x^*) = 0$, and $\nabla^2 f(x^*) \succ 0$ (positive definite).  
**Conclusion:** There exist $\varepsilon > 0$ and $\mu > 0$ such that
$$f(x) - f(x^*) \ge \frac{\mu}{4}\|x - x^*\|^2 \qquad \forall x \in B_\varepsilon(x^*). \tag{5.4}$$
In particular, $x^*$ is an **isolated local minimizer** of $f$.

### <a id="rem-5-6"></a>Remark 5.6 — Quadratic Growth Condition (p. 24)
Inequality (5.4) is called the **quadratic growth condition**.

### <a id="cor-5-7"></a>Corollary 5.7 — Equivalence of SOSC & Quadratic Growth (p. 24)
For $f \in C^2$ near $x^*$, the quadratic growth condition (5.4) is **equivalent** to SOSC ($\nabla f(x^*) = 0$ and $\nabla^2 f(x^*) \succ 0$).

> [!PROOF] <a id="pattern-sonc-sosc-mvt"></a>Proof Pattern 4 (4 steps) — 2nd-Order MVT for SONC & Quadratic Growth Converse (`Prop 5.4, Cor 5.7`)
> 1. **Perturb along unit direction:** For any $s \in \mathbb{R}^n$ and small $t > 0$, set $x = x^* + ts$.
> 2. **Apply 2nd-order MVT ([Lemma 1.6](#lem-1-6)):** $\exists \tau_t \in [0,1]$ with $f(x^*+ts) - f(x^*) = t\nabla f(x^*)^\top s + \frac{t^2}{2}s^\top \nabla^2 f(x^* + \tau_t ts)s$.
> 3. **Cancel $\nabla f(x^*) = 0$ & divide by $t^2/2$:** Obtain $s^\top \nabla^2 f(x^* + \tau_t ts)s \ge 0$ (for SONC) or $\ge \frac{\mu}{2}\|s\|^2$ (from (5.4) in Cor 5.7).
> 4. **Pass $t \searrow 0$:** By continuity of $\nabla^2 f$, conclude $s^\top \nabla^2 f(x^*) s \ge 0$ (Prop 5.4) or $\ge \frac{\mu}{2}\|s\|^2 > 0$ for $s \neq 0$ (Cor 5.7).

> [!TRAP] Exam Trap — Unconstrained Optimality Hierarchy Gaps
> - Stationary ($\nabla f = 0$) $\not\implies$ local min (could be local max or saddle, e.g., $x_1^2 - 2x_2^2$).
> - SONC ($\nabla f = 0, \nabla^2 f \succeq 0$) $\not\implies$ local min ($f(x) = x^3$ at $x = 0$).
> - Isolated local min $\not\implies$ SOSC / quadratic growth ($f(x) = x^4$ at $x = 0$ has $f''(0) = 0$).

---

# Chapter 3: Unconstrained Optimization Algorithms

## <a id="sec-6"></a>§6 General Descent Algorithms
<!-- meta: sec=§6 | tier=Core | coverage=Drilled | coverageLabel=Drilled (Sheet 02) | topic=topics/general-descent.html -->

### <a id="def-6-1"></a>Definition 6.1 — Descent Direction (p. 25)
For $f$ differentiable at $x$, $s \in \mathbb{R}^n$ is a **descent direction** if $\nabla f(x)^\top s < 0$.

### <a id="lem-6-2"></a>Lemma 6.2 — Local Descent Along a Descent Direction (p. 25)
If $f$ is differentiable at $x$ and $\nabla f(x)^\top s < 0$, then $\exists \bar\sigma > 0$ such that $f(x + \sigma s) < f(x)$ for all $\sigma \in (0, \bar\sigma]$.

### <a id="alg-6-3"></a>Algorithm 6.3 — General Descent Algorithm (pp. 25–26)
1. Choose $x_0 \in \mathbb{R}^n$, set $k = 0$.
2. **While** $\nabla f(x_k) \neq 0$:
   - Choose a descent direction $s_k \in \mathbb{R}^n$ ($\nabla f(x_k)^\top s_k < 0$).
   - Choose a step size $\sigma_k > 0$ with $f(x_k + \sigma_k s_k) < f(x_k)$.
   - Update $x_{k+1} = x_k + \sigma_k s_k$, $k \leftarrow k + 1$.

### <a id="ex-6-5"></a>Example 6.5 — Canonical Descent Directions (p. 26)
1. **Anti-gradient:** $s = -\nabla f(x)$ ($\nabla f(x)^\top s = -\|\nabla f(x)\|^2 < 0$).
2. **SPD-scaled direction:** $B s = -\nabla f(x)$ for SPD $B \implies \nabla f(x)^\top s = -\nabla f(x)^\top B^{-1} \nabla f(x) \le -\frac{1}{\lambda_{\max}(B)}\|\nabla f(x)\|^2 < 0$.
3. **Newton direction:** $\nabla^2 f(x) s = -\nabla f(x)$ whenever $\nabla^2 f(x) \succ 0$.

### <a id="rem-6-6"></a>Remark 6.6 — Practical Stopping Criterion (p. 26)
In practice, $\nabla f(x_k) \neq 0$ is replaced by $\|\nabla f(x_k)\| > \mathrm{TOL}$ (or relative residual).

### <a id="def-6-7"></a>Definition 6.7 — Admissible Search Directions (p. 27)
A sequence $\{s_k\}$ of descent directions generated by a non-terminating Algorithm 6.3 is **admissible** if
$$\frac{\nabla f(x_k)^\top s_k}{\|s_k\|} \to 0 \implies \nabla f(x_k) \to 0.$$

### <a id="def-6-8"></a>Definition 6.8 — Uniform Angle Condition (Gradient-Based Directions) (p. 27)
Search directions $\{s_k\}$ satisfy the **uniform angle condition** (are **gradient-based**) if $\exists c_0 > 0$ such that
$$-\frac{\nabla f(x_k)^\top s_k}{\|s_k\|} \ge c_0 \|\nabla f(x_k)\| \qquad \forall k \in \mathbb{N}_0 \qquad \left(\text{i.e., } \cos\angle(-\nabla f(x_k), s_k) \ge c_0\right).$$

### <a id="lem-6-9"></a>Lemma 6.9 — Uniform Angle Implies Admissibility (p. 28)
If $\{s_k\}$ satisfies the uniform angle condition (Definition 6.8) in a non-terminating Algorithm 6.3, then $\{s_k\}$ is admissible.

### <a id="ex-6-10"></a>Example 6.10 — Verifying Uniform Angle for Anti-Gradient & SPD Matrices (p. 28)
1. Anti-gradient $s_k = -\nabla f(x_k)$ satisfies Definition 6.8 with $c_0 = 1$.
2. Scaled steps $B_k s_k = -\nabla f(x_k)$ with SPD $B_k$ satisfying $\lambda_{\min}(B_k) \ge \underline{\lambda} > 0$ and $\|B_k\| \le \overline{\lambda}$ satisfy Definition 6.8 with $c_0 = \underline{\lambda}/\overline{\lambda}$.

> [!PROOF] <a id="pattern-spd-uniform-angle"></a>Proof Pattern 5 (3 steps) — SPD Uniform Angle Verification (`Ex 6.10(2)`, Sheet 01 Ex 2)
> 1. **Lower-bound inner product:** $-\nabla f(x_k)^\top s_k = s_k^\top B_k s_k \ge \lambda_{\min}(B_k)\|s_k\|^2 \ge \underline{\lambda}\|s_k\|^2$ ([Lemma 1.5](#lem-1-5)).
> 2. **Upper-bound gradient:** $\|\nabla f(x_k)\| = \|B_k s_k\| \le \|B_k\|\|s_k\| \le \overline{\lambda}\|s_k\|$.
> 3. **Divide by $\|s_k\|$:** $-\frac{\nabla f(x_k)^\top s_k}{\|s_k\|} \ge \underline{\lambda}\|s_k\| \ge \frac{\underline{\lambda}}{\overline{\lambda}}\|\nabla f(x_k)\|$, giving $c_0 = \underline{\lambda}/\overline{\lambda}$.

### <a id="def-6-11"></a>Definition 6.11 — Admissible Step Sizes (p. 28)
Step sizes $\{\sigma_k\}$ with $f(x_k + \sigma_k s_k) < f(x_k)$ are **admissible** if
$$f(x_k) - f(x_k + \sigma_k s_k) \to 0 \implies \frac{\nabla f(x_k)^\top s_k}{\|s_k\|} \to 0.$$

### <a id="rem-6-12"></a>Remark 6.12 — Efficient Step Sizes (p. 29)
The stronger **efficient step size** condition $f(x_k) - f(x_k + \sigma_k s_k) \ge \theta \left(\frac{\nabla f(x_k)^\top s_k}{\|s_k\|}\right)^2$ ($\theta > 0$) trivially implies admissibility.

### <a id="thm-6-13"></a>Theorem 6.13 — Global Convergence of General Descent (pp. 29–30)
**Hypotheses:** $f \in C^1(\mathbb{R}^n)$, Algorithm 6.3 does not terminate finitely, $\{s_k\}$ is admissible, and $\{\sigma_k\}$ is admissible.  
**Conclusion:**
1. $f(x_{k+1}) < f(x_k)$ for all $k \in \mathbb{N}_0$.
2. Every accumulation point $x^*$ of $\{x_k\}$ is stationary ($\nabla f(x^*) = 0$).
3. If $\{x_k\}$ admits an accumulation point, then $\lim_{k\to\infty} \nabla f(x_k) = 0$.

> [!PROOF] <a id="pattern-monotone-cauchy"></a>Proof Pattern 6 (5 steps) — Monotone-Cauchy Stationarity Chain (`Thm 6.13`)
> 1. **Monotonicity + cluster point:** $f(x_{k+1}) < f(x_k)$ and a subsequence $x_{k_\ell} \to x^*$ imply $f(x_{k_\ell}) \to f(x^*)$, hence the whole monotone sequence satisfies $f(x_k) \searrow f(x^*) > -\infty$.
> 2. **Cauchy difference:** Therefore $f(x_k) - f(x_{k+1}) \to 0$.
> 3. **Step admissibility ([Def 6.11](#def-6-11)):** $\implies \frac{\nabla f(x_k)^\top s_k}{\|s_k\|} \to 0$.
> 4. **Direction admissibility ([Def 6.7](#def-6-7)):** $\implies \nabla f(x_k) \to 0$.
> 5. **Continuity:** $\nabla f(x^*) = \lim_{\ell\to\infty} \nabla f(x_{k_\ell}) = 0$.

### <a id="thm-6-15"></a>Theorem 6.15 — Full Convergence Under Strict Convexity (pp. 30–31)
**Hypotheses:** $f \in C^1(\mathbb{R}^n)$, $N_f(x_0)$ is **convex and compact**, $f$ is **strictly convex** on $N_f(x_0)$, and $\{s_k\}, \{\sigma_k\}$ are admissible.  
**Conclusion:** $f$ has a unique global minimizer $x^*$ on $N_f(x_0)$ and $x_k \to x^*$.

### <a id="rem-6-16"></a>Remark 6.16 — Compactness & Strict Convexity Caveats (p. 31)
Compactness of $N_f(x_0)$ follows from radial unboundedness ([Theorem 3.12](#thm-3-12)); Theorem 6.15 is restrictive because $x_0$ must already lie in a region where $N_f(x_0)$ is strictly convex.

> [!TRAP] Exam Traps — Descent & Step-Size Failure Modes (Sheet 02 Ex 2 & Ex 3)
> - **Tangential drift:** Descent alone ($\nabla f(x_k)^\top s_k < 0$) is **not** enough! If $\angle(-\nabla f(x_k), s_k) \to \pi/2$, iterates spiral/creep along contours without reaching a stationary point.
> - **Vanishing / overshooting steps:** Strict decrease $f(x_{k+1}) < f(x_k)$ alone is **not** enough! Tiny steps $\sigma_k = 2^{-(k+2)}$ stall before $x^*$.
> - **Existence of cluster points:** Theorem 6.13 does **not** guarantee an accumulation point exists (need compact $N_f(x_0)$) nor that accumulation points are local *minima* (only stationary).

---

## <a id="sec-7"></a>§7 Step Size Control
<!-- meta: sec=§7 | tier=Core (trimmed) | coverage=Drilled | coverageLabel=Drilled (Sheet 03) | topic=topics/step-size-control.html -->

### <a id="alg-7-1"></a>Algorithm 7.1 — Armijo Backtracking Line Search (p. 32)
**Exact line search & quadratic step approximations (pp. 31–32):** Exact $\sigma_k^* = \arg\min_{\sigma \ge 0} f(x_k + \sigma s_k)$ satisfies $\varphi_k'(\sigma_k^*) = 0$. Quadratic model estimates give $\tilde\sigma_k = -\frac{\nabla f(x_k)^\top s_k}{s_k^\top \nabla^2 f(x_k) s_k}$ (fails if $s_k^\top \nabla^2 f(x_k) s_k \le 0$!) and Hessian-free $\hat\sigma_k = -\frac{\nabla f(x_k)^\top s_k}{2(f(x_k+s_k)-f(x_k)-\nabla f(x_k)^\top s_k)}$.

**Backtracking Armijo Rule:** Given $\beta, \gamma \in (0,1)$, $\sigma^{(0)} > 0$, $x$, and descent direction $s$:
1. Set $m = 0$.
2. **While** $f(x) - f(x + \sigma^{(m)} s) < -\gamma \sigma^{(m)} \nabla f(x)^\top s$:
   - Set $\sigma^{(m+1)} = \beta \sigma^{(m)}$, $m \leftarrow m + 1$.
3. Return $\sigma = \sigma^{(m)}$.

### <a id="rem-7-2"></a>Remark 7.2 — Armijo Condition & Typical Parameters (p. 32)
Inequality $f(x) - f(x + \sigma s) \ge -\gamma \sigma \nabla f(x)^\top s$ (7.5) is the **Armijo condition** (typical: $\beta = 0.5$, $\gamma = 10^{-2}$).

### <a id="lem-7-3"></a>Lemma 7.3 — Finite Termination of Armijo (pp. 32–33)
**Hypotheses:** $f$ differentiable at $x$, $\gamma \in (0,1)$, $\nabla f(x)^\top s < 0$.  
**Conclusion:** $\exists \bar\sigma > 0$ such that Armijo (7.5) holds for all $\sigma \in [0, \bar\sigma]$; thus Algorithm 7.1 terminates finitely.

> [!PROOF] <a id="pattern-armijo-unit-step"></a>Proof Pattern 7 (4 steps) — Armijo Finite Termination & $\gamma < 1/2$ Unit Step (`Lem 7.3`, `Thm 8.15(2)`)
> - **Finite termination (`Lem 7.3`):** $\lim_{\sigma \searrow 0} \frac{f(x) - f(x+\sigma s)}{\sigma} = -\nabla f(x)^\top s > -\gamma \nabla f(x)^\top s$ since $\gamma < 1$; thus the ratio exceeds $-\gamma \nabla f(x)^\top s$ for all sufficiently small $\sigma > 0$.
> - **Why $\gamma < 1/2$ accepts $\sigma_k = 1$ near $x^*$ (`Thm 8.15(2)`):** Plug $\nabla f(x_k) = -\nabla^2 f(x_k) s_k^N$ into 2nd-order MVT ([Lemma 1.6](#lem-1-6)) to obtain
>   $$f(x_k) - f(x_k+s_k^N) + \gamma \nabla f(x_k)^\top s_k^N = \left(\tfrac{1}{2} - \gamma\right)(s_k^N)^\top \nabla^2 f(x_k) s_k^N + o(\|s_k^N\|^2) > 0,$$
>   using $\frac{1}{2} - \gamma > 0$ and $\nabla^2 f(x^*) \succ 0$! *(If $\gamma \ge 1/2$, Armijo rejects $\sigma_k=1$ asymptotically.)*

### <a id="thm-7-4"></a>Theorem 7.4 — Admissibility of Armijo Step Sizes (pp. 33–35)
**Hypotheses:** $f \in C^1(\mathbb{R}^n)$, $N_f(x_0)$ **compact**, constant $\beta, \gamma \in (0,1)$ and $\sigma^{(0)} > 0$, and descent directions $\{s_k\}$ satisfy the **non-vanishing step-length condition**
$$\|s_k\| \ge \varphi\!\left(-\frac{\nabla f(x_k)^\top s_k}{\|s_k\|}\right) \qquad \forall k \in \mathbb{N}_0 \tag{7.7}$$
for some strictly increasing function $\varphi : [0, \infty) \to [0, \infty)$.  
**Conclusion:** Armijo backtracking produces **admissible step sizes** $\{\sigma_k\}$. *(Long technical proof cut.)*

> [!TRAP] Exam Trap — Why Condition (7.7) Is Needed for Armijo
> If $\|s_k\| \to 0$ too fast while $-\nabla f(x_k)^\top s_k / \|s_k\| \not\to 0$, Armijo accepts $\sigma_k = \sigma^{(0)}$ immediately with tiny step $\sigma^{(0)}\|s_k\|$, breaking admissibility! Checking (7.7) via Cauchy–Schwarz: $\|s_k\| \ge c\|\nabla f(x_k)\| \ge c\frac{-\nabla f(x_k)^\top s_k}{\|s_k\|}$ gives $\varphi(t) = ct$.

### <a id="rem-7-5"></a>Remark 7.5 — Variable Initial Step Size (p. 35)
$\sigma^{(0)}$ need not be constant — it suffices that $\sigma_k^{(0)} \ge \sigma_{\min} > 0$, allowing $\sigma_k^{(0)} = \max\{\sigma_{\min}, \tilde\sigma_k\}$.

### <a id="lem-7-6"></a>Lemma 7.6 — Admissibility of Powell–Wolfe Step Sizes (pp. 35–36)
**Hypotheses:** $f \in C^1(\mathbb{R}^n)$, $N_f(x_0)$ **compact**, $0 < \gamma < \theta < 1$, and $\{\sigma_k\}$ satisfies both **Armijo** (7.5) and the **curvature condition**:
$$\nabla f(x_k + \sigma_k s_k)^\top s_k \ge \theta \nabla f(x_k)^\top s_k. \tag{7.17}$$
**Conclusion:** $\{\sigma_k\}$ is admissible for **any** descent directions $\{s_k\}$ (condition (7.7) is **not** needed!).

### <a id="alg-7-8"></a>Algorithm 7.8 — Powell–Wolfe Line Search (Concept, p. 37)
Two-phase bracket-and-bisect search requiring $0 < \gamma < \theta < 1$:
1. **Bracket:** Find $[\sigma_-, \sigma_+]$ where $\sigma_-$ satisfies Armijo and $\sigma_+$ violates Armijo (halving or doubling from $\sigma^{(0)}$; requires $\inf_{\sigma > 0} f(x + \sigma s) > -\infty$).
2. **Bisect:** Repeatedly test midpoint $\sigma = \frac{1}{2}(\sigma_- + \sigma_+)$, updating $\sigma_-$ or $\sigma_+$, until $\sigma_-$ also satisfies curvature condition (7.17).

### <a id="rem-7-9"></a>Remark 7.9 — Powell–Wolfe Cost & Parameter Ordering (pp. 37–38)
Powell–Wolfe costs extra function and gradient evaluations per step compared to Armijo (typical: $\gamma = 10^{-2}, \theta = 0.9$). **Parameter trap:** $0 < \gamma < \theta < 1$ is strictly required; if $\theta \le \gamma$, no acceptable step need exist in the bracket! *(Auxiliaries `Lem 7.7`, `Lem 7.10`, `Rem 7.11` cut.)*

---

## <a id="sec-8"></a>§8 Gradient & Newton's Method
<!-- meta: sec=§8 | tier=Core (trimmed) | coverage=Drilled | coverageLabel=Drilled (Sheets 04–05) | topic=topics/gradient-newton.html -->

### <a id="alg-8-1"></a>Algorithm 8.1 — Gradient Method with Armijo Line Search (p. 39)
[Algorithm 6.3](#alg-6-3) with $s_k = -\nabla f(x_k)$ and Armijo backtracking ([Algorithm 7.1](#alg-7-1)).

### <a id="thm-8-2"></a>Theorem 8.2 — Global Convergence of Gradient + Armijo (p. 39)
**Hypotheses:** $f \in C^1(\mathbb{R}^n)$, $N_f(x_0)$ compact, non-terminating Algorithm 8.1.  
**Conclusion:** Every accumulation point of $\{x_k\}$ is stationary. If $N_f(x_0)$ is also convex and $f$ is strictly convex on $N_f(x_0)$, then $x_k \to x^*$ (unique global minimizer).

> [!NOTE] [Script note on Thm 8.2]
> The script statement omits compact $N_f(x_0)$ from the first sentence, even though its proof immediately invokes [Theorem 7.4](#thm-7-4) which requires compact $N_f(x_0)$.

### <a id="rem-8-3"></a>Remark 8.3 — Zigzagging of Steepest Descent (p. 40)
Exact-line-search gradient steps satisfy $\nabla f(x_{k+1})^\top s_k = 0 \implies s_{k+1}^\top s_k = 0$ (orthogonal zigzagging, linear convergence rate $\frac{\kappa-1}{\kappa+1}$), making it slow for ill-conditioned problems ($\kappa \gg 1$), though cheap and robust ($C^1$ only).

### <a id="alg-8-4"></a>Algorithm 8.4 — Local Newton's Method (pp. 40–41)
For $F(x) = 0$: solve $F'(x_k) s_k = -F(x_k)$ and set $x_{k+1} = x_k + s_k$ ($\sigma_k \equiv 1$). For optimization ($F = \nabla f$): solve $\nabla^2 f(x_k) s_k^N = -\nabla f(x_k)$ (minimizing the 2nd-order Taylor model $q_k(s)$ when $\nabla^2 f(x_k) \succ 0$).

### <a id="def-8-5"></a>Definition 8.5 — Convergence Rates (p. 41)
Let $x_k \to x^*$ with $x_k \neq x^*$:
- **Linear:** $\exists \gamma \in (0,1), \ell \in \mathbb{N}$ s.t. $\|x_{k+1} - x^*\| \le \gamma \|x_k - x^*\|$ for all $k \ge \ell$.
- **Superlinear:** $\lim_{k\to\infty} \frac{\|x_{k+1} - x^*\|}{\|x_k - x^*\|} = 0$.
- **Quadratic:** $\exists C > 0, \ell \in \mathbb{N}$ s.t. $\|x_{k+1} - x^*\| \le C \|x_k - x^*\|^2$ for all $k \ge \ell$.

### <a id="rem-8-6"></a>Remark 8.6 — Rate Hierarchy (p. 42)
Quadratic $\implies$ superlinear $\implies$ linear (for any $\gamma \in (0,1)$). *(Counterexample to converse: $x_k = (1/4)^{2^k}$ for even $k$, $x_{k-1}/k$ for odd $k$ is superlinear but not quadratic, Sheet 05 Ex 1.)*

### <a id="thm-8-7"></a>Theorem 8.7 — Local Convergence of Newton's Method (p. 42)
**Hypotheses:** $F \in C^1(\mathbb{R}^n, \mathbb{R}^n)$, $F(x^*) = 0$, and $F'(x^*)$ is **regular (invertible)**.  
**Conclusion:** $\exists \delta > 0$ s.t. $\forall x_0 \in B_\delta(x^*)$, Algorithm 8.4 converges **superlinearly** to $x^*$ (or terminates finitely). If $F'$ is **locally Lipschitz** on $B_\delta(x^*)$, convergence is **quadratic**: $\|x_{k+1} - x^*\| \le \|F'(x^*)^{-1}\| L \|x_k - x^*\|^2$.

> [!TRAP] Exam Traps — Pure Newton Failure & Singular Hessian (Sheet 04 Ex 1–2)
> 1. Pure Newton (Alg 8.4) can diverge even on strictly convex functions ($f(x) = |x| - \arctan|x|$ for $|x_0| \ge 2$), or converge to a local *maximizer* or saddle point!
> 2. If $F'(x^*)$ is **singular** (e.g., $f(x) = |x|^p, p > 2$, $f''(0) = 0$), Newton converges only **linearly** with rate $\frac{p-2}{p-1}$ — no contradiction to Theorem 8.7!

### <a id="alg-8-8"></a>Algorithm 8.8 — Globalized Newton's Method (p. 43)
Given $\gamma \in (0, 1/2)$, $\beta \in (0,1)$, $\sigma^{(0)} > 0$, $\alpha \in (0,1)$, $0 < \underline{\lambda} \le \overline{\lambda}$:
1. If $\nabla^2 f(x_k)$ is invertible, solve $\nabla^2 f(x_k) s_k^N = -\nabla f(x_k)$.
2. **Angle test:** If $-\nabla f(x_k)^\top s_k^N \ge \alpha \|\nabla f(x_k)\| \|s_k^N\|$, set $s_k = s_k^N$; otherwise fall back to solving $B_k s_k = -\nabla f(x_k)$ with SPD $B_k$ satisfying $\lambda_{\min}(B_k) \ge \underline{\lambda}$ and $\|B_k\| \le \overline{\lambda}$.
3. Compute $\sigma_k$ by Armijo backtracking ([Algorithm 7.1](#alg-7-1)) and update $x_{k+1} = x_k + \sigma_k s_k$.

### <a id="rem-8-9"></a>Remark 8.9 — Fallback Choices & $\gamma < 1/2$ (p. 44)
Why $\gamma \in (0, 1/2)$? To allow $\sigma_k = 1$ locally ([Pattern 7](#pattern-armijo-unit-step)). Valid SPD fallbacks include $B_k = I$ (anti-gradient) or the spectral shift $B_k = \nabla^2 f(x_k) + (\mu - \min\{0, \lambda_{\min}(\nabla^2 f(x_k))\})I$. The angle test ensures uniform angle constant $c_0 = \min\{\alpha, \underline{\lambda}/\overline{\lambda}\}$.

### <a id="thm-8-10"></a>Theorem 8.10 — Global Convergence of Globalized Newton (pp. 44–45)
**Hypotheses:** $f \in C^2(\mathbb{R}^n)$, $N_f(x_0)$ compact, non-terminating Algorithm 8.8.  
**Conclusion:** $\{s_k\}$ and $\{\sigma_k\}$ are admissible (verifying (7.7) using $\max_{N_f(x_0)} \|\nabla^2 f\| \le C$ and $\|B_k\| \le \overline{\lambda}$), so Theorems 6.13 and 6.15 apply.

### <a id="rem-8-11"></a>Remark 8.11 — "Globalization" $\neq$ Global Minimum (p. 45)
"Globalization" means convergence from **arbitrary (global) starting points $x_0$** to a stationary point / local minimizer — it does **not** guarantee finding a *global* minimum!

### <a id="thm-8-15"></a>Theorem 8.15 — Fast Local Convergence of Globalized Newton (pp. 47–49)
**Hypotheses:** $f \in C^2(\mathbb{R}^n)$, $N_f(x_0)$ compact, non-terminating Algorithm 8.8 has an accumulation point $x^*$ with $\nabla^2 f(x^*) \succ 0$, $\gamma \in (0, 1/2)$, $0 < \alpha \le \bar\alpha := \frac{\lambda_{\min}(\nabla^2 f(x^*))}{4\|\nabla^2 f(x^*)\|}$.  
**Conclusion:**
1. $x^*$ is an isolated local minimizer and $x_k \to x^*$.
2. If $\sigma^{(0)} = 1$, $\exists M$ s.t. $s_k = s_k^N$ and $\sigma_k = 1$ for all $k \ge M$, yielding superlinear (or quadratic if $\nabla^2 f$ is locally Lipschitz) convergence. *(Long proof & `Lem 8.12–8.14` cut.)*

### <a id="rem-8-16"></a>Remark 8.16 — Removing the $\bar\alpha$ Restriction (p. 49)
Replacing the angle test with $-\nabla f(x_k)^\top s_k^N \ge \min\{c_1, c_2\|\nabla f(x_k)\|^p\}\|\nabla f(x_k)\|\|s_k^N\|$ removes the unknown threshold $\alpha \le \bar\alpha$.

---

## <a id="sec-9"></a>§9 Quasi-Newton Algorithms
<!-- meta: sec=§9 | tier=Core (trimmed) | coverage=Drilled | coverageLabel=Drilled (Sheet 05) | topic=topics/quasi-newton-bfgs.html -->

### <a id="alg-9-1"></a>Algorithm 9.1 — Globalized Newton-Type Algorithm (p. 50)
Identical to [Algorithm 8.8](#alg-8-8), except $\nabla^2 f(x_k)$ is replaced by a symmetric invertible approximation $H_k \in \mathbb{R}^{n\times n}$ solving $H_k \hat s_k = -\nabla f(x_k)$, with angle test, SPD fallback $B_k$, and Armijo backtracking ($\gamma \in (0, 1/2)$).
- **Gauss–Newton for nonlinear least squares $f(x) = \frac{1}{2}\|F(x)\|^2$ (Sheet 05 Ex 2):** Uses $H_k = F'(x_k)^\top F'(x_k)$ (neglecting $\sum_i F_i(x_k) \nabla^2 F_i(x_k)$, which vanishes as $F(x_k) \to 0$).

### <a id="rem-9-2"></a>Remark 9.2 — Variable Metric Algorithms (p. 50)
$H_k$ is chosen symmetric (matching Schwarz's theorem) and ideally SPD; also called **variable metric algorithms**.

### <a id="thm-9-3"></a>Theorem 9.3 — Dennis–Moré Theorem (pp. 51–54)
**Hypotheses:** $F \in C^1(\mathbb{R}^n, \mathbb{R}^n)$, $F(x^*) = 0$, $F'(x^*)$ invertible, $\{M_k\}$ invertible, and $x_{k+1} = x_k - M_k^{-1} F(x_k) \to x^*$.  
**Conclusion:**
1. If the **Dennis–Moré condition** holds:
   $$\lim_{k\to\infty} \frac{\|(M_k - F'(x^*))(x_{k+1} - x_k)\|}{\|x_{k+1} - x_k\|} = 0, \tag{9.3}$$
   then $x_k \to x^*$ **superlinearly**.
2. If $F'$ is locally Lipschitz around $x^*$ and $\|(M_k - F'(x^*))(x_{k+1} - x_k)\| \le C\|x_{k+1} - x_k\|^2$ (9.4), then $x_k \to x^*$ **quadratically**. *(Long proof cut.)*

### <a id="cor-9-4"></a>Corollary 9.4 — Proof of Theorem 8.7 (pp. 51–52)
Sets $M_k = F'(x_k)$ and proves local contraction on $B_\delta(x^*)$, then invokes Theorem 9.3 to deduce [Theorem 8.7](#thm-8-7).

### <a id="rem-9-5"></a>Remark 9.5 — Optimization Form of Dennis–Moré (p. 52)
Setting $F = \nabla f$, $M_k = H_k$, and $\hat s_k = x_{k+1} - x_k$ gives the optimization Dennis–Moré condition $\frac{\|(H_k - \nabla^2 f(x^*))\hat s_k\|}{\|\hat s_k\|} \to 0$ (9.6).

### <a id="rem-9-6"></a>Remark 9.6 — Key Properties & Equivalence (p. 54)
1. Dennis–Moré (9.3) is **necessary and sufficient** for superlinear convergence (converse holds, Sheet 05 Ex 3).
2. Condition (9.4) $\implies$ (9.3).
3. **Classic trap:** $\|H_k - \nabla^2 f(x_k)\| \to 0$ is **sufficient but NOT necessary** — $H_k$ only needs to match $\nabla^2 f(x^*)$ **along the step direction** $\hat s_k$! *(Also by Lemma 9.7, replacing $F'(x^*)$ with $F'(x_k)$ in (9.3) is equivalent when $x_k \to x^*$.)*

### <a id="thm-9-8"></a>Theorem 9.8 — Global & Local Convergence of Newton-Type Methods (p. 55) <span class="sheet-drift">Sheet 05 Ex 2.4 cites Theorem 9.7</span>
**Hypotheses:** $f \in C^2(\mathbb{R}^n)$, $N_f(x_0)$ compact, non-terminating Algorithm 9.1 with $\{\|H_k\|\}$ bounded.  
**Conclusion:**
1. $\{s_k\}$ and $\{\sigma_k\}$ are admissible (Theorems 6.13 & 6.15 apply).
2. If Dennis–Moré (9.6) holds, $\sigma^{(0)} = 1$, and an accumulation point $x^*$ satisfies $\nabla^2 f(x^*) \succ 0$, then for $0 < \alpha \le \bar\alpha$, $x_k \to x^*$ **superlinearly** (and **quadratically** under (9.7) + locally Lipschitz $\nabla^2 f$).

> [!NOTE] [Script note on Thm 9.8(2)]
> Quadratic convergence in part (2) additionally requires $\nabla^2 f$ to be **locally Lipschitz continuous** near $x^*$ (carried over from [Theorem 9.3(2)](#thm-9-3)).

### <a id="rem-9-9"></a>Remark 9.9 — Why SPD Approximations $H_k$ (p. 56)
At a strict local minimizer $\nabla^2 f(x^*) \succ 0$, choosing $H_k$ SPD guarantees $s_k = \hat s_k$ is a descent direction and aligns with local curvature.

### <a id="lem-9-10"></a>Lemma 9.10 — BFGS & Inverse BFGS Update (pp. 56–58)
With step $d_k := x_{k+1} - x_k$ and gradient difference $y_k := \nabla f(x_{k+1}) - \nabla f(x_k)$, the **Quasi-Newton (secant) equation** is $H_{k+1} d_k = y_k$ (9.17). The rank-2 **BFGS update** is:
$$H_{k+1} = H_k - \frac{H_k d_k (H_k d_k)^\top}{d_k^\top H_k d_k} + \frac{y_k y_k^\top}{y_k^\top d_k}. \tag{9.21}$$
If $H_k$ is **SPD** and the **curvature condition** $y_k^\top d_k > 0$ (9.22) holds, then $H_{k+1}$ is SPD and its inverse is:
$$H_{k+1}^{-1} = H_k^{-1} + \frac{(d_k - H_k^{-1} y_k) d_k^\top + d_k (d_k - H_k^{-1} y_k)^\top}{y_k^\top d_k} - \frac{(d_k - H_k^{-1} y_k)^\top y_k}{(y_k^\top d_k)^2} d_k d_k^\top. \tag{9.23}$$

### <a id="alg-9-11"></a>Algorithm 9.11 — Globalized BFGS Algorithm (p. 58)
Identical to [Algorithm 9.1](#alg-9-1), except it updates $H_k^{-1}$ directly via (9.23), computes $\hat s_k = -H_k^{-1}\nabla f(x_k)$ without solving a linear system, and uses **Powell–Wolfe line search** ([Algorithm 7.8](#alg-7-8)) with $\gamma \in (0, 1/2)$, $\theta \in (\gamma, 1)$.

### <a id="rem-9-12"></a>Remark 9.12 — Initialization & Restarts (p. 58)
Standard initialization is $H_0 = I$ (starts with an anti-gradient step); occasional restarts or sliding windows are used in practice.

### <a id="lem-9-13"></a>Lemma 9.13 — Powell–Wolfe Guarantees $y_k^\top d_k > 0$ & SPD BFGS Matrices (p. 59)
**Hypotheses:** $H_0^{-1}$ SPD, Algorithm 9.11 uses Powell–Wolfe step sizes ($\theta < 1$).  
**Conclusion:** $y_k^\top d_k > 0$ and $H_k$ is SPD for all $k \in \mathbb{N}_0$.

> [!PROOF] <a id="pattern-powell-wolfe-bfgs"></a>Proof Pattern 8 (3 steps) — Powell–Wolfe $\implies y_k^\top d_k > 0$ (`Lem 9.13`)
> 1. **Expand $y_k^\top d_k$:** $y_k^\top d_k = (\nabla f(x_{k+1}) - \nabla f(x_k))^\top (\sigma_k s_k) = \sigma_k \nabla f(x_k + \sigma_k s_k)^\top s_k - \sigma_k \nabla f(x_k)^\top s_k$.
> 2. **Apply Powell–Wolfe curvature (7.17):** $\nabla f(x_k + \sigma_k s_k)^\top s_k \ge \theta \nabla f(x_k)^\top s_k$, giving
>    $$y_k^\top d_k \ge \sigma_k (\theta - 1) \nabla f(x_k)^\top s_k > 0 \qquad (\text{since } \sigma_k > 0,\; \theta < 1,\; \nabla f(x_k)^\top s_k < 0).$$
> 3. **Induct with [Lemma 9.10](#lem-9-10):** $H_k$ SPD and $y_k^\top d_k > 0 \implies H_{k+1}$ is SPD. *(Armijo alone does NOT guarantee $y_k^\top d_k > 0$!)*

### <a id="lem-9-14"></a>Lemma 9.14 — Quasi-Newton + $\|H_{k+1}-H_k\|\to 0 \implies$ Dennis–Moré (pp. 59–60)
If $f \in C^2$, $H_{k+1} d_k = y_k$, $\|H_{k+1} - H_k\| \to 0$, and $x_k \to x^*$, then Dennis–Moré holds and $x_{k+1} = x_k - H_k^{-1}\nabla f(x_k)$ converges superlinearly.

### <a id="rem-9-15"></a>Remark 9.15 — Applicability Beyond BFGS (p. 60)
Lemma 9.14 holds for any Quasi-Newton update satisfying the secant equation; BFGS satisfies $\|H_{k+1} - H_k\| \to 0$ when $\{\|H_k\|\}$ stays bounded.

### <a id="rem-9-16"></a>Remark 9.16 — Limited-Memory BFGS (L-BFGS) Trade-Off (p. 60)
Full BFGS matrices $H_k, H_k^{-1}$ become dense even when $\nabla^2 f$ is sparse. Writing $H_{k+1}^{-1} = V_k^\top H_k^{-1} V_k + \rho_k d_k d_k^\top$ ($V_k = I - \rho_k y_k d_k^\top$, $\rho_k = 1/(y_k^\top d_k)$) and keeping only the last $m+1$ pairs $(y_j, d_j)$ ($m \in \{3, \dots, 9\}$) drops memory/time to $O(mn)$ matrix-free — **at the cost of losing superlinear convergence in general**.

---

## <a id="sec-10"></a>§10 Conjugate Gradient Algorithms
<!-- meta: sec=§10 | tier=Compressed | coverage=Skipped in Part 1 | coverageLabel=Skipped in Part 1 | topic=topics/conjugate-gradient.html -->

> [!INFO] Compressed Section Takeaway (pp. 61–66)
> **What it does:** Solves large SPD quadratic problems $\min_{x\in\mathbb{R}^n} \frac{1}{2}x^\top A x + b^\top x + c$ ($Ax = -b$) using $O(n)$ memory and matrix-vector products $As_k$ by generating mutually **$A$-conjugate** directions $s_i^\top A s_j = 0$ ($i \neq j$, which are linearly independent via `Lem 10.1`).  
> **Key trade-off:** Linear CG terminates in $\le n$ steps in exact arithmetic ([Theorem 10.5](#thm-10-5)) and achieves iterative bound $\|x_k - x^*\| \le 2\sqrt{\kappa}\left(\frac{\sqrt{\kappa}-1}{\sqrt{\kappa}+1}\right)^k \|x_0 - x^*\|$ — strictly faster than steepest descent's $\frac{\kappa-1}{\kappa+1}$! For general $C^1$ functions, **Fletcher–Reeves** ($\beta_k^{\mathrm{FR}} = \frac{\|\nabla f(x_{k+1})\|^2}{\|\nabla f(x_k)\|^2}$) has stronger global convergence theory, while **Polak–Ribière** ($\beta_k^{\mathrm{PR}} = \frac{(\nabla f(x_{k+1})-\nabla f(x_k))^\top \nabla f(x_{k+1})}{\|\nabla f(x_k)\|^2}$) performs better practically (both agree on quadratics since $g_{k+1}^\top g_k = 0$). *(`Lem 10.2` induction cut.)*

### <a id="alg-10-3"></a>Algorithm 10.3 — Linear Conjugate Gradient Algorithm (p. 64)
Given SPD $A$, $x_0$, $g_0 = Ax_0 + b$, $s_0 = -g_0$: for $k = 0, 1, \dots$ while $g_k \neq 0$:
$$\sigma_k = \frac{\|g_k\|^2}{s_k^\top A s_k}, \quad x_{k+1} = x_k + \sigma_k s_k, \quad g_{k+1} = g_k + \sigma_k A s_k, \quad \beta_k = \frac{\|g_{k+1}\|^2}{\|g_k\|^2}, \quad s_{k+1} = -g_{k+1} + \beta_k s_k.$$
*(Satisfies $g_k^\top s_k = -\|g_k\|^2 < 0$ and expanding orthogonality $g_{k+1}^\top s_j = 0$ for all $j \le k$.)*

### <a id="thm-10-5"></a>Theorem 10.5 — Finite Termination of Linear CG (p. 64)
For SPD $A \in \mathbb{R}^{n\times n}$, [Algorithm 10.3](#alg-10-3) finds the unique global minimizer $x^* = -A^{-1}b$ in at most $n$ iterations (in exact arithmetic).

---

## <a id="sec-11"></a>§11 Trust-Region Algorithms
<!-- meta: sec=§11 | tier=Core | coverage=Drilled | coverageLabel=Drilled (Sheets 06–07) | topic=topics/trust-region.html -->

### <a id="tr-subproblem"></a>Exact Trust-Region Subproblem & Auxiliary $\tilde q$ Optimality (pp. 66–68, Sheet 06 Ex 1–2)
Minimize the quadratic model $q_k(s) := f(x_k) + \nabla f(x_k)^\top s + \frac{1}{2} s^\top H_k s$ ($H_k = H_k^\top$, $\|H_k\| \le C_H$) over the trust region:
$$\min_{s \in \mathbb{R}^n} q_k(s) \quad \text{s.t.} \quad \|s\| \le \Delta_k. \tag{11.2}$$
With $c := \nabla f(x_k)$ and $H := H_k$, a point $\bar s$ is a **global minimizer** of (11.2) if (and in fact iff) $\exists \lambda \ge 0$ such that:
$$(H + \lambda I)\bar s = -c, \qquad \lambda(\|\bar s\| - \Delta_k) = 0, \qquad \|\bar s\| \le \Delta_k, \qquad H + \lambda I \succeq 0.$$

> [!PROOF] <a id="pattern-aux-qtilde"></a>Proof Pattern 9 (3 steps) — Auxiliary Convex Quadratic $\tilde q$ (`TR Optimality`, Sheet 06 Ex 1.2)
> 1. **Define penalized model:** Set $\tilde q(s) := q(s) + \frac{\lambda}{2}\|s\|^2$. Since $\nabla^2 \tilde q = H + \lambda I \succeq 0$ and $\nabla \tilde q(\bar s) = (H + \lambda I)\bar s + c = 0$, $\bar s$ globally minimizes $\tilde q$ on $\mathbb{R}^n$ ([Thm 4.4](#thm-4-4) + [Thm 4.11](#thm-4-11)).
> 2. **Write global optimality:** For all $s \in \mathbb{R}^n$, $q(s) + \frac{\lambda}{2}\|s\|^2 \ge q(\bar s) + \frac{\lambda}{2}\|\bar s\|^2$.
> 3. **Use complementarity:** For any $\|s\| \le \Delta_k$, $\lambda(\|\bar s\|^2 - \|s\|^2) = \lambda(\Delta_k^2 - \|s\|^2) \ge 0$ since $\lambda \ge 0$ and $\lambda(\|\bar s\| - \Delta_k) = 0$, whence $q(s) \ge q(\bar s)$.

### <a id="alg-11-1"></a>Algorithm 11.1 — Trust-Region Algorithm (p. 68)
Given $\Delta_{\min} > 0$, $0 < \eta_1 \ll \eta_2 < 1$, $0 < \beta_1 < 1 < \beta_2$, $\Delta_0 \ge \Delta_{\min}$:
1. Compute an approximate solution $s_k$ to (11.2) with $\|s_k\| \le \Delta_k$.
2. Compute the reduction ratio $\rho_k := \frac{\mathrm{ared}_k}{\mathrm{pred}_k} = \frac{f(x_k) - f(x_k + s_k)}{f(x_k) - q_k(s_k)}$.
3. **Update:**
   - If $\rho_k < \eta_1$ (**null step**): $x_{k+1} = x_k$, $\Delta_{k+1} = \beta_1 \Delta_k$.
   - If $\eta_1 \le \rho_k < \eta_2$ (**successful**): $x_{k+1} = x_k + s_k$, $\Delta_{k+1} = \max\{\Delta_{\min}, \Delta_k\}$.
   - If $\rho_k \ge \eta_2$ (**very successful**): $x_{k+1} = x_k + s_k$, $\Delta_{k+1} = \max\{\Delta_{\min}, \beta_2 \Delta_k\}$.

### <a id="rem-11-2"></a>Remark 11.2 — Line-Search vs. Trust-Region Philosophy (p. 68)
Line search chooses the **direction first** and then the step size; trust-region chooses the **step bound $\Delta_k$ first** and then optimizes direction and length simultaneously inside $B_{\Delta_k}(0)$ (typical: $\eta_1 = 10^{-3}, \eta_2 = 0.9, \beta_1 = 0.5, \beta_2 = 2$).

### <a id="def-11-3"></a>Definition 11.3 — Generalized Cauchy Decrease Condition (p. 69)
Step $s_k$ ($\|s_k\| \le \Delta_k$) satisfies **generalized Cauchy decrease** with constant $\mu \in (0,1]$ if ($\|H_k\| \le C_H$):
$$\mathrm{pred}_k = f(x_k) - q_k(s_k) \ge \frac{\mu}{2}\|\nabla f(x_k)\| \min\left\{\Delta_k,\, \frac{\|\nabla f(x_k)\|}{C_H}\right\}. \tag{11.5}$$

### <a id="lem-11-4"></a>Lemma 11.4 — Global TR Minimizer Satisfies Cauchy Decrease ($\mu = 1$) (p. 69)
If $s_k$ is a global solution of (11.2) with $\|H_k\| \le C_H$, then $s_k$ satisfies (11.5) with $\mu = 1$.

> [!PROOF] <a id="pattern-cauchy-decrease"></a>Proof Pattern 9b (3 steps) — Generalized Cauchy Decrease (`Lem 11.4`, `Lem 11.14`)
> 1. **Test scaled anti-gradient:** Compare $\tilde s = -\frac{\Delta_k}{\|\nabla f(x_k)\|}\nabla f(x_k)$ (when $\Delta_k C_H \le \|\nabla f(x_k)\|$) vs. $\hat s = -\frac{1}{C_H}\nabla f(x_k)$ (when $\Delta_k C_H > \|\nabla f(x_k)\|$); both satisfy $\|s\| \le \Delta_k$.
> 2. **Bound quadratic term:** Using $s^\top H_k s \le C_H \|s\|^2$, plug into $f(x_k) - q_k(s) = -\nabla f(x_k)^\top s - \frac{1}{2} s^\top H_k s$.
> 3. **Conclude $\mu = 1$:** Both cases yield $f(x_k) - q_k(s_k) \ge f(x_k) - q_k(s) \ge \frac{1}{2}\|\nabla f(x_k)\|\min\left\{\Delta_k, \frac{\|\nabla f(x_k)\|}{C_H}\right\}$.

### <a id="def-11-5"></a>Definition 11.5 — Successful Iteration vs. Null Step (p. 69)
Iteration $k$ is **successful** if $\rho_k \ge \eta_1$ (then $x_{k+1} = x_k + s_k$); otherwise it is a **null step** ($x_{k+1} = x_k$).

### <a id="thm-11-9"></a>Theorem 11.9 — Global Convergence of Trust-Region (p. 72)
**Hypotheses:** $f \in C^1(\mathbb{R}^n)$, non-terminating Algorithm 11.1, $\|H_k\| \le C_H$, $\|s_k\| \le \Delta_k$, and generalized Cauchy decrease (11.5). *(Does NOT require compact $N_f(x_0)$!)*  
**Conclusion:** Every accumulation point of $\{x_k\}$ is stationary ($\nabla f(x^*) = 0$). *(Auxiliaries `Lem 11.6–11.8` cut.)*

### <a id="alg-11-10"></a>Algorithm 11.10 — Trust-Region-Newton Step (p. 72)
In step 1 of Algorithm 11.1 (with $H_k = \nabla^2 f(x_k)$):
- If $\lambda_{\min}(\nabla^2 f(x_k)) > 0$ **and** $\|s_k^N\| \le \Delta_k$, take $s_k = s_k^N$ ($= -\nabla^2 f(x_k)^{-1}\nabla f(x_k)$).
- Otherwise, compute any $s_k$ with $\|s_k\| \le \Delta_k$ satisfying Cauchy decrease (11.5).

> [!TRAP] Exam Trap — Invertible $\neq$ Positive Definite in Alg 11.10
> Unlike Globalized Newton ([Algorithm 8.8](#alg-8-8)), Trust-Region-Newton **must check $\lambda_{\min}(\nabla^2 f(x_k)) > 0$**, not merely invertibility! If $\nabla^2 f(x_k)$ is invertible but indefinite, $s_k^N$ is a saddle/maximizer of $q_k$, not a minimizer, breaking Cauchy decrease.

### <a id="cor-11-11"></a>Corollary 11.11 — Global Convergence of TR-Newton (p. 73) <span class="sheet-drift">Sheet 07 Ex 2.4 cites Theorem 11.11</span>
Algorithm 11.10 satisfies Cauchy decrease (11.5), so [Theorem 11.9](#thm-11-9) applies whenever $\{\|\nabla^2 f(x_k)\|\}$ is bounded (e.g., compact $N_f(x_0)$).

### <a id="thm-11-12"></a>Theorem 11.12 — Fast Local Convergence of TR-Newton (p. 73)
**Hypotheses:** $f \in C^2(\mathbb{R}^n)$, $N_f(x_0)$ **compact**, accumulation point $x^*$ of Algorithm 11.10 satisfies $\nabla^2 f(x^*) \succ 0$.  
**Conclusion:** $x_k \to x^*$ **superlinearly** (and **quadratically** if $\nabla^2 f$ is locally Lipschitz near $x^*$). *(Note: converges to a local min/stationary point, not necessarily a global minimum — Sheet 07 Ex 2.5.)*

### <a id="def-11-13"></a>Definition 11.13 — Cauchy Point (p. 74) <span class="sheet-drift">Sheet 07 Ex 1 cites (11.11)</span>
With $g_k := \nabla f(x_k) \neq 0$, the **Cauchy point** $s_k^C := -\frac{t^*}{\|g_k\|} g_k$ solves the 1D subproblem $\min_{t \in [0,\Delta_k]} q_k\left(-t \frac{g_k}{\|g_k\|}\right)$ (11.15), giving closed form:
$$t^* = \begin{cases} \min\left\{\Delta_k,\; \dfrac{\|g_k\|^3}{g_k^\top H_k g_k}\right\} & \text{if } g_k^\top H_k g_k > 0, \\[8pt] \Delta_k & \text{if } g_k^\top H_k g_k \le 0. \end{cases}$$

### <a id="lem-11-14"></a>Lemma 11.14 — Cauchy Point Satisfies Cauchy Decrease (p. 74)
For any symmetric $H_k$ with $\|H_k\| \le C_H$, the Cauchy point $s_k^C$ satisfies (11.5) with $\mu = 1$.

### <a id="alg-11-15"></a>Algorithm 11.15 — Dogleg Algorithm (pp. 74–75) <span class="sheet-drift">Sheet 07 Ex 2.1 cites Algorithm 11.14</span>
Concrete implementation of Algorithm 11.10 with $H_k = \nabla^2 f(x_k)$:
1. **Case 1 ($\nabla^2 f(x_k) \succ 0$ and $\|s_k^N\| \le \Delta_k$):** Return full Newton step $s_k = s_k^N$.
2. **Case 2 ($\nabla^2 f(x_k) \succ 0$ and $\|s_k^N\| > \Delta_k$):** Compute Cauchy point $s_k^C$ and minimize $q_k$ along the dogleg segment $s_k^D(t) = s_k^C + t(s_k^N - s_k^C)$ ($t \in [0,1]$) subject to $\|s_k^D(t)\| \le \Delta_k$ (11.17).
3. **Case 3 ($\nabla^2 f(x_k) \not\succ 0$):** Return Cauchy point $s_k = s_k^C$.

### <a id="lem-11-16"></a>Lemma 11.16 — Dogleg Satisfies Cauchy Decrease (pp. 75–76)
The dogleg step $s_k$ satisfies (11.5) with $\mu = 1$ (proved in Case 2 via convexity of $q_k$: $q_k(s_k^D(\bar t)) \le (1-\bar t)q_k(s_k^C) + \bar t q_k(s_k^N) \le q_k(s_k^C)$). Hence Corollary 11.11 and Theorem 11.12 apply.

### <a id="lem-11-17"></a>Lemma 11.17 — Dogleg Boundary Formula (p. 76) <span class="sheet-drift">Sheet 07 Ex 2.1 cites Lemma 11.16 &amp; (11.13)</span>
In Dogleg Case 2 ($\nabla f(x_k) \neq 0$, $\nabla^2 f(x_k) \succ 0$, $\|s_k^N\| > \Delta_k$), $t \mapsto q_k(s_k^D(t))$ is strictly convex with unconstrained minimum at $t=1$, hence strictly decreasing on $[0,1]$. Thus the optimal dogleg point lies on the **boundary** $\|s_k^D(\bar t)\| = \Delta_k$, where $\bar t \in [0,1]$ solves the scalar quadratic:
$$\|s_k^N - s_k^C\|^2 \bar t^2 + 2 (s_k^C)^\top (s_k^N - s_k^C) \bar t + \|s_k^C\|^2 - \Delta_k^2 = 0.$$

### <a id="rem-11-18"></a>Remark 11.18 — Alternative Subproblem Solvers (p. 76)
Large-scale alternatives include **Steihaug-CG** (truncating CG [Algorithm 10.3](#alg-10-3) at $\|s\| \le \Delta_k$) and exact penalty methods (§16).

---

## <a id="sec-12"></a>§12 Derivative-Free Algorithms (Nelder–Mead)
<!-- meta: sec=§12 | tier=Compressed | coverage=Skipped in Part 1 | coverageLabel=Skipped in Part 1 | topic=topics/nelder-mead.html -->

> [!INFO] Compressed Section Takeaway (pp. 77–79)
> **What it does:** Minimizes $f : \mathbb{R}^n \to \mathbb{R}$ using only function evaluations on a geometric simplex (no derivatives!).  
> **Key trade-offs:** Easy to implement and derivative-free, but slow, restricted to low dimensions $n$, lacks general convergence guarantees (can fail on smooth functions for $n \ge 2$). When $f$ is differentiable in complex code, prefer **Automatic Differentiation (AD)** (`Rem 12.5`).  
> **Exam Trap:** The Nelder–Mead **simplex** algorithm has **nothing** to do with the Dantzig **simplex** algorithm for Linear Programming!

### <a id="def-12-1"></a>Definition 12.1 — $n$-Dimensional Simplex (p. 77)
An **$n$-dimensional simplex** $S = \operatorname{conv}\{x_0, \dots, x_n\}$ is the convex hull of $n+1$ affinely independent points ($x_1 - x_0, \dots, x_n - x_0$ linearly independent).

### <a id="alg-12-2"></a>Algorithm 12.2 — Nelder–Mead Simplex Algorithm (pp. 77–78)
Given $0 < \alpha < 1 < \beta$, $0 < \gamma \le 1$ (typical: $\alpha = 0.5, \beta = 2, \gamma = 1$), let $x_{k,m}$ be the worst vertex, $x_{k,\ell}$ the best, $\bar f$ the second-worst value, and $s_k = \frac{1}{n}\sum_{i \neq m} x_{k,i}$ the opposite face's barycenter:
1. **Reflection:** $r_k = s_k + \gamma(s_k - x_{k,m})$.
2. **Expansion** (if $f(r_k) < f(x_{k,\ell})$): test $e_k = s_k + \beta(r_k - s_k)$; replace $x_{k,m}$ with better of $e_k, r_k$.
3. **Accept reflection** (if $f(x_{k,\ell}) \le f(r_k) \le \bar f$): replace $x_{k,m}$ with $r_k$.
4. **Outer contraction** (if $\bar f < f(r_k) \le f(x_{k,m})$): $c_k = s_k + \alpha(r_k - s_k)$; accept if $f(c_k) < f(x_{k,m})$.
5. **Inner contraction** (if $f(r_k) > f(x_{k,m})$): $c_k = s_k + \alpha(x_{k,m} - s_k)$; accept if $f(c_k) < f(x_{k,m})$.
6. **Total shrink** (if contraction fails): $x_{k+1,i} = \frac{1}{2}(x_{k,i} + x_{k,\ell})$ for all $i \neq \ell$. Stop when $|S_k| \le \mathrm{TOL}$.

---

# Chapter 4: Optimality Conditions (Constrained)

## <a id="sec-13a"></a>§13a Tangent Cones & Constraint Qualifications
<!-- meta: sec=§13a | tier=Core | coverage=Drilled | coverageLabel=Drilled (Sheet 08) | topic=topics/cones-cqs.html -->

> [!INFO] <a id="sec-13"></a>§13 Overview: Constrained Setup (pp. 83–100)
> General constrained problem: $\min_{x \in \mathcal{F}} f(x)$ (13.1), and standard nonlinear program **(NLP)**: $\min_{x \in \mathbb{R}^n} f(x)$ s.t. $h(x) = 0$, $g(x) \le 0$ (13.2) with differentiable $f : \mathbb{R}^n \to \mathbb{R}$, $h : \mathbb{R}^n \to \mathbb{R}^p$, $g : \mathbb{R}^n \to \mathbb{R}^m$. Section §13 is split into **§13a (Tangent Cones & CQs)** and **[§13b (KKT Conditions & Lagrangian Duality)](#sec-13b)**.

### <a id="def-13-1"></a>Definition 13.1 — Cone (p. 83)
$K \subset \mathbb{R}^n$ is a **cone** if $x \in K \implies \lambda x \in K$ for all $\lambda > 0$.

### <a id="def-13-2"></a>Definition 13.2 — Tangent Cone $T(M; x)$ (p. 83)
For $\emptyset \neq M \subset \mathbb{R}^n$ and $x \in M$, $s \in \mathbb{R}^n$ belongs to the **tangent cone** $T(M; x)$ iff there exist sequences $\{x_k\} \subset M$ and $\{t_k\} \subset (0, \infty)$ such that
$$x_k \to x, \qquad t_k \searrow 0, \qquad \lim_{k\to\infty} \frac{x_k - x}{t_k} = s.$$

### <a id="prop-13-3"></a>Proposition 13.3 — $T(M; x)$ Is a Cone (p. 84)
For $\emptyset \neq M \subset \mathbb{R}^n$ and $x \in M$, $T(M; x)$ is a cone (rescale $\tilde t_k = t_k / \lambda$).

### <a id="thm-13-4"></a>Theorem 13.4 — Primal Necessary Optimality Condition (pp. 84–85)
**Hypotheses:** $x^* \in \mathcal{F}$ is a local minimizer of $\min_{x \in \mathcal{F}} f(x)$ and $f$ is differentiable at $x^*$. *(**No CQ needed!**)*  
**Conclusion:**
$$\nabla f(x^*)^\top s \ge 0 \qquad \forall s \in T(\mathcal{F}; x^*).$$

> [!PROOF] <a id="pattern-tangent-taylor"></a>Proof Pattern 10 (4 steps) — Tangent-Sequence Taylor Limit (`Thm 13.4`, `Lem 13.25`)
> 1. **Take tangent sequence:** For any $s \in T(\mathcal{F}; x^*)$, pick $x_k \in \mathcal{F}$ with $x_k \to x^*$, $t_k \searrow 0$, and $\frac{x_k - x^*}{t_k} \to s$.
> 2. **Expand Taylor remainder:** For differentiable $f$ (or $g_i, h_j$ in [Lemma 13.25](#lem-13-25)):
>    $$f(x_k) - f(x^*) = \nabla f(x^*)^\top (x_k - x^*) + o(\|x_k - x^*\|).$$
> 3. **Divide by $t_k > 0$:** For large $k$, $x_k \in \mathcal{F} \cap B_r(x^*) \implies f(x_k) - f(x^*) \ge 0$, while $\frac{\|x_k - x^*\|}{t_k} \to \|s\|$ stays bounded so $\frac{o(\|x_k - x^*\|)}{t_k} \to 0$.
> 4. **Pass $k \to \infty$:** Deduce $\nabla f(x^*)^\top s \ge 0$ (and analogously $\nabla g_i(x^*)^\top s \le 0$ for $i \in A(x^*)$, $\nabla h_j(x^*)^\top s = 0$ in `Lem 13.25`).

### <a id="def-13-5"></a>Definition 13.5 — Dual (Negative Polar) Cone $K^*$ (p. 85)
The **dual cone** of $K \subset \mathbb{R}^n$ is $K^* := \{d \in \mathbb{R}^n : d^\top s \le 0\;\forall s \in K\}$. Thus Theorem 13.4 reads $-\nabla f(x^*) \in T(\mathcal{F}; x^*)^*$.

### <a id="def-13-6"></a>Definition 13.6 — Conic Hull $K(C; x)$ (p. 86)
For nonempty $C \subset \mathbb{R}^n$ and $x \in C$, $K(C; x) := \{\alpha(z - x) : z \in C,\; \alpha > 0\}$.

### <a id="lem-13-7"></a>Lemma 13.7 — Tangent Cone of a Convex Set (p. 86) <span class="sheet-drift">Sheet 08 Ex 2.2(b) cites Lemma 13.6</span>
If $C \subset \mathbb{R}^n$ is **convex** and $x \in C$, then $T(C; x) = \overline{K(C; x)}$. *(For non-convex $M$, only $T(M; x) \subseteq \overline{K(M; x)}$ holds in general — Sheet 08 Ex 2.2.)*

### <a id="cor-13-8"></a>Corollary 13.8 — Equivalence of Primal Condition and (VI) (pp. 86–87)
If $\mathcal{F}$ is convex and $f$ is differentiable at $x^* \in \mathcal{F}$, then $\nabla f(x^*)^\top s \ge 0\;\forall s \in T(\mathcal{F}; x^*)$ $\iff$ (VI) $\nabla f(x^*)^\top (x - x^*) \ge 0\;\forall x \in \mathcal{F}$.

### <a id="def-13-9"></a>Definition 13.9 — Active & Inactive Index Sets (p. 87)
For $x \in \mathcal{F}$: **active set** $A(x) := \{i \in \{1,\dots,m\} : g_i(x) = 0\}$; **inactive set** $I(x) := \{i \in \{1,\dots,m\} : g_i(x) < 0\}$. For $J \subseteq \{1,\dots,m\}$, $g_J$ and $g'_J(x)$ restrict to indices in $J$.

### <a id="def-13-10"></a>Definition 13.10 — Linearization Cone $L(\mathcal{F}; x)$ (p. 87)
The **linearization cone** of (NLP) at $x \in \mathcal{F}$ is
$$L(\mathcal{F}; x) := \{s \in \mathbb{R}^n : g'_{A(x)}(x) s \le 0,\; h'(x) s = 0\}.$$

### <a id="def-13-11"></a>Definition 13.11 — Abadie Constraint Qualification (ACQ) (p. 88)
(NLP) satisfies the **Abadie Constraint Qualification (ACQ)** at $x \in \mathcal{F}$ (called a **regular point**) if
$$T(\mathcal{F}; x) = L(\mathcal{F}; x).$$

### <a id="rem-13-12"></a>Remark 13.12 — Representation Dependence of ACQ (p. 88)
ACQ depends only on the constraints (not $f$), **and** depends critically on the explicit algebraic representation $(g, h)$ of $\mathcal{F}$.

### <a id="thm-13-13"></a>Theorem 13.13 — Linearized Primal Necessary Condition (p. 88)
If $x^*$ is a local minimizer of (NLP) satisfying ACQ, then $\nabla f(x^*)^\top s \ge 0$ for all $s \in L(\mathcal{F}; x^*)$, i.e., $-\nabla f(x^*) \in L(\mathcal{F}; x^*)^*$.

### <a id="ex-13-22"></a>Example 13.22 — Cusp Counterexample: Failure of ACQ & KKT (p. 92)
For $\mathcal{F} = \{x \in \mathbb{R}^2 : -x_1^3 + x_2 \le 0,\; -x_2 \le 0\}$ at $x^* = (0,0)^\top$:
$$T(\mathcal{F}; 0) = \{s \in \mathbb{R}^2 : s_1 \ge 0,\; s_2 = 0\} \subsetneq \{s \in \mathbb{R}^2 : s_2 = 0\} = L(\mathcal{F}; 0).$$
ACQ fails! Minimizing $f(x) = x_1$ has global minimizer $x^* = 0$ where $-\nabla f(0) = (-1, 0)^\top \notin L(\mathcal{F}; 0)^*$ — **KKT fails**.

### <a id="ex-13-23"></a>Example 13.23 — Equality-Constraint ACQ Failure (p. 92)
For $\mathcal{F} = \{x \in \mathbb{R}^2 : x_2^2 = 0\}$ at $x = (0,0)^\top$: $T(\mathcal{F}; 0) = \{s_2 = 0\} \subsetneq \mathbb{R}^2 = L(\mathcal{F}; 0)$ (ACQ fails).

### <a id="rem-13-24"></a>Remark 13.24 — Algebraic Reformulation Restores ACQ (p. 92)
Rewriting $x_2^2 = 0$ as $x_2 = 0$ keeps $\mathcal{F}$ and $T(\mathcal{F}; 0)$ identical while turning $\tilde L(\mathcal{F}; 0) = \{s_2 = 0\} = T(\mathcal{F}; 0)$, restoring ACQ!

### <a id="lem-13-25"></a>Lemma 13.25 — Universal Inclusion $T(\mathcal{F}; x) \subseteq L(\mathcal{F}; x)$ (p. 93)
If $g, h$ are differentiable at $x \in \mathcal{F}$, then $T(\mathcal{F}; x) \subseteq L(\mathcal{F}; x)$ **always holds** ([Pattern 10](#pattern-tangent-taylor)). Hence proving ACQ reduces to showing $L(\mathcal{F}; x) \subseteq T(\mathcal{F}; x)$, and disproving ACQ means finding $s \in L(\mathcal{F}; x) \setminus T(\mathcal{F}; x)$.

### <a id="thm-13-26"></a>Theorem 13.26 — Affine Constraint Qualification (pp. 93–94)
If $h$ and $g_{A(x)}$ are **affine**, then ACQ holds at $x \in \mathcal{F}$. *(Does NOT require linearly independent gradients!)*

> [!PROOF] <a id="pattern-straight-line-cq"></a>Proof Pattern 11 (4 steps) — Straight-Line CQ & Slater (`Thm 13.26`, `Thm 13.31`, `Cor 13.34`)
> 1. **Pick $s \in L(\mathcal{F}; x)$:** Goal is $s \in T(\mathcal{F}; x)$ via $x_k = x + \frac{1}{k} s$ (for affine constraints) or $x_k = x + \frac{1}{k}(s + \alpha d)$ (for Slater/MFCQ with $\alpha \searrow 0$).
> 2. **Check active & equality constraints:** By affinity ($g_i(x + t s) = g_i(x) + t \nabla g_i(x)^\top s \le 0$) or strict derivative ($\nabla g_i(x)^\top (s + \alpha d) < 0$), $x_k$ stays feasible for $A(x)$ and $h$ for large $k$.
> 3. **Check inactive constraints:** For $i \in I(x)$, $g_i(x) < 0$ and continuity of $g_i$ ensure $g_i(x_k) < 0$ for all sufficiently large $k$.
> 4. **Slater bridge (`Cor 13.34`):** If $g_i$ is convex and $g_i(v) < 0$, set $d = v - x$; then $\nabla g_i(x)^\top d \le g_i(v) - g_i(x) < 0$ ([Thm 4.3](#thm-4-3)).

### <a id="rem-13-27"></a>Remark 13.27 — Polyhedral Feasible Sets (p. 94)
If all constraints are affine, ACQ holds at every $x \in \mathcal{F}$, so KKT is always necessary.

### <a id="thm-13-29"></a>Theorem 13.29 — Equality CQ (pp. 95–96)
If $\mathcal{F} = \{x : h(x) = 0\}$, $h \in C^1$, and $\nabla h_1(x), \dots, \nabla h_p(x)$ are linearly independent, then ACQ holds at $x$. *(IFT `Thm 13.28`, `Lem 13.30`, and long proof cut.)*

### <a id="thm-13-31"></a>Theorem 13.31 — Pure Inequality CQ (pp. 97–98)
If $\mathcal{F} = \{x : g(x) \le 0\}$, $g$ differentiable at $x$, and $\exists d \in \mathbb{R}^n$ with $\nabla g_i(x)^\top d < 0$ for all $i \in A(x)$, then ACQ holds at $x$.

### <a id="cor-13-32"></a>Corollary 13.32 — Sharpened Mixed Affine / Non-Affine CQ (p. 98)
Only $\nabla g_i(x)^\top d \le 0$ is needed for affine active $g_i$ ($i \in A_{\mathrm{lin}}(x)$), and $\nabla g_i(x)^\top d < 0$ for $i \in A(x) \setminus A_{\mathrm{lin}}(x)$, to imply ACQ.

### <a id="cor-13-33"></a>Corollary 13.33 — Linearized Slater Condition (p. 98)
If $\exists d \in \mathbb{R}^n$ with $g(x) + g'(x) d < 0$, then ACQ holds at $x$.

### <a id="cor-13-34"></a>Corollary 13.34 — Slater Condition (Convex Inequalities) (p. 98)
If $g_i$ ($i \in A(x)$) are convex and differentiable at $x$, and $\exists v \in \mathbb{R}^n$ with $g_i(v) < 0$ for all $i \in A(x)$, then ACQ holds at $x$ ([Pattern 11](#pattern-straight-line-cq)).

### <a id="rem-13-35"></a>Remark 13.35 — Global Slater Condition (p. 98)
The stronger global condition $\exists v \in \mathbb{R}^n$ with $g(v) < 0$ (13.29) is commonly called **the** Slater condition.

### <a id="def-13-36"></a>Definition 13.36 — Mangasarian–Fromovitz CQ (MFCQ) (p. 99)
(NLP) satisfies **MFCQ** at $x \in \mathcal{F}$ if:
1. $\nabla h_1(x), \dots, \nabla h_p(x)$ are linearly independent (or $h$ is affine), **and**
2. $\exists d \in \mathbb{R}^n$ such that $h'(x) d = 0$ and $\nabla g_i(x)^\top d < 0$ for all $i \in A(x)$.

### <a id="thm-13-37"></a>Theorem 13.37 — MFCQ $\implies$ ACQ $\implies$ KKT (p. 99)
MFCQ at $x \in \mathcal{F}$ implies ACQ at $x$. Hence at a local minimizer $x^*$ satisfying MFCQ, KKT holds (multipliers exist, though not necessarily unique).

### <a id="def-13-38"></a>Definition 13.38 — Linear Independence CQ (LICQ) (p. 99)
(NLP) satisfies **LICQ** at $x \in \mathcal{F}$ if all active constraint gradients
$$\{\nabla h_1(x), \dots, \nabla h_p(x)\} \cup \{\nabla g_j(x) : j \in A(x)\}$$
are **linearly independent** in $\mathbb{R}^n$.

---

## <a id="sec-13b"></a>§13b KKT Conditions & Lagrangian Duality
<!-- meta: sec=§13b | tier=Core | coverage=Drilled | coverageLabel=Drilled (Sheet 08) | topic=topics/kkt-conditions.html -->

### <a id="lem-13-14"></a>Lemma 13.14 — Farkas' Lemma (pp. 88–89)
For $A \in \mathbb{R}^{n \times m}$, $B \in \mathbb{R}^{n \times p}$, $b \in \mathbb{R}^n$:
$$\bigl(A^\top s \le 0,\; B^\top s = 0 \implies b^\top s \le 0\bigr) \iff \bigl(\exists u \in \mathbb{R}^m,\; v \in \mathbb{R}^p:\; u \ge 0,\; b = Au + Bv\bigr).$$

### <a id="lem-13-15"></a>Lemma 13.15 — Explicit Dual of the Linearization Cone (p. 89)
By Farkas' Lemma ([Lemma 13.14](#lem-13-14)):
$$L(\mathcal{F}; x)^* = \left\{ \sum_{i=1}^p \mu_i \nabla h_i(x) + \sum_{j \in A(x)} \lambda_j \nabla g_j(x) : \mu \in \mathbb{R}^p,\; \lambda_j \ge 0\;\forall j \in A(x) \right\}.$$

### <a id="thm-13-16"></a>Theorem 13.16 — Karush–Kuhn–Tucker (KKT) Conditions (pp. 89–90)
**Hypotheses:** $x^* \in \mathcal{F}$ is a local minimizer of (NLP) ($f, g, h$ differentiable at $x^*$) satisfying **ACQ** ([Def 13.11](#def-13-11)).  
**Conclusion:** There exist **Lagrange multipliers** $\lambda^* \in \mathbb{R}^m$, $\mu^* \in \mathbb{R}^p$ such that:
1. **Primal feasibility:** $h(x^*) = 0$, $g(x^*) \le 0$.
2. **Stationarity:** $\nabla f(x^*) + g'(x^*)^\top \lambda^* + h'(x^*)^\top \mu^* = 0$.
3. **Dual feasibility & complementarity:** $\lambda^* \ge 0$ and $(\lambda^*)^\top g(x^*) = 0$ (equivalently $\lambda_i^* g_i(x^*) = 0\;\forall i$, forcing $\lambda^*_{I(x^*)} = 0$).

### <a id="def-13-17"></a>Definition 13.17 — Lagrange Multipliers & KKT Stationary Point (p. 89)
Vectors $(\lambda^*, \mu^*)$ satisfying Theorem 13.16 are **Lagrange multipliers**; $x^*$ satisfying KKT (13.8) is a **stationary point** of (NLP).

### <a id="rem-13-18"></a>Remark 13.18 — Guignard Constraint Qualification (GCQ) (p. 90)
Theorem 13.16 only requires $T(\mathcal{F}; x^*)^* = L(\mathcal{F}; x^*)^*$ (**GCQ**), which is strictly weaker than ACQ.  
**CQ Hierarchy:** $\text{LICQ} \implies \text{MFCQ} \implies \text{ACQ} \implies \text{GCQ} \implies \text{KKT necessary at local min}$ (and $\text{Affine} \implies \text{ACQ}$ directly!).

### <a id="rem-13-19"></a>Remark 13.19 — Componentwise Complementarity Notation (p. 90)
Since $\lambda^* \ge 0$ and $g(x^*) \le 0$, $(\lambda^*)^\top g(x^*) = 0 \iff \lambda_i^* g_i(x^*) = 0\;\forall i \in \{1,\dots,m\}$, written shorthand as $0 \le \lambda^* \perp g(x^*) \le 0$.

### <a id="def-13-20"></a>Definition 13.20 — Lagrangian Function (p. 91)
The **Lagrangian** of (NLP) is $\mathcal{L}(x, \lambda, \mu) := f(x) + \lambda^\top g(x) + \mu^\top h(x)$. KKT reads compactly: $\nabla_x \mathcal{L}(x^*, \lambda^*, \mu^*) = 0$, $\nabla_\mu \mathcal{L} = 0$, $\nabla_\lambda \mathcal{L} \le 0$, $\lambda^* \ge 0$, $(\lambda^*)^\top \nabla_\lambda \mathcal{L} = 0$.

### <a id="rem-13-21"></a>Remark 13.21 — Complementarity via $\max$ (p. 91)
$0 \ge a \perp b \le 0 \iff \max\{a, b\} = 0$. Thus complementarity becomes the nonsmooth equation $\max\{-\lambda^*, g(x^*)\} = 0$ (or $-\rho\lambda^* + \max\{0, g(x^*) + \rho\lambda^*\} = 0$, §21).

### <a id="thm-13-39"></a>Theorem 13.39 — LICQ $\implies$ MFCQ + Unique Multipliers (p. 100)
If (NLP) satisfies **LICQ** ([Def 13.38](#def-13-38)) at $x \in \mathcal{F}$, then MFCQ (hence ACQ) holds at $x$. If $x^*$ is a local minimizer with LICQ, Lagrange multipliers $(\lambda^*, \mu^*)$ exist and are **unique**.

> [!PROOF] <a id="pattern-licq-uniqueness"></a>Proof Pattern 12 (3 steps) — LICQ $\implies$ MFCQ & Unique Multipliers (`Thm 13.39`)
> 1. **Row matrix:** Stack active gradients as rows of $M := \begin{pmatrix} h'(x) \\ g'_{A(x)}(x) \end{pmatrix} \in \mathbb{R}^{(p+|A(x)|)\times n}$. By LICQ, $M$ has full row rank (so $M$ is surjective and $M^\top$ is injective).
> 2. **MFCQ direction:** Surjectivity of $M$ solves $Md = (0, -\mathbf{1})^\top$, giving $h'(x)d = 0$ and $\nabla g_i(x)^\top d = -1 < 0\;\forall i \in A(x)$.
> 3. **Uniqueness:** Complementarity forces $\lambda^*_{I(x^*)} = 0$, leaving $M^\top \begin{pmatrix}\mu^* \\ \lambda^*_{A(x^*)}\end{pmatrix} = -\nabla f(x^*)$, which has a unique solution by injectivity of $M^\top$.

### <a id="rem-13-40"></a>Remark 13.40 — A Posteriori Verification of CQs (p. 100)
Except for global Slater (13.29) and affine constraints, CQs depend on $x$ and can only be verified *a posteriori* at KKT candidates.

---

## <a id="sec-14"></a>§14 Sufficient Optimality Conditions (Constrained)
<!-- meta: sec=§14 | tier=Core | coverage=Upcoming | coverageLabel=Upcoming (Part 2) | topic=topics/constrained-sosc.html -->

### <a id="thm-14-1"></a>Theorem 14.1 — KKT Sufficiency for Convex Problems (No CQ!) (p. 101)
**Hypotheses:** Problem (14.1) has $h(x) = Hx - a$ **affine**, $f$ and $g_1, \dots, g_m$ **convex and differentiable**, and $(x^*, \lambda^*, \mu^*)$ is a KKT triple. *(**No ACQ/Slater/LICQ needed!**)*  
**Conclusion:** $x^*$ is a **global minimizer** of (14.1).

> [!PROOF] <a id="pattern-convex-kkt"></a>Proof Pattern 13 (4 steps) — Convex KKT Sufficiency (`Thm 14.1`)
> 1. **Convexity of $g_i$:** For any feasible $x \in \mathcal{F}$, $g_i(x) - g_i(x^*) \ge \nabla g_i(x^*)^\top (x - x^*)$ ([Thm 4.3](#thm-4-3)).
> 2. **Multiply by $\lambda_i^* \ge 0$:** Use $\lambda_i^* g_i(x^*) = 0$ and $g_i(x) \le 0$ to get $\lambda_i^* \nabla g_i(x^*)^\top (x - x^*) \le \lambda_i^* g_i(x) \le 0$.
> 3. **Affine $h$:** $H(x - x^*) = h(x) - h(x^*) = 0 \implies (\mu^*)^\top h'(x^*)(x - x^*) = 0$.
> 4. **Combine with $f$ & stationarity:** $f(x) - f(x^*) \ge \nabla f(x^*)^\top (x - x^*) = -\sum \lambda_i^* \nabla g_i(x^*)^\top (x - x^*) - (\mu^*)^\top h'(x^*)(x - x^*) \ge 0$.

### <a id="rem-14-2"></a>Remark 14.2 — Convexity on $\mathcal{F}$ / $C$ Suffices (p. 101)
Theorem 14.1 remains valid if $f$ is convex only on a convex set $C \supseteq \mathcal{F}$ (not all of $\mathbb{R}^n$).

### <a id="def-14-3"></a>Definition 14.3 — Critical Cone $\mathcal{K}(\mathcal{F}; x, \lambda)$ (p. 102)
For $x \in \mathcal{F}$ and $\lambda \ge 0$, the **critical cone** is
$$\mathcal{K}(\mathcal{F}; x, \lambda) := \{s \in \mathbb{R}^n : h'(x)s = 0,\; \nabla g_i(x)^\top s = 0 \text{ if } i \in A(x),\lambda_i > 0,\; \nabla g_i(x)^\top s \le 0 \text{ if } i \in A(x),\lambda_i = 0\}.$$
It is a closed cone satisfying $\mathcal{K}(\mathcal{F}; x, \lambda) \subseteq L(\mathcal{F}; x)$.

### <a id="lem-14-4"></a>Lemma 14.4 — Lagrangian Lower-Bound Property at KKT (pp. 102–103)
At any KKT triple $(x^*, \lambda^*, \mu^*)$ of (NLP): $\mathcal{L}(x^*, \lambda^*, \mu^*) = f(x^*)$ and $\mathcal{L}(x, \lambda^*, \mu^*) \le f(x)$ for all $x \in \mathcal{F}$.

### <a id="thm-14-5"></a>Theorem 14.5 — Constrained SOSC & Quadratic Growth (pp. 103–105)
**Hypotheses:** $f, g, h \in C^2(\mathbb{R}^n)$, $(x^*, \lambda^*, \mu^*)$ is a KKT triple of (NLP), and $\exists \alpha > 0$ such that
$$s^\top \nabla_{xx}^2 \mathcal{L}(x^*, \lambda^*, \mu^*) s \ge \alpha \|s\|^2 \qquad \forall s \in \mathcal{K}(\mathcal{F}; x^*, \lambda^*). \tag{14.4}$$
*(**No CQ required!**)*  
**Conclusion:** For every $\beta \in (0, \alpha)$, $\exists \rho > 0$ such that $f(x) \ge f(x^*) + \frac{\beta}{2}\|x - x^*\|^2$ for all $x \in \mathcal{F} \cap B_\rho(x^*)$; hence $x^*$ is an **isolated local minimizer**. *(Long proof cut.)*

> [!TRAP] Exam Traps — Constrained SOSC & CQ Asymmetry
> 1. **CQ asymmetry:** Neither Theorem 14.1 nor Theorem 14.5 needs ANY CQ! CQs are for *necessity* (KKT/SONC), not *sufficiency*.
> 2. **Constraint curvature matters:** SOSC tests $\nabla_{xx}^2 \mathcal{L} = \nabla^2 f + \sum \lambda_i^* \nabla^2 g_i + \sum \mu_j^* \nabla^2 h_j$, **not** $\nabla^2 f$ alone!
> 3. **Critical cone $\mathcal{K}$ vs. $\mathbb{R}^n$:** Even if $\nabla^2 f(x^*) \prec 0$ (concave!), $\mathcal{K} = \{0\}$ (e.g., strongly active vertex) makes SOSC hold vacuously.

### <a id="cor-14-6"></a>Corollary 14.6 — Equivalent Formulations of SOSC (pp. 105–106)
At a KKT triple $(x^*, \lambda^*, \mu^*)$, coercivity (14.4) is equivalent to:
1. **Strict positivity on $\mathcal{K} \setminus \{0\}$:** $s^\top \nabla_{xx}^2 \mathcal{L}(x^*, \lambda^*, \mu^*) s > 0$ for all $s \in \mathcal{K}(\mathcal{F}; x^*, \lambda^*) \setminus \{0\}$.
2. **Coercivity on zero-slope linearization cone:** $s^\top \nabla_{xx}^2 \mathcal{L} s \ge \alpha \|s\|^2$ for all $s \in \{s \in L(\mathcal{F}; x^*) : \nabla f(x^*)^\top s = 0\}$ (because KKT forces $\mathcal{K} = \{s \in L : \nabla f(x^*)^\top s = 0\}$!).

> [!PROOF] <a id="pattern-unit-sphere-compactness"></a>Proof Pattern 14 (4 steps) — Unit-Sphere Compactness Equivalence (`Cor 14.6(1)`)
> 1. **Negate coercivity:** Suppose $s^\top A s > 0$ on closed cone $\mathcal{K} \setminus \{0\}$ (here $A = \nabla_{xx}^2 \mathcal{L}$), yet $\forall k\;\exists s_k \in \mathcal{K} \setminus \{0\}$ with $s_k^\top A s_k < \frac{1}{k}\|s_k\|^2$.
> 2. **Normalize to unit sphere:** Set $y_k := s_k / \|s_k\| \in \mathcal{K} \cap \mathbb{S}^{n-1}$, so $y_k^\top A y_k < \frac{1}{k}$.
> 3. **Extract limit:** Since the unit sphere $\mathbb{S}^{n-1}$ is compact and $\mathcal{K}$ is closed, a subsequence satisfies $y_{k_\ell} \to \bar y \in \mathcal{K}$ with $\|\bar y\| = 1$.
> 4. **Contradict:** Passing $\ell \to \infty$ gives $\bar y^\top A \bar y \le 0$ for $\bar y \in \mathcal{K} \setminus \{0\}$, contradiction!

### <a id="rem-14-7"></a>Remark 14.7 — Constrained SONC (p. 106)
Under **LICQ**, a local minimizer $x^*$ satisfies **SONC**: $s^\top \nabla_{xx}^2 \mathcal{L}(x^*, \lambda^*, \mu^*) s \ge 0$ for all $s \in \mathcal{K}(\mathcal{F}; x^*, \lambda^*)$.

---

## <a id="sec-15"></a>§15 Linear-Quadratic Problems
<!-- meta: sec=§15 | tier=Core | coverage=Upcoming | coverageLabel=Upcoming (Part 2 / Midterm 2) | topic=topics/linear-quadratic.html -->

General QP (15.1): $\min_{x \in \mathbb{R}^n} q(x) := \frac{1}{2} x^\top Q x + q^\top x + c$ s.t. $Ax = b$, $Gx \le r$ ($Q = Q^\top \in \mathbb{R}^{n\times n}$, $A \in \mathbb{R}^{p\times n}$, $G \in \mathbb{R}^{m\times n}$).

### <a id="thm-15-1"></a>Theorem 15.1 — Necessary KKT Conditions for QP (p. 107)
Every local minimizer $x^*$ of (15.1) automatically satisfies ACQ ([Thm 13.26](#thm-13-26)) and thus admits multipliers $(\lambda^*, \mu^*)$ solving:
$$Qx^* + q + G^\top \lambda^* + A^\top \mu^* = 0, \quad Ax^* = b, \quad Gx^* \le r, \quad \lambda^* \ge 0, \quad (Gx^* - r)^\top \lambda^* = 0. \tag{15.3}$$
If LICQ holds ($\operatorname{Rg}(A; G_{A(x^*)}) = p + |A(x^*)|$, eq. 15.2), $(\lambda^*, \mu^*)$ is unique.

### <a id="thm-15-2"></a>Theorem 15.2 — Sufficient Conditions (SSCQa/SSCQb) for QP (p. 107)
If $(x^*, \lambda^*, \mu^*)$ satisfies KKT (15.3) and $s^\top Q s > 0$ for all nonzero $s \in \mathcal{K}(\mathcal{F}; x^*, \lambda^*)$ (equivalently $s^\top Q s \ge \alpha \|s\|^2$ on $\mathcal{K}$), then $x^*$ is an isolated local minimizer of (15.1) with quadratic growth.

> [!NOTE] [Script note on Thm 15.2]
> On p. 107, the script cites "(10.1)" and "(5.4)"; these are minor numbering typos from an earlier edition and mean **(15.1)** (the QP) and **(14.5)** (or Theorem 14.5 SOSC).

### <a id="thm-15-3"></a>Theorem 15.3 — Strictly Convex QP on $\ker(A)$: Existence, Uniqueness & KKT Equivalence (p. 108)
**Hypotheses:** $\exists \alpha > 0$ such that
$$s^\top Q s \ge \alpha \|s\|^2 \qquad \forall s \in \ker(A). \tag{15.5}$$
**Conclusion:** (15.1) is **strictly convex on $\mathcal{F}$**. If $\mathcal{F} \neq \emptyset$, then (15.1) has a **unique global minimizer**, and KKT (15.3) is both necessary and sufficient.

> [!PROOF] <a id="pattern-ker-a-coercivity"></a>Proof Pattern 15 (3 steps) — $\ker(A)$-Coercivity for QPs (`Thm 15.3`)
> 1. **Strict convexity on $\mathcal{F}$:** For any $x \neq y \in \mathcal{F}$, $y - x \in \ker(A)$, so Taylor expansion gives $q(y) - q(x) = \nabla q(x)^\top (y - x) + \frac{1}{2}(y - x)^\top Q (y - x) > \nabla q(x)^\top (y - x)$ ([Thm 4.3(2)](#thm-4-3)).
> 2. **Radial unboundedness on $\mathcal{F}$:** Pick $x_0 \in \mathcal{F}$; since $x - x_0 \in \ker(A)$ for all $x \in \mathcal{F}$,
>    $$q(x) = \tfrac{1}{2}(x - x_0)^\top Q (x - x_0) + (Qx_0 + q)^\top (x - x_0) + q(x_0) \ge \tfrac{\alpha}{2}\|x - x_0\|^2 - \|Qx_0 + q\|\|x - x_0\| + q(x_0) \to \infty.$$
> 3. **Conclude:** Closedness of $\mathcal{F}$ + [Thm 3.12](#thm-3-12) gives existence; strict convexity ([Thm 4.7](#thm-4-7)) gives uniqueness; [Thm 15.1](#thm-15-1) + [Thm 4.11](#thm-4-11) give KKT $\iff$ global min.

> [!TRAP] Exam Trap — $Q$ Need NOT Be Positive Definite on $\mathbb{R}^n$!
> Even an **indefinite** matrix $Q$ yields a strictly convex QP with a unique global minimizer whenever $s^\top Q s > 0$ on $\ker(A)$!

### <a id="cor-15-4"></a>Corollary 15.4 — Equality-Constrained QP & Saddle-Point KKT System (p. 109)
For $\min q(x)$ s.t. $Ax = b$ (15.6):
1. Any local minimizer $x^*$ admits $\mu^* \in \mathbb{R}^p$ solving the **linear KKT saddle-point system**:
   $$\begin{pmatrix} Q & A^\top \\ A & 0 \end{pmatrix} \begin{pmatrix} x^* \\ \mu^* \end{pmatrix} = \begin{pmatrix} -q \\ b \end{pmatrix}, \tag{15.7}$$
   with unique $\mu^*$ if $\operatorname{Rg}(A) = p$.
2. Under (15.5) ($Q$ coercive on $\ker(A)$), (15.7) is sufficient, and $\mathcal{F} \neq \emptyset$ guarantees a unique global minimizer.

---

# Chapter 5: Optimization Algorithms (Constrained)

## <a id="sec-16"></a>§16 Penalty Methods
<!-- meta: sec=§16 | tier=Core | coverage=Upcoming | coverageLabel=Upcoming (Part 2) | topic=topics/penalty-methods.html -->

Replaces $\min_{x \in \mathcal{F}} f(x)$ with unconstrained surrogates $\min_{x \in \mathbb{R}^n} P_\rho(x) := f(x) + \rho S(x)$ (16.3), where $S(x) = 0$ on $\mathcal{F}$ and $S(x) > 0$ on $\mathbb{R}^n \setminus \mathcal{F}$.

### <a id="ex-16-1"></a>Example 16.1 — Quadratic ($S_2$) & $\ell_1$ ($S_1$) Penalty Terms (pp. 112–113)
- **Quadratic penalty ($C^1$):** $S_2(x) = \frac{1}{2}(\|g(x)_+\|^2 + \|h(x)\|^2)$, where $(g_+(x))_i = \max\{0, g_i(x)\}$.
- **$\ell_1$-penalty (continuous, non-differentiable on $\partial\mathcal{F}$):** $S_1(x) = \|g(x)_+\|_1 + \|h(x)\|_1$.

### <a id="rem-16-2"></a>Remark 16.2 — Indicator Function View (p. 113)
$P_\rho(x)$ approximates $f(x) + I_{\mathcal{F}}(x)$ ($0$ on $\mathcal{F}$, $+\infty$ outside).

### <a id="alg-16-3"></a>Algorithm 16.3 — Penalty Algorithm (p. 113)
Given $\rho_0 > 0$: while $x_k \notin \mathcal{F}$, compute global minimizer $x_k$ of $\min_{x \in \mathbb{R}^n} P_{\rho_k}(x)$ (warm-started at $x_{k-1}$) and increase $\rho_{k+1} > \rho_k$ with $\rho_k \to \infty$.

### <a id="rem-16-4"></a>Remark 16.4 — Practical Considerations (p. 113)
In practice, subproblems are solved to stationarity; if $x_k \in \mathcal{F}$ occurs, $x_k$ is already globally optimal for (NLP); growing $\rho_k$ trades fast feasibility against ill-conditioning.

### <a id="rem-16-5"></a>Remark 16.5 — Smooth Penalties Never Terminate Finitely at Boundary Minima (p. 114)
If $S$ is differentiable everywhere, $x_k \in \mathcal{F}$ minimizes $S \implies \nabla S(x_k) = 0$, so $0 = \nabla P_{\rho_k}(x_k) = \nabla f(x_k)$. Since constrained boundary solutions rarely have $\nabla f(x_k) = 0$, smooth penalties approach $\mathcal{F}$ from **outside** and require $\rho_k \to \infty$.

### <a id="thm-16-6"></a>Theorem 16.6 — Global Convergence of Penalty Algorithm (pp. 114–115)
**Hypotheses:** $\mathcal{F} \neq \emptyset$, $S$ continuous, $\rho_k \to \infty$, each $P_{\rho_k}$ solved globally.  
**Conclusion:** Every accumulation point $x^*$ of $\{x_k\}$ is a **global minimizer** of (NLP).

> [!PROOF] <a id="pattern-two-step-monotonicity"></a>Proof Pattern 16 (4 steps) — Two-Step Optimality Monotonicity (`Thm 16.6`, `Thm 18.6`)
> 1. **Add two optimality inequalities:** Write $P_{\rho_k}(x_k) \le P_{\rho_k}(x_{k+1})$ and $P_{\rho_{k+1}}(x_{k+1}) \le P_{\rho_{k+1}}(x_k)$, add them to cancel $f(x_k) + f(x_{k+1})$, and divide by $\rho_{k+1} - \rho_k > 0$ to obtain **$S(x_{k+1}) \le S(x_k)$** (and **$f(x_k) \le f(x_{k+1})$**; in Barrier `Thm 18.6`, $\tau_{k+1} < \tau_k$ gives $b(x_k) \le b(x_{k+1})$ and $f(x_{k+1}) \le f(x_k)$).
> 2. **Compare with feasible $x \in \mathcal{F}$:** $f(x_k) + \rho_k S(x_k) \le f(x)$ since $S(x) = 0$.
> 3. **Prove feasibility of cluster point $x_{k_\ell} \to x^*$:** Since $f(x_{k_\ell}) \ge f(x_0)$ is bounded below and $\rho_k \to \infty$, $0 \le S(x_{k_\ell}) \le \frac{f(x) - f(x_0)}{\rho_{k_\ell}} \to 0$, so $S(x^*) = 0 \implies x^* \in \mathcal{F}$.
> 4. **Global optimality:** $f(x^*) = \lim_\ell f(x_{k_\ell}) \le \lim_\ell P_{\rho_{k_\ell}}(x_{k_\ell}) \le f(x)$ for all $x \in \mathcal{F}$.

### <a id="rem-16-7"></a>Remark 16.7 — Ill-Conditioning of Quadratic Penalty ($\kappa = O(\rho)$) (pp. 115–116)
For $h(x) = Ax + b$ ($p < n$), $\nabla^2 P_\rho(x) = \nabla^2 f(x) + \rho A^\top A$. Testing Rayleigh quotients ([Lemma 1.5](#lem-1-5)) on $v_0 \in \ker(A)$ ($\lambda_{\min} \le C_0$) and $e \notin \ker(A)$ ($\lambda_{\max} \ge C_1 + \rho C_2$) gives $\kappa(\nabla^2 P_\rho) = O(\rho) \to \infty$!

### <a id="def-16-8"></a>Definition 16.8 — Exact Penalty Function (p. 116)
$P_\rho$ is **exact** at local minimizer $x^*$ if $\exists \bar\rho < \infty$ such that $x^*$ is a local minimizer of $\min_{x \in \mathbb{R}^n} P_\rho(x)$ for **all** $\rho \ge \bar\rho$.

### <a id="lem-16-9"></a>Lemma 16.9 — KKT Point Minimizes Lagrangian (Convex Case) (p. 116)
If $(x^*, \lambda^*, \mu^*)$ is a KKT triple and $f, g_i$ are convex ($h$ affine), then $\mathcal{L}^*(x) := \mathcal{L}(x, \lambda^*, \mu^*)$ is convex and $x^*$ globally minimizes $\mathcal{L}^*$ on $\mathbb{R}^n$.

### <a id="thm-16-10"></a>Theorem 16.10 — Exactness of $\ell_1$-Penalty (Convex Case) (p. 117)
**Hypotheses:** $f, g_i \in C^1$ convex, $h$ affine, $(x^*, \lambda^*, \mu^*)$ KKT triple.  
**Conclusion:** $x^*$ globally minimizes $P_{1,\rho}(x) = f(x) + \rho(\|g(x)_+\|_1 + \|h(x)\|_1)$ on $\mathbb{R}^n$ for all finite
$$\rho \ge \bar\rho := \max\left\{\max_{1 \le i \le m} \lambda_i^*,\; \max_{1 \le j \le p} |\mu_j^*|\right\} = \|(\lambda^*, \mu^*)\|_\infty. \tag{16.11}$$

> [!NOTE] [Script note on Thm 16.10]
> On p. 116, the script prints a stray $\frac{1}{2}$ before $\|h(x)\|_1$ in the definition of $P_{1,\rho}$; both [Example 16.1](#ex-16-1) and the proof of Theorem 16.10 use $P_{1,\rho}(x) = f(x) + \rho(\|g(x)_+\|_1 + \|h(x)\|_1)$ without $\frac{1}{2}$.

> [!PROOF] <a id="pattern-l1-saddle-chain"></a>Proof Pattern 17 (3 steps) — Exact $\ell_1$-Penalty Chain & Saddle-Point Regularity (`Thm 16.10`, `Lem 19.4`)
> - **Exact $\ell_1$ chain (`Thm 16.10`):** Using [Lemma 14.4](#lem-14-4), [Lemma 16.9](#lem-16-9), and $\rho \ge \bar\rho$:
>   $$P_{1,\rho}(x^*) = f(x^*) = \mathcal{L}^*(x^*) \le \mathcal{L}^*(x) \le f(x) + \bar\rho(\|g(x)_+\|_1 + \|h(x)\|_1) \le P_{1,\rho}(x) \quad \forall x \in \mathbb{R}^n.$$
> - **Saddle-point regularity (`Lem 19.4`):** To show $\begin{pmatrix} Q & A^\top \\ A & 0 \end{pmatrix}$ is invertible when $\operatorname{Rg}(A) = m$ and $Q$ is coercive on $\ker(A)$, interpret $S \begin{pmatrix} x \\ \mu \end{pmatrix} = \begin{pmatrix} -q \\ b \end{pmatrix}$ as the KKT system of $\min_{Ax=b} \frac{1}{2}x^\top Q x + q^\top x$ — uniquely solvable for every RHS by [Corollary 15.4](#cor-15-4)!

### <a id="rem-16-11"></a>Remark 16.11 — Smoothness vs. Exactness Trade-Off (p. 117)
$P_{1,\rho}$ avoids $\rho \to \infty$ and ill-conditioning, at the price of **non-differentiability** on $\partial\mathcal{F}$.

---

## <a id="sec-17"></a>§17 Augmented Lagrangian Algorithms
<!-- meta: sec=§17 | tier=Core (compact) | coverage=Upcoming | coverageLabel=Upcoming (Part 2) | topic=topics/augmented-lagrangian.html -->

For purely equality-constrained (NLP) $\min f(x)$ s.t. $h(x) = 0$, define the **Augmented Lagrangian** (note factor of $1$, not $1/2$, on $\rho\|h\|^2$!):
$$\mathcal{L}_A(x, \mu, \rho) := f(x) + \sum_{i=1}^p \mu_i h_i(x) + \rho \|h(x)\|^2.$$

### <a id="thm-17-1"></a>Theorem 17.1 — Stationary-Point Limit of Quadratic Penalty (pp. 117–118)
Solving $f(x) + \rho_k \|h(x)\|^2$ to $\|\nabla P_{\rho_k}(x_k)\| \le \tau_k$ with $\rho_k \to \infty, \tau_k \to 0$: infeasible cluster points are stationary for $\|h(x)\|^2$; feasible cluster points under **LICQ** are KKT points with $2\rho_{k_n} h_i(x_{k_n}) \to \mu_i^*$.

### <a id="alg-17-2"></a>Algorithm 17.2 — Augmented Lagrangian Algorithm (p. 118)
1. Minimize $\mathcal{L}_A(\cdot, \mu^k, \rho_k)$ up to $\|\nabla_x \mathcal{L}_A(x_k, \mu^k, \rho_k)\| \le \tau_k$.
2. **Multiplier update:** $\mu_i^{k+1} = \mu_i^k + 2\rho_k h_i(x_k)$ (17.1) *(matching $\nabla_x \mathcal{L}_A = \nabla f + \sum(\mu_i^k + 2\rho_k h_i)\nabla h_i = 0$ against KKT!)*.
3. Update $\rho_{k+1} \ge \rho_k$, $\tau_{k+1} \le \tau_k$.

> [!INFO] Why $\rho_k \not\to \infty$ (Key Exam Insight)
> Rearranging (17.1) gives $h_i(x_k) = \frac{1}{2\rho_k}(\mu_i^{k+1} - \mu_i^k)$. Thus feasibility $h(x_k) \to 0$ holds as $\mu^k \to \mu^*$ **without** driving $\rho_k \to \infty$, avoiding both smooth-penalty ill-conditioning and $\ell_1$ non-smoothness! *(Watch the factor of $2$ in $2\rho_k h_i(x_k)$.)*

### <a id="thm-17-3"></a>Theorem 17.3 — Exactness of $\mathcal{L}_A$ at $\mu^*$ for Finite $\rho$ (p. 119)
If $x^*$ is a local minimizer satisfying **LICQ** + **SOSC** (14.4) with multiplier $\mu^*$, then $\exists \bar\rho > 0$ s.t. for all $\rho \ge \bar\rho$, $x^*$ is an isolated local minimizer of $\mathcal{L}_A(\cdot, \mu^*, \rho)$.

### <a id="thm-17-4"></a>Theorem 17.4 — Local Error Bounds & Linear Multiplier Convergence (p. 119)
Under LICQ + SOSC and $\rho_k \ge \bar\rho$ with $\frac{\|\mu^k - \mu^*\|}{2\rho_k} \le \delta$: (1) unique local subproblem minimizer $x_k \in B_\varepsilon(x^*)$ satisfies $\|x_k - x^*\| \le M \frac{\|\mu^k - \mu^*\|}{2\rho_k}$; (2) $\|\mu^{k+1} - \mu^*\| \le M \frac{\|\mu^k - \mu^*\|}{2\rho_k}$; (3) $\nabla_{xx}^2 \mathcal{L}_A(x_k, \mu^k, \rho_k) \succ 0$ and $\nabla h_i(x_k)$ linearly independent.

### <a id="rem-17-5"></a>Remark 17.5 — Practical Takeaway of Theorem 17.4 (p. 119)
Choosing fixed $\rho_k \ge \max\{\bar\rho, M/2 + \eta\}$ yields **linear convergence** $\mu^k \to \mu^*$ without $\rho_k \to \infty$.

---

## <a id="sec-18"></a>§18 Barrier Algorithms
<!-- meta: sec=§18 | tier=Core | coverage=Upcoming | coverageLabel=Upcoming (Part 2) | topic=topics/barrier-methods.html -->

For convex inequality-constrained (NLPU): $\min f(x)$ s.t. $g(x) \le 0$ ($f, g_i$ convex & $C^1$, eq. 18.1). Solves open-domain barrier subproblems $(BP_\tau)$: $\min_{x \in \mathcal{F}_0} B_\tau(x) := f(x) + \tau b(x)$ with $\tau \searrow 0$ on the **strict interior** $\mathcal{F}_0 := \{x \in \mathbb{R}^n : g(x) < 0\}$.

### <a id="lem-18-1"></a>Lemma 18.1 — Strict Interior vs. Topological Interior (pp. 120–121)
If $g_i$ are convex & differentiable and $\mathcal{F}_0 \neq \emptyset$ (Slater!), then $\operatorname{int}(\mathcal{F}) = \mathcal{F}_0$ and $\overline{\mathcal{F}_0} = \mathcal{F}$.

> [!TRAP] Exam Trap — Necessity of $\mathcal{F}_0 \neq \emptyset$ (p. 121 Counterexample)
> $g(x) = (x+1)^2$ ($x < -1$), $0$ ($x \in [-1,1]$), $(x-1)^2$ ($x > 1$) is convex $C^1$ with $\mathcal{F} = [-1,1]$ and $\operatorname{int}(\mathcal{F}) = (-1,1) \neq \emptyset$, yet $\mathcal{F}_0 = \emptyset$! Barrier methods require **$\mathcal{F}_0 \neq \emptyset$** (cannot handle equality constraints $h(x) = 0$ directly!).

### <a id="def-18-2"></a>Definition 18.2 — Barrier Function & Log-Barrier (p. 121)
$b : \mathcal{F}_0 \to \mathbb{R}$ satisfies $x_k \to x \in \partial\mathcal{F} \implies b(x_k) \to +\infty$. Standard form (18.5): $b(x) = \sum_{i=1}^m c(-g_i(x))$ with $c : (0,\infty) \to \mathbb{R}$ smooth, strictly convex, decreasing, $\lim_{t \searrow 0} c(t) = \infty$. Flagship: **log-barrier** $b(x) = -\sum_{i=1}^m \ln(-g_i(x))$.

### <a id="thm-18-3"></a>Theorem 18.3 — Existence & Stationarity for $(BP_\tau)$ (pp. 121–122)
**Hypotheses:** Convex (18.1), standard barrier (18.5), $\mathcal{F}$ **compact**, $\mathcal{F}_0 \neq \emptyset$, $\tau > 0$.  
**Conclusion:** A minimizer $x_\tau \in \mathcal{F}_0$ of $(BP_\tau)$ exists (closedness of $N_{B_\tau}(\tilde x)$ inside open $\mathcal{F}_0$ follows from barrier blow-up on $\partial\mathcal{F}$), and $x_\tau$ solves $(BP_\tau) \iff \nabla B_\tau(x_\tau) = \nabla f(x_\tau) - \tau \sum_{i=1}^m c'(-g_i(x_\tau))\nabla g_i(x_\tau) = 0$ (18.6).

### <a id="alg-18-4"></a>Algorithm 18.4 — Generic Barrier Algorithm (p. 122)
Start $\tau_0 > 0$; while not optimal, solve $(BP_{\tau_k})$ for $x_k \in \mathcal{F}_0$ and decrease $0 < \tau_{k+1} < \tau_k$ ($\tau_k \searrow 0$).

### <a id="rem-18-5"></a>Remark 18.5 — Stopping Criterion & Ill-Conditioning (p. 123)
Small $\tau_k$ causes $\kappa(\nabla^2 B_\tau) = O(1/\tau)$ ill-conditioning (just like penalty); log-barrier stopping criterion $|m\tau_k| \le \mathrm{TOL}$ tracks the duality/complementarity gap directly.

### <a id="thm-18-6"></a>Theorem 18.6 — Global Convergence of Barrier Algorithm (pp. 124–125)
Under Theorem 18.3 hypotheses and $\tau_k \searrow 0$: $f(x_k) \searrow \min_{x \in \mathcal{F}} f(x)$ monotonically from above (via [Pattern 16](#pattern-two-step-monotonicity) + $\overline{\mathcal{F}_0} = \mathcal{F}$), and every accumulation point of $\{x_k\}$ globally solves (NLPU).

> [!NOTE] [Script note on Thm 18.6]
> In the proof on p. 124, the script prints a stray minus sign in $b(x) = \sum -c(-g_i(x))$ instead of $+c(-g_i(x))$; on p. 125, it prints $\nabla B_\tau(x) - \sum \frac{\tau}{g_i}\nabla g_i = 0$ instead of $\nabla f(x) - \sum \frac{\tau}{g_i}\nabla g_i = 0$.

### <a id="central-path"></a>Central Path, Perturbed Complementarity & Primal-Dual Fix (pp. 123–125)
For the **log-barrier**, defining $\lambda_i^\tau := -\frac{\tau}{g_i(x_\tau)} > 0$ rewrites $\nabla B_\tau(x_\tau) = 0$ as the **central path** equations:
$$\nabla f(x_\tau) + g'(x_\tau)^\top \lambda^\tau = 0, \qquad g(x_\tau) < 0, \qquad \lambda^\tau > 0, \qquad (\lambda^\tau)^\top g(x_\tau) = -m\tau.$$
Solving the **primal-dual system** $\nabla f(x) + \sum \lambda_i \nabla g_i(x) = 0$, $\lambda_i g_i(x) = -\tau$ by Newton's method avoids the $O(1/\tau)$ ill-conditioning of $\nabla^2 B_\tau$.

---

## <a id="sec-19"></a>§19 SQP Algorithms
<!-- meta: sec=§19 | tier=Core (trimmed) | coverage=Upcoming | coverageLabel=Upcoming (Part 2) | topic=topics/sqp-algorithms.html -->

Standing assumption: $f, g, h \in C^2(\mathbb{R}^n)$. Sequential Quadratic Programming (SQP) solves (NLP) by iteratively solving the **SQP quadratic subproblem** (19.7):
$$\min_{s \in \mathbb{R}^n} q_k(s) := \tfrac{1}{2} s^\top H_k s + \nabla f(x_k)^\top s + f(x_k) \quad \text{s.t.} \quad g(x_k) + g'(x_k)s \le 0,\; h(x_k) + h'(x_k)s = 0. \tag{19.7}$$

### <a id="alg-19-1"></a>Algorithm 19.1 — Local SQP Algorithm (p. 127)
From $(x_0, \lambda^0, \mu^0)$: while not KKT, solve (19.7) with exact Lagrangian Hessian $H_k = \nabla_{xx}^2 \mathcal{L}(x_k, \lambda^k, \mu^k)$ for local solution $s_k$ and multipliers $(\lambda^{k+1}, \mu^{k+1})$; set $x_{k+1} = x_k + s_k$.

### <a id="def-19-2"></a>Definition 19.2 — Strict Complementarity (pp. 127–128)
KKT triple $(x^*, \lambda^*, \mu^*)$ satisfies **strict complementarity** if $\lambda_i^* > 0$ for **every** active constraint $i \in A(x^*)$ (no weakly active constraint with $g_i(x^*) = 0 = \lambda_i^*$). This turns $\mathcal{K}(\mathcal{F}; x^*, \lambda^*) = \ker(h'(x^*); g'_{A(x^*)}(x^*))$ into a linear subspace.

### <a id="assump-19-3"></a>Assumption 19.3 — Standard Local SQP Regularity Assumptions (p. 128)
KKT triple $(x^*, \lambda^*, \mu^*)$ satisfies: (1) **LICQ**, (2) **SOSC** (14.4), and (3) **strict complementarity** (Def 19.2).

### <a id="lem-19-4"></a>Lemma 19.4 — Regularity of Saddle-Point Matrices (p. 128)
If $\operatorname{Rg}(A) = m$ and $Q = Q^\top$ is coercive on $\ker(A)$, then $S = \begin{pmatrix} Q & A^\top \\ A & 0 \end{pmatrix}$ is nonsingular ([Pattern 17](#pattern-l1-saddle-chain)).

### <a id="thm-19-8"></a>Theorem 19.8 — Local Superlinear/Quadratic Convergence of SQP (pp. 129–132)
**Hypotheses:** Assumption 19.3 holds at $(x^*, \lambda^*, \mu^*)$.  
**Conclusion:** $\exists r > 0$ s.t. for $(x_0, \lambda^0, \mu^0) \in B_r(x^*, \lambda^*, \mu^*)$, there exists a sequence of isolated local solutions $\{s_k\}$ to (19.7) with unique multipliers $(\lambda^{k+1}, \mu^{k+1})$, and $(x_k, \lambda^k, \mu^k) \to (x^*, \lambda^*, \mu^*)$ **superlinearly** (and **quadratically** if $\nabla^2 f, \nabla^2 g, \nabla^2 h$ are locally Lipschitz). *(Intuition: locally equivalent to Newton's method on the active-set equality KKT system! Long proof and `Lem 19.5, Rem 19.6, Lem 19.7, Lem 19.11, Lem 19.14` cut.)*

### <a id="rem-19-9"></a>Remark 19.9 — Non-Convexity of SQP Subproblems (p. 130)
Because SOSC only holds on $\mathcal{K}$ (not $\mathbb{R}^n$), exact $\nabla_{xx}^2 \mathcal{L}$ can be indefinite outside $\mathcal{K}$, so (19.7) need not be convex or uniquely solvable globally.

### <a id="rem-19-10"></a>Remark 19.10 — Locally Unique Solution in $B_r(0)$ (p. 132)
There exists a locally unique solution $s_k$ in $B_r(0)$ matching the active-KKT Newton step.

### <a id="def-19-12"></a>Definition 19.12 — Merit Function (p. 134)
$\phi : \mathbb{R}^n \to \mathbb{R}$ is a **merit function** for (NLP) if (1) every local min of (NLP) is a local min of $\phi$, and (2) the SQP step $s_k$ is a descent direction of $\phi$ at $x_k$. Canonical choice: exact $\ell_1$-penalty $P_{1,\rho}$.

### <a id="def-19-13"></a>Definition 19.13 — Directional Derivative & Generalized Descent (p. 134)
$f'(x; s) := \lim_{t \searrow 0} \frac{f(x + ts) - f(x)}{t}$; $s$ is a descent direction if $f'(x; s) < 0$ (needed since $P_{1,\rho}$ is nonsmooth).

### <a id="lem-19-15"></a>Lemma 19.15 — SQP Step Is a Descent Direction of $P_{1,\rho}$ (pp. 135–136)
If $(s, \lambda^s, \mu^s)$ is a KKT triple of SQP subproblem (19.7) and $\rho \ge \bar\rho := \max\{\max_i \lambda_i^s, \max_j |\mu_j^s|\}$ (19.30), then $P'_{1,\rho}(x_k; s) \le -s^\top H_k s$ ($< 0$ whenever $s \neq 0$ and $H_k \succ 0$).

### <a id="alg-19-16"></a>Algorithm 19.16 — Globalized SQP Algorithm (pp. 136–137)
At each step: solve (19.7) (modifying $H_k$ if $s_k^\top H_k s_k \le 0$); update $\rho_k = \max\{\rho_{k-1}, \alpha + \max_{i,j}\{\lambda_i^{k+1}, |\mu_j^{k+1}|\}\}$; perform Armijo backtracking on $P_{1,\rho_k}$ using $P'_{1,\rho_k}(x_k; s_k)$; update $H_k$ (e.g. BFGS).

> [!TRAP] Exam Traps — Practical SQP Pitfalls (p. 137)
> 1. **Infeasible SQP subproblem:** Linearized constraints $g(x_k) + g'(x_k)s \le 0, h(x_k) + h'(x_k)s = 0$ can be **empty** (requires slack relaxation).
> 2. **Maratos effect:** Near curved constraints, a full step $\sigma_k = 1$ can *increase* $P_{1,\rho}$ due to 2nd-order constraint curvature, causing Armijo to reject $\sigma_k = 1$ and ruin fast local convergence!
> 3. **BFGS for SQP:** Must use the **Lagrangian gradient difference** $y_k = \nabla_x \mathcal{L}(x_{k+1}, \lambda^k, \mu^k) - \nabla_x \mathcal{L}(x_k, \lambda^k, \mu^k)$ with *fixed* multipliers $(\lambda^k, \mu^k)$, NOT $\nabla f(x_{k+1}) - \nabla f(x_k)$!

---

## <a id="sec-20"></a>§20 Active-Set Strategy I (Primal)
<!-- meta: sec=§20 | tier=Core | coverage=Upcoming | coverageLabel=Upcoming (Part 2) | topic=topics/active-set-1.html -->

Solves convex QP (Q): $\min q(x) = \frac{1}{2}x^\top Q x + q^\top x + c$ s.t. $Ax = b$, $Gx \le r$ while maintaining **feasible iterates** and changing **at most one active index per iteration**.

### <a id="assump-20-1"></a>Assumption 20.1 — Standing Convex-QP Regularity (p. 138)
$Q = Q^\top$ is coercive (PD) on $\ker(A)$, and $\operatorname{Rg}(A; G) = p + m$ (full row rank of all constraints combined). Implies $\mathcal{F} \neq \emptyset$, unique global minimizer $x^*$, and unique multipliers $(\lambda^*, \mu^*)$.

### <a id="prop-20-2"></a>Proposition 20.2 — Known Optimal Active Set $\implies$ Single Saddle-Point Solve (pp. 138–139)
With $A^* = A(x^*)$, $(x^*, \lambda_{A^*}^*, \mu^*)$ is the unique solution of the equality KKT system:
$$\begin{pmatrix} Q & G_{A^*}^\top & A^\top \\ G_{A^*} & 0 & 0 \\ A & 0 & 0 \end{pmatrix} \begin{pmatrix} x \\ \lambda_{A^*} \\ \mu \end{pmatrix} = \begin{pmatrix} -q \\ r_{A^*} \\ b \end{pmatrix}. \tag{20.4}$$

### <a id="alg-20-3"></a>Algorithm 20.3 — Primal Active-Set Algorithm (Strategy I) (pp. 140–141)
Start **feasible** $x_0 \in \mathcal{F}$, $A_0 = A(x_0)$. In iteration $k$:
1. Set $I_k = \{1,\dots,m\} \setminus A_k$ and solve equality QP $(Q_k)$ ($\min q(x)$ s.t. $Ax = b, G_{A_k} x = r_{A_k}$) for $(\bar x_k, \nu^{k+1}, \mu^{k+1})$; set $\lambda^{k+1}_{A_k} = \nu^{k+1}$, $\lambda^{k+1}_{I_k} = 0$.
2. **Case 1 ($\bar x_k \in \mathcal{F}$ and $\lambda^{k+1} \ge 0$):** Stop — optimal!
3. **Case 2 (Inactivation: $\bar x_k \in \mathcal{F}$ and $\lambda^{k+1} \not\ge 0$):** Pick $\ell \in A_k$ with $\lambda_\ell^{k+1} < 0$ (most negative), set $x_{k+1} = \bar x_k$ and $A_{k+1} = A_k \setminus \{\ell\}$.
4. **Case 3 (Activation: $\bar x_k \notin \mathcal{F}$):** Move to the first blocking constraint $j \in I_k$:
   $$\sigma_k = \min\left\{ \frac{r_i - g_i^\top x_k}{g_i^\top (\bar x_k - x_k)} : i \in I_k,\; g_i^\top \bar x_k > r_i \right\}, \qquad x_{k+1} = x_k + \sigma_k(\bar x_k - x_k), \qquad A_{k+1} = A_k \cup \{j\}. \tag{20.6}$$

> [!NOTE] [Script note on Alg 20.3]
> In step 10 of Algorithm 20.3 (p. 140), the script prints $\lambda_\ell^k < 0$; this is a typo for **$\lambda_\ell^{k+1} < 0$** (the newly computed multiplier from step 4).

### <a id="rem-20-4"></a>Remark 20.4 — Termination & First-Step Shortcut (p. 141)
In iteration $k = 0$, if $x_0$ already solves $(Q_0)$, $\bar x_0 = x_0$ and only the multipliers need to be computed.

### <a id="lem-20-5"></a>Lemma 20.5 — Feasibility & Working-Set Invariant (p. 141)
For all $k \ge 0$: $x_k \in \mathcal{F}$ and $A_k \subseteq A(x_k)$. *(Note: $A_k$ can be a strict subset of $A(x_k)$, causing $\sigma_k = 0$ blocking steps at degenerate points!)*

### <a id="lem-20-6"></a>Lemma 20.6 — Monotone Strict Objective Decrease (p. 141)
$q(x_{k+1}) \le q(x_k)$ for all $k$, with strict decrease $q(x_{k+1}) < q(x_k)$ whenever $x_{k+1} \neq x_k$.

### <a id="lem-20-7"></a>Lemma 20.7 — Stagnation Lemma (pp. 141–142)
If Algorithm 20.3 generates infinitely many iterates, then $\exists N \in \mathbb{N}$ such that $x_k = x_N$ for all $k \ge N$ (by pigeonhole over the $2^m$ subsets $A_k$ and strict descent of Lemma 20.6).

### <a id="lem-20-8"></a>Lemma 20.8 — Two Consecutive Inactivations Strictly Move $x_k$ (p. 142)
If steps $k$ and $k+1$ are both inactivation steps, then $x_{k+2} \neq x_{k+1}$. Hence once frozen ($x_k = x_N$), inactivation alternates with zero-step ($\sigma_k = 0$) activation (**cycling** at degenerate points; prevented by anti-cycling rules). Direct solvers exploit **incremental LU updates** since $A_k$ changes by one row at a time.

> [!PROOF] <a id="pattern-neg-mult-semismooth"></a>Proof Pattern 18 (3–5 steps) — Negative-Multiplier Descent & Semismooth Newton (`Lem 20.8`, `Thm 21.10`)
> - **Negative-multiplier descent (`Lem 20.8`):** Using $\operatorname{Rg}(A; G) = p + m$, pick $d$ with $Ad = 0$, $G_{A_k \setminus \{\ell\}} d = 0$, and $g_\ell^\top d = -1$ (moving strictly inside constraint $\ell$). Dotting with KKT stationarity gives $\nabla q(x_{k+1})^\top d = -\lambda_\ell^{k+1} g_\ell^\top d = \lambda_\ell^{k+1} < 0$, so $x_{k+1} + \varepsilon d$ is feasible for $(Q_{k+1})$ with strictly smaller $q$.
> - **Semismooth Newton in 5 lines (`Thm 21.10`):** Shrink $U_1(x^*)$ so $\|F(x) - F(x^*) - J(x - x^*)\| \le \frac{1}{2M}\|x - x^*\|$; then $\|x_{k+1} - x^*\| = \|J_k^{-1}(J_k(x_k - x^*) - F(x_k) + F(x^*))\| \le M \cdot \frac{1}{2M}\|x_k - x^*\| = \frac{1}{2}\|x_k - x^*\|$ (linear invariance), and dividing by $\|x_k - x^*\|$ sends the ratio to $0$ by semismoothness (21.8)!

---

## <a id="sec-21"></a>§21 Active-Set Strategy II (PDAS & Semismooth Newton)
<!-- meta: sec=§21 | tier=Compressed | coverage=Upcoming | coverageLabel=Upcoming (Part 2) | topic=topics/active-set-2-pdas.html -->

> [!INFO] Compressed Section Takeaway (pp. 143–156)
> **What it does:** Solves convex QP (Q) under Assumption 20.1 without requiring a feasible start $x_0$, flipping **arbitrarily many** active indices per step via the **primal-dual rule** $A_{k+1} = \{i : (Gx_{k+1})_i + \rho \lambda_i^{k+1} > r_i\}$ ($\rho > 0$).  
> **Key insight:** [Algorithm 21.2](#alg-21-2) is **algebraically identical** to the **semismooth Newton method** applied to the $\max$-KKT system $F(x, \lambda, \mu) = 0$ ([Corollary 21.14](#cor-21-14)), yielding **local superlinear convergence** (usually only a handful of large linear solves). *(`Lem 21.8, 21.11, 21.12` and `Rem 21.17–21.18` cut.)*

### <a id="alg-21-2"></a>Algorithm 21.2 — Primal-Dual Active-Set Algorithm (PDAS / Strategy II) (p. 144)
Pick any $A_0 \subset \{1,\dots,m\}$ ($\rho > 0$). Repeat: solve the saddle-point system (20.4) on $A_k$ for $(x_{k+1}, \lambda^{k+1}_{A_k}, \mu^{k+1})$, set $\lambda^{k+1}_{I_k} = 0$, and update $A_{k+1} = \{i : (Gx_{k+1})_i + \rho\lambda_i^{k+1} > r_i\}$ (21.4); stop when $A_{k-1} = A_k$.

> [!NOTE] [Script note on Alg 21.2]
> On p. 144, the sentence introducing Algorithm 21.2 prints "the same as in Algorithm 17.2"; it means **Algorithm 20.3** (Active-Set Strategy I).

### <a id="lem-21-3"></a>Lemma 21.3 — Exact Termination Criterion (p. 145)
If $A_{k-1} = A_k$ in Algorithm 21.2, then $(x_k, \lambda^k, \mu^k)$ is a KKT triple (the unique global solution under Assumption 20.1). *(Intermediate iterates $x_k$ are generally **infeasible** until termination!)*

### <a id="def-21-5"></a>Definition 21.5 — Semi-Smoothness & Newton-Derivative $\partial F$ (p. 146)
$F : \mathbb{R}^n \to \mathbb{R}^m$ is **semi-smooth** at $x$ iff $\exists r > 0$ and $\partial F : B_r(x) \to 2^{\mathbb{R}^{m\times n}}$ ($\partial F(\xi) \neq \emptyset$) s.t.
$$\lim_{h \to 0} \sup_{J \in \partial F(x+h)} \frac{\|F(x+h) - F(x) - Jh\|}{\|h\|} = 0. \tag{21.8}$$
**Exam Trap:** $J \in \partial F(x+h)$ is evaluated at the **perturbed point $x+h$**, not at $x$!

### <a id="thm-21-10"></a>Theorem 21.10 — Local Superlinear Convergence of Semismooth Newton (p. 148)
If $F(x^*) = 0$, $F$ is semi-smooth at $x^*$, and $\exists U_0(x^*), M > 0$ s.t. every $J \in \partial F(x)$ ($x \in U_0$) is invertible with $\|J^{-1}\| \le M$, then $x_{k+1} = x_k - J_k^{-1} F(x_k)$ converges **superlinearly** to $x^*$ for $x_0$ near $x^*$ ([Pattern 18](#pattern-neg-mult-semismooth)).

### <a id="cor-21-14"></a>Corollary 21.14 — Local Superlinear Convergence of PDAS (pp. 152–153)
Under Assumption 20.1, semismooth Newton on $F = (Qx + q + G^\top \lambda + A^\top \mu,\; -\rho\lambda + \max\{0, Gx + \rho\lambda - r\},\; Ax - b) = 0$ with $\{0,1\}$-restricted $\partial \max$ converges locally **superlinearly**; setting $\varphi_i = 0$ on ties makes it identical to Algorithm 21.2.

| Feature | Strategy I ([§20 Alg 20.3](#alg-20-3)) | Strategy II / PDAS ([§21 Alg 21.2](#alg-21-2)) |
|---|---|---|
| Starting point | Requires feasible $x_0 \in \mathcal{F}$ | Any initial index set $A_0$ |
| Iterates | Always feasible; $q(x_{k+1}) \le q(x_k)$ | Generally infeasible until $A_{k-1} = A_k$ |
| Active-set change | At most 1 index per iteration | Arbitrarily many indices per iteration |
| Linear algebra / Convergence | Cheap incremental LU; finite barring degeneracy | Few iterations; locally superlinear (semismooth Newton); can cycle ($A_{k+2}=A_k$) |

---

## <a id="proof-patterns-index"></a>Master Index: 18 Recurring Proof Techniques
<!-- meta: sec=Patterns | tier=Core | coverage=ALL | coverageLabel=Always Visible (All 18 Exam Patterns) | topic=index.html -->

> [!INFO] Closed-Book Exam Proof Playbook
> Every 2–5 step **Recurring Proof Technique** below is linked both to its inline `[PROOF]` box and to the canonical theorem(s) it proves.

| # | Pattern Link | Section & Theorems | Core Idea (2–5 Steps) |
|---:|---|---|---|
| 1 | [Spectral & Rayleigh Bounds](#pattern-spectral-rayleigh) | §1 ([Lem 1.3](#lem-1-3), [1.4](#lem-1-4), [1.5](#lem-1-5)) | Diagonalize $A = Q^\top D Q$, substitute $y = Qx$, sandwich $\sum \lambda_i y_i^2$. |
| 2 | [Radial Unboundedness $\Rightarrow$ Existence](#pattern-radial-existence) | §3 ([Thm 3.9](#thm-3-9), [Thm 3.12](#thm-3-12)) | Pick $x_0 \in F$; show $N_f(x_0)$ is bounded (coercivity) & closed (l.s.c. + closed $F$). |
| 3 | [Convexity & (VI) $\Rightarrow$ Global Min](#pattern-convex-vi) | §4 ([Thm 4.3](#thm-4-3), [4.8](#thm-4-8), [4.11](#thm-4-11)) | Perturb $x^* + t(x - x^*)$ for (VI); chain $f(x) - f(x^*) \ge \nabla f(x^*)^\top(x - x^*) \ge 0$. |
| 4 | [2nd-Order MVT for SONC & Quadratic Growth](#pattern-sonc-sosc-mvt) | §5 ([Prop 5.4](#prop-5-4), [Cor 5.7](#cor-5-7)) | Expand $f(x^* + ts) - f(x^*)$, cancel $\nabla f(x^*) = 0$, divide by $t^2/2$, send $t \searrow 0$. |
| 5 | [SPD Uniform Angle Verification](#pattern-spd-uniform-angle) | §6 ([Ex 6.10](#ex-6-10)) | Bound $-\nabla f^\top s = s^\top B s \ge \underline{\lambda}\|s\|^2$ and $\|\nabla f\| \le \overline{\lambda}\|s\|$ to get $c_0 = \underline{\lambda}/\overline{\lambda}$. |
| 6 | [Monotone-Cauchy Stationarity Chain](#pattern-monotone-cauchy) | §6 ([Thm 6.13](#thm-6-13)) | Monotone $f(x_k) \searrow f(x^*) \implies \Delta f_k \to 0 \implies \frac{\nabla f^\top s}{\|s\|} \to 0 \implies \nabla f(x^*) = 0$. |
| 7 | [Armijo Finite Termination & $\gamma < 1/2$](#pattern-armijo-unit-step) | §7–§8 ([Lem 7.3](#lem-7-3), [Thm 8.15](#thm-8-15)) | Difference quotient $> -\gamma\nabla f^\top s$; 2nd-order MVT isolates $(\frac{1}{2} - \gamma) s^\top \nabla^2 f s > 0$. |
| 8 | [Powell–Wolfe $\implies y_k^\top d_k > 0$](#pattern-powell-wolfe-bfgs) | §9 ([Lem 9.10](#lem-9-10), [Lem 9.13](#lem-9-13)) | Curvature cond. gives $y_k^\top d_k \ge \sigma_k(\theta - 1)\nabla f(x_k)^\top s_k > 0$ ($\theta < 1$). |
| 9 | [Auxiliary $\tilde q$ & Cauchy Decrease](#pattern-aux-qtilde) / [Cauchy](#pattern-cauchy-decrease) | §11 ([TR Opt.](#tr-subproblem), [Lem 11.4](#lem-11-4), [11.16](#lem-11-16)) | Add $\frac{\lambda}{2}\|s\|^2$ to convexify $q$ + complementarity; test anti-gradient multiples for $\mu=1$. |
| 10 | [Tangent-Sequence Taylor Limit](#pattern-tangent-taylor) | §13a ([Thm 13.4](#thm-13-4), [Lem 13.25](#lem-13-25)) | Expand $f(x_k) - f(x)$ along $x_k \to x$, divide by $t_k \searrow 0$, send $k \to \infty$. |
| 11 | [Straight-Line CQ & Slater](#pattern-straight-line-cq) | §13a ([Thm 13.26](#thm-13-26), [Cor 13.34](#cor-13-34)) | Test $x_k = x + \frac{1}{k} s$ (or $s + \alpha d$) on active/affine vs. continuous inactive constraints. |
| 12 | [LICQ $\implies$ MFCQ & Unique Multipliers](#pattern-licq-uniqueness) | §13b ([Thm 13.39](#thm-13-39)) | Full row rank of active Jacobian $M$ gives surjectivity ($Md = (0, -\mathbf{1})$) & $M^\top$ injectivity. |
| 13 | [4-Line Convex KKT Sufficiency](#pattern-convex-kkt) | §14 ([Thm 14.1](#thm-14-1)) | Combine convex $g_i$ inequality, $\lambda_i^* \ge 0$, complementarity, affine $h$, and KKT stationarity. |
| 14 | [Unit-Sphere Compactness Equivalence](#pattern-unit-sphere-compactness) | §14 ([Cor 14.6](#cor-14-6)) | Negate coercivity, normalize $y_k = s_k/\|s_k\| \in \mathbb{S}^{n-1}$, pass limit in closed cone $\mathcal{K}$. |
| 15 | [$\ker(A)$-Coercivity for QPs](#pattern-ker-a-coercivity) | §15 ([Thm 15.3](#thm-15-3), [Cor 15.4](#cor-15-4)) | Use $x - x_0 \in \ker(A)$ to prove both strict convexity on $\mathcal{F}$ and radial unboundedness. |
| 16 | [Two-Step Optimality Monotonicity](#pattern-two-step-monotonicity) | §16 & §18 ([Thm 16.6](#thm-16-6), [Thm 18.6](#thm-18-6)) | Add $P_{\rho_k}(x_k) \le P_{\rho_k}(x_{k+1})$ and $P_{\rho_{k+1}}(x_{k+1}) \le P_{\rho_{k+1}}(x_k)$ to cancel $f$. |
| 17 | [Exact $\ell_1$ Chain & Saddle-Point Regularity](#pattern-l1-saddle-chain) | §16 & §19 ([Thm 16.10](#thm-16-10), [Lem 19.4](#lem-19-4)) | Chain $P_{1,\rho}(x^*) = \mathcal{L}^*(x^*) \le \mathcal{L}^*(x) \le P_{1,\rho}(x)$; solve $Sz=b$ as a convex QP. |
| 18 | [Negative-Multiplier Descent & Semismooth Newton](#pattern-neg-mult-semismooth) | §20–§21 ([Lem 20.8](#lem-20-8), [Thm 21.10](#thm-21-10)) | Pick $d$ off $\ell$ to get $\nabla q^\top d = \lambda_\ell < 0$; bound $\|x_{k+1}-x^*\| \le M\|J_k\Delta x - \Delta F\| \le \frac{1}{2}\|x_k-x^*\|$. |
