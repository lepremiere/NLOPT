**Prof. Dr. Paul Manns** | **Winter semester 26/27**
M. Sc. Mariia Pokotylo | 03.11.2026
M. Sc. Niklas Eidecker |
M. Sc. Lorenzo Sommella |

# Nonlinear Optimization
## Midterm Assessment 1C

**Last name, name:** \_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_\_  
**Time given:** 20 min

---

### Exercise 1: (1+2 points)

**(a)** Assume $f : \mathbb{R}^n \to \mathbb{R}$ is a smooth function. We call $f$ convex if the inequality

$$f(\lambda x + (1 - \lambda)y) \le \lambda f(x) + (1 - \lambda)f(y)$$

holds for all $x, y \in \mathbb{R}^n$ and for all $\lambda \in [0, 1]$. Give an equivalent characterization of convexity.

<br>

---
---

**(b)** Give an example of a real-valued function without a minimum whose infimum is $-\infty$.

<br>

---
---

### Exercise 2: (7 points)

Consider the constrained optimizational problem

$$\begin{aligned}
\min_{x \in \mathbb{R}^2} \quad & (x_1 - 1)^2 + x_2 - 4 - (x_1 - 1)^4, \\
\text{s.t.} \quad & 2 \le x_1 \le 3, \quad x_2 \ge 0.
\end{aligned} \tag{P}$$

**(a)** Verify whether $x^\star = (2, 0)^T$ satisfies the variational inequality. Does this imply that $x^\star$ is a local minimizer of (P)?

**(b)** Find a global minimizer to (P). Is it unique? Justify your answer.