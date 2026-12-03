import numpy as np
import matplotlib.pyplot as plt

rng = np.random.default_rng(0)

# ================= Linear Regression =================
m = 100
x = rng.uniform(0, 10, m)
y = 3.0 * x + 5.0 + rng.normal(0, 2, m)  # True: slope 3, intercept 5

X = np.c_[np.ones(m), x]
w = np.zeros(2)

alpha, iters = 0.01, 2000
cost_lin = []

for _ in range(iters):
    err = X @ w - y
    cost_lin.append((err ** 2).sum() / (2 * m))
    w -= alpha * (X.T @ err) / m

print('Linear regression: intercept = %.3f, slope = %.3f' % (w[0], w[1]))

w_lin = w.copy()

# ================= Logistic Regression =================
n = 100
X0 = rng.normal([-2, -2], 1.0, (n, 2))
X1 = rng.normal([2, 2], 1.0, (n, 2))

Xc = np.vstack([X0, X1])
yc = np.r_[np.zeros(n), np.ones(n)]
Xb = np.c_[np.ones(2 * n), Xc]
wc = np.zeros(3)

alpha, iters = 0.1, 1000
cost_log = []

sigmoid = lambda z: 1 / (1 + np.exp(-z))

for _ in range(iters):
    h = sigmoid(Xb @ wc)
    eps = 1e-12

    cost_log.append(
        -np.mean(
            yc * np.log(h + eps)
            + (1 - yc) * np.log(1 - h + eps)
        )
    )

    wc -= alpha * (Xb.T @ (h - yc)) / (2 * n)

acc = np.mean((sigmoid(Xb @ wc) >= 0.5) == yc)
print('Logistic regression accuracy: %.2f%%' % (acc * 100))

# ================= Plots =================
fig, ax = plt.subplots(1, 4, figsize=(18, 4))

ax[0].scatter(x, y, s=10)
ax[0].plot(x, X @ w_lin, 'r')
ax[0].set_title('Linear Fit')

ax[1].plot(cost_lin)
ax[1].set_title('Linear: Cost vs Iteration')

ax[2].scatter(Xc[:, 0], Xc[:, 1], c=yc, cmap='bwr', s=10)
xs = np.linspace(-5, 5, 10)
ax[2].plot(xs, -(wc[0] + wc[1] * xs) / wc[2], 'k')
ax[2].set_title('Logistic Boundary')

ax[3].plot(cost_log)
ax[3].set_title('Logistic: Cost vs Iteration')

plt.tight_layout()
plt.show()