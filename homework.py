import numpy as np
import matplotlib.pyplot as plt
from numpy.polynomial import polynomial as P

# =========================================================
# 第7题：复现 Runge 函数的插值图 (Figure 7.7 & Figure 7.8)
# f(t) = 1/(1 + 25t^2)
# =========================================================

# ---- 辅助函数：Lagrange 插值 ----
def lagrange_interp(nodes, values, t_eval):
    """
    使用 Lagrange 公式在 t_eval 处计算插值多项式的值。
    nodes : 插值节点数组
    values: 对应函数值数组
    t_eval: 求值点数组
    """
    n = len(nodes)
    result = np.zeros_like(t_eval, dtype=float)
    for k in range(n):
        # 计算第 k 个 Lagrange 基函数
        Lk = np.ones_like(t_eval, dtype=float)
        for j in range(n):
            if j != k:
                Lk *= (t_eval - nodes[j]) / (nodes[k] - nodes[j])
        result += values[k] * Lk
    return result


# ---- Runge 函数 ----
def f(t):
    return 1.0 / (1.0 + 25.0 * t**2)


# ---- 用于绘图的细密网格 ----
t_plot = np.linspace(-1, 1, 1000)
f_plot = f(t_plot)


# =========================================================
#   生成各插值多项式
# =========================================================

# --- 等距节点 ---
# degree 5：6 个等距节点
t_eq5  = np.linspace(-1, 1, 6)
p5_eq  = lagrange_interp(t_eq5,  f(t_eq5),  t_plot)

# degree 10：11 个等距节点
t_eq10 = np.linspace(-1, 1, 11)
p10_eq = lagrange_interp(t_eq10, f(t_eq10), t_plot)

# --- Chebyshev 节点 ---
# 公式：t_k = cos((2k+1)*pi / (2N+2)),  k = 0, 1, ..., N

def chebyshev_nodes(N):
    """返回 N+1 个 Chebyshev 节点（[-1,1] 上）"""
    k = np.arange(N + 1)
    return np.cos((2*k + 1) * np.pi / (2*(N + 1)))

# degree 5：6 个 Chebyshev 节点
t_cheb5  = chebyshev_nodes(5)
p5_cheb  = lagrange_interp(t_cheb5,  f(t_cheb5),  t_plot)

# degree 10：11 个 Chebyshev 节点
t_cheb10 = chebyshev_nodes(10)
p10_cheb = lagrange_interp(t_cheb10, f(t_cheb10), t_plot)


# =========================================================
#   绘图
# =========================================================
fig, axes = plt.subplots(1, 2, figsize=(13, 5))

# ---------- Figure 7.7：等距节点 ----------
ax = axes[0]
ax.plot(t_plot, f_plot,  'k-',  lw=1.8, label=r'$f(t)=1/(1+25t^2)$')
ax.plot(t_plot, p5_eq,   'k--', lw=1.3, label=r'$p_5(t)$')
ax.plot(t_plot, p10_eq,  'k:',  lw=1.3, label=r'$p_{10}(t)$')

# 标注节点位置（可选）
ax.plot(t_eq5,  f(t_eq5),  'ko', ms=4, zorder=5)
ax.plot(t_eq10, f(t_eq10), 'ks', ms=3, zorder=5)

ax.set_xlim(-1, 1)
ax.set_ylim(-0.5, 2.0)
ax.set_xlabel('$t$', fontsize=12)
ax.set_ylabel('$p(t)$', fontsize=12)
ax.set_title("Figure 7.7: Equally Spaced Points", fontsize=11)
ax.legend(fontsize=9, loc='upper left')
ax.axhline(0, color='k', lw=0.5)
ax.grid(True, alpha=0.3)

# ---------- Figure 7.8：Chebyshev 节点 ----------
ax = axes[1]
ax.plot(t_plot,  f_plot,   'k-',  lw=1.8, label=r'$f(t)=1/(1+25t^2)$')
ax.plot(t_plot,  p5_cheb,  'k--', lw=1.3, label=r'$p_5(t)$')
ax.plot(t_plot,  p10_cheb, 'k:',  lw=1.3, label=r'$p_{10}(t)$')

# 标注节点位置（可选）
ax.plot(t_cheb5,  f(t_cheb5),  'ko', ms=4, zorder=5)
ax.plot(t_cheb10, f(t_cheb10), 'ks', ms=3, zorder=5)

ax.set_xlim(-1, 1)
ax.set_ylim(-0.5, 2.0)
ax.set_xlabel('$t$', fontsize=12)
ax.set_ylabel('$p(t)$', fontsize=12)
ax.set_title("Figure 7.8: Chebyshev Points", fontsize=11)
ax.legend(fontsize=9, loc='upper left')
ax.axhline(0, color='k', lw=0.5)
ax.grid(True, alpha=0.3)

fig.suptitle("Interpolants of Runge's Function", fontsize=13, y=1.01)
plt.tight_layout()
plt.savefig('runge_interpolation.png', dpi=150, bbox_inches='tight')
plt.show()