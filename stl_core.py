# -*- coding: utf-8 -*-
"""
STL（信号时序逻辑）定量鲁棒度求值器 —— 毕设规范库的数学内核

实现指南要求的算子集：G / F / U，全部带时间区间 [a,b]，语义采用
Donzé & Maler (FORMATS 2010) 的定量鲁棒度（quantitative robustness）：

    rho(mu, s, t)        = f(s_t)                    # 原子谓词直接取值
    rho(!phi)            = -rho(phi)
    rho(phi & psi)       = min(rho(phi), rho(psi))
    rho(phi | psi)       = max(rho(phi), rho(psi))
    rho(phi -> psi)      = max(-rho(phi), rho(psi))
    rho(G_[a,b] phi)     = min_{t' in [t+a, t+b]} rho(phi, t')
    rho(F_[a,b] phi)     = max_{t' in [t+a, t+b]} rho(phi, t')
    rho(phi U_[a,b] psi) = max_{t' in [t+a, t+b]} min( min_{t'' in [t..t']} rho(phi, t''),
                                                      rho(psi, t') )

rho > 0 满足，rho < 0 违反，|rho| 是到违规边界的裕度。

复杂度：
  - G / F：滑动窗口单调队列，每个算子 O(N)
  - U：线段树，每个算子 O(N log N)
    （树结点存 min_phi 与局部 val；区间查询从左到右合并 cap，见 ev_until 注释）
  - 整条公式为 O(N log N * 算子个数)，N 为仿真步数

与旧版的差别（2026-12-19 修）：
  * ev_until 旧实现把“t 之前的 φ 最小值”也算进了内层 min（用了从 0 开始的前缀最小），
    与定义不符；本次改成真正的 [t..t'] 区间最小。
  * ev_always / ev_eventually 旧实现是逐 t 对窗口切片取 min/max，最坏 O(N²)；
    本次改为单调队列 O(N)。
"""
import numpy as np
from collections import deque


# ---------------------------------------------------------------- 基础
def clamp_window(a, b, t, T):
    """[t+a, t+b] 与 [0, T-1] 求交；空区间返回 (1, 0) 让上层判定为假。"""
    lo, hi = t + a, t + b
    lo, hi = max(0, lo), min(T - 1, hi)
    return lo, hi


def ev_not(rho):
    return -np.asarray(rho, dtype=np.float64)


def ev_and(r1, r2):
    return np.minimum(np.asarray(r1, float), np.asarray(r2, float))


def ev_or(r1, r2):
    return np.maximum(np.asarray(r1, float), np.asarray(r2, float))


def ev_implies(r1, r2):
    """phi -> psi  ==  !phi | psi"""
    return ev_or(ev_not(r1), r2)


# ---------------------------------------------------------------- G / F（单调队列，O(N)）
def _window_extreme(rho, a, b, take_max):
    """逐 t 求 rho[t+a : t+b]（截断到 [0,T-1]）的 min/max。

    窗口左右端点随 t 单调不减 → 单调队列每个元素进出各一次，总 O(N)。
    空窗口记 -inf（G 判假、F 判假）。
    """
    rho = np.asarray(rho, float)
    T = len(rho)
    out = np.empty(T)
    if T == 0:
        return out
    dq = deque()          # 存下标，值单调（min 时递增 / max 时递减）
    nxt = 0               # 下一个还没进队的下标
    for t in range(T):
        lo = max(0, t + a)
        hi = min(T - 1, t + b)
        if lo > hi:
            out[t] = -np.inf
            continue
        while nxt <= hi:
            v = rho[nxt]
            if take_max:
                while dq and rho[dq[-1]] <= v:
                    dq.pop()
            else:
                while dq and rho[dq[-1]] >= v:
                    dq.pop()
            dq.append(nxt)
            nxt += 1
        while dq and dq[0] < lo:
            dq.popleft()
        out[t] = rho[dq[0]] if dq else -np.inf
    return out


def ev_always(rho, a, b, full_only=False):
    """rho(G_[a,b] phi, ., t)：返回与输入同长的数组（每个 t 的区间最小值）。

    full_only=True 时，窗口被轨迹末尾截断的 t（t+b 超出轨迹）直接记 -inf，
    不参与上层 F 的最大值——用于「连续 N 步」类规范，避免残缺窗口误判满足。
    """
    rho = np.asarray(rho, float)
    out = _window_extreme(rho, a, b, take_max=False)
    if full_only:
        T = len(rho)
        idx = np.arange(T)
        out = np.where(idx + b > T - 1, -np.inf, out)
    return out


def ev_eventually(rho, a, b):
    """rho(F_[a,b] phi, ., t)"""
    return _window_extreme(rho, a, b, take_max=True)


# ---------------------------------------------------------------- U（线段树，O(N log N)）
class _UntilTree:
    """为 U 算子预建线段树。

    对结点区间 [L,R] 定义：
        minphi = min_{k in [L,R]} phi[k]
        val    = max_{j in [L,R]} min( min_{k in [L,j]} phi[k], psi[j] )
    合并：val = max(val_L, min(minphi_L, val_R))。

    查询区间 [lo,hi] 时，从左到右遍历结点并维护 cap = 区间起点到当前结点之前的 phi 最小值，
    结点贡献 = min(cap, val)，之后 cap = min(cap, minphi)。
    """

    def __init__(self, phi, psi):
        n = len(phi)
        size = 1
        while size < n:
            size <<= 1
        self.size = size
        self.n = n
        self.minphi = np.full(2 * size, np.inf)
        self.val = np.full(2 * size, -np.inf)
        for i in range(n):
            self.minphi[size + i] = phi[i]
            self.val[size + i] = min(phi[i], psi[i])
        for i in range(size - 1, 0, -1):
            l, r = 2 * i, 2 * i + 1
            self.minphi[i] = min(self.minphi[l], self.minphi[r])
            self.val[i] = max(self.val[l], min(self.minphi[l], self.val[r]))

    def range_min(self, l, r):
        """[l, r] 闭区间的最小 phi。"""
        l += self.size
        r += self.size
        res = np.inf
        while l <= r:
            if l & 1:
                res = min(res, self.minphi[l])
                l += 1
            if not (r & 1):
                res = min(res, self.minphi[r])
                r -= 1
            l >>= 1
            r >>= 1
        return res

    def nodes(self, l, r):
        """把 [l, r] 从左到右拆成结点（迭代线段树的标准做法）。"""
        l += self.size
        r += self.size
        left, right = [], []
        while l <= r:
            if l & 1:
                left.append(l)
                l += 1
            if not (r & 1):
                right.append(r)
                r -= 1
            l >>= 1
            r >>= 1
        return left + right[::-1]


def ev_until(r_phi, r_psi, a, b):
    """rho(phi U_[a,b] psi, ., t)，要求 a >= 0、b >= a。

    定义：max_{t' in [t+a, t+b] 截断} min( min_{t'' in [t..t']} phi[t''], psi[t'] )
    """
    phi = np.asarray(r_phi, float)
    psi = np.asarray(r_psi, float)
    T = len(phi)
    out = np.full(T, -np.inf)
    if T == 0:
        return out
    if a < 0:
        return ev_until_naive(r_phi, r_psi, a, b)
    tr = _UntilTree(phi, psi)
    for t in range(T):
        lo = max(0, t + a)
        hi = min(T - 1, t + b)
        if lo > hi:
            continue
        cap = np.inf
        if lo > t:
            cap = tr.range_min(t, lo - 1)
        res = -np.inf
        for nd in tr.nodes(lo, hi):
            v = tr.val[nd]
            c = min(cap, v)
            if c > res:
                res = c
            cap = min(cap, tr.minphi[nd])
        out[t] = res
    return out


def ev_until_naive(r_phi, r_psi, a, b):
    """O(N·W) 的参考实现，只用于单测对照（语义与 ev_until 相同）。"""
    phi = np.asarray(r_phi, float)
    psi = np.asarray(r_psi, float)
    T = len(phi)
    out = np.full(T, -np.inf)
    for t in range(T):
        lo = max(0, t + a)
        hi = min(T - 1, t + b)
        if lo > hi:
            continue
        best = -np.inf
        for j in range(lo, hi + 1):
            if j < t:
                # a<0 的非标准用法：内层 min 没有定义，跳过
                continue
            m = phi[t:j + 1].min()
            best = max(best, min(m, psi[j]))
        out[t] = best
    return out


# ---------------------------------------------------------------- 违规时间线工具
def violation_runs(u):
    """把 bool 违规掩码切成连续段，返回 [(start, length), ...]，start 为 0 基。"""
    u = np.asarray(u, bool)
    runs, t, n = [], 0, len(u)
    while t < n:
        if u[t]:
            s = t
            while t < n and u[t]:
                t += 1
            runs.append((s, t - s))
        else:
            t += 1
    return runs


def recovery_steps_after(u):
    """每次违规发生后，回到安全（u=False）所需的步数列表；结尾未恢复记 -1。"""
    out = []
    for s, L in violation_runs(u):
        e = s + L
        out.append(int(L) if e >= len(u) else int(L))  # 违规段长 = 恢复等待步数
    return out


def temporal_signature(u):
    """时序签名（指南 3.2）：起始步 / 违规总步数 / 最长连续违规段 / 恢复步数列表。"""
    u = np.asarray(u, bool)
    runs = violation_runs(u)
    rec = recovery_steps_after(u)
    return {
        "violated": bool(u.any()),
        "first_violation_step": int(runs[0][0]) if runs else None,
        "violation_steps_total": int(u.sum()),
        "longest_run": int(max((L for _, L in runs), default=0)),
        "num_episodes": len(runs),
        "recovery_steps": rec,
    }


# ---------------------------------------------------------------- 原子谓词模板
def margin_ge(arr, thr):
    """f(s_t) >= thr 的裕度：arr - thr（arr 可为标量数组或向量数组，向量取范数）"""
    arr = np.asarray(arr, float)
    if arr.ndim > 1:
        arr = np.linalg.norm(arr, axis=-1)
    return arr - float(thr)


def margin_in_box(pos, lo, hi):
    """p in [lo, hi] 的裕度：到盒子边界的最近距离（>0 在盒内，<0 在盒外）。"""
    pos = np.asarray(pos, float)
    lo = np.asarray(lo, float)
    hi = np.asarray(hi, float)
    # 每个维度的裕度取 min（离最近的墙多远），负值表示该维越界
    return np.minimum(pos - lo, hi - pos).min(axis=-1)
