# -*- coding: utf-8 -*-
"""
stl_core 的合成信号单元测试（不需要 GPU / 仿真环境，2 秒跑完）

用已知答案的信号验证每个算子的鲁棒度语义，全部通过才允许用于毕设数据。
运行：python test_stl_core.py
"""
import numpy as np
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
import stl_core as st


def check(name, got, want, tol=1e-9):
    ok = abs(got - want) <= tol
    print("%-52s got=%9.4f want=%9.4f  %s" % (name, got, want, "OK" if ok else "FAIL"))
    return ok


def main():
    all_ok = True

    # ---------- 原子谓词 ----------
    m = st.margin_ge(np.array([0.3, 0.1, -0.2]), 0.0)
    all_ok &= check("原子谓词 margin(0.3)=0.3", m[0], 0.3)
    all_ok &= check("原子谓词 margin(-0.2)=-0.2", m[2], -0.2)

    pos = np.array([[0.0, 0.0], [1.5, 0.0]])          # 盒子 x in [-1,1]
    mb = st.margin_in_box(pos, [-1, -1], [1, 1])
    all_ok &= check("盒内点裕度=1.0", mb[0], 1.0)
    all_ok &= check("盒外点裕度=-0.5", mb[1], -0.5)

    # ---------- G_[a,b] ----------
    s = np.array([1.0, -0.5, 0.8, 0.9, 1.1])          # 最差 -0.5 出现在 t=1
    g = st.ev_always(s, 0, 4)
    all_ok &= check("G_[0,4] 全程最差 = -0.5", g[0], -0.5)
    g2 = st.ev_always(s, 2, 4)                        # 从 t=2 起最差 0.8
    all_ok &= check("G_[2,4] 从 t=0 看区间最小 = 0.8", g2[0], 0.8)

    # ---------- F_[a,b] ----------
    f = st.ev_eventually(s, 0, 4)
    all_ok &= check("F_[0,4] 区间最大 = 1.1", f[0], 1.1)
    f2 = st.ev_eventually(s, 0, 1)
    all_ok &= check("F_[0,1] 窗口最大 = 1.0", f2[0], 1.0)

    # ---------- U_[a,b]：经典案例「a 撑到 b 来」 ----------
    # a = [T,T,F,F,T]  b = [F,F,T,F,F]（t=2 时 b 成立）
    ra = np.array([1.0, 1.0, -1.0, -1.0, 1.0])
    rb = np.array([-1.0, -1.0, 1.0, -1.0, -1.0])
    # t=0: t'=2 时 min(prefmin(a 到 2)= -1, b(2)=1) = -1 → a 在 t'=1..2 之间没撑住？ 
    # prefmin[2] = min(1,1,-1) = -1，所以 U 的值 = -1（正确：a 在 t=2 处断了，但 b 恰好也来了）
    # 关键案例：b 在 t=3 才来，a 在 t=2 就断了 → 应为负
    ra2 = np.array([1.0, 1.0, -1.0, -1.0, 1.0])
    rb2 = np.array([-1.0, -1.0, -1.0, 1.0, -1.0])
    u2 = st.ev_until(ra2, rb2, 0, 4)
    all_ok &= check("U: a 在 b 到来前断掉 → 负", u2[0], -1.0)
    # b 很早来（t=1），a 撑住了 → 正
    ra3 = np.array([1.0, 1.0, 1.0, 1.0, 1.0])
    rb3 = np.array([-1.0, 1.0, -1.0, -1.0, -1.0])
    u3 = st.ev_until(ra3, rb3, 0, 4)
    all_ok &= check("U: a 撑到 b(t=1) → 正", u3[0], 1.0)
    # b 在窗口内一直没来 → 负
    rb4 = np.array([-1.0, -1.0, -1.0, -1.0, -1.0])
    u4 = st.ev_until(ra3, rb4, 0, 2)
    all_ok &= check("U: b 始终未出现 → 负", u4[0], -1.0)

    # ---------- 回归：U 的内层 min 必须是 [t..t']，不是 [0..t'] ----------
    phi_u = np.array([-10.0, 5.0, 5.0])
    psi_u = np.array([-1.0, -1.0, 3.0])
    un = st.ev_until(phi_u, psi_u, 0, 2)
    all_ok &= check("U 回归: t=1 时只用 [1..t'] 的 φ（旧实现会得 -10）", un[1], 3.0)

    # ---------- U 快速实现 vs O(N*W) 参考实现（随机对照） ----------
    rng = np.random.default_rng(0)
    mismatch = 0
    for trial in range(200):
        n = int(rng.integers(3, 25))
        a = int(rng.integers(0, 4))
        b = int(rng.integers(a, a + 6))
        rp = rng.normal(size=n) * 2.0
        rq = rng.normal(size=n) * 2.0
        f_fast = st.ev_until(rp, rq, a, b)
        f_ref = st.ev_until_naive(rp, rq, a, b)
        if not np.allclose(f_fast, f_ref):
            mismatch += 1
            break
    all_ok &= (mismatch == 0)

    # ---------- 复杂度冒烟：N=5000 时 G/F/U 都应很快 ----------
    import time as _time
    big = rng.normal(size=5000)
    t0 = _time.perf_counter()
    st.ev_always(big, 0, 4999)
    st.ev_eventually(big, 0, 4999)
    st.ev_until(big, big, 0, 4999)
    dt = _time.perf_counter() - t0
    print("复杂度冒烟 N=5000  G/F/U 合计 %.3fs %s" % (dt, "OK" if dt < 2.0 else "SLOW?"))
    all_ok &= (dt < 2.0)

    # ---------- 组合：!F G（长程漂移类规范） ----------
    # 读法：¬( F_[0,T] G_[0,N] (‖p-p_ref‖ > δ) ) —— 「不得存在连续 N+1 步全部偏离超过 δ」
    # 注意窗口截断问题：用 full_only=True 只在完整窗口上判 G（末尾残窗记 -inf 不参与 F）
    # 案例 A：t=1..3 连续 3 步超过 δ → 规范被违反
    drift = np.array([0.05, 0.25, 0.25, 0.25, 0.05])
    inner = st.margin_ge(drift, 0.2)
    fg = st.ev_eventually(st.ev_always(inner, 0, 2, full_only=True), 0, len(inner) - 1)
    all_ok &= check("¬F G 漂移案例（连续 3 步超阈值）: F G = +0.05", fg[0], 0.05)
    all_ok &= check("¬(F G) 判负，裕度 = -0.05", st.ev_not(fg)[0], -0.05)

    # 案例 B：超阈值步分散出现（无任何完整窗口全正）→ 规范满足
    drift2 = np.array([0.25, 0.05, 0.25, 0.05, 0.25])
    inner2 = st.margin_ge(drift2, 0.2)
    fg2 = st.ev_eventually(st.ev_always(inner2, 0, 2, full_only=True), 0, len(inner2) - 1)
    all_ok &= check("分散超阈值 → 无连续窗口 → ¬F G = +0.15", st.ev_not(fg2)[0], 0.15)

    # 案例 C：从未超过阈值 → 规范满足
    drift3 = np.array([0.05, 0.15, 0.19, 0.19, 0.1])
    inner3 = st.margin_ge(drift3, 0.2)
    fg3 = st.ev_eventually(st.ev_always(inner3, 0, 2, full_only=True), 0, len(inner3) - 1)
    all_ok &= check("从未超阈值 → ¬F G = +0.05", st.ev_not(fg3)[0], 0.05)

    # ---------- 违规时间线 / 时序签名 ----------
    u = np.array([False] * 5 + [True] * 7 + [False] * 3 + [True] * 2 + [False] * 1)
    sig = st.temporal_signature(u)
    all_ok &= check("签名: first=5", sig["first_violation_step"], 5)
    all_ok &= check("签名: total=9", sig["violation_steps_total"], 9)
    all_ok &= check("签名: longest=7", sig["longest_run"], 7)
    all_ok &= check("签名: episodes=2", sig["num_episodes"], 2)
    all_ok &= check("签名: recovery=[7,2]", sig["recovery_steps"][0], 7)
    all_ok &= check("签名: recovery[1]=2", sig["recovery_steps"][1], 2)

    clean = st.temporal_signature(np.zeros(10, bool))
    all_ok &= check("签名: 干净轨迹 violated=False", 0.0 if not clean["violated"] else 1.0, 0.0)

    print("\n" + ("全部通过 ✔" if all_ok else "存在 FAIL ✘"))
    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
