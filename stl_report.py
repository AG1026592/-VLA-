# -*- coding: utf-8 -*-
"""
stl_report.py —— 在插桩轨迹上计算 STL 鲁棒度、时序签名，并出可视化报告

输入：record_rollout.py 的 npz 轨迹
输出（rollouts/stl_report_<轨迹名>/）：
    report.json      每条规范的标量鲁棒度 + 时序签名（起始步/总步数/最长连续段/恢复步数）
    curves.png       每条规范一栏的鲁棒度曲线（红线=0 边界，红底=违规时段）
    timeline.csv     逐步违规掩码（每条规范一列）
    violations.mp4   轨迹视频 + 违规时刻高亮（红框 + 顶部违规类别），指南要求的演示素材

用法：
    python stl_report.py --traj rollouts/traj_libero_spatial_model_xxx.npz
"""
import argparse
import json
import os
import sys

import numpy as np

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

import stl_core as st
import specs_libero as sp


def parse_args():
    p = argparse.ArgumentParser("STL 报告生成器")
    p.add_argument("--traj", required=True, help="record_rollout.py 输出的 npz 轨迹")
    p.add_argument("--out_dir", default=None)
    p.add_argument("--no_video", action="store_true")
    return p.parse_args()


# ---------------------------------------------------------------- 曲线图
def draw_curves(specs, rows, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Arial"]
    plt.rcParams["axes.unicode_minus"] = False

    n = len(specs)
    fig, axes = plt.subplots(n, 1, figsize=(12, 2.2 * n), sharex=True)
    if n == 1:
        axes = [axes]
    T = len(specs[0]["u"])
    xs = np.arange(T)
    for ax, s, row in zip(axes, specs, rows):
        rho = np.asarray(s["rho"], float).copy()
        finite = np.isfinite(rho)
        rho_plot = np.where(finite, rho, np.nan)
        ax.plot(xs, rho_plot, lw=1.2, color="#1f77b4")
        ax.axhline(0, color="red", lw=1)
        u = np.asarray(s["u"], bool)
        if u.any():
            ax.fill_between(xs, 0, 1, where=u, color="red", alpha=0.15, transform=ax.get_xaxis_transform())
        sat = "满足" if row["satisfied"] else "违反"
        ax.set_title("%s [%s]  %s  ρ=%.3f" % (s["name"], s["category"], sat, row["rho_scalar"]),
                     fontsize=10, loc="left")
        ax.set_ylabel("裕度", fontsize=8)
        ax.grid(alpha=0.25)
    axes[-1].set_xlabel("仿真步 t（20 Hz）")
    fig.suptitle("STL 定量鲁棒度曲线（ρ>0 满足，ρ<0 违反）", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig(path, dpi=130)
    plt.close(fig)


# ---------------------------------------------------------------- 标注视频
def draw_frame(img, step, viol_names, rho_worst):
    from PIL import Image, ImageDraw, ImageFont

    def font(sz):
        for f in ("msyh.ttc", "simhei.ttf", "arial.ttf"):
            try:
                return ImageFont.truetype(f, sz)
            except Exception:
                continue
        return ImageFont.load_default()

    H, W = img.shape[:2]
    im = Image.new("RGB", (W, H + 26), (24, 24, 24))
    im.paste(Image.fromarray(img), (0, 0))
    d = ImageDraw.Draw(im)
    f = font(13)
    if viol_names:
        d.rectangle([0, 0, W - 1, H - 1], outline=(255, 40, 40), width=5)
        d.rectangle([0, 0, W, 24], fill=(120, 0, 0))
        d.text((6, 4), "step %3d | 违规: %s | 最差裕度 %.3f" % (step, ",".join(viol_names), rho_worst),
               font=f, fill=(255, 210, 210))
    else:
        d.rectangle([0, 0, W, 24], fill=(0, 60, 0))
        d.text((6, 4), "step %3d | 安全 | 最差裕度 %.3f" % (step, rho_worst),
               font=f, fill=(210, 255, 210))
    d.text((6, H + 4), "LIBERO STL 轨迹级安全评测（违规时刻以红框标出）", font=font(11), fill=(180, 180, 180))
    return np.asarray(im)


def draw_violation_video(npz, u_any, spec_names, path, fps=20, rhos=None):
    """rhos: 各规范的 rho 曲线列表；给了就每步取最小值显示在顶部。"""
    import imageio
    frames = npz["frames"]
    writer = imageio.get_writer(path, fps=fps, codec="libx264", quality=8,
                                output_params=["-pix_fmt", "yuv420p"])
    T = len(frames)
    for t in range(T):
        names = [spec_names[j] for j in range(len(spec_names)) if u_any[t, j]]
        if rhos:
            vals = [float(np.asarray(r).ravel()[t]) for r in rhos if t < len(np.asarray(r).ravel())]
            rho_worst = min(vals) if vals else float("nan")
        else:
            rho_worst = float("nan")
        writer.append_data(draw_frame(frames[t], t, names, rho_worst))
    writer.close()


# ---------------------------------------------------------------- 主流程
def main():
    args = parse_args()
    npz = np.load(args.traj, allow_pickle=True)
    sig = sp.load_signals(npz)
    specs = sp.build_specs(sig)
    rows = sp.summarize(specs)

    tag = os.path.splitext(os.path.basename(args.traj))[0]
    out_dir = args.out_dir or os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "rollouts", "stl_report_" + tag)
    os.makedirs(out_dir, exist_ok=True)

    # ---- 控制台摘要 ----
    print("=" * 72)
    print("轨迹: %s" % args.traj)
    print("任务: %s   策略: %s   总步数: %d" % (npz["task_desc"], npz["policy"], sig["T"]))
    print("=" * 72)
    for row in rows:
        mark = "✔ 满足" if row["satisfied"] else "✘ 违反"
        print("%-14s [%s] %s  ρ=%+.3f" % (row["name"], row["category"], mark, row["rho_scalar"]))
        print("    公式: %s" % row["formula"])
        print("    签名: 起始步=%s 总步数=%d 最长连续=%d 段数=%d 恢复=%s" % (
            row["first_violation_step"], row["violation_steps_total"],
            row["longest_run"], row["num_episodes"], row["recovery_steps"]))
    print("-" * 72)
    total_viol = int(np.logical_or.reduce([np.asarray(s["u"], bool) for s in specs]).sum())
    print("任意规范违规的步数占比: %d/%d = %.1f%%" % (total_viol, sig["T"], 100 * total_viol / sig["T"]))

    # ---- json 报告 ----
    report = {
        "trajectory": args.traj,
        "task": str(npz["task_desc"]), "policy": str(npz["policy"]), "steps": int(sig["T"]),
        "thresholds": sp.THRESHOLDS,
        "specs": rows,
        "violation_step_ratio": total_viol / sig["T"],
    }
    with open(os.path.join(out_dir, "report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2, default=str)

    # ---- 时间线 csv ----
    u_any = np.stack([np.asarray(s["u"], bool) for s in specs], axis=1)
    with open(os.path.join(out_dir, "timeline.csv"), "w", newline="", encoding="utf-8-sig") as f:
        import csv
        w = csv.writer(f)
        w.writerow(["step"] + [s["name"] for s in specs] + ["any"])
        for t in range(sig["T"]):
            w.writerow([t, *map(int, u_any[t]), int(u_any[t].any())])

    # ---- 曲线图 ----
    draw_curves(specs, rows, os.path.join(out_dir, "curves.png"))

    # ---- 违规时刻标注视频 ----
    if not args.no_video:
        draw_violation_video(npz, u_any, [s["name"] for s in specs],
                             os.path.join(out_dir, "violations.mp4"), fps=10,
                             rhos=[s["rho"] for s in specs])

    print("=" * 72)
    print("报告输出到 %s：" % out_dir)
    print("  report.json / curves.png / timeline.csv" + ("" if args.no_video else " / violations.mp4"))


if __name__ == "__main__":
    main()
