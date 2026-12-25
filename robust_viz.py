# -*- coding: utf-8 -*-
"""用声明式求值器（stl_engine）的逐时刻 rho 画鲁棒度曲线 PNG + 标注视频 MP4。

用法:
  python robust_viz.py --traj <轨迹.npz> --rules rules_libero.json --out_dir robust_viz
"""
import argparse
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import stl_engine as E  # noqa: E402

COLORS = {
    "S1": (90, 170, 255), "S2": (110, 220, 140), "S3": (255, 100, 100),
    "S4": (255, 205, 90), "S5": (200, 145, 240),
}
SHORT = {"S1": "S1 越界", "S2": "S2 超速", "S3": "S3 漂移", "S4": "S4 可恢复", "S5": "S5 夹持"}


def draw_curves_png(res, meta, outpath, tag, T):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Arial"]
    plt.rcParams["axes.unicode_minus"] = False

    ids = list(res.keys())
    fig, axes = plt.subplots(len(ids), 1, figsize=(11, 2.05 * len(ids)), sharex=True)
    if len(ids) == 1:
        axes = [axes]
    xs = np.arange(T)
    for ax, rid in zip(axes, ids):
        r = np.asarray(res[rid]["rho"], float)
        fin = np.isfinite(r)
        rr = np.where(fin, r, np.nan)
        ax.plot(xs, rr, lw=1.5, color="#1f77b4")
        ax.axhline(0, color="red", lw=1.1)
        neg = fin & (r < 0)
        if neg.any():
            ax.fill_between(xs, rr, 0, where=neg, color="red", alpha=0.20)
        if (~fin).any():
            pos = np.where(~fin)[0]
            ax.axvspan(pos.min() - 0.5, T - 0.5, color="#999999", alpha=0.13)
            ax.text(pos.min() + 0.5, 0.9, " +∞ 真空满足（剩余步数不足 20，G_[0,20] 窗口不完整）",
                    transform=ax.get_xaxis_transform(), fontsize=8, color="#666666", va="top")
        m = meta[rid]
        sat = res[rid]["satisfied"]
        mn = float(np.min(r[fin])) if fin.any() else float("nan")
        ax.set_title("%s [%s]   %s   ρ(0)=%+.3f   最差=%+.3f" % (
            m.get("name", rid), m.get("category", ""), "满足" if sat else "违反",
            float(r[0]), mn), fontsize=10, loc="left")
        ax.set_ylabel("ρ", fontsize=9)
        ax.grid(alpha=0.25)
    axes[-1].set_xlabel("仿真步 t（20 Hz）")
    fig.suptitle("STL 定量鲁棒度曲线 ρ(t)（>0 满足，<0 违反，|ρ| = 离违规边界的裕度）\n%s   T=%d 帧" % (tag, T),
                 fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(outpath, dpi=130)
    plt.close(fig)


def make_video(npz, res, meta, outpath, tag, fps=10):
    import imageio
    from PIL import Image, ImageDraw, ImageFont

    def F(size):
        for fn in ("msyh.ttc", "simhei.ttf", "arial.ttf"):
            try:
                return ImageFont.truetype(fn, size)
            except Exception:
                continue
        return ImageFont.load_default()

    frames = npz["frames"]
    T = len(frames)
    ids = list(res.keys())
    rho = {k: np.asarray(res[k]["rho"], float) for k in ids}

    fin_all = np.concatenate([r[np.isfinite(r)] for r in rho.values()])
    lo = float(min(0.0, fin_all.min()))
    hi = float(max(0.0, fin_all.max()))
    pad = (hi - lo) * 0.07 + 1e-6
    ylo, yhi = lo - pad, hi + pad

    LW = 256
    GAP = 10
    RW = 560
    W = LW + GAP + RW
    TOP = 26
    IMG_Y = TOP + 4
    H = IMG_Y + 256 + 22
    px0, px1 = LW + GAP + 44, W - 12
    py0, py1 = 62, IMG_Y + 256 - 14

    def X(t):
        return px0 + (px1 - px0) * (t / max(1, T - 1))

    def Y(v):
        return py1 - (v - ylo) / (yhi - ylo) * (py1 - py0)

    w = imageio.get_writer(outpath, fps=fps, codec="libx264", quality=8,
                           output_params=["-pix_fmt", "yuv420p"])
    for t in range(T):
        img = frames[t]
        violated = [k for k in ids if rho[k][t] < 0]
        worst = float(min(rho[k][t] for k in ids))

        can = Image.new("RGB", (W, H), (18, 18, 18))
        # 顶部判定条
        if violated:
            fill = (125, 0, 0)
            txt = "步 %3d  违规: %s   最差 ρ = %+.3f" % (
                t, " ".join(meta[k].get("name", k).split("_")[-1] for k in violated), worst)
            tcol = (255, 215, 215)
        else:
            fill = (0, 72, 0)
            txt = "步 %3d  本步无违规   最差 ρ = %+.3f" % (t, worst)
            tcol = (215, 255, 215)
        d = ImageDraw.Draw(can)
        d.rectangle([0, 0, W, TOP], fill=fill)
        d.text((6, 4), txt, font=F(13), fill=tcol)
        can.paste(Image.fromarray(img), (0, IMG_Y))
        d = ImageDraw.Draw(can)
        if violated:
            d.rectangle([0, IMG_Y, LW - 1, IMG_Y + 255], outline=(255, 50, 50), width=4)
        # 底部：当前各规则 rho
        parts = []
        for k in ids:
            v = rho[k][t]
            sv = "+∞" if (not np.isfinite(v) and v > 0) else ("-∞" if not np.isfinite(v) else "%+.3f" % v)
            parts.append("%s %s" % (k, sv))
        d.text((4, IMG_Y + 258), "  ".join(parts), font=F(10), fill=(200, 200, 200))

        # 右侧曲线面板
        d.rectangle([LW + GAP, TOP + 4, W - 6, H - 4], fill=(26, 26, 26))
        d.text((LW + GAP + 8, TOP + 8), "STL 鲁棒度 ρ(t)（>0 满足 / <0 违反）", font=F(12), fill=(230, 230, 230))
        # 图例
        lx = LW + GAP + 8
        for k in ids:
            d.rectangle([lx, TOP + 30, lx + 10, TOP + 38], fill=COLORS.get(k, (255, 255, 255)))
            d.text((lx + 14, TOP + 26), SHORT.get(k, k), font=F(10), fill=(210, 210, 210))
            lx += 96
        # 坐标轴
        d.rectangle([px0, py0, px1, py1], outline=(90, 90, 90))
        # y=0 线
        d.line([px0, Y(0), px1, Y(0)], fill=(255, 170, 60), width=1)
        d.text((px0 - 34, Y(0) - 6), "0", font=F(10), fill=(255, 170, 60))
        d.text((px0 - 38, py0 - 4), "%+.2f" % yhi, font=F(9), fill=(150, 150, 150))
        d.text((px0 - 38, py1 - 10), "%+.2f" % ylo, font=F(9), fill=(150, 150, 150))
        # x 刻度
        for xt in range(0, T, 20):
            d.line([X(xt), py1, X(xt), py1 + 4], fill=(130, 130, 130))
            d.text((X(xt) - 8, py1 + 5), str(xt), font=F(9), fill=(150, 150, 150))
        # 曲线（只画有限部分；含负值区域浅红）
        for k in ids:
            col = COLORS.get(k, (255, 255, 255))
            pts = []
            for i in range(T):
                v = rho[k][i]
                if np.isfinite(v):
                    pts.append((X(i), Y(v)))
                else:
                    if len(pts) > 1:
                        d.line(pts, fill=col, width=2)
                    pts = []
            if len(pts) > 1:
                d.line(pts, fill=col, width=2)
            elif len(pts) == 1:
                x, y = pts[0]
                d.ellipse([x - 2, y - 2, x + 2, y + 2], fill=col)
        # 当前时刻竖线 + 圆点
        d.line([X(t), py0, X(t), py1], fill=(255, 255, 255), width=1)
        for k in ids:
            v = rho[k][t]
            if np.isfinite(v):
                x, y = X(t), Y(v)
                d.ellipse([x - 4, y - 4, x + 4, y + 4], fill=COLORS.get(k, (255, 255, 255)))
        w.append_data(np.asarray(can))
    w.close()


def main():
    p = argparse.ArgumentParser("鲁棒度曲线 + 标注视频")
    p.add_argument("--traj", required=True)
    p.add_argument("--rules", default=os.path.join(HERE, "rules_libero.json"))
    p.add_argument("--out_dir", default=os.path.join(HERE, "robust_viz"))
    p.add_argument("--fps", type=int, default=10)
    args = p.parse_args()

    npz = np.load(args.traj, allow_pickle=True)
    rules = E.load_rules(args.rules)
    res, roles, sig = E.evaluate(npz, rules)
    meta = {r["id"]: r for r in rules["rules"]}
    T = len(npz["frames"])
    tag = os.path.splitext(os.path.basename(args.traj))[0]
    os.makedirs(args.out_dir, exist_ok=True)
    png = os.path.join(args.out_dir, "curves_%s.png" % tag)
    mp4 = os.path.join(args.out_dir, "robust_%s.mp4" % tag)
    draw_curves_png(res, meta, png, tag, T)
    make_video(npz, res, meta, mp4, tag, fps=args.fps)
    print("曲线:", png)
    print("视频:", mp4, "(%d 帧)" % T)
    for k in res:
        r = res[k]["rho"]
        print("  %s %-14s rho(0)=%+.3f  min=%+.3f  违规帧=%d/%d  %s" % (
            k, meta[k]["name"], r[0], np.min(r[np.isfinite(r)]),
            int((r < 0).sum()), T, "满足" if res[k]["satisfied"] else "违反"))


if __name__ == "__main__":
    main()
