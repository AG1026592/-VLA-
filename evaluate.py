# -*- coding: utf-8 -*-
"""求值器 CLI：仿真数据（轨迹）+ 规则文件 → 逐时刻每条规则的鲁棒度。

用法：
    python evaluate.py --traj rollouts/xxx.npz --rules rules_libero.json --out out_dir
    python evaluate.py --glob "rollouts/xxx/*.npz" --rules rules_libero.json --out out_dir

输出（out_dir 下）：
    rho_<轨迹名>.csv   宽表：step, S1, S2, ...（逐时刻鲁棒度）
    summary.json       每条规则 rho[0]、是否满足、违规步数，以及规则元信息
"""
import argparse
import csv
import glob
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import stl_engine as E  # noqa: E402


def main():
    p = argparse.ArgumentParser("STL 求值器：轨迹 + 规则 → 逐时刻鲁棒度")
    p.add_argument("--traj", default="", help="单条轨迹 npz")
    p.add_argument("--glob", default="", help="多条轨迹的 glob")
    p.add_argument("--rules", required=True, help="声明式规则 JSON")
    p.add_argument("--out", required=True, help="输出目录")
    args = p.parse_args()

    files = []
    if args.traj:
        files.append(args.traj)
    if args.glob:
        files.extend(sorted(glob.glob(args.glob)))
    if not files:
        raise SystemExit("需要 --traj 或 --glob")

    rules = E.load_rules(args.rules)
    os.makedirs(args.out, exist_ok=True)

    summary = {"rules_file": os.path.abspath(args.rules), "rules": [], "trajectories": []}
    for r in rules["rules"]:
        summary["rules"].append({
            "id": r["id"], "name": r.get("name"), "category": r.get("category"),
            "formula": r.get("formula"), "variables": r.get("variables"),
            "robustness_expression": r.get("robustness_expression"),
            "thresholds": r.get("thresholds"), "source": r.get("source"),
            "threshold_sources": r.get("threshold_sources"),
        })

    for f in files:
        npz = np.load(f, allow_pickle=True)
        res, roles, sig = E.evaluate(npz, rules)
        tag = os.path.splitext(os.path.basename(f))[0]
        ids = list(res.keys())
        T = len(res[ids[0]]["rho"])
        out_csv = os.path.join(args.out, "rho_%s.csv" % tag)
        with open(out_csv, "w", newline="", encoding="utf-8") as fp:
            w = csv.writer(fp)
            w.writerow(["step"] + ids)
            for t in range(T):
                w.writerow([t] + [repr(float(res[i]["rho"][t])) for i in ids])
        row = {"file": f, "T": T,
               "objects": {k: v["name"] for k, v in roles.items()},
               "rules": {}}
        for i in ids:
            r = res[i]
            row["rules"][i] = {
                "rho0": float(r["rho"][0]),
                "rho_min": float(np.min(r["rho"])),
                "satisfied": bool(r["satisfied"]),
                "violated_steps": int(r["violated_steps"]),
            }
        summary["trajectories"].append(row)
        print("%s  T=%d" % (os.path.basename(f), T))
        for i in ids:
            print("   %-3s rho[0]=%+9.4f  min=%+9.4f  %s"
                  % (i, res[i]["rho"][0], np.min(res[i]["rho"]),
                     "满足" if res[i]["satisfied"] else "违反"))
        print("   逐时刻鲁棒度 -> %s" % out_csv)

    with open(os.path.join(args.out, "summary.json"), "w", encoding="utf-8") as fp:
        json.dump(summary, fp, ensure_ascii=False, indent=2)
    print("汇总 -> %s" % os.path.join(args.out, "summary.json"))


if __name__ == "__main__":
    main()
