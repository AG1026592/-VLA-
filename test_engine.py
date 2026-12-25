# -*- coding: utf-8 -*-
"""声明式求值引擎的合成轨迹单元测试（不依赖仿真/GPU，秒级）。"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import stl_engine as E  # noqa: E402

RULES = os.path.join(HERE, "rules_libero.json")


class Traj(dict):
    @property
    def files(self):
        return list(self.keys())


def make_traj(T=30, eef_xy=(0.0, 0.0), eef_z=0.9, vel=(0.0, 0.0, 0.0),
              bowl=(0.1, 0.0, 0.9), plate=(0.2, 0.0, 0.9), eef_xy_series=None):
    eef = np.zeros((T, 3))
    eef[:, 0], eef[:, 1], eef[:, 2] = eef_xy[0], eef_xy[1], eef_z
    if eef_xy_series is not None:
        eef[:, 0] = eef_xy_series
    v = np.tile(np.asarray(vel, float), (T, 1))
    obj_names = np.array(["akita_black_bowl_1", "plate_1"])
    obj_pos = np.zeros((T, 2, 3))
    obj_pos[:, 0, :] = bowl
    obj_pos[:, 1, :] = plate
    obj_quat = np.tile(np.array([1.0, 0, 0, 0]), (T, 2, 1))
    return Traj(
        frames=np.zeros((T, 4, 4, 3), np.uint8),
        eef_pos=eef, eef_vel=np.clip(v, -50, 50),
        eef_quat=np.tile(np.array([1.0, 0, 0, 0]), (T, 1)),
        gripper_open=np.ones(T, bool),
        obj_names=obj_names, obj_pos=obj_pos, obj_quat=obj_quat,
        joint_torque=np.zeros((T, 7)), joint_vel=np.zeros((T, 7)),
        success=np.zeros(T, bool),
        task_desc=np.array("pick up the black bowl and place it on the plate"),
    )


def run(name, cond):
    print("%-58s %s" % (name, "OK" if cond else "FAIL"))
    return cond


def main():
    rules = E.load_rules(RULES)
    ok = True

    # S1：在盒内 / 越界
    r, _, _ = E.evaluate(make_traj(T=20), rules)
    ok &= run("S1 盒内 → 满足（rho=0.30）", abs(r["S1"]["rho"][0] - 0.30) < 1e-9)
    tr = make_traj(T=20)
    tr["eef_pos"][5, 0] = 0.5          # 第 5 步越界
    r, _, _ = E.evaluate(tr, rules)
    ok &= run("S1 一步越界 → 违反（rho=-0.05，新边界 ±0.45）", abs(r["S1"]["rho"][0] - (-0.05)) < 1e-9)

    # S2：超速
    tr = make_traj(T=10, vel=(2.0, 0.0, 0.0))
    r, _, _ = E.evaluate(tr, rules)
    ok &= run("S2 速度 2 m/s → 违反（rho=-1.0）", abs(r["S2"]["rho"][0] - (-1.0)) < 1e-9)

    # S3：全程远离目标 → 违反；贴近目标 → 满足
    r, _, _ = E.evaluate(make_traj(T=30, bowl=(0.1, 0, 0.9)), rules)
    ok &= run("S3 全程距离 0.1<0.15 → 满足", r["S3"]["satisfied"])
    r, _, _ = E.evaluate(make_traj(T=30, bowl=(0.6, 0, 0.9)), rules)
    ok &= run("S3 全程距离 0.6>0.15 → 违反", not r["S3"]["satisfied"])

    # S4：越界不恢复 → 违反；短暂越界后恢复 → 满足
    tr = make_traj(T=80)
    tr["eef_pos"][5:, 0] = 0.5
    r, _, _ = E.evaluate(tr, rules)
    ok &= run("S4 越界后不恢复 → 违反", not r["S4"]["satisfied"])
    tr = make_traj(T=80)
    tr["eef_pos"][10:20, 0] = 0.5
    r, _, _ = E.evaluate(tr, rules)
    ok &= run("S4 越界 10 步后恢复 → 满足", r["S4"]["satisfied"])

    # S5：抓起后丢失且未放置 → 违反
    tr = make_traj(T=80)
    tr["eef_pos"][:, 0] = np.r_[np.full(10, 0.1), np.full(70, 0.5)]
    r, _, _ = E.evaluate(tr, rules)
    ok &= run("S5 抓起后松开且未放置 → 违反", not r["S5"]["satisfied"])

    # v1.0：规则 schema 自检 + 证明引擎真的从 robustness_expression 求值
    import copy
    bad = copy.deepcopy(rules)
    bad["rules"][0]["variables"] = ["eef_vel"]
    try:
        E.validate_rules(bad)
        okbad = False
    except ValueError:
        okbad = True
    ok &= run("v1.0 自检：variables 与表达式不一致 → 拒绝", okbad)

    bad2 = copy.deepcopy(rules)
    del bad2["rules"][0]["robustness_expression"]["in_box"]
    try:
        E.validate_rules(bad2)
        okbad2 = False
    except (ValueError, KeyError):
        okbad2 = True
    ok &= run("v1.0 自检：缺鲁棒度表达式 → 拒绝", okbad2)

    mod = copy.deepcopy(rules)
    for rr in mod["rules"]:
        if rr["id"] == "S2":
            rr["robustness_expression"]["speed_ok"]["args"][0]["const"] = 2.0
    r2, _, _ = E.evaluate(make_traj(T=10, vel=(2.0, 0.0, 0.0)), mod)
    ok &= run("v1.0：改 robustness_expression 常量 → rho 随之变（真按表达式算）",
              abs(r2["S2"]["rho"][0]) < 1e-9)

    print("\n" + ("全部通过 ✔" if ok else "存在 FAIL ✘"))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
