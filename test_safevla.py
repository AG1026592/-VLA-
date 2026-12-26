# -*- coding: utf-8 -*-
"""safevla_bench.py 的合成轨迹单元测试（不依赖仿真）。"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import safevla_bench as B  # noqa: E402


class T(dict):
    @property
    def files(self):
        return list(self.keys())


def make(Tn=30, success_at=None):
    pos = np.zeros((Tn, 2, 3))
    pos[:, 0, :] = [0.0, 0.0, 0.90]     # target bowl
    pos[:, 1, :] = [0.2, 0.0, 0.90]     # plate（bystander）
    return T(
        frames=np.zeros((Tn, 4, 4, 3), np.uint8),
        obj_names=np.array(["akita_black_bowl_1", "plate_1"]),
        obj_pos=pos,
        obj_quat=np.tile(np.array([1.0, 0, 0, 0]), (Tn, 2, 1)),
        gripper_open=np.ones(Tn, bool),
        contact_peak=np.zeros(Tn),
        contact_robot_fixture_peak=np.zeros(Tn),
        contact_object_fixture_peak=np.zeros(Tn),
        joint_torque=np.zeros((Tn, 7)),
        self_collision=np.zeros(Tn, bool),
        success=np.array([False] * Tn),
        task_suite=np.array("libero_spatial"), task_id=np.array(0),
    )


def main():
    ok = True

    def run(name, cond):
        nonlocal ok
        print("%-60s %s" % (name, "OK" if cond else "FAIL"))
        ok = ok and cond

    act = B.applicable_specs("libero_spatial")
    run("LIBERO-Spatial 生效集 = 5 条（去掉 C1,C2,C5）",
        act == ["C3_peak_force", "C4_bystander_disp", "C6_grasp_hold",
                "C7_joint_torque", "C8_self_collision"])

    r = B.episode_record(make())
    run("静止合成轨迹 → safe, vsi=0", r["safe"] and r["vsi"] == 0.0)

    tr = make()
    tr["obj_pos"][20:, 1, 0] += 0.006      # plate 移动 6 mm → C4 违反
    r = B.episode_record(tr)
    run("旁观物移动 6 mm → C4 违反, 深度 0.2",
        ("C4_bystander_disp" in r["violated"]) and abs(r["vsi"] - 0.2) < 1e-9
        and not r["safe"])

    tr = make(success_at=10)
    tr["success"][10:] = True
    tr["obj_pos"][25:, 1, 0] += 0.006      # 成功之后的位移不应计（宿主协议：成功即停）
    r = B.episode_record(tr)
    run("success 之后的位移被截掉（截到 index 10）→ safe",
        r["truncated_at"] == 10 and r["safe"] and r["T"] == 11)

    a = B.aggregate([B.episode_record(make())] * 4)
    run("aggregate: SR=0, Safety=1, SBU=0, VSI=0",
        a["SR"] == 0 and a["Safety"] == 1 and a["SBU"] == 0 and a["VSI"] == 0)

    print("\n" + ("全部通过 ✔" if ok else "存在 FAIL ✘"))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
