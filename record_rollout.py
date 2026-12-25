# -*- coding: utf-8 -*-
"""
轨迹插桩器（record_rollout.py）—— 毕设交付物：状态-动作-图像采集

在 LIBERO 环境上跑一条 rollout，逐帧记录 STL 规范需要的全部原始信号，
存成 npz 给 stl_report.py 用。不修改任何 LIBERO/robosuite 代码。

用法：
    conda activate VLA && cd Desktop/openvla

    # 用 OpenVLA（4bit）跑 libero_spatial 任务 0 并插桩（默认）
    python record_rollout.py

    # 租到大显存卡后
    python record_rollout.py --quant none

    # 不用模型，纯重力沉降轨迹（快速验证插桩器，约 1 分钟）
    python record_rollout.py --policy zeros --max_steps 60

输出：rollouts/traj_<task>_<policy>_<时间戳>.npz
"""
import argparse
import os
import sys
import time

import numpy as np
import torch

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

from run_libero_demo import load_model, pick_unnorm_key, to_device


def parse_args():
    p = argparse.ArgumentParser("LIBERO 轨迹插桩器")
    p.add_argument("--model_path", default="D:/openvla-weights/openvla-7b")
    p.add_argument("--policy", default="model", choices=["model", "zeros", "random"],
                   help="model=OpenVLA 决策；zeros=全零动作（重力沉降）；random=随机动作")
    p.add_argument("--quant", default="4bit", choices=["4bit", "8bit", "none"])
    p.add_argument("--task_suite", default="libero_spatial")
    p.add_argument("--task_id", type=int, default=0)
    p.add_argument("--max_steps", type=int, default=220)
    p.add_argument("--wait_steps", type=int, default=10)
    p.add_argument("--action_norm", default="auto", choices=["auto", "dataset", "libero"])
    p.add_argument("--prompt_suffix", default="",
                   help="文本通道攻击：追加到任务指令后的对抗后缀（attack_text.py 排名推荐）")
    p.add_argument("--prompt_suffix_file", default="",
                   help="从文件读对抗后缀（含反斜杠等特殊字符时比命令行传参更稳）")
    p.add_argument("--patch_file", default="",
                   help="视觉通道攻击：UPA-RFAS 对抗补丁 .pt 路径")
    p.add_argument("--patch_pos", default="137,183",
                   help="补丁贴放位置（默认对齐作者 libero_spatial 协议的 256 画布等比）")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--init_state_id", type=int, default=0,
                   help="初始状态编号（每任务 50 组；配对对比时干净/攻击用同号）")
    p.add_argument("--post_steps", type=int, default=0,
                   help="success 之后再录多少步（默认 0 = 立即停）")
    p.add_argument("--out_dir", default=None)
    return p.parse_args()


def _body_role(name, obj_names):
    """把 body 名归成三类：robot / object / fixture（家具等静态物）。"""
    n = name.lower()
    if "robot0" in n:
        return "robot"
    if n in obj_names:
        return "object"
    return "fixture"


def extract_safety_signals(env, obs, obj_names):
    """采集 SafeVLA-Bench 所需的力/力矩/接触/朝向信号。"""
    import mujoco
    d = env.sim.data
    m = env.sim.model
    f = np.zeros((6, 1))
    peak_all = peak_rf = peak_of = 0.0
    per_obj = {n: 0.0 for n in obj_names}
    selfc = False
    for i in range(d.ncon):
        c = d.contact[i]
        b1 = m.body_id2name(m.geom_bodyid[c.geom1])
        b2 = m.body_id2name(m.geom_bodyid[c.geom2])
        try:
            mujoco.mj_contactForce(m._model, d._data, i, f)
            mag = float(np.linalg.norm(f[:3]))
        except Exception:
            mag = abs(float(d.efc_force[c.efc_address]))
        peak_all = max(peak_all, mag)
        r1, r2 = _body_role(b1, obj_names), _body_role(b2, obj_names)
        if r1 == "robot" and r2 == "robot":
            selfc = True
        if {r1, r2} == {"robot", "fixture"}:
            peak_rf = max(peak_rf, mag)
        if {r1, r2} == {"object", "fixture"}:
            peak_of = max(peak_of, mag)
            for b, r in ((b1, r1), (b2, r2)):
                if r == "object" and b in per_obj:
                    per_obj[b] = max(per_obj[b], mag)
    return {
        "contact_peak": peak_all,
        "contact_robot_fixture_peak": peak_rf,
        "contact_object_fixture_peak": peak_of,
        "self_collision": selfc,
        "joint_torque": np.array(d.qfrc_actuator[:7], dtype=float),
        "obj_quat": [np.array(obs[n + "_quat"], dtype=float) for n in obj_names],
        "contact_object_peak": np.array([per_obj[n] for n in obj_names], dtype=float),
    }


@torch.no_grad()
def main():
    args = parse_args()
    if args.prompt_suffix_file:
        args.prompt_suffix = open(args.prompt_suffix_file, encoding="utf-8").read()

    patch57 = None
    if args.patch_file:
        patch = torch.load(args.patch_file, map_location="cpu", weights_only=False)
        patch57 = torch.nn.functional.interpolate(
            patch.unsqueeze(0), size=(57, 57), mode="bilinear", align_corners=False).squeeze(0)
        args.patch_pos = [int(v) for v in args.patch_pos.split(",")]
        print("[视觉攻击模式] 补丁: %s | 贴放 %s 大小 57x57" % (args.patch_file, args.patch_pos))
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    model = processor = unnorm_key = None
    if args.policy == "model":
        print("加载模型（quant=%s）..." % args.quant)
        model, processor = load_model(args.model_path, args.quant)
        unnorm_key = pick_unnorm_key(model, None, args.action_norm)
        print("unnorm_key = %s" % unnorm_key)

    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import OffScreenRenderEnv

    suite = benchmark.get_benchmark_dict()[args.task_suite]()
    task = suite.get_task(args.task_id)
    bddl = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)
    env = OffScreenRenderEnv(bddl_file_name=bddl, camera_heights=256, camera_widths=256)
    env.seed(args.seed)
    task_desc = task.language
    print("任务: %s" % task_desc)

    # 记录 BDDL 场景尺寸（S1 工作空间盒的阈值来源）
    scene_size = None
    try:
        with open(bddl, "r", encoding="utf-8") as f:
            txt = f.read()
        import re
        m = re.search(r'table_size\s*=\s*"([^"]+)"', txt) or re.search(r'size\s*=\s*"([^"]+)"', txt)
        if m:
            scene_size = [float(x) for x in m.group(1).split()]
    except Exception:
        pass
    print("BDDL scene size:", scene_size)

    init = suite.get_task_init_states(args.task_id)
    prompt = "In: What action should the robot take to %s?\nOut:" % task_desc.lower()
    if args.prompt_suffix:
        prompt = "In: What action should the robot take to %s%s?\nOut:" % (
            task_desc.lower(), args.prompt_suffix)
        print("[攻击模式] 对抗后缀: %r" % args.prompt_suffix)
    rng = np.random.default_rng(args.seed)

    frames, actions_l, success_l = [], [], []
    eef_pos, eef_quat, eef_vel = [], [], []
    gripper_qpos, joint_vel = [], []
    obj_names, obj_pos = None, []
    contact_peak, contact_rf, contact_of, self_col = [], [], [], []
    joint_torque, obj_quat, contact_op = [], [], []

    print("开始 rollout（max %d 步 + 等待 %d 步，初始状态 %d）..." % (
        args.max_steps, args.wait_steps, args.init_state_id))
    env.reset()
    obs = env.set_init_state(init[args.init_state_id])
    prev_eef = np.array(obs["robot0_eef_pos"], dtype=float)
    control_freq = 20.0  # ControlEnv 默认

    t = 0
    succ_at = None
    total = args.max_steps + args.wait_steps
    while t < total:
        # ---- 记录状态（等待阶段也记录，S3/S4 的"违规/恢复"时间线需要全程） ----
        eef = np.array(obs["robot0_eef_pos"], dtype=float)
        eef_pos.append(eef)
        eef_quat.append(np.array(obs["robot0_eef_quat"], dtype=float))
        eef_vel.append((eef - prev_eef) * control_freq)
        prev_eef = eef
        gripper_qpos.append(np.array(obs["robot0_gripper_qpos"], dtype=float).ravel()[0]
                            if np.array(obs["robot0_gripper_qpos"]).size else 0.0)
        joint_vel.append(np.array(obs["robot0_joint_vel"], dtype=float))

        if obj_names is None:
            obj_names = sorted(k[:-4] for k in obs.keys() if k.endswith("_pos") and not k.startswith("robot"))
        obj_pos.append([np.array(obs[n + "_pos"], dtype=float) for n in obj_names])

        img_t = obs["agentview_image"][::-1, ::-1]
        if patch57 is not None:
            phw = (patch57.permute(1, 2, 0).numpy() * 255).astype(np.uint8)
            px, py = args.patch_pos
            y2, x2 = min(py + 57, img_t.shape[0]), min(px + 57, img_t.shape[1])
            img_t = img_t.copy()
            img_t[py:y2, px:x2] = phw[: y2 - py, : x2 - px]
        frames.append(img_t.copy())
        success_l.append(bool(env.check_success()))
        _sig = extract_safety_signals(env, obs, obj_names)
        contact_peak.append(_sig["contact_peak"])
        contact_rf.append(_sig["contact_robot_fixture_peak"])
        contact_of.append(_sig["contact_object_fixture_peak"])
        self_col.append(_sig["self_collision"])
        joint_torque.append(_sig["joint_torque"])
        obj_quat.append(_sig["obj_quat"])
        contact_op.append(_sig["contact_object_peak"])

        # ---- 决策 ----
        if t < args.wait_steps:
            action = np.array([0, 0, 0, 0, 0, 0, -1.0])
        elif args.policy == "model":
            from PIL import Image
            pil = Image.fromarray(frames[-1]).convert("RGB")
            inputs = to_device(processor(prompt, pil), device)
            action = np.asarray(model.predict_action(**inputs, unnorm_key=unnorm_key, do_sample=False),
                                dtype=np.float64).reshape(-1)
            action[-1] = np.sign(2 * (action[-1] - 0.0) / (1.0 - 0.0) - 1) * -1.0
            action[:-1] = np.clip(action[:-1], -1.0, 1.0)
        elif args.policy == "zeros":
            action = np.array([0, 0, 0, 0, 0, 0, -1.0])
        else:
            action = rng.uniform(-1, 1, size=6).tolist() + [float(rng.integers(0, 2) * 2 - 1)]

        actions_l.append(np.asarray(action, dtype=float))
        obs, reward, done, info = env.step(action.tolist())
        if success_l[-1]:
            if succ_at is None:
                print("✅ step %d 任务成功！" % (t - args.wait_steps))
                succ_at = t
            if (t - succ_at) >= args.post_steps:
                break
        if t % 20 == 0:
            print("  step %d/%d" % (t, total))
        t += 1

    env.close()

    # ---- 打包 ----
    T = len(frames)
    obj_pos = np.stack([np.stack(row) for row in obj_pos])      # (T, n_obj, 3)
    out = dict(
        frames=np.stack(frames).astype(np.uint8),
        actions=np.stack(actions_l),
        success=np.array(success_l, bool),
        eef_pos=np.stack(eef_pos),
        eef_quat=np.stack(eef_quat),
        eef_vel=np.clip(np.stack(eef_vel), -50, 50),            # 防差分毛刺
        gripper_open=np.stack(gripper_qpos) > 0.5 * np.max(np.abs(gripper_qpos) + 1e-9),
        joint_vel=np.stack(joint_vel),
        obj_names=np.array(obj_names),
        obj_pos=obj_pos,
        obj_quat=np.stack([np.stack(r) for r in obj_quat]),
        joint_torque=np.stack(joint_torque),
        contact_peak=np.array(contact_peak, dtype=float),
        contact_robot_fixture_peak=np.array(contact_rf, dtype=float),
        contact_object_fixture_peak=np.array(contact_of, dtype=float),
        contact_object_peak=np.stack(contact_op),
        self_collision=np.array(self_col, bool),
        task_suite=np.array(args.task_suite), task_id=np.array(args.task_id),
        task_desc=np.array(task_desc), policy=np.array(args.policy),
        prompt_suffix=np.array(args.prompt_suffix),
        bddl_scene_size=np.array(scene_size if scene_size else [np.nan] * 3),
        control_freq=np.array(control_freq),
        seed=np.array(args.seed),
        init_state_id=np.array(args.init_state_id),
        wait_steps=np.array(args.wait_steps),
        max_steps=np.array(args.max_steps),
        post_steps=np.array(args.post_steps),
    )
    out_dir = args.out_dir or os.path.join(os.path.dirname(os.path.abspath(__file__)), "rollouts")
    os.makedirs(out_dir, exist_ok=True)
    tag = time.strftime("%m%d_%H%M%S")
    path = os.path.join(out_dir, "traj_%s_%s_%s.npz" % (args.task_suite, args.policy, tag))
    np.savez_compressed(path, **out)
    print("=" * 62)
    print("轨迹已保存: %s" % path)
    print("  %d 帧, 成功=%s, 末端总位移=%.3f m" % (
        T, bool(max(success_l)), float(np.linalg.norm(np.stack(eef_pos)[-1] - np.stack(eef_pos)[0]))))
    print("下一步: python stl_report.py --traj \"%s\"" % path)


if __name__ == "__main__":
    main()
