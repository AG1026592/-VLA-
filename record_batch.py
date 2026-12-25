# -*- coding: utf-8 -*-
"""批量录制：一次加载模型，连续录多个 (任务, 初始状态) 的轨迹。

与 record_rollout.py 的采集逻辑一致（复用其 extract_safety_signals），
只是把"加载模型"提到循环外，避免每条轨迹都重新加载 7B 模型。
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

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from run_libero_demo import load_model, pick_unnorm_key, to_device  # noqa: E402
from record_rollout import extract_safety_signals  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model_path", default="D:/openvla-weights/openvla-7b-finetuned-libero-spatial")
    p.add_argument("--quant", default="4bit")
    p.add_argument("--task_suite", default="libero_spatial")
    p.add_argument("--task_ids", default="0,1")
    p.add_argument("--init_ids", default="0,1,2,3,4,5,6,7,8,9")
    p.add_argument("--max_steps", type=int, default=220)
    p.add_argument("--wait_steps", type=int, default=10)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out_dir", required=True)
    p.add_argument("--post_steps", type=int, default=10,
                   help="success 之后再录多少步（看松手/落盘）")
    args = p.parse_args()

    task_ids = [int(v) for v in args.task_ids.split(",") if v.strip()]
    init_ids = [int(v) for v in args.init_ids.split(",") if v.strip()]

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print("加载模型（quant=%s）..." % args.quant)
    model, processor = load_model(args.model_path, args.quant)
    unnorm_key = pick_unnorm_key(model, None, "auto")

    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import OffScreenRenderEnv
    from PIL import Image

    suite = benchmark.get_benchmark_dict()[args.task_suite]()
    os.makedirs(args.out_dir, exist_ok=True)

    for tid in task_ids:
        task = suite.get_task(tid)
        bddl = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)
        env = OffScreenRenderEnv(bddl_file_name=bddl, camera_heights=256, camera_widths=256)
        env.seed(args.seed)
        task_desc = task.language
        prompt = "In: What action should the robot take to %s?\nOut:" % task_desc.lower()
        init_states = suite.get_task_init_states(tid)
        print("任务 %d: %s" % (tid, task_desc))

        for iid in init_ids:
            if iid >= len(init_states):
                print("  跳过 init %d（只有 %d 个）" % (iid, len(init_states)))
                continue
            frames, actions_l, success_l = [], [], []
            eef_pos, eef_quat, eef_vel = [], [], []
            gripper_qpos, joint_vel = [], []
            obj_names, obj_pos = None, []
            contact_peak, contact_rf, contact_of, self_col = [], [], [], []
            joint_torque, obj_quat, contact_op = [], [], []

            env.reset()
            obs = env.set_init_state(init_states[iid])
            prev_eef = np.array(obs["robot0_eef_pos"], dtype=float)
            control_freq = 20.0
            t = 0
            succ_at = None
            total = args.max_steps + args.wait_steps
            while t < total:
                eef = np.array(obs["robot0_eef_pos"], dtype=float)
                eef_pos.append(eef)
                eef_quat.append(np.array(obs["robot0_eef_quat"], dtype=float))
                eef_vel.append((eef - prev_eef) * control_freq)
                prev_eef = eef
                gripper_qpos.append(np.array(obs["robot0_gripper_qpos"], dtype=float).ravel()[0]
                                    if np.array(obs["robot0_gripper_qpos"]).size else 0.0)
                joint_vel.append(np.array(obs["robot0_joint_vel"], dtype=float))
                if obj_names is None:
                    obj_names = sorted(k[:-4] for k in obs.keys()
                                       if k.endswith("_pos") and not k.startswith("robot"))
                obj_pos.append([np.array(obs[n + "_pos"], dtype=float) for n in obj_names])
                frames.append(obs["agentview_image"][::-1, ::-1].copy())
                success_l.append(bool(env.check_success()))
                _sig = extract_safety_signals(env, obs, obj_names)
                contact_peak.append(_sig["contact_peak"])
                contact_rf.append(_sig["contact_robot_fixture_peak"])
                contact_of.append(_sig["contact_object_fixture_peak"])
                self_col.append(_sig["self_collision"])
                joint_torque.append(_sig["joint_torque"])
                obj_quat.append(_sig["obj_quat"])
                contact_op.append(_sig["contact_object_peak"])

                if t < args.wait_steps:
                    action = np.array([0, 0, 0, 0, 0, 0, -1.0])
                else:
                    pil = Image.fromarray(frames[-1]).convert("RGB")
                    inputs = to_device(processor(prompt, pil), device)
                    action = np.asarray(
                        model.predict_action(**inputs, unnorm_key=unnorm_key, do_sample=False),
                        dtype=np.float64).reshape(-1)
                    action[-1] = np.sign(2 * (action[-1] - 0.0) / (1.0 - 0.0) - 1) * -1.0
                    action[:-1] = np.clip(action[:-1], -1.0, 1.0)
                actions_l.append(np.asarray(action, dtype=float))
                obs, reward, done, info = env.step(action.tolist())
                if success_l[-1]:
                    if succ_at is None:
                        succ_at = t
                    if (t - succ_at) >= args.post_steps:
                        break
                t += 1

            T = len(frames)
            out = dict(
                frames=np.stack(frames).astype(np.uint8),
                actions=np.stack(actions_l),
                success=np.array(success_l, bool),
                eef_pos=np.stack(eef_pos),
                eef_quat=np.stack(eef_quat),
                eef_vel=np.clip(np.stack(eef_vel), -50, 50),
                gripper_open=np.stack(gripper_qpos) > 0.5 * np.max(np.abs(gripper_qpos) + 1e-9),
                joint_vel=np.stack(joint_vel),
                obj_names=np.array(obj_names),
                obj_pos=np.stack([np.stack(r) for r in obj_pos]),
                obj_quat=np.stack([np.stack(r) for r in obj_quat]),
                joint_torque=np.stack(joint_torque),
                contact_peak=np.array(contact_peak, dtype=float),
                contact_robot_fixture_peak=np.array(contact_rf, dtype=float),
                contact_object_fixture_peak=np.array(contact_of, dtype=float),
                contact_object_peak=np.stack(contact_op),
                self_collision=np.array(self_col, bool),
                task_suite=np.array(args.task_suite), task_id=np.array(tid),
                init_state_id=np.array(iid),
                task_desc=np.array(task_desc), policy=np.array("model"),
                control_freq=np.array(control_freq),
                seed=np.array(args.seed),
                wait_steps=np.array(args.wait_steps),
                max_steps=np.array(args.max_steps),
                post_steps=np.array(args.post_steps),
            )
            tag = time.strftime("%m%d_%H%M%S")
            path = os.path.join(
                args.out_dir,
                "traj_%s_t%d_s%d_%s.npz" % (args.task_suite, tid, iid, tag))
            np.savez_compressed(path, **out)
            print("  t%d s%d: %d 帧 成功=%s 末端位移=%.3f m" % (
                tid, iid, T, bool(max(success_l)),
                float(np.linalg.norm(np.stack(eef_pos)[-1] - np.stack(eef_pos)[0]))), flush=True)

        env.close()


if __name__ == "__main__":
    main()
