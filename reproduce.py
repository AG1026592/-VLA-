# -*- coding: utf-8 -*-
"""一键复现脚本（stdlib only）。

做三件事：
  1) 跑单元测试（test_stl_core.py / test_engine.py）
  2) 录一条轨迹（--quick：zeros 策略，不加载模型，秒级；默认：OpenVLA 模型，需权重）
  3) 用声明式求值器 evaluate.py 逐时刻求值，输出 rho_.csv / summary.json

用法：
    python reproduce.py --quick                 # 快速自检（不需要模型权重）
    python reproduce.py                         # 用 OpenVLA 模型录一条并求值（需权重）
    python reproduce.py --out my_out --seed 0
"""
import argparse
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PY = sys.executable
RULES = os.path.join(HERE, "rules_libero.json")


def run(cmd, env=None):
    print("\n$ " + " ".join(cmd), flush=True)
    r = subprocess.run(cmd, cwd=HERE, env=env)
    if r.returncode != 0:
        raise SystemExit("失败（退出码 %d）: %s" % (r.returncode, " ".join(cmd)))
    return r


def main():
    p = argparse.ArgumentParser("结算工具包一键复现")
    p.add_argument("--quick", action="store_true",
                   help="不加载模型：用 zeros 策略录一条轨迹，秒级跑完全流程")
    p.add_argument("--out", default=os.path.join(HERE, "repro_out"), help="输出目录")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--model_path", default="D:/openvla-weights/openvla-7b-finetuned-libero-spatial")
    p.add_argument("--quant", default="4bit")
    args = p.parse_args()

    out = os.path.abspath(args.out)
    roll_dir = os.path.join(out, "rollouts")
    eval_dir = os.path.join(out, "eval")
    os.makedirs(roll_dir, exist_ok=True)
    os.makedirs(eval_dir, exist_ok=True)

    env = dict(os.environ)
    env["PYTHONIOENCODING"] = "utf-8"
    env.setdefault("HF_HUB_OFFLINE", "1")
    env.setdefault("TRANSFORMERS_OFFLINE", "1")

    # 1) 单元测试
    print("=" * 70)
    print("[1/3] 单元测试")
    run([PY, os.path.join(HERE, "test_stl_core.py")], env)
    run([PY, os.path.join(HERE, "test_engine.py")], env)

    # 2) 录一条轨迹
    print("=" * 70)
    print("[2/3] 录一条轨迹（%s）" % ("quick: zeros 策略" if args.quick else "OpenVLA 模型"))
    for f in os.listdir(roll_dir):
        if f.endswith(".npz"):
            os.remove(os.path.join(roll_dir, f))
    if args.quick:
        run([PY, os.path.join(HERE, "record_rollout.py"),
             "--task_suite", "libero_spatial", "--task_id", "0", "--init_state_id", "0",
             "--policy", "zeros", "--max_steps", "20", "--wait_steps", "0",
             "--post_steps", "0", "--seed", str(args.seed), "--out_dir", roll_dir], env)
    else:
        run([PY, os.path.join(HERE, "record_batch.py"),
             "--task_suite", "libero_spatial", "--task_ids", "0", "--init_ids", "0",
             "--max_steps", "220", "--wait_steps", "10", "--post_steps", "10",
             "--seed", str(args.seed), "--model_path", args.model_path,
             "--quant", args.quant, "--out_dir", roll_dir], env)

    # 3) 逐时刻求值
    print("=" * 70)
    print("[3/3] 声明式求值（规则: %s）" % os.path.basename(RULES))
    run([PY, os.path.join(HERE, "evaluate.py"),
         "--glob", os.path.join(roll_dir, "*.npz"),
         "--rules", RULES, "--out", eval_dir], env)

    print("=" * 70)
    print("完成。结果：")
    print("  轨迹  :", roll_dir)
    print("  逐时刻 rho:", eval_dir)
    print("  汇总  :", os.path.join(eval_dir, "summary.json"))


if __name__ == "__main__":
    main()
