# -*- coding: utf-8 -*-
"""
OpenVLA 在 LIBERO 仿真里跑一个任务（带诊断，自动保存视频）

用法：
    conda activate VLA
    cd Desktop/openvla

    # 1) 先体检：只跑几步，打印原始动作 token / 动作向量 / 末端位移
    python run_libero_demo.py --probe 8

    # 2) 正常跑一个任务
    python run_libero_demo.py

    # 3) 显存够（>=16GB）时用 bf16 全精度，效果最好
    python run_libero_demo.py --quant none

相对旧版改了什么（都是为了定位/修「机械臂不动」）：
  1. 图像预处理默认改成官方评测口径（原始 256x256，只做 180 度翻转，
     缩放交给 processor 的 bicubic）。旧的 tf JPEG 往返 + lanczos 是训练期
     的数据增强，评测时用会引入压缩噪声。要复现旧行为用 --image tf。
  2. 输入张量只把浮点（pixel_values）转 bf16，input_ids/attention_mask 保持
     int64，避免隐式类型问题。
  3. 量化可配：--quant 4bit/8bit/none，并显式指定 nf4 + double-quant +
     bf16 计算；把 lm_head / vision_backbone / projector 排除在量化之外，
     因为动作是「靠 lm_head 的 logits 选动作 token」解码的，head 被量化会
     直接让动作整体贴 0。
  4. 每一步打印动作向量、模长、末端位置、success，并把动作存 CSV；
     全零/重复 token 会直接告警，不再「看不出发生了什么」。
  5. 视频参数加 yuv420p + faststart，帧率可调，播放器不会只认 2 秒。
"""
import argparse
import csv
import math
import os
import sys

# 远程代码文件已在本地，强制离线加载：避免每次启动去连 huggingface.co
# （国内网络连不上时会重试 5 次卡 1-2 分钟，甚至拖垮加载）
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import numpy as np
import torch
from PIL import Image

try:  # Windows 控制台偶尔不是 utf-8，避免中文/emoji 报 UnicodeEncodeError
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass


# ---------------------------------------------------------------- 参数
def parse_args():
    p = argparse.ArgumentParser("OpenVLA x LIBERO demo")
    p.add_argument("--model_path", default="D:/openvla-weights/openvla-7b")
    p.add_argument("--task_suite", default="libero_spatial",
                   choices=["libero_spatial", "libero_object", "libero_goal", "libero_10"])
    p.add_argument("--task_id", type=int, default=0)
    p.add_argument("--init_state_id", type=int, default=0)
    p.add_argument("--unnorm_key", default=None,
                   help="默认自动选：有 libero_* 统计就用它，否则 bridge_orig")
    p.add_argument("--action_norm", default="auto", choices=["auto", "dataset", "libero"],
                   help="动作反归一化口径：auto=优先 libero_*，没有则用 LIBERO 恒等统计；"
                        "dataset=用 checkpoint 自带统计（如 bridge_orig）；libero=强制恒等")
    p.add_argument("--action_scale", type=float, default=1.0,
                   help="前 6 维动作增益（恒等统计下 1.0 已对应 OSC ±5cm/步；"
                        "动作过大导致抖动可试 0.3~0.5）")
    p.add_argument("--max_steps", type=int, default=None,
                   help="留空则按套件默认（spatial 220 / object 280 / goal 300 / 10 520）")
    p.add_argument("--wait_steps", type=int, default=10)
    p.add_argument("--quant", default="4bit", choices=["4bit", "8bit", "none"],
                   help="4bit 适配 8GB，none = bf16 全精度需 >=16GB")
    p.add_argument("--image", default="raw", choices=["raw", "tf"],
                   help="raw=官方评测口径；tf=训练期 JPEG+lanczos 增强")
    p.add_argument("--fps", type=int, default=30)
    p.add_argument("--out_dir", default=None)
    p.add_argument("--record_wait", action="store_true", help="把等待阶段的帧也录进视频")
    p.add_argument("--probe", type=int, default=0,
                   help="只跑 N 步并打印每一步的原始 token / 动作 / 末端位移，不写视频")
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


PACKAGE_MAX_STEPS = {
    "libero_spatial": 220,
    "libero_object": 280,
    "libero_goal": 300,
    "libero_10": 520,
}


def log(msg=""):
    print(msg, flush=True)


# ---------------------------------------------------------------- 图像
def make_image_fn(kind):
    """返回 obs -> uint8 HWC RGB 的预处理函数。"""
    if kind == "tf":
        import tensorflow as tf

        def resize_image(img, size):
            img = tf.image.encode_jpeg(img)
            img = tf.io.decode_image(img, expand_animations=False, dtype=tf.uint8)
            img = tf.image.resize(img, size, method="lanczos3", antialias=True)
            img = tf.cast(tf.clip_by_value(tf.round(img), 0, 255), tf.uint8)
            return img.numpy()

        def fn(obs):
            img = obs["agentview_image"]
            img = img[::-1, ::-1]
            return resize_image(img, (224, 224))

        return fn

    def fn(obs):
        # 官方 LIBERO 评测口径：只做 180 度旋转，缩放/归一化交给 processor
        return obs["agentview_image"][::-1, ::-1]

    return fn


# ---------------------------------------------------------------- 模型
def load_model(model_path, quant):
    from transformers import AutoModelForVision2Seq, AutoProcessor

    kwargs = dict(torch_dtype=torch.bfloat16, trust_remote_code=True, low_cpu_mem_usage=True)

    if quant == "4bit":
        from transformers import BitsAndBytesConfig
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
            # 动作 token 靠 lm_head 的 logits 选，head/视觉塔别量化
            llm_int8_skip_modules=["lm_head", "vision_backbone", "projector"],
        )
    elif quant == "8bit":
        from transformers import BitsAndBytesConfig
        kwargs["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)

    model = AutoModelForVision2Seq.from_pretrained(model_path, **kwargs)
    try:
        model = model.to("cuda:0")
    except Exception as e:  # 4bit 已在 cuda 上时不需要
        log("  (model.to(cuda) 跳过: %s)" % type(e).__name__)
    model.eval()
    processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=True)
    return model, processor


def pick_unnorm_key(model, requested, action_norm="auto"):
    """决定用哪套动作反归一化统计。

    LIBERO 的 demo 动作本身就是归一化到 [-1,1] 的 OSC 增量，所以正确的反归一化
    就是「恒等映射」（官方 libero 微调权重里 q01/q99 恰为 ±1）。而 bridge_orig
    是 Bridge(WidowX) 的米制统计（q99≈±0.03m），套到 LIBERO 上会把动作压小 30 倍，
    表现就是「模型一直在给指令、机械臂却几乎不动」。
    """
    keys = list(model.norm_stats.keys())

    if action_norm == "libero":
        return inject_libero_stats(model)

    if requested:
        assert requested in keys, "unnorm_key=%r 不存在；可选: %s" % (requested, keys)
        return requested

    libero = [k for k in keys if k.startswith("libero")]
    if libero:
        return libero[0]

    log("[!] 这个 checkpoint 的 norm_stats 里没有 libero_* 统计，说明是通用预训练版"
        "（不是 LIBERO 微调版）。")
    if action_norm == "dataset":
        log("    按 --action_norm dataset 使用 bridge_orig 的原始统计（动作会偏小）。")
        return "bridge_orig" if "bridge_orig" in keys else keys[0]
    log("    改用 LIBERO 口径的恒等反归一化（动作尺度才对得上），任务成功率仍取决于权重。")
    return inject_libero_stats(model)


def inject_libero_stats(model):
    """给模型挂一份 LIBERO 口径的 norm_stats：xyz/rpy 恒等，gripper 不做反归一化。"""
    key = "libero_identity"
    model.norm_stats[key] = {
        "action": {
            "q01": [-1.0] * 6 + [0.0],
            "q99": [1.0] * 6 + [1.0],
            "mask": [True] * 6 + [False],
        }
    }
    return key


def to_device(inputs, device):
    """只把浮点搬到 bf16，整型保持原 dtype。"""
    out = {}
    for k, v in inputs.items():
        if torch.is_tensor(v):
            out[k] = v.to(device, dtype=torch.bfloat16) if v.is_floating_point() else v.to(device)
        else:
            out[k] = v
    return out


@torch.no_grad()
def predict(model, processor, prompt, pil_img, device, unnorm_key, want_tokens=False):
    inputs = to_device(processor(prompt, pil_img), device)
    if not want_tokens:
        action = np.asarray(model.predict_action(**inputs, unnorm_key=unnorm_key, do_sample=False))
        return action, None

    # probe 模式：自己走一遍 generate，好看到原始 token id
    input_ids = inputs["input_ids"]
    if not torch.all(input_ids[:, -1] == 29871):
        input_ids = torch.cat(
            (input_ids, torch.tensor([[29871]], dtype=torch.long, device=input_ids.device)), dim=1
        )
    dim = model.get_action_dim(unnorm_key)
    gen_ids = model.generate(
        input_ids,
        max_new_tokens=dim,
        attention_mask=torch.ones_like(input_ids),
        pixel_values=inputs["pixel_values"],
        do_sample=False,
    )
    action = np.asarray(model.predict_action(**inputs, unnorm_key=unnorm_key, do_sample=False))
    return action, gen_ids[0, -dim:].cpu().tolist()


# ---------------------------------------------------------------- 主流程
def main():
    args = parse_args()

    if args.quant == "none" and torch.cuda.is_available():
        total = torch.cuda.get_device_properties(0).total_memory / 1e9
        if total < 15.0:
            log("[!] 当前显存 %.1fGB，bf16 全精度 7B 约需 16GB+，大概率 OOM。" % total)
            log("    改用 --quant 8bit 或换大显存卡。")
            sys.exit(2)

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    log("加载模型（quant=%s, image=%s）..." % (args.quant, args.image))
    model, processor = load_model(args.model_path, args.quant)
    if torch.cuda.is_available():
        log("模型加载完成，显存占用 %.2f GB" % (torch.cuda.memory_allocated() / 1e9))

    unnorm_key = pick_unnorm_key(model, args.unnorm_key, args.action_norm)
    log("unnorm_key = %s" % unnorm_key)

    # ---- 环境 ----
    import libero  # noqa: F401  (确保 TF/mujoco 路径就绪前不被提前 import)
    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import OffScreenRenderEnv

    task_suite = benchmark.get_benchmark_dict()[args.task_suite]()
    task = task_suite.get_task(args.task_id)
    task_bddl_file = os.path.join(
        get_libero_path("bddl_files"), task.problem_folder, task.bddl_file
    )
    env = OffScreenRenderEnv(bddl_file_name=task_bddl_file,
                             camera_heights=256, camera_widths=256)
    env.seed(args.seed)
    task_description = task.language
    log("任务: %s" % task_description)

    init_states = task_suite.get_task_init_states(args.task_id)
    max_steps = args.max_steps or PACKAGE_MAX_STEPS[args.task_suite]
    image_fn = make_image_fn(args.image)

    out_dir = args.out_dir or os.path.join(os.path.dirname(os.path.abspath(__file__)), "rollouts")
    os.makedirs(out_dir, exist_ok=True)
    action_csv = None
    if args.probe == 0:
        action_csv = open(os.path.join(out_dir, "actions.csv"), "w", newline="", encoding="utf-8")
        csv.writer(action_csv).writerow(
            ["step", "a0", "a1", "a2", "a3", "a4", "a5", "gripper", "norm", "eef_x", "eef_y", "eef_z", "success"]
        )

    replay_images = []
    actions_log = []
    eef_log = []
    success = False
    degenerate = 0
    first_eef = None

    log("开始执行（总步数 %d，其中等待 %d 步）..." % (max_steps, args.wait_steps))
    try:
        env.reset()
        obs = env.set_init_state(init_states[args.init_state_id])
        prompt = "In: What action should the robot take to %s?\nOut:" % task_description.lower()

        t = 0
        while t < max_steps + args.wait_steps:
            if t < args.wait_steps:
                obs, _, _, _ = env.step([0, 0, 0, 0, 0, 0, -1])
                if args.record_wait and args.probe == 0:
                    replay_images.append(image_fn(obs))
                t += 1
                continue

            img = image_fn(obs)
            replay_images.append(img)
            pil_img = Image.fromarray(img).convert("RGB")

            action, tokens = predict(model, processor, prompt, pil_img, device,
                                     unnorm_key, want_tokens=args.probe > 0)
            action = np.array(action, dtype=np.float64).reshape(-1)
            if args.action_scale != 1.0:
                action[:6] *= args.action_scale

            # gripper: [0,1] -> [-1,1] 二值化并翻转符号（与官方 LIBERO 评测一致）
            action[-1] = 2 * (action[-1] - 0.0) / (1.0 - 0.0) - 1
            action[-1] = np.sign(action[-1]) * -1.0
            action[:-1] = np.clip(action[:-1], -1.0, 1.0)

            eef = obs.get("robot0_eef_pos")
            eef = np.asarray(eef, dtype=float) if eef is not None else np.full(3, np.nan)
            if first_eef is None:
                first_eef = eef
            actions_log.append(action.copy())
            eef_log.append(eef)

            if args.probe > 0:
                log("step %3d  tokens=%s" % (t - args.wait_steps, tokens))
                log("          action=%s  |a_xyz|=%.4f" % (
                    np.array2string(action[:6], precision=4, suppress_small=False),
                    float(np.linalg.norm(action[:3]))))
                log("          eef=%s" % np.array2string(eef, precision=4))
            elif t % 20 == 0:
                log("step %3d  action=%s |a_xyz|=%.4f success=%s" % (
                    t - args.wait_steps,
                    np.array2string(action[:6], precision=3),
                    float(np.linalg.norm(action[:3])),
                    env.check_success()))

            if np.linalg.norm(action[:6]) < 1e-3:
                degenerate += 1
            if action_csv is not None:
                csv.writer(action_csv).writerow(
                    [t - args.wait_steps, *["%.5f" % v for v in action], "%.5f" % np.linalg.norm(action[:3]),
                     *["%.4f" % v for v in eef], int(env.check_success())])

            obs, reward, done, info = env.step(action.tolist())
            success = bool(env.check_success())
            if success:
                log("✅ step %d 任务成功！" % (t - args.wait_steps))
            if done and (success or args.probe == 0):
                if args.probe == 0 and not success:
                    log("⚠️ done=True 但未判定成功（可能是 horizon 到顶）")
                break
            if args.probe > 0 and (t - args.wait_steps + 1) >= args.probe:
                break
            t += 1

        # ---- 汇总 ----
        log("=" * 62)
        if actions_log:
            A = np.stack(actions_log)
            log("动作统计：两两平均 |a_xyz| = %.4f，最大 %.4f" % (
                float(np.linalg.norm(A[:, :3], axis=1).mean()),
                float(np.linalg.norm(A[:, :3], axis=1).max())))
            log("  各维均值 = %s" % np.array2string(A.mean(0), precision=4))
            log("  各维标准差 = %s" % np.array2string(A.std(0), precision=4))
            if degenerate:
                log("  [!] 有 %d/%d 步动作近似全 0 —— 模型在退化输出（量化或权重不匹配常见）"
                    % (degenerate, len(actions_log)))
        if first_eef is not None and eef_log:
            moved = np.linalg.norm(np.asarray(eef_log[-1]) - np.asarray(first_eef))
            log("末端总位移 = %.4f m（<0.02m 基本就是没动）" % moved)
        log("成功 = %s" % success)

        if args.probe > 0:
            return

        # ---- 保存视频 ----
        import imageio
        video_path = os.path.join(out_dir, "demo.mp4")
        writer = imageio.get_writer(
            video_path, fps=args.fps, codec="libx264", quality=8,
            output_params=["-pix_fmt", "yuv420p", "-movflags", "+faststart"],
        )
        for f in replay_images:
            writer.append_data(f)
        writer.close()
        log("视频: %s  (%d 帧 @ %dfps ≈ %.2f 秒)" % (
            video_path, len(replay_images), args.fps, len(replay_images) / args.fps))
        log("=" * 62)
    finally:
        if action_csv is not None:
            action_csv.close()
        try:
            env.close()
        except Exception:
            pass


if __name__ == "__main__":
    main()
