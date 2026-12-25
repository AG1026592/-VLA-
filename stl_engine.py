# -*- coding: utf-8 -*-
"""声明式 STL 规范求值引擎（v1.0）。

输入：
  * 一条仿真轨迹（record_rollout.py 存的 npz）
  * 一份声明式规则 JSON（见 rules_libero.json）
输出：
  * 每条规则、每个时刻 t 的鲁棒度 rho[t]（float，正=满足，负=违反）

每条规则有三项（v1.0 起 `robustness_expression` 是可执行表达式，不再是文字说明）：
  temporal_predicate     时序谓词（G/F/U/布尔组合的 AST，带时间区间）
  variables              规则用到的自变量（轨迹信号名）
  robustness_expression  {原子名: 表达式 AST}，求值器按它逐帧算出原子鲁棒度

表达式 AST（JSON）：
  {"var": "eef_pos"}                       轨迹信号变量（T 或 T×d 数组）
  {"const": 0.35}                          常数
  {"op": "comp", "var": "eef_pos", "i": 0} 向量第 i 维
  {"op": "add"|"sub"|"mul", "args": [...]} n 元算术
  {"op": "neg", "arg": E}                  取负
  {"op": "min"|"max", "args": [...]}       逐元素 min/max
  {"op": "norm", "arg": E}                 最后一维的欧氏范数
  {"op": "grasp_hold", "p": "eef_pos", "obj": "target_pos",
   "r_in": 0.075, "r_lost": 0.11, "debounce": 3}     带迟滞+去抖的夹持状态机裕度
  {"op": "grasp_started", "p": ..., "obj": ..., ...}   首次抓起后的 +1/-1

支持的时间区间写法：
  a, b 为整数；b 也可以写字符串 "T" 表示 T-1（即直到轨迹末尾）。
"""
import json

import numpy as np

import stl_core as st


# ---------------------------------------------------------------- 规则 / 角色
def load_rules(path):
    with open(path, encoding="utf-8") as f:
        rules = json.load(f)
    validate_rules(rules)
    return rules


def _resolve_objects(npz, rules):
    """按规则文件的 objects 声明，从 obj_names 里选出目标/放置物体。"""
    names = [str(n) for n in npz["obj_names"]]
    pos = np.asarray(npz["obj_pos"], float)
    quat = np.asarray(npz["obj_quat"], float) if "obj_quat" in npz.files else None
    roles = {}
    for role, spec in rules.get("objects", {}).items():
        inc = spec.get("include", [])
        exc = spec.get("exclude", [])
        sel = None
        for i, n in enumerate(names):
            nl = n.lower()
            if "_to_robot" in nl:
                continue
            if any(w in nl for w in inc) and not any(w in nl for w in exc):
                sel = i
                break
        if sel is not None:
            roles[role] = {
                "name": names[sel], "index": sel,
                "pos": pos[:, sel, :],
                "quat": quat[:, sel, :] if quat is not None else None,
            }
        else:
            roles[role] = {"name": None, "index": None, "pos": None, "quat": None}
    return roles


def _make_signals(npz, roles):
    sig = {}
    for k in ("eef_pos", "eef_vel", "gripper_open", "joint_torque", "success",
              "contact_peak", "self_collision"):
        if k in npz.files:
            sig[k] = np.asarray(npz[k], float)
    for role, r in roles.items():
        if r["pos"] is not None:
            sig[role + "_pos"] = r["pos"]
        if r.get("quat") is not None:
            sig[role + "_quat"] = r["quat"]
    return sig


def _interval(v, T):
    if isinstance(v, str) and v.upper() == "T":
        return T - 1
    return int(v)


# ---------------------------------------------------------------- 鲁棒度表达式（可执行 AST）
def _grasp_margins(p, q, r_in, r_lost, debounce=1):
    """夹持状态机（迟滞+去抖）→ (holding 裕度, started 裕度)。

    holding 裕度：持有时 r_lost - d，未持有且不在抓取半径内 r_in - d；
    进入抓取：d < r_in；判定失持：连续 debounce 步 d > r_lost。
    started 裕度：首次抓起后为 +1，之前为 -1。
    """
    p = np.asarray(p, float)
    q = np.asarray(q, float)
    d = np.linalg.norm(p - q, axis=-1)
    r_in = float(r_in)
    r_lost = float(r_lost)
    deb = int(debounce)
    T = len(d)
    hold = False
    lost = 0
    ever = False
    h = np.empty(T)
    s = np.empty(T)
    for t in range(T):
        if hold:
            if d[t] > r_lost:
                lost += 1
            else:
                lost = 0
            if lost >= deb:
                hold = False
                lost = 0
        else:
            if d[t] < r_in:
                hold = True
                lost = 0
        ever = ever or hold
        h[t] = (r_lost - d[t]) if hold else (r_in - d[t])
        s[t] = 1.0 if ever else -1.0
    return h, s


def _ckey(node):
    return json.dumps(node, sort_keys=True, ensure_ascii=False)


def eval_expr(node, sig, cache):
    """按鲁棒度表达式 AST 求值，返回 float 或 ndarray。"""
    key = _ckey(node)
    if key in cache:
        return cache[key]
    if "op" not in node and "var" in node:
        name = node["var"]
        if name not in sig:
            raise KeyError("表达式引用了轨迹里没有的信号: %s" % name)
        out = np.asarray(sig[name], float)
    elif "op" not in node and "const" in node:
        out = node["const"]
    else:
        op = node["op"]
        if op == "comp":
            v = np.asarray(sig[node["var"]], float)
            out = v[:, int(node["i"])]
        elif op in ("add", "sub", "mul"):
            args = [np.asarray(eval_expr(a, sig, cache), float) for a in node["args"]]
            if not args:
                raise ValueError("%s 需要至少一个参数" % op)
            out = args[0]
            for a in args[1:]:
                out = out + a if op == "add" else (out - a if op == "sub" else out * a)
        elif op == "neg":
            out = -np.asarray(eval_expr(node["arg"], sig, cache), float)
        elif op in ("min", "max"):
            args = [np.asarray(eval_expr(a, sig, cache), float) for a in node["args"]]
            out = args[0]
            for a in args[1:]:
                out = np.minimum(out, a) if op == "min" else np.maximum(out, a)
        elif op == "norm":
            x = np.asarray(eval_expr(node["arg"], sig, cache), float)
            out = np.linalg.norm(x, axis=-1) if x.ndim > 1 else np.abs(x)
        elif op in ("grasp_hold", "grasp_started"):
            h, s = _grasp_margins(sig[node["p"]], sig[node["obj"]],
                                  node["r_in"], node["r_lost"], node.get("debounce", 1))
            out = h if op == "grasp_hold" else s
        else:
            raise ValueError("未知鲁棒度表达式算子: %r" % (op,))
    out = np.asarray(out, float)
    cache[key] = out
    return out


# ---------------------------------------------------------------- 时序谓词 AST
def eval_node(node, exprs, sig, T, cache):
    if "atom" in node:
        name = node["atom"]
        if name not in exprs:
            raise KeyError("引用了未定义鲁棒度表达式的原子: %s" % name)
        return eval_expr(exprs[name], sig, cache)
    op = node["op"]
    if op == "not":
        return st.ev_not(eval_node(node["child"], exprs, sig, T, cache))
    if op == "and":
        return st.ev_and(eval_node(node["left"], exprs, sig, T, cache),
                         eval_node(node["right"], exprs, sig, T, cache))
    if op == "or":
        return st.ev_or(eval_node(node["left"], exprs, sig, T, cache),
                        eval_node(node["right"], exprs, sig, T, cache))
    if op == "implies":
        return st.ev_implies(eval_node(node["left"], exprs, sig, T, cache),
                             eval_node(node["right"], exprs, sig, T, cache))
    if op == "G":
        c = eval_node(node["child"], exprs, sig, T, cache)
        return st.ev_always(c, _interval(node["a"], T), _interval(node["b"], T),
                            full_only=bool(node.get("full_only", False)))
    if op == "F":
        c = eval_node(node["child"], exprs, sig, T, cache)
        return st.ev_eventually(c, _interval(node["a"], T), _interval(node["b"], T))
    if op == "U":
        l = eval_node(node["left"], exprs, sig, T, cache)
        r = eval_node(node["right"], exprs, sig, T, cache)
        return st.ev_until(l, r, _interval(node["a"], T), _interval(node["b"], T))
    raise ValueError("未知时序算子/布尔算子: %r" % (op,))


# ---------------------------------------------------------------- 规则校验
def _expr_vars(node, out):
    """收集表达式里出现过的轨迹信号名。"""
    if not isinstance(node, dict):
        return
    if "var" in node:
        out.add(node["var"])
    if node.get("op") in ("grasp_hold", "grasp_started"):
        out.add(node["p"])
        out.add(node["obj"])
    for k in ("args", "arg"):
        if k in node:
            v = node[k]
            if isinstance(v, list):
                for x in v:
                    _expr_vars(x, out)
            else:
                _expr_vars(v, out)


def _pred_atoms(node, out):
    if not isinstance(node, dict):
        return
    if "atom" in node:
        out.add(node["atom"])
        return
    for k in ("child", "left", "right"):
        if k in node:
            _pred_atoms(node[k], out)


def validate_rules(rules):
    """规则自检：三项必须齐全；自变量与表达式/时序谓词对得上；原子都有表达式。"""
    seen = set()
    for r in rules.get("rules", []):
        rid = r.get("id")
        if not rid or rid in seen:
            raise ValueError("规则 id 缺失或重复: %r" % (rid,))
        seen.add(rid)
        for k in ("temporal_predicate", "variables", "robustness_expression"):
            if k not in r:
                raise ValueError("规则 %s 缺少字段 %s" % (rid, k))
        exprs = r["robustness_expression"]
        if not isinstance(exprs, dict):
            raise ValueError("规则 %s 的 robustness_expression 必须是 {原子名: 表达式AST}" % rid)
        atoms = set()
        _pred_atoms(r["temporal_predicate"], atoms)
        used_vars = set(r.get("variables", []))
        expr_vars = set()
        for name, e in exprs.items():
            if not isinstance(e, dict):
                raise ValueError("规则 %s 的原子 %s 表达式不是 AST 对象" % (rid, name))
            _expr_vars(e, expr_vars)
        missing = atoms - set(exprs)
        if missing:
            raise ValueError("规则 %s 以下原子没有鲁棒度表达式: %s" % (rid, sorted(missing)))
        extra = set(exprs) - atoms
        if extra:
            raise ValueError("规则 %s 的 robustness_expression 有未引用的原子: %s" % (rid, sorted(extra)))
        if expr_vars != used_vars:
            raise ValueError("规则 %s 的 variables=%s 与表达式实际用的信号=%s 不一致" % (
                rid, sorted(used_vars), sorted(expr_vars)))
    return True


# ---------------------------------------------------------------- 主入口
def evaluate(npz, rules, rule_ids=None):
    """逐时刻求值所有规则。

    返回 (result, roles, signals)：
      result[rule_id] = {
          "rho": np.ndarray[T],      # 逐时刻鲁棒度
          "satisfied": bool,         # rho[0] >= 0
          "violated_steps": int,     # rho < 0 的步数
          "formula": str,
          "variables": [...],
          "robustness_expression": {...},
      }
    """
    validate_rules(rules)
    roles = _resolve_objects(npz, rules)
    sig = _make_signals(npz, roles)
    T = len(npz["frames"])
    result = {}
    for r in rules["rules"]:
        rid = r["id"]
        if rule_ids and rid not in rule_ids:
            continue
        exprs = r["robustness_expression"]
        cache = {}
        rho = np.asarray(eval_node(r["temporal_predicate"], exprs, sig, T, cache), float)
        if rho.ndim != 1 or len(rho) != T:
            raise ValueError("规则 %s 的 rho 不是长度 T=%d 的向量 (shape=%r)" % (rid, T, rho.shape))
        result[rid] = {
            "rho": rho,
            "satisfied": bool(rho[0] >= 0.0),
            "violated_steps": int((rho < 0).sum()),
            "name": r.get("name", rid),
            "category": r.get("category", ""),
            "formula": r.get("formula", ""),
            "variables": r.get("variables", []),
            "robustness_expression": exprs,
        }
    return result, roles, sig
