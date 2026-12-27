#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
- 入参：
  --total               数据集总条数（>=1）
  --num-prefixes        总公共前缀数（>=1）
  --length              单条请求长度（token数，>=1）
  --prefix-ratio        前缀占比；可用百分比如 "50%" 或小数如 "0.5"
  --tokenizer-dir       tokenizer 路径
  --seed                随机种子（int）
- 产物：
  1) 公共前缀（GSM8K格式）：保存到 ./{seed}_{length}_{前缀占比%}_{tokenizer名}_prefix/ 目录下
     文件：prefix.jsonl  —— 共 num_prefixes 行，每行 {"question": <prefix_text>, "answer": ""}
  2) 完整数据集（GSM8K格式）：保存到 ./{seed}_{length}_{前缀占比%}_{tokenizer名}.jsonl
     文件：dataset.jsonl —— 共 total 行，每行 {"question": <full_text>, "answer": ""}
    
python gen_multi_prefix_dataset.py \
  --total 500 \
  --num-prefixes 10 \
  --length 4096 \
  --prefix-ratio 50% \
  --tokenizer-dir /mnt/weight/deepseek_r1 \
  --seed 202508167
"""

import argparse
import json
import math
import os
import random
import re
from typing import List, Tuple

from transformers import AutoTokenizer

ALLOWED_RE = re.compile(r'^[A-Za-z0-9 ]+$')

# ------------------------- 基础工具（不抛异常，内部自愈） -------------------------

def ensure_dir(path: str):
    try:
        os.makedirs(path, exist_ok=True)
    except Exception:
        pass  # 极端情况下忽略

def has_jsonl_rows(path: str, expected_rows: int) -> bool:
    try:
        with open(path, "r", encoding="utf-8") as file:
            return sum(1 for line in file if line.strip()) == expected_rows
    except OSError:
        return False

def basename_of(path: str) -> str:
    try:
        name = os.path.basename(os.path.normpath(path))
        return name or "tokenizer"
    except Exception:
        return "tokenizer"

def decode_ids(tokenizer, ids: List[int]) -> str:
    try:
        return tokenizer.decode(ids, clean_up_tokenization_spaces=False)
    except Exception:
        return ""

def encode_ids(tokenizer, text: str) -> List[int]:
    try:
        return tokenizer.encode(text, add_special_tokens=False)
    except Exception:
        return []

def encode_len(tokenizer, text: str) -> int:
    return len(encode_ids(tokenizer, text))

def is_allowed_text(s: str) -> bool:
    if not s:
        return False
    if any(c in s for c in ("\n", "\r", "\t")):
        return False
    return ALLOWED_RE.fullmatch(s) is not None

def filter_allowed(s: str) -> str:
    # 仅保留英文字母/数字/空格；把换行制表转空格
    s2 = "".join(ch for ch in s if (ch.isalnum() or ch == " "))
    s2 = s2.replace("\n", " ").replace("\r", " ").replace("\t", " ")
    return s2

def build_safe_token_pools(tokenizer) -> Tuple[List[int], List[int], int]:
    """
    返回：(nospace_ids, space_ids, filler_id)
    - 从 vocab 中筛选“安全 token”（解码仅含 A-Za-z0-9 空格），剔除特殊/换行。
    - space_ids: 以空格开头的“可读安全” token
    - nospace_ids: 其它“可读安全” token
    - filler_id：兜底填充 id（优先取 space_ids[0]）
    """
    nospace_ids, space_ids = [], []
    try:
        special_ids = set(getattr(tokenizer, "all_special_ids", []) or [])
    except Exception:
        special_ids = set()
    vocab_size = int(getattr(tokenizer, "vocab_size", 0) or 0)

    for tid in range(vocab_size):
        if tid in special_ids:
            continue
        piece = decode_ids(tokenizer, [tid])
        if not piece:
            continue
        if not is_allowed_text(piece):
            continue
        if piece.startswith(" "):
            space_ids.append(tid)
        else:
            nospace_ids.append(tid)

    filler_id = None
    if space_ids:
        filler_id = space_ids[0]
    else:
        for cand in [" 0", " 1", " a", " A", " B", " 2"]:
            ids = encode_ids(tokenizer, cand)
            if ids:
                t = ids[-1]
                if t not in special_ids:
                    filler_id = t
                    break
        if filler_id is None and nospace_ids:
            filler_id = nospace_ids[0]

    def try_add_space_like(chs: List[str]):
        for ch in chs:
            ids = encode_ids(tokenizer, ch)
            if not ids:
                continue
            t = ids[-1]
            dec = decode_ids(tokenizer, [t])
            if is_allowed_text(dec):
                space_ids.append(t)
                if len(space_ids) >= 3:
                    return

    def try_add_nospace_like(chs: List[str]):
        for ch in chs:
            ids = encode_ids(tokenizer, ch)
            if not ids:
                continue
            t = ids[-1]
            dec = decode_ids(tokenizer, [t])
            if is_allowed_text(dec) and not dec.startswith(" "):
                nospace_ids.append(t)
                if len(nospace_ids) >= 2:
                    return

    if len(space_ids) < 3:
        try_add_space_like([" 0", " 1", " a", " b", " A", " B", " 2", " 3", " X", " Z"])
    if len(nospace_ids) < 2:
        try_add_nospace_like(["a", "b", "A", "B", "Z", "X", "0", "1", "2"])

    if not space_ids and filler_id is not None:
        space_ids.append(filler_id)
    if not nospace_ids and filler_id is not None:
        nospace_ids.append(filler_id)

    if filler_id is None:
        for tid in range(vocab_size):
            if tid in special_ids:
                continue
            filler_id = tid
            break

    return nospace_ids, space_ids, (filler_id if filler_id is not None else 0)

def fix_to_target_token_len_by_ids(tokenizer, ids: List[int], target_len: int,
                                   add_token_id: int) -> List[int]:
    """
    通过“增删 token id + decode→过滤→re-encode”闭环，保证最终编码长度 == target_len。
    """
    ids = list(ids)
    for _ in range(32):
        text = decode_ids(tokenizer, ids)
        if not is_allowed_text(text):
            text = filter_allowed(text)
        cur_ids = encode_ids(tokenizer, text)
        cur_len = len(cur_ids)
        if cur_len == target_len:
            return cur_ids
        if cur_len < target_len:
            ids = cur_ids + [add_token_id] * (target_len - cur_len)
        else:
            ids = cur_ids[:target_len]

    raise RuntimeError(f"unable to build text with exactly {target_len} tokens")

def make_prefix_ids(tokenizer, nospace_ids: List[int], space_ids: List[int],
                    base_len: int, rng: random.Random, filler_id: int) -> List[int]:
    """
    生成长度为 base_len 的“公共前缀” ids：首 token 选 nospace，其余优先选 space。
    """
    first = (nospace_ids[0] if nospace_ids else filler_id)
    if space_ids:
        ids = [first] + rng.choices(space_ids, k=max(0, base_len - 1))
    else:
        ids = [first] + [filler_id] * max(0, base_len - 1)
    ids = fix_to_target_token_len_by_ids(tokenizer, ids, base_len,
                                         add_token_id=(space_ids[0] if space_ids else filler_id))
    return ids

def idx_to_bit_ids(idx: int, bits: int, bit0_id: int, bit1_id: int) -> List[int]:
    if bits <= 0:
        return []
    s = format(idx, f"0{bits}b")
    return [bit0_id if ch == "0" else bit1_id for ch in s]

def parse_prefix_ratio(r: str) -> float:
    """
    "50%" -> 0.5, "0.5" -> 0.5, "0.500" -> 0.5
    """
    r = str(r).strip()
    if r.endswith("%"):
        v = float(r[:-1]) / 100.0
    else:
        v = float(r)
    if not (0.0 <= v <= 1.0):
        raise ValueError("prefix-ratio 必须在 [0,1] 区间或百分数 [0%,100%]")
    return v

# ------------------------- 主流程 -------------------------

def create_multi_prefix_dataset(data_num, prefix_num, length, ratio, model_path, seeds, dataset_path):
    # ap = argparse.ArgumentParser(description="生成仅含 英文+空格+数字 的 JSONL 数据集（GSM8K格式，自愈长度）")
    # ap.add_argument("--total", type=int, required=True, help="数据集总条数")
    # ap.add_argument("--num-prefixes", type=int, required=True, help="总公共前缀数")
    # ap.add_argument("--length", type=int, required=True, help="单条请求长度（token数）")
    # ap.add_argument("--prefix-ratio", type=str, required=True, help='前缀占比，如 "50%%" 或 "0.5"')
    # ap.add_argument("--tokenizer-dir", type=str, required=True, help="tokenizer 路径")
    # ap.add_argument("--seed", type=int, required=True, help="随机种子")
    # args = ap.parse_args()

    total = max(1, int(data_num))
    num_prefixes = max(1, int(prefix_num))
    tokens = max(1, int(length))
    ratio = parse_prefix_ratio(ratio)
    seed = int(seeds)
    rng = random.Random(seed)

    # 计算前缀长度（四舍五入到最邻近整数，且夹紧到 [0, tokens]）
    prefix_len = int(round(tokens * ratio))
    if prefix_len < 0:
        prefix_len = 0
    if prefix_len > tokens:
        prefix_len = tokens

    # 加载 tokenizer（fast 优先）
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_path, use_fast=True)
    except Exception:
        tokenizer = AutoTokenizer.from_pretrained(model_path, use_fast=False)

    nospace_ids, space_ids, filler_id = build_safe_token_pools(tokenizer)

    # 选择 bit0/bit1：优先两个不同的“空格型安全 token”；不足再用 nospace/filler
    bit0_id = (space_ids[0] if len(space_ids) >= 1 else filler_id)
    bit1_id = (space_ids[1] if len(space_ids) >= 2 else (nospace_ids[0] if nospace_ids else filler_id))
    if bit1_id == bit0_id:
        pool = (space_ids + nospace_ids) or [filler_id]
        for t in pool:
            if t != bit0_id:
                bit1_id = t
                break

    # 每条样本允许的“位段”长度（确保“额外公共前缀”<=16）
    # 若剩余空间不足，则 bits 下降；若为 0 则跳过位段
    max_extra = 16
    bits = min(max_extra, max(0, tokens - prefix_len))

    tok_name = basename_of(model_path)
    pct_label = f"{int(round(ratio*100))}p"  # 命名用 50p 表示 50%
    base_tag = f"seed{seed}_in{tokens}_{pct_label}_num{total}_{tok_name}"

    # 输出路径
    prefix_dir = os.path.join(dataset_path, f"{base_tag}_prefix")
    ensure_dir(prefix_dir)
    prefix_jsonl_path = os.path.join(prefix_dir, "prefix.jsonl")
    dataset_jsonl_path = os.path.join(dataset_path, f"{base_tag}.jsonl")

    if (
        has_jsonl_rows(prefix_jsonl_path, num_prefixes)
        and has_jsonl_rows(dataset_jsonl_path, total)
    ):
        return prefix_jsonl_path, dataset_jsonl_path

    # 生成 num_prefixes 个“公共前缀”
    prefix_list_ids: List[List[int]] = []
    for _ in range(num_prefixes):
        if prefix_len == 0:
            prefix_ids = []
        else:
            prefix_ids = make_prefix_ids(tokenizer, nospace_ids, space_ids, prefix_len, rng, filler_id)
        prefix_list_ids.append(prefix_ids)

    # 写公共前缀文件（GSM8K格式）
    try:
        with open(prefix_jsonl_path, "w", encoding="utf-8") as pf:
            for pids in prefix_list_ids:
                ptxt = decode_ids(tokenizer, pids) if pids else ""
                if not is_allowed_text(ptxt):
                    ptxt = filter_allowed(ptxt)
                # 再严格对齐长度
                fixed_ids = fix_to_target_token_len_by_ids(
                    tokenizer, encode_ids(tokenizer, ptxt), prefix_len,
                    add_token_id=(space_ids[0] if space_ids else filler_id)
                ) if prefix_len > 0 else []
                ptxt = decode_ids(tokenizer, fixed_ids) if fixed_ids else ""
                pf.write(json.dumps({"question": ptxt, "answer": ""}, ensure_ascii=True))
                pf.write("\n")
    except Exception:
        # 兜底：纯 A0 A1 ... 文本填充
        with open(prefix_jsonl_path, "w", encoding="utf-8") as pf:
            for _ in range(num_prefixes):
                seed_text = " ".join(f"A{i%10}" for i in range(max(1, prefix_len))) if prefix_len > 0 else ""
                fixed_ids = fix_to_target_token_len_by_ids(
                    tokenizer, encode_ids(tokenizer, seed_text), prefix_len,
                    add_token_id=(space_ids[0] if space_ids else filler_id)
                ) if prefix_len > 0 else []
                ptxt = decode_ids(tokenizer, fixed_ids) if fixed_ids else ""
                pf.write(json.dumps({"question": ptxt, "answer": ""}, ensure_ascii=True))
                pf.write("\n")

    # 读回已落盘前缀（保证与写盘一致）
    loaded_prefix_texts: List[str] = []
    with open(prefix_jsonl_path, "r", encoding="utf-8") as pf:
        for line in pf:
            try:
                obj = json.loads(line)
                loaded_prefix_texts.append(obj.get("question", ""))
            except Exception:
                loaded_prefix_texts.append("")

    # 生成数据集（总计 total 行），按“逐组 ceil 配额，最后一组可能更少”的策略分配
    remaining = total
    groups_left = num_prefixes

    dataset_tmp_path = f"{dataset_jsonl_path}.tmp.{os.getpid()}"
    with open(dataset_tmp_path, "w", encoding="utf-8") as df:
        for g_idx in range(num_prefixes):
            if remaining <= 0:
                break
            group_target = int(math.ceil(remaining / groups_left))  # 该组计划条数
            groups_left -= 1
            # 该组使用的前缀文本
            prefix_text = loaded_prefix_texts[g_idx] if g_idx < len(loaded_prefix_texts) else ""
            prefix_ids_fixed = encode_ids(tokenizer, prefix_text) if prefix_text else []

            for i in range(group_target):
                # 位段（控制“额外公共前缀”<=16）
                bit_ids = idx_to_bit_ids(i, bits=bits, bit0_id=bit0_id, bit1_id=bit1_id)
                cur_ids = list(prefix_ids_fixed) + bit_ids

                # 先用随机“空格型安全 token”填充至接近目标，再闭环修正
                cur_text = decode_ids(tokenizer, cur_ids)
                cur_len = encode_len(tokenizer, filter_allowed(cur_text))
                remain_len = max(0, tokens - cur_len)

                if space_ids:
                    cur_ids.extend(rng.choices(space_ids, k=remain_len))
                else:
                    cur_ids.extend([filler_id] * remain_len)

                final_ids = fix_to_target_token_len_by_ids(
                    tokenizer, cur_ids, tokens,
                    add_token_id=(space_ids[0] if space_ids else filler_id)
                )
                q = decode_ids(tokenizer, final_ids)
                if not is_allowed_text(q):
                    q = filter_allowed(q)
                df.write(json.dumps({"question": q, "answer": ""}, ensure_ascii=True))
                df.write("\n")

            remaining -= group_target
    os.replace(dataset_tmp_path, dataset_jsonl_path)
    return prefix_jsonl_path, dataset_jsonl_path
#     print("[完成] 数据集已生成：")
#     print(f"  - 公共前缀：{prefix_jsonl_path}  (行数={num_prefixes})")
#     print(f"  - 数据集：  {dataset_jsonl_path} (行数={total})")
#     print("[信息] 配置：")
#     print(f"  tokens(单条长度)={tokens}, prefix_len={prefix_len} (prefix_ratio={args.prefix_ratio})")
#     print(f"  bits(额外公共前缀控制)={bits}，num_prefixes={num_prefixes}, seed={seed}")

# if __name__ == "__main__":
#     main()
