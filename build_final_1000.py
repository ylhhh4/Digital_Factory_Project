import os
import shutil
import yaml
import numpy as np
import pandas as pd
from PIL import Image
import imagehash

# ==================== 1. 路径与规则阈值配置 ====================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RAW_DATASET_DIR = os.path.join(BASE_DIR, "11106655_pallet_part00_phase20")
RUNS_CSV_PATH = os.path.join(RAW_DATASET_DIR, "generation", "runs.csv")
FINAL_DATASET_DIR = os.path.join(BASE_DIR, "11106655_pallet_part00_phase20_final")

PHASH_THRESHOLD = 5       # R11: 感知哈希汉明距离阈值
MAX_ALLOWED_DUPS = 9      # R11: 严格控制全局近重复图片数 <= 19 张 (1.90% <= 2.00%)
MAX_POLY_DIFF_PX = 2.0    # R10: 框与多边形外接矩最大像素偏差
MIN_SHORT_SIDE_PX = 16.0  # R9 : 最小短边像素
RANDOM_SEED = 42

np.random.seed(RANDOM_SEED)

# ==================== 2. 读取并关联 manifest.csv 与 runs.csv ====================
manifest_path = os.path.join(RAW_DATASET_DIR, "manifest.csv")
if not os.path.exists(manifest_path):
    raise FileNotFoundError(f"找不到 manifest.csv: {manifest_path}")

manifest = pd.read_csv(manifest_path)
if not os.path.exists(RUNS_CSV_PATH):
    RUNS_CSV_PATH = os.path.join(RAW_DATASET_DIR, "pilot", "runs_pilot.csv")
runs = pd.read_csv(RUNS_CSV_PATH)

img_col = next((c for c in ["image", "file", "filename", "img"] if c in manifest.columns), manifest.columns[0])

manifest["_key"] = manifest["source_json"].apply(lambda x: os.path.splitext(os.path.basename(str(x).strip()))[0].lower())
runs["_key"] = runs["export_file"].apply(lambda x: os.path.splitext(os.path.basename(str(x).strip()))[0].lower())

merge_cols = [
    "_key", "run_id", "mode", "surface_mode", "seed",
    "jitterRatio", "materialVariation",
    "alphaMin", "alphaMax", "alphaStep",
    "betaMin", "betaMax", "betaStep",
    "radiusFactorMin", "radiusFactorMax", "radiusFactorStep"
]
manifest = manifest.drop(columns=[c for c in merge_cols if c != "_key" and c in manifest.columns])
manifest = manifest.merge(runs[merge_cols], on="_key", how="left")
manifest["mode"] = manifest["mode"].fillna(
    manifest["_key"].str.extract(r"^(m[1-5])", expand=False).str.upper()
)
manifest.drop(columns=["_key"], inplace=True)

# 确认目标类别 ID
target_cls_id = 0
yaml_path = os.path.join(RAW_DATASET_DIR, "data.yaml")
if os.path.exists(yaml_path):
    with open(yaml_path, "r", encoding="utf-8") as yf:
        ycfg = yaml.safe_load(yf)
        names = ycfg.get("names", {})
        if isinstance(names, dict):
            for k, v in names.items():
                if "pallet" in str(v).lower():
                    target_cls_id = int(k)
        elif isinstance(names, list):
            for k, v in enumerate(names):
                if "pallet" in str(v).lower():
                    target_cls_id = int(k)

# ==================== 3. 逐图质检过滤 (R3, R9, R10) ====================
valid_rows = []
skip_reasons = {"no_file": 0, "inst_cnt": 0, "fmt_cls": 0, "min_px": 0, "poly_diff": 0}

for _, row in manifest.iterrows():
    img_name = os.path.basename(str(row[img_col]).strip())
    stem = os.path.splitext(img_name)[0]
    img_path = os.path.join(RAW_DATASET_DIR, "images", img_name)
    box_path = os.path.join(RAW_DATASET_DIR, "labels", f"{stem}.txt")
    seg_path = os.path.join(RAW_DATASET_DIR, "labels_seg", f"{stem}.txt")

    if not (os.path.exists(img_path) and os.path.exists(box_path) and os.path.exists(seg_path)):
        skip_reasons["no_file"] += 1
        continue

    with Image.open(img_path) as im:
        w_px, h_px = im.size

    with open(box_path, "r") as fb, open(seg_path, "r") as fs:
        box_lines = [l.strip() for l in fb if l.strip()]
        seg_lines = [l.strip() for l in fs if l.strip()]

    n_inst = len(box_lines)
    if n_inst != len(seg_lines) or not (1 <= n_inst <= 5):
        skip_reasons["inst_cnt"] += 1
        continue

    is_ok = True
    n_small, n_med, n_large = 0, 0, 0
    n_center, n_outer = 0, 0
    n_trunc = 0

    for b_line, s_line in zip(box_lines, seg_lines):
        b_parts = list(map(float, b_line.split()))
        s_parts = list(map(float, s_line.split()))
        if len(b_parts) != 5 or len(s_parts) < 7 or (len(s_parts) - 1) % 2 != 0:
            skip_reasons["fmt_cls"] += 1
            is_ok = False; break

        cls_b, cx, cy, bw, bh = int(b_parts[0]), b_parts[1], b_parts[2], b_parts[3], b_parts[4]
        cls_s = int(s_parts[0])
        pts = np.array(s_parts[1:], dtype=float).reshape(-1, 2)

        if cls_b != target_cls_id or cls_s != target_cls_id or len(pts) < 3:
            skip_reasons["fmt_cls"] += 1
            is_ok = False; break
        if not (0 <= cx <= 1 and 0 <= cy <= 1 and 0 < bw <= 1 and 0 < bh <= 1):
            skip_reasons["fmt_cls"] += 1
            is_ok = False; break
        if np.any(pts < 0) or np.any(pts > 1):
            skip_reasons["fmt_cls"] += 1
            is_ok = False; break
        if min(bw * w_px, bh * h_px) < MIN_SHORT_SIDE_PX:
            skip_reasons["min_px"] += 1
            is_ok = False; break

        bx1, by1 = (cx - bw / 2.0) * w_px, (cy - bh / 2.0) * h_px
        bx2, by2 = (cx + bw / 2.0) * w_px, (cy + bh / 2.0) * h_px
        px1, py1 = pts[:, 0].min() * w_px, pts[:, 1].min() * h_px
        px2, py2 = pts[:, 0].max() * w_px, pts[:, 1].max() * h_px
        if max(abs(bx1 - px1), abs(by1 - py1), abs(bx2 - px2), abs(by2 - py2)) > MAX_POLY_DIFF_PX:
            skip_reasons["poly_diff"] += 1
            is_ok = False; break

        area_pct = bw * bh * 100.0
        if area_pct < 1.0:
            n_small += 1
        elif area_pct <= 10.0:
            n_med += 1
        else:
            n_large += 1

        col, r_idx = min(int(cx * 3), 2), min(int(cy * 3), 2)
        if col == 1 and r_idx == 1:
            n_center += 1
        else:
            n_outer += 1

        eps = 1e-4
        if (cx - bw / 2.0 <= eps) or (cy - bh / 2.0 <= eps) or (cx + bw / 2.0 >= 1.0 - eps) or (cy + bh / 2.0 >= 1.0 - eps):
            n_trunc += 1

    if is_ok:
        rec = row.to_dict()
        rec["_clean_img"] = img_name
        rec["n_instances"] = n_inst
        rec["n_small"] = n_small
        rec["n_med"] = n_med
        rec["n_large"] = n_large
        rec["n_center"] = n_center
        rec["n_outer"] = n_outer
        rec["n_trunc"] = n_trunc
        rec["score"] = (
            10.0
            + 60.0 * n_large
            + 50.0 * n_small
            - 100.0 * n_med
            + 2.0 * n_outer
            + 1.0 * n_trunc
            + np.random.uniform(0, 0.5)
        )
        valid_rows.append(rec)

if len(valid_rows) == 0:
    raise RuntimeError(f"0 张图片通过质检！跳过原因统计: {skip_reasons}")

df_valid = pd.DataFrame(valid_rows)
print(f"[1/4] 原始合规池 total Large: {df_valid['n_large'].sum()}, Small: {df_valid['n_small'].sum()} (共 {len(df_valid)} 张图，跳过明细: {skip_reasons})")

# ==================== 4. R11 向量化感知哈希去重 ====================
hash_bits = {}
for img_name in df_valid["_clean_img"]:
    with Image.open(os.path.join(RAW_DATASET_DIR, "images", img_name)) as im:
        hash_bits[img_name] = imagehash.phash(im).hash.flatten()

df_valid = df_valid.sort_values(by="score", ascending=False).reset_index(drop=True)
kept_mat = []
keep_mask = []
protected_dups = 0

for _, row in df_valid.iterrows():
    hb = hash_bits[row["_clean_img"]]
    if len(kept_mat) == 0:
        is_dup = False
    else:
        dists = np.count_nonzero(np.array(kept_mat) != hb, axis=1)
        is_dup = bool(np.any(dists <= PHASH_THRESHOLD))

    if not is_dup:
        kept_mat.append(hb)
        keep_mask.append(True)
    elif row["n_large"] > 0 and protected_dups < MAX_ALLOWED_DUPS:
        kept_mat.append(hb)
        keep_mask.append(True)
        protected_dups += 1
    else:
        keep_mask.append(False)

df_clean = df_valid[keep_mask].copy().reset_index(drop=True)
print(f"[2/4] 智能去重后剩余: {len(df_clean)} 张 (Large={df_clean['n_large'].sum()}, Small={df_clean['n_small'].sum()})")

# ==================== 5. 分层目标抽样与尺度闭环配平 (R1, R2, R4, R5) ====================
selected_dfs = []
m2_quotas = {2: 130, 3: 80, 4: 45, 5: 45}  # M2 精确 300 张
m2_pool = df_clean[df_clean["mode"] == "M2"]
for k, target_n in m2_quotas.items():
    sub = m2_pool[m2_pool["n_instances"] == k].sort_values(by="score", ascending=False)
    selected_dfs.append(sub.head(target_n))

auto_modes = ["M1", "M3", "M4", "M5"]
auto_pool = df_clean[df_clean["mode"].isin(auto_modes)]
min_each = 105
forced_dfs = []
used_auto_imgs = set()

for m in auto_modes:
    sub = auto_pool[auto_pool["mode"] == m].sort_values(by="score", ascending=False).head(min_each)
    forced_dfs.append(sub)
    used_auto_imgs.update(sub["_clean_img"])

rem_needed = 700 - sum(len(d) for d in forced_dfs)
rem_auto_pool = auto_pool[~auto_pool["_clean_img"].isin(used_auto_imgs)].sort_values(by="score", ascending=False)
selected_dfs.extend(forced_dfs)
selected_dfs.append(rem_auto_pool.head(rem_needed))

df_final = pd.concat(selected_dfs, ignore_index=True)

def count_near_dups_fast(img_list):
    mat = np.array([hash_bits[x] for x in img_list], dtype=np.uint8)
    s = mat.sum(axis=1, keepdims=True)
    dist_mat = s + s.T - 2 * (mat @ mat.T)
    np.fill_diagonal(dist_mat, 99)
    return int(np.any(dist_mat <= PHASH_THRESHOLD, axis=1).sum())

# 闭环替换多余的纯 Medium 图，确保 Medium <= 44.5% 且全局重复 <= 19 张
target_med_max = int(df_final["n_instances"].sum() * 0.445)
if df_final["n_med"].sum() > target_med_max:
    used_all = set(df_final["_clean_img"])
    cand_non_med = df_valid[
        (~df_valid["_clean_img"].isin(used_all))
        & (df_valid["mode"].isin(auto_modes))
        & (df_valid["n_instances"] == 1)
        & ((df_valid["n_large"] == 1) | (df_valid["n_small"] == 1))
    ].copy()

    cur_mat = np.array([hash_bits[x] for x in df_final["_clean_img"]], dtype=np.uint8)
    cand_non_med["min_dist"] = cand_non_med["_clean_img"].apply(
        lambda x: int(np.count_nonzero(cur_mat != hash_bits[x], axis=1).min())
    )
    cand_non_med = cand_non_med.sort_values(by=["min_dist", "n_large"], ascending=[False, False])

    mode_counts = df_final["mode"].value_counts().to_dict()
    replaced = 0

    for _, c_row in cand_non_med.iterrows():
        if df_final["n_med"].sum() <= target_med_max:
            break
        cand_drop = df_final[(df_final["mode"].isin(auto_modes)) & (df_final["n_med"] == 1)]
        drop_idx = None
        for idx, f_row in cand_drop.iterrows():
            if mode_counts[f_row["mode"]] > 102:
                drop_idx = idx
                break
        if drop_idx is None:
            break

        old_mode = df_final.loc[drop_idx, "mode"]
        trial_imgs = df_final.drop(index=drop_idx)["_clean_img"].tolist() + [c_row["_clean_img"]]
        if count_near_dups_fast(trial_imgs) <= 19:
            df_final = pd.concat([df_final.drop(index=drop_idx), pd.DataFrame([c_row.to_dict()])], ignore_index=True)
            mode_counts[old_mode] -= 1
            mode_counts[c_row["mode"]] += 1
            replaced += 1

    print(f"    -> 已闭环替换 {replaced} 张纯 Medium 图为纯 Large/Small 图")

assert len(df_final) == 1000, f"最终数量为 {len(df_final)}，未达到 1000！"
actual_dup_cnt = count_near_dups_fast(df_final["_clean_img"].tolist())

# ==================== 6. 写入干净的交付目录 ====================
if os.path.exists(FINAL_DATASET_DIR):
    shutil.rmtree(FINAL_DATASET_DIR)

for sub in ["images", "labels", "labels_seg"]:
    os.makedirs(os.path.join(FINAL_DATASET_DIR, sub), exist_ok=True)

for _, row in df_final.iterrows():
    img_name = row["_clean_img"]
    stem = os.path.splitext(img_name)[0]
    shutil.copy2(os.path.join(RAW_DATASET_DIR, "images", img_name), os.path.join(FINAL_DATASET_DIR, "images", img_name))
    with open(os.path.join(RAW_DATASET_DIR, "labels", f"{stem}.txt"), "r") as fb_in, \
         open(os.path.join(FINAL_DATASET_DIR, "labels", f"{stem}.txt"), "w") as fb_out:
        for line in fb_in:
            parts = line.strip().split()
            if parts:
                parts[0] = "0"
                fb_out.write(" ".join(parts) + "\n")
    with open(os.path.join(RAW_DATASET_DIR, "labels_seg", f"{stem}.txt"), "r") as fs_in, \
         open(os.path.join(FINAL_DATASET_DIR, "labels_seg", f"{stem}.txt"), "w") as fs_out:
        for line in fs_in:
            parts = line.strip().split()
            if parts:
                parts[0] = "0"
                fs_out.write(" ".join(parts) + "\n")

if os.path.exists(os.path.join(RAW_DATASET_DIR, "generation")):
    shutil.copytree(os.path.join(RAW_DATASET_DIR, "generation"), os.path.join(FINAL_DATASET_DIR, "generation"))
if os.path.exists(yaml_path):
    with open(yaml_path, "r", encoding="utf-8") as yf:
        ycfg = yaml.safe_load(yf)
    ycfg["nc"] = 1
    ycfg["names"] = ["pallet_part00_phase20"]
    with open(os.path.join(FINAL_DATASET_DIR, "data.yaml"), "w", encoding="utf-8") as yf_out:
        yaml.safe_dump(ycfg, yf_out, sort_keys=False)

drop_temp_cols = ["_clean_img", "n_small", "n_med", "n_large", "n_center", "n_outer", "n_trunc", "score"]
manifest_out = df_final.drop(columns=[c for c in drop_temp_cols if c in df_final.columns])
manifest_out.to_csv(os.path.join(FINAL_DATASET_DIR, "manifest.csv"), index=False)

# ==================== 7. 打印 R1-R11 关键指标预览 ====================
tot_inst = df_final["n_instances"].sum()
s_pct = df_final["n_small"].sum() / tot_inst * 100
m_pct = df_final["n_med"].sum() / tot_inst * 100
l_pct = df_final["n_large"].sum() / tot_inst * 100
c_pct = df_final["n_center"].sum() / tot_inst * 100
t_pct = df_final["n_trunc"].sum() / tot_inst * 100

print(f"\n[3/4] 已生成最终数据集: {FINAL_DATASET_DIR} (1000 张图像, {tot_inst} 个实例)")
print("[4/4] 关键指标预览:")
print(f"  - R2 实例数占比 (1/2/3/4/5): " + " / ".join(f"{(df_final['n_instances']==k).mean()*100:.1f}%" for k in [1,2,3,4,5]))
print(f"  - R4 模式分布: {dict(df_final['mode'].value_counts())}")
print(f"  - R5 尺度分布 (Small / Med / Large): {s_pct:.1f}% / {m_pct:.1f}% / {l_pct:.1f}% (目标 30/40/30% ±5%)")
print(f"  - R7 中心格占比: {c_pct:.1f}% (目标 <= 50.0%)")
print(f"  - R8 边缘截断率: {t_pct:.2f}% (目标 5.0% - 15.0%)")
print(f"  - R11 实测近重复率: {actual_dup_cnt / 1000 * 100:.2f}% ({actual_dup_cnt}/1000 张, 目标 <= 2.00%)")