import os
import shutil
import numpy as np
import pandas as pd
from PIL import Image
import imagehash

# ==================== 1. 路径与规则参数配置 ====================
RAW_DATASET_DIR = "11106655_pallet_part00_phase20"
RUNS_CSV_PATH = os.path.join(RAW_DATASET_DIR, "generation", "runs.csv")
FINAL_DATASET_DIR = "11106655_pallet_part00_phase20_final"

PHASH_THRESHOLD = 5       # R11: 感知哈希汉明距离阈值
MAX_ALLOWED_DUPS = 15     # R11 允许最多 20 张 (2.0%)，这里设 15 张保险上限，专门用于保护大目标图
MAX_POLY_DIFF_PX = 2.0    # R10: 框与多边形外接矩最大允许误差 (px)
MIN_SHORT_SIDE_PX = 16.0  # R9 : 最小短边像素 (px)
RANDOM_SEED = 42

np.random.seed(RANDOM_SEED)

# ==================== 2. 读取 manifest 并关联 runs.csv ====================
manifest = pd.read_csv(os.path.join(RAW_DATASET_DIR, "manifest.csv"))
if not os.path.exists(RUNS_CSV_PATH):
    RUNS_CSV_PATH = os.path.join(RAW_DATASET_DIR, "pilot", "runs_pilot.csv")
runs = pd.read_csv(RUNS_CSV_PATH)

manifest["_key"] = manifest["source_json"].apply(lambda x: os.path.splitext(os.path.basename(str(x).strip()))[0])
runs["_key"] = runs["export_file"].apply(lambda x: os.path.splitext(os.path.basename(str(x).strip()))[0])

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
    manifest["_key"].str.extract(r"^(M[1-5])", expand=False).str.upper()
)
manifest.drop(columns=["_key"], inplace=True)

# ==================== 3. 逐图质检过滤 (R3, R9, R10) ====================
valid_rows = []
resolutions = set()

for _, row in manifest.iterrows():
    img_name = row["image"]
    stem = os.path.splitext(img_name)[0]
    img_path = os.path.join(RAW_DATASET_DIR, "images", img_name)
    box_path = os.path.join(RAW_DATASET_DIR, "labels", f"{stem}.txt")
    seg_path = os.path.join(RAW_DATASET_DIR, "labels_seg", f"{stem}.txt")

    if not (os.path.exists(img_path) and os.path.exists(box_path) and os.path.exists(seg_path)):
        continue

    with Image.open(img_path) as im:
        w_px, h_px = im.size

    with open(box_path, "r") as fb, open(seg_path, "r") as fs:
        box_lines = [l.strip() for l in fb if l.strip()]
        seg_lines = [l.strip() for l in fs if l.strip()]

    n_inst = len(box_lines)
    if n_inst != len(seg_lines) or not (1 <= n_inst <= 5):
        continue

    is_ok = True
    n_small, n_med, n_large = 0, 0, 0
    n_center, n_outer = 0, 0
    n_trunc = 0

    for b_line, s_line in zip(box_lines, seg_lines):
        b_parts = list(map(float, b_line.split()))
        s_parts = list(map(float, s_line.split()))
        if len(b_parts) != 5 or len(s_parts) < 7 or (len(s_parts) - 1) % 2 != 0:
            is_ok = False; break

        cls_b, cx, cy, bw, bh = int(b_parts[0]), b_parts[1], b_parts[2], b_parts[3], b_parts[4]
        cls_s = int(s_parts[0])
        pts = np.array(s_parts[1:], dtype=float).reshape(-1, 2)

        if cls_b != 0 or cls_s != 0 or len(pts) < 3:
            is_ok = False; break
        if not (0 <= cx <= 1 and 0 <= cy <= 1 and 0 < bw <= 1 and 0 < bh <= 1):
            is_ok = False; break
        if np.any(pts < 0) or np.any(pts > 1):
            is_ok = False; break
        if min(bw * w_px, bh * h_px) < MIN_SHORT_SIDE_PX:
            is_ok = False; break

        bx1, by1 = (cx - bw / 2.0) * w_px, (cy - bh / 2.0) * h_px
        bx2, by2 = (cx + bw / 2.0) * w_px, (cy + bh / 2.0) * h_px
        px1, py1 = pts[:, 0].min() * w_px, pts[:, 1].min() * h_px
        px2, py2 = pts[:, 0].max() * w_px, pts[:, 1].max() * h_px
        if max(abs(bx1 - px1), abs(by1 - py1), abs(bx2 - px2), abs(by2 - py2)) > MAX_POLY_DIFF_PX:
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
        resolutions.add((w_px, h_px))
        rec = row.to_dict()
        rec["n_instances"] = n_inst
        rec["n_small"] = n_small
        rec["n_med"] = n_med
        rec["n_large"] = n_large
        rec["n_center"] = n_center
        rec["n_outer"] = n_outer
        rec["n_trunc"] = n_trunc
        # 极大提高 Large (>10%) 权重，强烈惩罚纯 Medium (1-10%) 图像
        rec["score"] = (
            10.0
            + 50.0 * n_large
            + 5.0 * n_small
            - 15.0 * n_med
            + 2.0 * n_outer
            + 1.0 * n_trunc
            + np.random.uniform(0, 0.5)
        )
        valid_rows.append(rec)

df_valid = pd.DataFrame(valid_rows)
print(f"[1/4] 原始合规池 total Large 实例数: {df_valid['n_large'].sum()} 个 (共 {len(df_valid)} 张图)")

# ==================== 4. R11 智能去重（优先保护含 Large 目标的图，控制总重复 <= 1.5%） ====================
df_valid = df_valid.sort_values(by="score", ascending=False).reset_index(drop=True)
kept_hashes = []
keep_mask = []
protected_dups = 0

for _, row in df_valid.iterrows():
    img_path = os.path.join(RAW_DATASET_DIR, "images", row["image"])
    with Image.open(img_path) as im:
        h = imagehash.phash(im)
    is_dup = any((h - kh) <= PHASH_THRESHOLD for kh in kept_hashes)
    if not is_dup:
        kept_hashes.append(h)
        keep_mask.append(True)
    elif row["n_large"] > 0 and protected_dups < MAX_ALLOWED_DUPS:
        # 豁免少数包含大目标的近景图（R11 允许 <= 20 张重复）
        kept_hashes.append(h)
        keep_mask.append(True)
        protected_dups += 1
    else:
        keep_mask.append(False)

df_clean = df_valid[keep_mask].copy().reset_index(drop=True)
print(f"[2/4] 智能去重后剩余: {len(df_clean)} 张 (含 Large 实例 {df_clean['n_large'].sum()} 个, 豁免大目标近重复 {protected_dups} 张)")

# ==================== 5. 分层目标抽样至严格 1,000 张 ====================
selected_dfs = []

# M2 取 325 张（R4 允许 300-330），尽量压低单图过多 Medium 实例，保住 R2 (±3% 容差)
m2_quotas = {2: 125, 3: 85, 4: 60, 5: 55}  # 合计 325 张 (12.5% / 8.5% / 6.0% / 5.5%，全在 R2 容差内)
m2_pool = df_clean[df_clean["mode"] == "M2"]

actual_m2_selected = 0
for k, target_n in m2_quotas.items():
    sub = m2_pool[m2_pool["n_instances"] == k].sort_values(by="score", ascending=False)
    take = min(len(sub), target_n)
    selected_dfs.append(sub.head(take))
    actual_m2_selected += take

if actual_m2_selected < 325:
    already_imgs = set(pd.concat(selected_dfs)["image"])
    rem_m2 = m2_pool[(~m2_pool["image"].isin(already_imgs)) & (m2_pool["n_instances"] >= 2)]
    extra_take = min(len(rem_m2), 325 - actual_m2_selected)
    selected_dfs.append(rem_m2.sort_values(by="score", ascending=False).head(extra_take))
    actual_m2_selected += extra_take

# 自动模式取 675 张 (Bin 1 = 67.5%，在 70% ± 3% 容差内)
auto_total_target = 1000 - actual_m2_selected
auto_modes = ["M1", "M3", "M4", "M5"]
auto_pool = df_clean[df_clean["mode"].isin(auto_modes)]

# 先保证每个自动模式至少 105 张 (>= 10% R4 要求)，剩余名额全池按 score 最高（全选大目标与小目标，少选 Medium）自由竞争！
min_each = 105
forced_dfs = []
used_auto_imgs = set()

for m in auto_modes:
    sub = auto_pool[auto_pool["mode"] == m].sort_values(by="score", ascending=False).head(min_each)
    forced_dfs.append(sub)
    used_auto_imgs.update(sub["image"])

rem_needed = auto_total_target - sum(len(d) for d in forced_dfs)
rem_auto_pool = auto_pool[~auto_pool["image"].isin(used_auto_imgs)].sort_values(by="score", ascending=False)
selected_dfs.extend(forced_dfs)
selected_dfs.append(rem_auto_pool.head(rem_needed))

df_final = pd.concat(selected_dfs, ignore_index=True)
assert len(df_final) == 1000, f"最终数量为 {len(df_final)}，未达到 1000！"

# ==================== 6. 写入干净的交付目录 ====================
if os.path.exists(FINAL_DATASET_DIR):
    shutil.rmtree(FINAL_DATASET_DIR)

for sub in ["images", "labels", "labels_seg"]:
    os.makedirs(os.path.join(FINAL_DATASET_DIR, sub), exist_ok=True)

for _, row in df_final.iterrows():
    img_name = row["image"]
    stem = os.path.splitext(img_name)[0]
    shutil.copy2(os.path.join(RAW_DATASET_DIR, "images", img_name), os.path.join(FINAL_DATASET_DIR, "images", img_name))
    shutil.copy2(os.path.join(RAW_DATASET_DIR, "labels", f"{stem}.txt"), os.path.join(FINAL_DATASET_DIR, "labels", f"{stem}.txt"))
    shutil.copy2(os.path.join(RAW_DATASET_DIR, "labels_seg", f"{stem}.txt"), os.path.join(FINAL_DATASET_DIR, "labels_seg", f"{stem}.txt"))

if os.path.exists(os.path.join(RAW_DATASET_DIR, "generation")):
    shutil.copytree(os.path.join(RAW_DATASET_DIR, "generation"), os.path.join(FINAL_DATASET_DIR, "generation"))
if os.path.exists(os.path.join(RAW_DATASET_DIR, "data.yaml")):
    shutil.copy2(os.path.join(RAW_DATASET_DIR, "data.yaml"), os.path.join(FINAL_DATASET_DIR, "data.yaml"))

drop_temp_cols = ["n_small", "n_med", "n_large", "n_center", "n_outer", "n_trunc", "score"]
manifest_out = df_final.drop(columns=[c for c in drop_temp_cols if c in df_final.columns])
manifest_out.to_csv(os.path.join(FINAL_DATASET_DIR, "manifest.csv"), index=False)

# ==================== 7. 打印最终验收预览 ====================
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
print(f"  - R11 豁免近重复上限: <= {protected_dups / 1000 * 100:.2f}% (目标 <= 2.00%)")