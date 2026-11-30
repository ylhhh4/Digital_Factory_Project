# Replication Instructions — Digital Factory Project Work

**Student Name:** `Yang Lang`  
**Student Code:** `11106655`  
**Assigned Object:** `pallet_part00_phase20.glb` (class name: `pallet_part00_phase20`, class ID: `0`)  
**Assigned Scene:** `FMS-02.json`  
**Repository:** https://github.com/ylhhh4/Digital_Factory_Project

This document provides step-by-step instructions to set up the environment, execute the pipeline, and reproduce the validated 1,000-image YOLO detection and segmentation dataset (`11106655_pallet_part00_phase20_final/`) and all validation figures (`report_figures/`).

---

## 1. Prerequisites & Environment Setup

1. Clone or extract the repository and open a terminal in the **project root** (`Digital_Factory_Project/`):
   ```bash
   git clone https://github.com/ylhhh4/Digital_Factory_Project.git
   cd Digital_Factory_Project
   ```
2. Create and activate the Conda environment from `environment.yaml` (Python 3.10):
   ```bash
   conda env create -f environment.yaml
   conda activate df-vebjs
   ```
   *Alternative manual setup:*
   ```bash
   conda create -n df-vebjs python=3.10 -y
   conda activate df-vebjs
   pip install numpy pandas matplotlib pillow pyyaml imagehash jupyter nbconvert ultralytics
   ```

---

## 2. Repository & Key Files

```text
Digital_Factory_Project/
├── environment.yaml                     # Reproducible Conda/pip environment (df-vebjs)
├── vebjs_yolo.py                        # VEB.js JSON -> YOLO (det + seg) converter & visual inspector
├── build_final_1000.py                  # Deterministic filtering, pHash deduplication & scale balancing
├── FMS-02.json / FMS-02_M2.json         # Base scene & custom multi-instance M2 scene
├── 11106655_pallet_part00_phase20/      # Raw converted YOLO pool (1,593 non-empty images)
│   └── generation/                      # 31 raw VEB.js JSON exports, 17 scene_env_*.json, runs.csv
├── 11106655_pallet_part00_phase20_final/# Final 1,000-image deliverable dataset (all R1–R11 PASS)
├── report_figures/                      # Validation plots (R2–R11) & summary_table.csv
├── analysis.ipynb                       # Automated R1–R11 validation & figure generation notebook
└── report.pdf                       # 5-page technical report
```

---

## 3. Quick Reproduction (From Included Raw VEB.js Exports)

All 31 raw VEB.js JSON exports (`M1_r01.json` … `M5_r03_seed309.json`), environment configs (`scene_env_*.json`), and `runs.csv` are already included under `11106655_pallet_part00_phase20/generation/` (and `11106655_pallet_part00_phase20_final/generation/`). Run all commands below from the **project root**.

### Step 1: Convert Raw VEB.js JSONs to YOLO Format (Detection & Segmentation)

**Linux / macOS / Git Bash:**
```bash
python vebjs_yolo.py veb2yolo 11106655_pallet_part00_phase20/generation/M*.json \
  -o 11106655_pallet_part00_phase20 \
  --task both \
  --rename K05=pallet_part00_phase20 K06=pallet_part00_phase20 K06_copy1=pallet_part00_phase20 K06_copy2=pallet_part00_phase20 K06_copy3=pallet_part00_phase20
```

**Windows PowerShell:**
```powershell
python vebjs_yolo.py veb2yolo (Get-ChildItem "11106655_pallet_part00_phase20/generation/M*.json").FullName `
  -o 11106655_pallet_part00_phase20 `
  --task both `
  --rename K05=pallet_part00_phase20 K06=pallet_part00_phase20 K06_copy1=pallet_part00_phase20 K06_copy2=pallet_part00_phase20 K06_copy3=pallet_part00_phase20
```
*Output:* Creates `11106655_pallet_part00_phase20/{images,labels,labels_seg}/`, `data.yaml`, and `manifest.csv` (1,593 non-empty images from 1,609 raw frames).

### Step 2: Build the Final 1,000-Image Validated Dataset

Run the deterministic curation script (`RANDOM_SEED = 42`):
```bash
python build_final_1000.py
```
This script:
1. Joins `manifest.csv` with `generation/runs.csv` on `source_json`.
2. Filters out images failing R3, R9 (shorter side `< 16.0 px`), or R10 (format errors or box–polygon extent diff `> 2.0 px`).
3. Performs 64-bit perceptual-hash deduplication (`imagehash.phash`, Hamming distance `<= 5`), capping global near-duplicates at `<= 19` (`1.90% <= 2.0%`).
4. Applies stratified quotas (`M2 = 300` across `k=2,3,4,5` as `130/80/45/45`; `700` across `M1, M3, M4, M5`) and closed-loop scale balancing to satisfy R1–R11.
5. Writes the clean deliverable to `11106655_pallet_part00_phase20_final/`.

### Step 3: Run Automated Validation & Generate Report Figures

Execute the validation notebook from the project root:
```bash
jupyter nbconvert --to notebook --execute --inplace analysis.ipynb
```
*(Or open `analysis_final.ipynb` in Jupyter/VS Code with the working directory set to the project root and run all cells.)*

*Output:* Verifies all 11 requirements (**R1–R11**) on `11106655_pallet_part00_phase20_final/` and writes the plots (`R2_*.png` – `R11_*.png`) and `summary_table.csv` into `report_figures/`.

### Step 4: Visual Overlay Inspection (Optional)

To visually inspect bounding boxes (red) and segmentation polygons (green) on 30 random images:
```bash
python vebjs_yolo.py show 11106655_pallet_part00_phase20_final -n 30 -o overlays_final
```

---

## 4. Reproducing Raw Captures from Scratch in VEB.js (Optional)

If you wish to regenerate the raw JSON exports directly in Chrome using VEB.js:

1. **Fix browser viewport** to `1920×1080` and set `Resize Image: 100%` with `Square Image` **unticked** and `Discard occlusions` **ticked** for all runs.
2. **Open the scene:**
   - **M1, M3, M4, M5 (Base Scene):**  
     `https://digital-factory.io/vebjs/?inputscene=https://murgo-polimi.github.io/VEB.js-FMS-00/scenes/UC/FMS-02.json&repoMod3d=https://murgo-polimi.github.io/VEB.js-FMS-00/models/FMS/GLB/`
   - **M2 (Custom Multi-Instance Scene, 2–5 copies):**  
     `https://digital-factory.io/vebjs/?inputscene=https://raw.githubusercontent.com/ylhhh4/Digital_Factory_Project/main/FMS-02_M2.json&repoMod3d=https://murgo-polimi.github.io/VEB.js-FMS-00/models/FMS/GLB/`
3. **Run captures per mode** according to `11106655_pallet_part00_phase20_final/generation/runs.csv`:
   - **M1 (2 runs):** `Artificial background` & `Only selected asset` **unticked**; load `scene_env_M1_r01.json` / `scene_env_M1_r02.json` and run Automatic Capture.
   - **M2 (14 runs):** `Artificial background` & `Only selected asset` **unticked**; tag 2–5 copies (`K05`, `K06`, `K06_copy1`–`K06_copy3`) and capture manually with Fly Camera (`WASD`/`EQ`).
   - **M3–M5 (15 runs):** `Artificial background` & `Only selected asset` **ticked**; load each `scene_env_M{3,4,5}_seed*.json` (`surfaceMode`: `plane`, `cylinder`, `sphere`) and run Automatic Capture.
4. Export each run as JSON into `11106655_pallet_part00_phase20/generation/`, then execute **Section 3 (Steps 1–3)** above.

---

## 5. Expected Verification Results

After completing Section 3, `report_figures/summary_table.csv` and `Writing/analysis_final.ipynb` will report **PASS** on all 11 requirements:

| Req | Metric | Target | Expected Measured Result | Status |
| :--- | :--- | :--- | :--- | :--- |
| **R1** | Dataset size & class | 1,000 images, 1 class | `1000 images, ['pallet_part00_phase20']` | **PASS** |
| **R2** | Instances per image | 70/10/8/6/6% (±3%) | `70.0% / 13.0% / 8.0% / 4.5% / 4.5%` | **PASS** |
| **R3** | Image format | 1 resolution, non-square | `1920×1080 (1 res)` | **PASS** |
| **R4** | Generation-mode mix | M2: 300–330; Auto ≥10% | `M1:129, M2:300, M3:192, M4:241, M5:138` | **PASS** |
| **R5** | Scale ladder | 30/40/30% (±5%) | `29.7% / 44.5% / 25.7%` | **PASS** |
| **R6** | Viewpoint coverage | 24/24 cells covered | `24/24 cells` | **PASS** |
| **R7** | Position in frame | Outer ≥3%, Centre ≤50% | `MinOuter=6.36%, Centre=39.50%` | **PASS** |
| **R8** | Truncation share | 5.0–15.0% of instances | `10.28% (165 / 1,605)` | **PASS** |
| **R9** | Minimum box size | ≥ 16.0 px short side | `21.00 px` | **PASS** |
| **R10** | Label quality | 0 errors, diff ≤ 2.0 px | `0 errors, max diff=2.00 px` | **PASS** |
| **R11** | Near-duplicate rate | ≤ 2.0% (pHash ≤ 5) | `1.90% (19 / 1,000)` | **PASS** |
