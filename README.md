# Digital Factory Project — Synthetic Dataset Generation & Validation
GitHub Repository: https://github.com/ylhhh4/Digital_Factory_Project

## 1. Repository Structure

```text
Digital_Factory_Project/
├── vebjs_yolo.py                        # VEB.js JSON to YOLO format converter & visual inspection tool
├── analysis.ipynb                       # Automated dataset quality validation (R1–R11 requirements)
├── FMS-02_M2.json                       # Custom M2 multi-instance scene configuration
├── FMS-02.json                          # Base scene configuration
├── scene_env_M*.json                    # Environment & camera sampling configs for modes M1–M5
└── 11106655_pallet_part00_phase20/
    ├── pilot/                           # Pilot test raw JSON exports
    └── generation/                      # Full-scale raw JSON exports
```

---

## 2. Environment Setup

Create and activate the Conda environment (Python 3.10 recommended) and install required packages:

```bash
conda create -n df-vebjs python=3.10 -y
conda activate df-vebjs
pip install numpy opencv-python pillow imagehash jupyter nbconvert matplotlib pandas
```

> **Note (Git Bash on Windows):** If `conda activate` is not initialized in Git Bash, initialize Conda first (e.g., `source /d/Anaconda/etc/profile.d/conda.sh && conda activate df-vebjs`).

---

## 3. Data Generation in VEB.js

1. Open VEB.js using the scene URL:
   - **Base Scene:**  
     https://digital-factory.io/vebjs/?inputscene=https://murgo-polimi.github.io/VEB.js-FMS-00/scenes/UC/FMS-02.json&repoMod3d=https://murgo-polimi.github.io/VEB.js-FMS-00/models/FMS/GLB/
   - **Custom M2 Multi-Instance Scene:**  
     https://digital-factory.io/vebjs/?inputscene=https://raw.githubusercontent.com/ylhhh4/Digital_Factory_Project/main/FMS-02_M2.json&repoMod3d=https://murgo-polimi.github.io/VEB.js-FMS-00/models/FMS/GLB/
2. Load the corresponding environment configuration files (`scene_env_M*.json`) for each generation mode (**M1–M5**) and export the generated `.json` files into `11106655_pallet_part00_phase20/generation/`.

---

## 4. Full-Scale Reproduction Pipeline

### Step 1: Convert VEB.js JSON to YOLO Dataset (Detection & Segmentation)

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

### Step 2: Random Visual Inspection
Generate overlay visualizations on 30 randomly sampled images to verify bounding boxes and segmentation masks:
```bash
python vebjs_yolo.py show 11106655_pallet_part00_phase20 -n 30 -o overlays_generation
```

### Step 3: Run Quality Validation (`analysis.ipynb`)
Execute the analysis notebook to verify all 11 dataset requirements (**R1–R11**):
```bash
jupyter nbconvert --to notebook --execute --inplace analysis.ipynb
```

```bash
python build_final_1000.py
```



---

## 5. Pilot Test (Optional Quick Verification)

To verify the pipeline on the smaller pilot subset before full-scale execution:

```bash
# Convert pilot data
python vebjs_yolo.py veb2yolo 11106655_pallet_part00_phase20/pilot/M*.json \
  -o 11106655_pallet_part00_phase20 \
  --task both \
  --rename K05=pallet_part00_phase20 K06=pallet_part00_phase20 K06_copy1=pallet_part00_phase20 K06_copy2=pallet_part00_phase20 K06_copy3=pallet_part00_phase20

# Visual check
python vebjs_yolo.py show 11106655_pallet_part00_phase20 -n 30 -o overlays_pilot
```
```