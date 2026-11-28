# Digital_Factory
https://github.com/ylhhh4/Digital_Factory_Project

## Environment Setup

Activate the Conda environment before running any scripts below:

```bash
conda activate df-vebjs
```

**Note (Git Bash on Windows):** If `conda activate` is not initialized in Git Bash, run:
```bash
source /d/Anaconda/etc/profile.d/conda.sh && conda activate df-vebjs
```

## Pilot Test

### To run

**Linux / Macos / Git Bash:**
```bash
python vebjs_yolo.py veb2yolo 11106655_pallet_part00_phase20/pilot/M*.json -o 11106655_pallet_part00_phase20 --task both --rename K05=pallet_part00_phase20 K06=pallet_part00_phase20 K06_copy1=pallet_part00_phase20 K06_copy2=pallet_part00_phase20 K06_copy3=pallet_part00_phase20
```

or

**Powershell:**
```powershell
python vebjs_yolo.py veb2yolo (Get-ChildItem "11106655_pallet_part00_phase20/pilot/M*.json").FullName -o 11106655_pallet_part00_phase20 --task both --rename K05=pallet_part00_phase20 K06=pallet_part00_phase20 K06_copy1=pallet_part00_phase20 K06_copy2=pallet_part00_phase20 K06_copy3=pallet_part00_phase20
```

### Random Inspection
```bash
python vebjs_yolo.py show 11106655_pallet_part00_phase20 -n 30 -o overlays_pilot
```

### To check the distribution of the images

```bash
python check_dist.py
```

### How to clone objects in M2 mode

Modify the json file or use Ontology

My own link:

https://digital-factory.io/vebjs/?inputscene=https://raw.githubusercontent.com/ylhhh4/Digital_Factory_Project/main/FMS-02_M2.json&repoMod3d=https://murgo-polimi.github.io/VEB.js-FMS-00/models/FMS/GLB/

Professor:

https://digital-factory.io/vebjs/?inputscene=https://raw.githubusercontent.com/ylhhh4/Digital_Factory_Project/main/FMS-02_mod.json&repoMod3d=https://murgo-polimi.github.io/VEB.js-FMS-00/models/FMS/GLB/

### How to use analysis.ipynb
```bash
source /d/Anaconda/etc/profile.d/conda.sh && conda activate df-vebjs
jupyter nbconvert --to notebook --execute --inplace analysis.ipynb
```

## Full-Scale Test

### To run

**Linux / Macos / Git Bash:**
```bash
python vebjs_yolo.py veb2yolo 11106655_pallet_part00_phase20/generation/M*.json -o 11106655_pallet_part00_phase20 --task both --rename K05=pallet_part00_phase20 K06=pallet_part00_phase20 K06_copy1=pallet_part00_phase20 K06_copy2=pallet_part00_phase20 K06_copy3=pallet_part00_phase20
```

or

**Powershell:**
```powershell
python vebjs_yolo.py veb2yolo (Get-ChildItem "11106655_pallet_part00_phase20/generation/M*.json").FullName -o 11106655_pallet_part00_phase20 --task both --rename K05=pallet_part00_phase20 K06=pallet_part00_phase20 K06_copy1=pallet_part00_phase20 K06_copy2=pallet_part00_phase20 K06_copy3=pallet_part00_phase20
```

### Random Inspection
```bash
python vebjs_yolo.py show 11106655_pallet_part00_phase20 -n 30 -o overlays_generation
```