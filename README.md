# Replication Package

This document describes how to reproduce the experiments reported in:

> **"Hierarchical Defect Inspection for Few-shot Electronic Manufacturing via Hybrid Coarse Routing and VLM Reasoning"**

---

## Package Contents

```
replication/
├── README.md                          # This file
├── requirements.txt                   # Python dependencies
├── scripts/
│   ├── classification/
│   │   ├── train_top5_classifier.py            # CNN baseline (ResNet, EfficientNet)
│   │   ├── train_top5_feature_classifier.py     # HFCR-RC hybrid classifier
│   │   └── summarize_top5_ablation.py           # Ablation table generation
│   └── vlm_rules/
│       ├── vlm_dialog_api.py                    # Qwen VLM API utilities
│       ├── board_optimize_question_order.py     # Board Appearance    (sequential)
│       ├── structure_optimize_question_order.py # Structural Parts    (exclusion)
│       ├── crimp_optimize_question_order.py     # Crimp Fittings      (exclusion)
│       ├── thd_optimize_question_order.py       # THD                 (gated)
│       ├── board_eval_fixed_order.py            # Fixed-order baseline evaluation
│       ├── build_defect_prompt.py               # Quality report prompt builder
│       ├── run_quality_inspection.py            # End-to-end pipeline
│       └── helpers/
│           ├── generate_experiment_tables.py    # Paper table generator
│           └── extract_order_opt_compare.py     # Cross-model comparison
├── configs/
│   ├── SMD.json                      # IPC inspection rules for SMD
│   ├── THD.json                      # IPC inspection rules for THD
│   ├── crimp.json                    # IPC inspection rules for Crimp Fittings
│   ├── structure.json                # IPC inspection rules for Structural Parts
│   └── board.json                    # IPC inspection rules for Board Appearance
├── artifacts/
│   ├── classification/
│   │   ├── top5_best/
│   │   │   ├── model.joblib           # Trained HFCR-RC model (100% val accuracy)
│   │   │   ├── metrics.json           # Training metrics
│   │   │   └── split.json             # Train/val split indices
│   │   ├── ablation_summary_20260403.json
│   │   └── ablation_summary_20260403.md
│   └── experiments/
│       ├── paper_tables_20260403.json
│       └── paper_tables_20260403.md
```

---

## Requirements

- Python 3.8+
- PyTorch 2.1+ (for CNN backbones)
- Alibaba DashScope API Key (for Qwen VLM access)

```bash
pip install -r requirements.txt
```

Set your API key:

```bash
# Linux/macOS
export DASHSCOPE_API_KEY="your-api-key"

# Windows PowerShell
$env:DASHSCOPE_API_KEY="your-api-key"
```

---

## Reproducing Results

### Step 1: Coarse Router (HFCR-RC) — Table 2

Train the hybrid coarse classifier from scratch:

```bash
python scripts/classification/train_top5_feature_classifier.py train \
    --data-root data \
    --output-dir artifacts/classification/coarse_router \
    --feature-archs resnet18 efficientnet_v2_s \
    --classifier logreg \
    --tta flips \
    --add-handcrafted
```

**Expected output** (from `artifacts/classification/coarse_router/metrics.json`):
```json
{
  "val_accuracy": 1.0,
  "val_macro_f1": 1.0,
  "val_correct": 18,
  "val_total": 18
}
```

The pre-trained model achieving **100.00%** on all three metrics is included at `artifacts/classification/top5_best/model.joblib`.

#### Verify the trained model

```bash
python scripts/classification/train_top5_feature_classifier.py predict \
    --model-path artifacts/classification/top5_best/model.joblib \
    --input data \
    --output-json predictions.json
```

#### CNN Baseline (for comparison)

```bash
python scripts/classification/train_top5_classifier.py train \
    --data-root data \
    --output-dir artifacts/classification/cnn_baseline \
    --model resnet18 \
    --epochs 30 --batch-size 8 --freeze-backbone
```

**Expected**: val_accuracy ≈ 88.89% (no handcrafted features, no post-rules)

#### Ablation Study

```bash
python scripts/classification/summarize_top5_ablation.py
```

Generates a combined ablation summary matching the paper's Table 3 / Hybrid Router Ablation.

---

### Step 2: Fine-Grained VLM Classification (TAR-VLM) — Table 5

Run structured question-answering experiments on each dataset:

```bash
# Sequential early stopping (Board Appearance)
python scripts/vlm_rules/board_optimize_question_order.py \
    --api-key $env:DASHSCOPE_API_KEY \
    --model qwen3-vl-8b-instruct \
    --data-root data/板材外观

# Exclusion-based routing (Structural Parts)
python scripts/vlm_rules/structure_optimize_question_order.py \
    --api-key $env:DASHSCOPE_API_KEY \
    --model qwen3-vl-8b-instruct \
    --data-root data/结构件

# Exclusion-based routing (Crimp Fittings)
python scripts/vlm_rules/crimp_optimize_question_order.py \
    --api-key $env:DASHSCOPE_API_KEY \
    --model qwen3-vl-8b-instruct \
    --data-root data/压接件

# Gated decision tree (THD)
python scripts/vlm_rules/thd_optimize_question_order.py \
    --api-key $env:DASHSCOPE_API_KEY \
    --model qwen3-vl-8b-instruct \
    --data-root data/THD
```

Each script outputs an `order_optimization_report.json` containing per-image accuracy and average question count.

Supported models (pass to `--model`):
- `qwen3-vl-8b-instruct` (best overall)
- `qwen3-vl-32b-instruct`
- `qwen3-vl-8b-thinking`
- `qwen3-vl-32b-thinking`
- `qwen2.5-vl-7b-instruct`
- `qwen2.5-vl-32b-instruct`

---

### Step 3: End-to-End Pipeline

Run the complete hierarchical inspection:

```bash
python scripts/vlm_rules/run_quality_inspection.py \
    --image <PATH_TO_IMAGE> \
    --api-key $env:DASHSCOPE_API_KEY \
    --model qwen3-vl-8b-instruct
```

This generates a `<run_name>/` directory with a 7-stage log trace:
1. `01_top5_classification.json` — Coarse category
2. `02_fine_grained_classification.json` — Fine defect class
3. `03_final_prompt.txt` — Generated IPC-based quality prompt
4. `04_final_vlm_raw.txt` — Raw VLM response
5. `05_final_result.json` — Parsed `{是否合格, 判断依据, 缺陷对应风险}`

#### Quality Report Format

```json
{
  "是否合格": "不合格",
  "判断依据": ["焊点表面存在不规则的波纹状纹理"],
  "缺陷对应风险": ["元件连接不良", "机械强度下降"]
}
```

---

### Step 4: Generate Paper Tables

```bash
# Generate full comparison tables (Table 5 in paper)
python scripts/vlm_rules/helpers/generate_experiment_tables.py

# Extract cross-model comparison LaTeX tables
python scripts/vlm_rules/helpers/extract_order_opt_compare.py
```

Pre-generated results are available in `artifacts/experiments/paper_tables_20260403.md`.

---

## Dataset EMDI-21

The package includes the full dataset: **91 images** across **5 coarse categories** and **21 fine-grained defect classes** from real electronic manufacturing production lines.

```
data/
├── SMD/                    # 21 images, 6 fine classes
│   ├── SMD引脚桥接/         # Pin Bridging
│   ├── SMD胶点/             # Glue Dots
│   ├── SMD焊锡毛刺/          # Solder Burrs
│   ├── SMD受扰焊点/          # Disturbed Solder Joints
│   ├── SMD旋出/             # Spin Out
│   └── SMD元件损坏/          # Component Damage
├── THD/                    # 14 images, 3 fine classes
│   ├── THD引线/             # Lead Forming
│   ├── THD焊点/             # Welding Cracks
│   └── THD元件损伤/          # Component Damage
├── 压接件/                  # 17 images, 3 fine classes
│   ├── 针体/                # Needle Appearance
│   ├── 壳体缺陷/             # Shell Defects
│   └── 金手指/               # Goldfinger Appearance
├── 结构件/                  # 20 images, 3 fine classes
│   ├── 端子/                # Terminal
│   ├── 导线/                # Wire Installation
│   └── 安装孔/               # Hole Defects
└── 板材外观/                # 19 images, 6 fine classes
    ├── 板边分层/             # Edge Delamination
    ├── 导体/                # Conductor Etching
    ├── 变形/                # Deformation
    ├── 气泡/                # Bubble
    ├── 烧痕/                # Burn Marks
    └── 污染/                # Contamination
```

---

## Key Results Summary

| Experiment | Paper Table | Best Result |
|:---|---:|---:|
| Coarse Routing (5-class) | Table 2 | **100.00%** accuracy (HFCR-RC) |
| Fine-Grained VLM Classification | Table 5 | **87.91%** weighted accuracy (qwen3-vl-8b) |
| End-to-End Hierarchical Path | Table 4 | **94.44%** (HFCR-RC + qwen3-vl-8b) |
| Coarse Router Ablation | Table 3 | 77.78% → 94.44% → **100.00%** |

---

## License

Code: MIT License. Dataset images: proprietary, available upon request for academic use.

## Citation

```bibtex
@article{sun2026hierarchical,
  title={Hierarchical Defect Inspection for Few-shot Electronic Manufacturing
         via Hybrid Coarse Routing and VLM Reasoning},
  author={Sun, Wenyun and Fan, Jingxi},
  journal={Under review},
  year={2026}
}
```
