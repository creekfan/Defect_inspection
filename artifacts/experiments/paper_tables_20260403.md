# 论文实验表格（2026-04-03）

说明：
- 大类路由表基于 `top5` 验证集 `18` 张图。
- 细类 VLM 表基于各细类数据集全量样本，共 `91` 张图。
- 端到端表使用 `top5` 验证集的 `18` 张图，细类结果完全复用已缓存的 `answers_cache.json`，未新增 API 调用。
- 主表默认汇总每个模型的首轮结果；`rerun` 结果暂不并入主表。

## 表1 数据集统计

| Coarse Class | #Images | #Fine Classes |
|---|---:|---:|
| SMD | 21 | 6 |
| THD | 14 | 3 |
| 压接件 | 17 | 3 |
| 结构件 | 20 | 3 |
| 板材外观 | 19 | 6 |
| Total | 91 | 21 |

## 表2 大类路由结果

| Method | Val Size | Coarse Accuracy | Coarse Macro-F1 | Coarse Balanced Acc |
|---|---:|---:|---:|---:|
| CNN-Coarse Baseline | 18 | 88.89 | 88.57 | 90.00 |
| Ours Coarse Router | 18 | 100.00 | 100.00 | 100.00 |

## 表3 细类分类主结果（按数据集）

| Dataset | #Images | Model | Accuracy | Avg Questions / Image |
|---|---:|---|---:|---:|
| SMD | 21 | qwen2.5-vl-32b-instruct | 52.38 | 2.14 |
|  |  | qwen2.5-vl-7b-instruct | 71.43 | 2.43 |
|  |  | qwen3-vl-8b-thinking | 71.43 | 3.71 |
|  |  | qwen3-vl-32b-thinking | 90.48 | 3.57 |
|  |  | qwen3-vl-32b-instruct | 85.71 | 3.33 |
|  |  | qwen3-vl-8b-instruct | 95.24 | 3.62 |
| THD | 14 | qwen2.5-vl-32b-instruct | 35.71 | 2.00 |
|  |  | qwen2.5-vl-7b-instruct | 64.29 | 2.00 |
|  |  | qwen3-vl-8b-thinking | 85.71 | 2.00 |
|  |  | qwen3-vl-32b-thinking | 92.86 | 2.00 |
|  |  | qwen3-vl-32b-instruct | 85.71 | 2.00 |
|  |  | qwen3-vl-8b-instruct | 78.57 | 2.00 |
| 压接件 | 17 | qwen2.5-vl-32b-instruct | 70.59 | 1.65 |
|  |  | qwen2.5-vl-7b-instruct | 88.24 | 1.41 |
|  |  | qwen3-vl-8b-thinking | 82.35 | 1.71 |
|  |  | qwen3-vl-32b-thinking | 88.24 | 1.59 |
|  |  | qwen3-vl-32b-instruct | 100.00 | 1.53 |
|  |  | qwen3-vl-8b-instruct | 94.12 | 1.53 |
| 结构件 | 20 | qwen2.5-vl-32b-instruct | 60.00 | 1.75 |
|  |  | qwen2.5-vl-7b-instruct | 60.00 | 1.45 |
|  |  | qwen3-vl-8b-thinking | 65.00 | 1.75 |
|  |  | qwen3-vl-32b-thinking | 60.00 | 1.60 |
|  |  | qwen3-vl-32b-instruct | 75.00 | 1.75 |
|  |  | qwen3-vl-8b-instruct | 90.00 | 1.65 |
| 板材外观 | 19 | qwen2.5-vl-32b-instruct | 31.58 | 3.84 |
|  |  | qwen2.5-vl-7b-instruct | 68.42 | 2.26 |
|  |  | qwen3-vl-8b-thinking | 73.68 | 2.58 |
|  |  | qwen3-vl-32b-thinking | 84.21 | 2.79 |
|  |  | qwen3-vl-32b-instruct | 89.47 | 3.16 |
|  |  | qwen3-vl-8b-instruct | 78.95 | 2.68 |

## 表4 细类分类主结果（总体）

| Model | Overall Accuracy | Macro Avg Accuracy | Avg Questions / Image | Correct / Total |
|---|---:|---:|---:|---:|
| qwen2.5-vl-32b-instruct | 50.55 | 50.05 | 2.30 | 46 / 91 |
| qwen2.5-vl-7b-instruct | 70.33 | 70.47 | 1.92 | 64 / 91 |
| qwen3-vl-8b-thinking | 74.73 | 75.64 | 2.41 | 68 / 91 |
| qwen3-vl-32b-thinking | 82.42 | 83.16 | 2.36 | 75 / 91 |
| qwen3-vl-32b-instruct | 86.81 | 87.18 | 2.41 | 79 / 91 |
| qwen3-vl-8b-instruct | 87.91 | 87.37 | 2.35 | 80 / 91 |

## 表5 端到端分层结果（Top5 验证集 18 张）

| Fine Model | Coarse Setting | Coarse Correct Rate | Hierarchical Path Accuracy |
|---|---|---:|---:|
| qwen2.5-vl-32b-instruct | Oracle-Coarse | 100.00 | 38.89 |
| qwen2.5-vl-32b-instruct | CNN-Coarse Baseline | 88.89 | 38.89 |
| qwen2.5-vl-32b-instruct | Ours Coarse Router | 100.00 | 38.89 |
| qwen2.5-vl-7b-instruct | Oracle-Coarse | 100.00 | 66.67 |
| qwen2.5-vl-7b-instruct | CNN-Coarse Baseline | 88.89 | 61.11 |
| qwen2.5-vl-7b-instruct | Ours Coarse Router | 100.00 | 66.67 |
| qwen3-vl-8b-thinking | Oracle-Coarse | 100.00 | 55.56 |
| qwen3-vl-8b-thinking | CNN-Coarse Baseline | 88.89 | 44.44 |
| qwen3-vl-8b-thinking | Ours Coarse Router | 100.00 | 55.56 |
| qwen3-vl-32b-thinking | Oracle-Coarse | 100.00 | 83.33 |
| qwen3-vl-32b-thinking | CNN-Coarse Baseline | 88.89 | 72.22 |
| qwen3-vl-32b-thinking | Ours Coarse Router | 100.00 | 83.33 |
| qwen3-vl-32b-instruct | Oracle-Coarse | 100.00 | 88.89 |
| qwen3-vl-32b-instruct | CNN-Coarse Baseline | 88.89 | 77.78 |
| qwen3-vl-32b-instruct | Ours Coarse Router | 100.00 | 88.89 |
| qwen3-vl-8b-instruct | Oracle-Coarse | 100.00 | 94.44 |
| qwen3-vl-8b-instruct | CNN-Coarse Baseline | 88.89 | 83.33 |
| qwen3-vl-8b-instruct | Ours Coarse Router | 100.00 | 94.44 |

## 表6 粗粒度纯 CNN 基线对比

| Method | Val Accuracy | Macro-F1 | Balanced Acc | Correct / Total | Note |
|---|---:|---:|---:|---:|---|
| ResNet18 finetune | 88.89 | 88.57 | 90.00 | 16 / 18 | pretrained backbone + frozen-start finetune |
| EfficientNetV2-S finetune | 77.78 | 77.62 | 80.00 | 14 / 18 | pretrained backbone + frozen-start finetune |

## 表7 粗粒度混合路由器消融

| Method | Val Accuracy | Macro-F1 | Balanced Acc | Correct / Total | Note |
|---|---:|---:|---:|---:|---|
| Single backbone: ResNet18 features | 77.78 | 78.57 | 78.33 | 14 / 18 | logreg, TTA flips, no handcrafted, no post rules |
| Single backbone: EfficientNetV2-S features | 83.33 | 83.78 | 83.33 | 15 / 18 | logreg, TTA flips, no handcrafted, no post rules |
| Dual backbone fusion | 83.33 | 83.14 | 83.33 | 15 / 18 | resnet18 + efficientnet_v2_s, logreg, TTA flips |
| Dual backbone + handcrafted | 94.44 | 94.29 | 95.00 | 17 / 18 | fusion + handcrafted features, no post rules |
| Dual backbone + handcrafted + post rules | 100.00 | 100.00 | 100.00 | 18 / 18 | full hybrid router |

## 表8 当前未补齐实验

| Experiment Block | Status | Missing Reason |
|---|---|---|
| VLM Direct Fine Classification | Pending | 当前仓库只实现了 QA / 规则式细类判别，没有单轮直接细类脚本与缓存结果。 |
| Caption Quality Evaluation | Pending | 缺少人工 caption 参考和属性槽位标注，无法严肃计算 BERTScore / Attribute F1 / Hallucination Rate。 |
| Useful Report Rate | Pending | 依赖 caption 可用性标注，目前只有分类和质检 prompt 生成，没有人工可用性评估集。 |
