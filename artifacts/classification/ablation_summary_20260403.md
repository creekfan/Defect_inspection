# Top5 粗粒度分类器消融（2026-04-03）

说明：
- 所有结果基于同一 `train=73 / val=18` 分层划分。
- `Pure CNN` 来自端到端微调。
- `Hybrid Router` 来自预训练特征 + 轻量分类头路线。

## 表1 纯 CNN 基线对比

| Method | Val Accuracy | Macro-F1 | Balanced Acc | Correct / Total | Note |
|---|---:|---:|---:|---:|---|
| ResNet18 finetune | 88.89 | 88.57 | 90.00 | 16 / 18 | pretrained backbone + frozen-start finetune |
| EfficientNetV2-S finetune | 77.78 | 77.62 | 80.00 | 14 / 18 | pretrained backbone + frozen-start finetune |

## 表2 混合路由器消融

| Method | Val Accuracy | Macro-F1 | Balanced Acc | Correct / Total | Note |
|---|---:|---:|---:|---:|---|
| Single backbone: ResNet18 features | 77.78 | 78.57 | 78.33 | 14 / 18 | logreg, TTA flips, no handcrafted, no post rules |
| Single backbone: EfficientNetV2-S features | 83.33 | 83.78 | 83.33 | 15 / 18 | logreg, TTA flips, no handcrafted, no post rules |
| Dual backbone fusion | 83.33 | 83.14 | 83.33 | 15 / 18 | resnet18 + efficientnet_v2_s, logreg, TTA flips |
| Dual backbone + handcrafted | 94.44 | 94.29 | 95.00 | 17 / 18 | fusion + handcrafted features, no post rules |
| Dual backbone + handcrafted + post rules | 100.00 | 100.00 | 100.00 | 18 / 18 | full hybrid router |
