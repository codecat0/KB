---
type: concept
aliases: [STUNet, STU-Net, STU-Net Base]
---

# STUNet

## 定义
Huang et al.（2023）提出的可扩展可迁移 3D 医学图像分割网络（UNet 变体），在 TotalSegmentator 等大规模数据上做监督预训练，提供不同规模（Tiny/Small/Base/Large/Huge）的预训练权重。

## 核心要点
1. UNet 式编码器-解码器；Base 版本是 RibFrac Challenge 中 FracNet+ 采用的配置（窗口 $R=128$）。
2. 可通过全模型微调迁移到下游任务，受益于大规模 CT 预训练特征。
3. 与任务特定解剖先验（如 RibSeg 肋骨分割）互补：预训练主要提升敏感度，对假阳性抑制有限（RibFrac Challenge Table IV：FROC 80.81→81.59 vs RibSeg 融合 83.27）。

## 代表工作
- [[Deep Rib Fracture Instance Segmentation and Classification from CT on the RibFrac Challenge|RibFrac Challenge]]: FracNet+ 体素分支用预训练 STUNet Base（TotalSegmentator 预训练全模型微调）。

## 相关概念
- [[TotalSegmentator]]
- [[3D U-Net]]
- [[U-Net]]
