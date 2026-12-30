---
type: concept
aliases: [Contrastive Language-Image Pretraining, 对比语言-图像预训练]
---
# CLIP

## 定义
OpenAI 提出的对比式视觉-语言预训练模型：图像编码器与文本编码器在共享嵌入空间中做图文配对对比学习；其图像编码器广泛作为 LVLM 的视觉骨干（亦被医学版 UniMed-CLIP、BiomedCLIP 等扩展到医学图像）。

## 数学形式
对称对比损失（InfoNCE）：
$$
\mathcal{L} = -\frac{1}{2B}\sum_{i=1}^{B}\left[\log\frac{\exp(\mathrm{sim}(v_i,t_i)/\tau)}{\sum_j \exp(\mathrm{sim}(v_i,t_j)/\tau)} + \log\frac{\exp(\mathrm{sim}(t_i,v_i)/\tau)}{\sum_j \exp(\mathrm{sim}(t_i,v_j)/\tau)}\right]
$$

## 核心要点
1. ViT 编码器输出为 patch 级 token 序列；上层特征偏向全局语义，空间细节（边界、纹理）较弱。
2. 全局特征（[CLS]）与任意类别的文本提示可直接分类，但 patch 特征对像素级定位支持有限，催生了"上采样 + 查询解码器"等改造。
3. 医学 LVLM 常用冻结的 CLIP 类编码器并在其上训练投影器（如 LLaVA-Med、MedSIGHT）。
4. 医学专用 CLIP（如 UniMed-CLIP）在医学图文对上预训练，跨模态检索与理解通常优于通用 CLIP。

## 代表工作
- [[MedSIGHT]]: 采用冻结的 UniMed-CLIP（ViT-L/14）作为视觉编码器；论文指出现有 Med-LVLMs 仅依赖 CLIP patch 特征会丢失空间细节，因此在其上再加区域感知器。

## 相关概念
- [[Vision Transformer]]
- [[医学大视觉语言模型]]
- [[区域感知器]]
