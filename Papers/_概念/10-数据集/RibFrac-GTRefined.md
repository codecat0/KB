---
type: concept
aliases: [RibFrac-GTRefined, GTRefined, RibFrac GTRefined 数据集]
---

# RibFrac-GTRefined

## 定义
RibFrac-GTRefined 是 [[RF-DTR]] 作者在公开 [[RibFrac]] 数据集基础上，利用 RibSeg v2 的肋骨标注修正肋骨骨折掩膜后得到的自建高质量版本，目的是降低原始标注的噪声、更好反映真实临床骨折形态（RF-DTR §4.1、补充 §D）。

## 核心要点
1. **构建方式**：以 RibFrac 原始骨折标注为基础，结合 RibSeg v2（Jin et al., TMI 2023）的肋骨标注做修正；具体细节在补充 §D（本笔记未读）。
2. **作用**：论文在两个数据集上分别评测；作者称 GTRefined 更贴近临床、更能体现其方法的鲁棒性。
3. **数值变化（RF-DTR Table 1/3）**：
   - 空间域（FracNet/UNETR/UNETR++）的 Dice 在 GTRefined 上基本不变或略降（如 UNETR 0.737→0.731）；
   - 频域方法明显上升：PatchDCT 0.694→0.767（+7.3pt），RF-DTR 0.760→0.787（+2.7pt）。
   说明修正标注系统性抬升了频率域 token 回归方法的 Dice；因此「GTRefined 更难」的说法与表中数值不一致（更准确说是标注质量提升后天花板抬高）。
4. **可比性**：GTRefined 是作者自建版本，论文未说明是否公开；与其它论文自报 Dice 不能直接跨论文排名。

## 代表工作
- [[RF-DTR]]: 构建并在该数据集上报告全部主结果与消融。

## 相关概念
- [[RibFrac]]
- [[PatchDCT]]
- [[Dice系数]]
