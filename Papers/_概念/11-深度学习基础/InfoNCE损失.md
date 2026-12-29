---
type: concept
aliases: [InfoNCE, InfoNCE Loss, 对比损失]
---

# InfoNCE损失

## 定义
对比学习中的经典损失：对锚点样本，用温度缩放的余弦相似度做 softmax，最大化正对相似度并最小化负对相似度（等价于把正对当作正确类别的交叉熵）。

## 数学形式
$$
\mathcal{L}_{\text{pix}}(i)=-\log\frac{\sum_{j\in\chi^+}\exp\left(\cos(x_i,x'_j)/\tau\right)}{\sum_{j\in\chi^+}\exp\left(\cos(x_i,x'_j)/\tau\right)+\sum_{k\in\chi^-}\exp\left(\cos(x_i,x'_k)/\tau\right)}
$$

## 核心要点
1. $\tau$ 为温度系数，取值越小 softmax 分布越尖锐。
2. 负样本集合（队列或批量内其它像素）的规模与质量对效果关键。
3. [[SA-FracNet]] 将其逐像素化：正/负像素按 3D 空间欧氏距离阈值 $\lambda$ 划分，$\tau=0.3$，并在重叠区域两侧对称平均（Eq. (2)–(3)）。

## 代表工作
- [[SA-FracNet]]: Eq. (2) 逐像素 InfoNCE 与 Eq. (3) 重叠区域总对比损失。
- MoCo-v2、SimCLR 等对比学习框架均使用 InfoNCE。

## 相关概念
- [[像素级对比学习]]
- [[MoCo-v2]]
- [[动量编码器]]
