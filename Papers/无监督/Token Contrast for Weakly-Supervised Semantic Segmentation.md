---
Date: 2026-12-17
tags:
  - CAM
  - 分割
来源: CVPR
年份: "2023"
机构: 武汉大学计算机学院; JD Explore Academy
Code: https://github.com/rulixiang/ToCo
---

## 1. 摘要总结

弱监督语义分割（WSSS）通常依赖 Class Activation Map（CAM）从图像级标签生成伪标签。传统 CNN 因局部感受野限制，CAM 往往只能激活物体最判别性区域。Vision Transformer（ViT）虽能通过自注意力建模全局依赖，却引入 **over-smoothing** 问题：最终层 patch token 趋于均一化，导致 CAM 语义区分能力下降。

本文提出 **Token Contrast（ToCo）**：

1. **Patch Token Contrast（PTC）**：利用中间层仍保留的语义多样性，生成伪 token 关系，监督最终层 patch token，抑制 over-smoothing，提升 CAM 质量。
    
2. **Class Token Contrast（CTC）**：利用 class token 聚合高层语义的能力，通过对比全局图像与局部不确定区域（以及背景区域）的 class token，强化前景一致性与前景-背景区分度。
    

ToCo 被嵌入单阶段 WSSS 框架，在 PASCAL VOC 和 MS COCO 上显著超越先前单阶段方法，并达到与多阶段方法可比的性能。


## 2. 要解决的问题与研究动机

### 2.1 核心问题

- **CNN CAM 的局部性缺陷**：只能激活最显著区域，难以覆盖完整物体。
    
- **ViT 的 over-smoothing 问题**：自注意力本质是低通滤波器，多层堆叠后 patch token 余弦相似度接近 1，最终层特征几乎均一，导致 CAM 无法区分不同语义区域。
    

### 2.2 观察与动机
![[Token Contrast for Weakly-Supervised Semantic Segmentation-1797491621244.webp]]

论文通过可视化（Figure 2）发现：

- 早期/中间 Transformer 层仍保留较好的语义多样性；
    
- 后期层（尤其接近最后一层）over-smoothing 严重。
    

因此，可利用中间层知识监督最终层，缓解过平滑。同时，class token 天然具备聚合前景语义的能力（参考 DINO、TS-CAM 等工作），可用于进一步区分 CAM 中的低置信区域。

### 2.3 目标

在不修改 ViT 主干结构、不增加推理期额外计算（如梯度）的前提下，提升伪标签质量，使单阶段 WSSS 达到接近多阶段方法的水平。


## 3. 方法拆解

### 3.1 整体框架
![[Token Contrast for Weakly-Supervised Semantic Segmentation-1797491680924.webp]]

ToCo 在 ViT 中插入一个辅助分类层（默认第 10 个 Transformer block），产生辅助 CAM，用于：

- 生成可靠的伪 token 关系（供 PTC）；
    
- 指导局部图像裁剪（供 CTC）。
    

最终 CAM 用于生成伪标签，经 PAR（Pixel-Adaptive Refinement）对齐低层边界后，监督分割解码器。

### 3.2 Patch Token Contrast（PTC）

**目标**：缓解最终层 patch token 的 over-smoothing，使不同语义区域的 token 保持可分性，从而得到高保真 CAM。

#### 3.2.1 动机与中间层选择

ViT 的自注意力具有低通滤波特性，多层堆叠等价于反复空间平滑。论文在 VOC train 上统计各 block 的平均成对余弦相似度，发现：

- 早期层相似度较低，语义多样性好；
    
- 中后层相似度快速升高；
    
- 最末几层几乎接近 1。
    

因此选择**中间偏后**的一层作为知识源：既有足够高层语义，又尚未被完全抹平。对 ViT-B（12 层）默认取 **第 10 层**。

#### 3.2.2 辅助 CAM 与伪 token 标签

1. 中间层 patch tokens $F^m \in \mathbb{R}^{n \times d}$ 经 **Global Max Pooling（GMP）** 聚合后，送入辅助分类头 $\theta^m$，得到辅助分类损失 $L_{cls}^m$（multi-label soft-margin）与辅助 CAM：
    $$  
    M^m = \mathrm{CAM}(F^m, \theta^m)  
    $$
    
2. 用双阈值 $\beta_l < \beta_h$（默认 0.25 / 0.7）将 $M^m$ 划分为三类区域，得到伪 token 标签 $Y^m$：
    
    - **可靠前景**：$M^m > \beta_h$
        
    - **可靠背景**：$M^m < \beta_l$
        
    - **不确定区域**：$\beta_l \le M^m \le \beta_h$（不参与 PTC 对构建）
        

只使用可靠前景/背景，是为了避免噪声伪标签污染对比关系。

**关键张量维度说明**（以 VOC、ViT-B、输入 $448\times448$、patch size 16 为例；B 为 batch size）：

| 符号               | 形状                                                                      | 典型数值                                            | 含义                                |
| ---------------- | ----------------------------------------------------------------------- | ----------------------------------------------- | --------------------------------- |
| 输入图像 X           | $\mathbb{R}^{B \times 3 \times H_0 \times W_0}$                         | $B\times 3\times 448\times 448$                 | 全局视图                              |
| patch 网格 (h,w)   | —                                                                       | $28\times 28$                                   | $H_0/16,\ W_0/16$                 |
| patch 数 n        | —                                                                       | 784                                             | $n=h\cdot w$                      |
| 特征维 d            | —                                                                       | 768                                             | ViT-B `embed_dim`                 |
| 中间层 tokens $F^m$ | $\mathbb{R}^{n \times d} 或 \mathbb{R}^{B \times d \times h \times w}$   | $784\times 768 / B\times 768\times 28\times 28$ | 辅助层输出（论文用前者，源码 `to_2D` 后用后者）      |
| 最终层 tokens F     | 同 $F^m$                                                                 | 同上                                              | 用于 PTC 与最终 CAM                    |
| 辅助头权重 $\theta^m$ | $\mathbb{R}^{C' \times d}$                                              | $20\times 768$                                  | `aux_classifier`；C'=C-1 为前景类数     |
| **辅助 CAM $M^m$** | **$\mathbb{R}^{C' \times h \times w}$（或 $B\times C'\times h\times w$）** | **$20\times 28\times 28$**                      | 每类一张空间激活图，值域经 ReLU+max 归一化到 [0,1] |
| 伪 token 标签 $Y^m$ | $\mathbb{R}^{h \times w}（或 B\times h\times w）$                          | $28\times 28$                                   | 每位置：前景类 id / 背景 0 / 不确定 255       |
| affinity mask    | $\mathbb{R}^{n \times n}（或 B\times n\times n）$                          | $784\times 784$                                 | PTC 正负对：同标为 1，异标为 0，ignore 为 255  |
| class token      | $\mathbb{R}^{d}（或 B\times d）$                                           | 768                                             | ViT 输出的分类 token                   |
| CTC 投影 p,q       | $\mathbb{R}^{D_{\mathrm{proj}}}$                                        | 1024                                            | `CTCHead` 输出维                     |
| 局部裁剪             | $\mathbb{R}^{B \times 3 \times 96 \times 96}$                           | —                                               | CTC 正/负局部视图                       |
| 最终 CAM           | $\mathbb{R}^{C' \times h \times w}$                                     | $20\times 28\times 28$                            | 由最终层 F + `classifier` 得到          |
| 分割预测             | $\mathbb{R}^{B \times C \times H' \times W'}$                           | $B\times 21\times \cdot$                          | decoder 输出（含背景）                   |

补充说明：

- $M^m$ **不是** $n\times d$ 的 token 矩阵，而是 **按类的空间激活图**。
    
- 划分 $Y^m$ 时，通常先对类别维做 $\max$（或按图像级标签选取有效类），得到单通道激活强度图，再与 \beta_l,\beta_h 比较；
    
- PTC 的 $|\cos(F_i,F_j)|$ 在 d 维特征上计算，再与 $n\times n$ 的 affinity mask 对齐。
    

#### 3.2.3 正负对构建与损失形式

- 两个 token 若同属可靠前景或同属可靠背景 → **正对**；
    
- 一个属可靠前景、一个属可靠背景 → **负对**；
    
- 任一端落在不确定区域 → **忽略**。
    

对最终层特征 F 施加：

$$  
\mathcal{L}_{ptc} = \frac{1}{N^+} \sum_{Y_i = Y_j} \big(1 - |\cos(F_i, F_j)|\big) + \frac{1}{N^-} \sum_{Y_i \neq Y_j} |\cos(F_i, F_j)|  
$$

  

**为何用绝对余弦相似度**：原始余弦可取负值，两个方向相反但高度相关的向量会被误判为“已充分分离”。`Abs(CosSim)` 同时压缩正、负相关，更利于真正拉开不同语义。补充实验（Table 6）：

|相似度形式|CAM mIoU|Seg mIoU|
|---|---|---|
|CosSim|36.5|29.6|
|ReLU(CosSim)|63.0|60.1|
|**Abs(CosSim)**|**70.5**|**68.1**|


### 3.3 Class Token Contrast（CTC）

**目标**：在 PTC 已基本解决过平滑之后，进一步区分 CAM 中仍模糊的低置信区域，促使非显著物体区域也被激活。

#### 3.3.1 动机

Class token 在 ViT 中天然聚合全局高层语义（DINO、TS-CAM 等均有验证）。若让“不确定局部区域”的 class token 与全局 class token 对齐，同时与背景局部 class token 拉开，即可把局部非显著区域拉回物体表示空间。

#### 3.3.2 局部视图采样策略

训练时先用多尺度辅助 CAM 生成 ROI mask，再裁剪局部视图，关键逻辑：

- 在不确定区域（ROI）内随机取窗口；
    
- 若窗口内不确定像素占比 **≤ 0.2**，则将该局部视图标为 **负样本（背景）**，`flags=0`；
    
- 否则标为 **正样本（不确定前景）**，`flags=1`；
    
- 默认共约 10 个局部视图（`ncrops=10`）。
    

这样既保证正样本来自“需要被拉回”的区域，又显式提供背景负样本。

#### 3.3.3 投影头与 EMA Teacher

投影头 `CTCHead` 结构类似 DINO：

- 3 层 MLP（hidden 2048 → bottleneck 256）+ GELU；
    
- L2 normalize；
    
- weight-norm 的最后一层映射到 1024 维。
    

存在两套投影头：

- **Student** $P^l$：可学习，处理 global + local；
    
- **Teacher** $P^g$：EMA 更新（默认 momentum $\rho=0.9$），只处理 global，且 stop-gradient。
#### 3.3.4 对比损失形式

`CTCLoss_neg`（简化 InfoNCE，带显式负样本）：

$$  
\mathcal{L}_{ctc} = \frac{1}{N^+} \sum_{q^+} \log \frac{e^{\langle p, q^+ \rangle / \tau}}{e^{\langle p, q^+ \rangle / \tau} + \sum_{q^-} e^{\langle p, q^- \rangle / \tau} + \epsilon}  
$$


其中 p 为 teacher 全局投影，$q^+ / q^-$ 为 student 的正/负局部投影，$\tau$ 默认 0.5。

#### 3.3.5 效果与可视化
![[Token Contrast for Weakly-Supervised Semantic Segmentation-1797492870810.webp]]
![[Token Contrast for Weakly-Supervised Semantic Segmentation-1797492985821.webp]]
- 定量：在 PTC 基础上再加 CTC，最终 CAM 从 62.5% → 67.2% mIoU（Table 4）。
    
- 定性（Figure 7）：全局 class token 主要关注显著物体区域；局部不确定视图的 class token 能关注到全局视图中被忽略的次显著区域；对比后两者表示趋于一致，CAM 激活更完整。
    
- 多类别场景：即使局部只覆盖部分类别，class token 仍可携带多类信息；跨图像的类别共现统计会在优化中起到中和作用，实践中 CTC 在多物体图像上仍然有效。
    

#### 4.3.6 超参敏感性（摘要）

| 超参                  | 较优取值   | 备注                   |
| ------------------- | ------ | -------------------- |
| 局部裁剪尺寸              | $96^2$ | 过小易不含前景，过大易全是显著区     |
| EMA momentum $\rho$ | 0.9    | 0 / 0.99 均略差         |
| 温度 $\tau$           | 0.5    | 控制 logits 锐度         |
| 损失权重 $\lambda_2$    | 0.5    | 与 $\lambda_1=0.2$ 配合 |

#### 4.3.7 InfoNCE 损失细节深探

CTC 的对比目标在论文中写作 InfoNCE 形式（式 4），源码实现（`CTCLoss_neg`）是其**非对称、显式负样本、多正样本**变体。下面按标准 InfoNCE → 论文公式 → 源码逐步对照。

**（1）标准 InfoNCE 回顾**

给定 query q、一个正样本 $k^+$、一组负样本 $\{k^-\}$，温度 $\tau$：

$$  
\mathcal{L}_{\text{InfoNCE}} = -\log \frac{\exp(q \cdot k^+ / \tau)}{\exp(q \cdot k^+ / \tau) + \sum_{k^-} \exp(q \cdot k^- / \tau)}  
$$

本质是：把“识别出真正的正样本”做成一个多分类交叉熵问题，分母包含正样本自身与所有负样本。

**（2）论文中的 CTC 公式**

$$  
\mathcal{L}_{ctc} = \frac{1}{N^+} \sum_{q^+} \log \frac{e^{\langle p^{\top} q^+ / \tau \rangle}}{e^{\langle p^{\top} q^+ / \tau \rangle} + \sum_{q^-} e^{\langle p^{\top} q^- / \tau \rangle} + \epsilon}  
$$

与标准形式的对应关系：

| 角色         | CTC 中的含义                                        |
| ---------- | ----------------------------------------------- |
| query $p$  | **Teacher** 全局 class token 的投影（stop-grad + EMA） |
| 正样本 $q^+$  | **Student** 从不确定区域裁出的局部 class token 投影          |
| 负样本 $q^-$  | **Student** 从背景区域裁出的局部 class token 投影           |
| $\epsilon$ | 数值稳定项（源码用 `1e-4`）                               |

注意论文公式里是 $\log$（正号），等价于标准 InfoNCE 的 $-\log$ 取负后的写法；优化方向仍是**最大化正样本相似度、最小化负样本相似度**。

**（3）与常见对比学习设定的差异**

1. **非对称（Asymmetric）** Query 只来自 Teacher 全局视图，Key 来自 Student 的全局+局部视图。Teacher 不接收梯度，表示更稳定，类似 DINO / MoCo。
    
2. **显式正负，而非“同一图像其它视图即正”** 正负由 ROI mask + 不确定占比阈值（≤0.2 判负）**显式标注**（`flags`），不是简单的“同图正、异图负”。这使 CTC 直接服务于“把不确定区域拉向物体、推离背景”的分割目标。
    
3. **多样本、变长正负集合** 每个图像有多个局部裁剪，正负数量不固定。源码对每个正样本单独写一项 InfoNCE，再平均。
    
4. **无 memory bank / 队列** 负样本仅来自当前图像的背景裁剪，batch 内不跨样本对比，实现简单，也避免引入与当前图像无关的语义。
    

**（4）温度 \tau 的作用**

- $\tau$ 越小，softmax 越“尖”，对难负样本惩罚更强，训练更难、也更易崩。
    
- $\tau$ 越大，分布更平滑，梯度更稳但区分力下降。
    
- 论文默认 $\tau=0.5$（源码 `args.temp`），消融显示 0.1～0.8 均可工作，0.5 最佳。
    

**（5）与 PTC 损失的对比**

| 维度     | PTC                       | CTC (InfoNCE)            |
| ------ | ------------------------- | ------------------------ |
| 对比对象   | 最终层 **patch tokens** 两两之间 | **class token** 全局 vs 局部 |
| 监督信号来源 | 中间层伪标签的同/异类关系             | ROI 裁剪的正/负 flags         |
| 损失形式   | 绝对余弦的吸引/排斥（非归一化 softmax）  | 归一化 softmax 交叉熵（InfoNCE） |
| 主要解决   | over-smoothing（token 均一化） | 低置信区域激活不完整               |
| 是否用温度  | 否                         | 是（$\tau$）                |

二者互补：PTC 在 token 空间维持多样性，CTC 在语义空间把局部不确定区域对齐到全局物体。

**（6）实现时的注意点**

- Teacher 必须 `detach` + EMA，否则易出现表征坍塌（collapse）。
    
- 正负样本比例受裁剪策略影响；不确定区域过少时负样本会偏多，可适当调低“≤0.2”阈值或增加正样本采样次数。
    
- 当前实现按样本 for-loop，batch 较大时略慢，可向量化，但逻辑上与论文一致。
    

#### 3.3.8 CTC 负样本挖掘策略深入分析

CTC 的效果高度依赖**负样本是否真的是背景**。若把含物体的局部误标为负，会把前景表示推开，反而伤害激活完整性。ToCo 采用的是**基于辅助 CAM 的硬挖掘 + 事后比例校验**，而不是随机裁剪或跨图负样本。下面按数据流拆解。

**（1）三值 ROI Mask 的定义**

先由辅助 CAM 得到每像素最大激活值 `cam_value`，再阈值化：

| `roi_mask` 值 | 含义           | 来源阈值（默认）             |
| ------------ | ------------ | -------------------- |
| 0            | 可靠背景         | $\le \beta_l$（0.25）  |
| 1            | 不确定（待挖的正样本池） | $(\beta_l, \beta_h)$ |
| 2            | 可靠前景（高置信物体）  | $\ge \beta_h（0.7）$   |

与 PTC 的伪标签划分一致，保证两套模块对“可信区域”的理解相同。

**（2）候选点采样：优先不确定+背景，避开高置信前景中心**

设计意图：

- **主动避开可靠前景中心**（值=2），因为高置信物体区域不需要再被“拉近”，且若当负样本会污染对比。
    
- `margin = crop_size//2` 保证裁剪窗口不越界。
    
- 候选不足（例如整图几乎被高激活占满）时退化为随机裁剪，避免无样本。
    

**（3）事后比例校验：真正决定正/负标签**

采样中心后，对每个 $96\times96$ 窗口统计不确定像素占比：

    
- 若窗口几乎全是背景（0），sum 很小 → 负样本。
	
- 若含较多不确定（1）或少量前景（2），sum 容易 >0.2 → 正样本。
        
- 阈值 **0.2** 是经验值：过严（更小）→ 负样本更“纯”但数量变少；过松 → 负样本可能混入物体碎片。
    

**（4）策略本质：Intra-image Hard Negative Mining**

|特性|说明|
|---|---|
|范围|**图像内（intra-image）**，不跨 batch、不用 memory bank|
|难度|负样本来自“当前图中看起来像背景、但可能靠近物体边界”的区域，比随机背景更难、更有信息量|
|动态性|随辅助 CAM 训练过程变化：早期 CAM 粗糙 → 负样本较易；后期 CAM 变好 → 负样本更贴近真实难点|
|与正样本的耦合|正负来自同一套 ROI 与同一次随机采样，分布匹配，减少 domain gap|

这与检测中的 hard negative mining、或对比学习中的 hard negative 思想一致，但完全由弱监督 CAM 驱动，无需额外标注。

**（5）失效模式与鲁棒性**

1. **辅助 CAM 早期很差** 几乎全图被标成不确定或全背景 → 负样本过少或过“易”。ToCo 用前 2000 iter 的 warmup（只开 cls + ptc + ctc，暂缓 seg）缓解。
    
2. **小物体 / 多物体拥挤** 不确定区域碎片化，随机中心可能落在物体边缘，窗口内混入前景却仍被标负（若 sum 仍 ≤0.2）。绝对余弦的 PTC 与多尺度 CAM 可部分抵消此类噪声。
    
3. **阈值 0.2 与 mask.sum() 的耦合** 因 sum 计入了值为 2 的前景像素，含少量高激活的窗口更容易被判为正，这在实践中偏保守（宁可少负、勿伤前景），符合“负样本纯度优先”的原则。
    
4. **无跨图负样本** 优点：实现简单、无类别冲突；缺点：负样本多样性受单图背景限制。对 VOC/COCO 这类场景图通常背景已足够丰富。
    

**（6）与其它 WSSS / 对比方法的比较**

|方法|负样本来源|是否依赖 CAM|备注|
|---|---|---|---|
|随机裁剪|任意位置|否|易把物体当负|
|跨图对比（如某些 prototype 方法）|其它图像|否/弱|可能引入类别冲突|
|**ToCo CTC**|当前图背景/低激活区 + 比例校验|**是**|与分割目标对齐的硬负样本|
|显著性先验|显著图反区|间接|需额外 saliency 模型|


### 3.4 总体训练目标

$$  
\mathcal{L}_{\text{ToCo}} = \mathcal{L}_{cls} + \mathcal{L}_{cls}^m + \lambda_1 \mathcal{L}_{ptc} + \lambda_2 \mathcal{L}_{ctc}  
$$


单阶段框架再加入分割损失与正则化损失：

$$  
\mathcal{L} = \mathcal{L}_{\text{ToCo}} + \lambda_3 \mathcal{L}_{seg} + \mathcal{L}_{reg}  
$$

  

默认权重：$\lambda_1=0.2,\ \lambda_2=0.5,\ \lambda_3=0.1$。

分割解码器为简单的两层 3×3 卷积（dilation=5）+ 1×1 预测层；伪标签经 PAR 模块对齐边界后用于监督。


## 4. 训练或推理流程

### 4.1 训练流程（单阶段）

```mermaid
sequenceDiagram
    participant Data as 数据加载
    participant ViT as ViT Encoder
    participant PTC as PTC
    participant CTC as CTC
    participant Dec as 分割 Decoder
    participant Loss as 总损失

    Data->>ViT: 全局图像 + 多裁剪局部图像
    ViT->>ViT: 前向（中间层 + 最终层）
    ViT->>PTC: 最终层特征 + 辅助伪标签
    PTC->>Loss: L_ptc
    ViT->>CTC: class token + 局部视图
    CTC->>Loss: L_ctc
    ViT->>Dec: 最终特征 → 分割预测
    Dec->>Loss: L_seg + L_reg
    Loss->>ViT: 反向传播（AdamW）
```

- 优化器：AdamW，学习率线性 warmup 至 6e-5，再 polynomial decay。
    
- VOC：batch size 4，总迭代 20k；COCO：batch size 8，总迭代 80k。
    
- 数据增强：全局/局部多裁剪策略参考 DINO。
    
### 4.2 推理流程

1. 前向得到最终 CAM。
    
2. Multi-scale 测试 + Dense CRF 后处理。
    
3. 输出语义分割结果。
    

无需提取注意力梯度或修改 ViT 结构，推理简洁。

---

## 5. 实验设置与关键结果

### 5.1 实验设置摘要

- **数据集**：VOC 2012 增强版（train 10582，val 1449，test 1456）；COCO 2014（约 82k/40k）。
    
- **评价指标**：mIoU。
    
- **骨干**：ViT-B / DeiT-B（ImageNet-1k 或 ImageNet-21k 预训练）。
    
- **默认超参**：辅助层 10；$\beta_l=0.25,\beta_h=0.7$；局部裁剪 $96^2$；EMA momentum 0.9；温度 $\tau=0.5$。
    

### 5.2 伪标签质量
![[Token Contrast for Weakly-Supervised Semantic Segmentation-1797493944241.webp]]
![[Token Contrast for Weakly-Supervised Semantic Segmentation-1797493827093.webp]]

ToCo 在 VOC train/val 上显著优于先前方法，包括同样使用 ViT 的 ViT-PCM。

### 6.3 语义分割结果
![[Token Contrast for Weakly-Supervised Semantic Segmentation-1797493850233.webp]]

|方法类型|方法|VOC val|VOC test|COCO val|
|---|---|---|---|---|
|单阶段|AFA|66.0|66.3|38.9|
|单阶段|SLRNet|67.2|67.6|35.0|
|**单阶段**|**ToCo (ViT-B)**|**69.8**|**70.5**|**41.3**|
|**单阶段**|**ToCo† (ViT-B†)**|**71.1**|**72.2**|**42.3**|
|多阶段 (仅图像级)|MCTformer|71.9|71.6|42.0|

ToCo 单阶段结果已超过多数仅用图像级标签的多阶段方法，接近使用额外显著性图（I+S）的多阶段方法。

### 6.4 消融实验
![[Token Contrast for Weakly-Supervised Semantic Segmentation-1797493873831.webp]]

| 组件          | 最终 CAM mIoU | 辅助 CAM mIoU | 分割 mIoU  |
| ----------- | ----------- | ----------- | -------- |
| 仅 $L_{cls}$ | 27.8        | –           | –        |
| + 辅助分类      | 27.9        | 53.8        | –        |
| + PTC       | **62.5**    | 57.8        | –        |
| + CTC       | 67.2        | 60.7        | –        |
| $+ L_{seg}$ | 69.9        | 61.2        | 66.6     |
| $+ L_{reg}$ | **70.5**    | 62.5        | **68.1** |

PTC 是解决 over-smoothing 的关键，带来质的飞跃；CTC 进一步提升完整性。

### 6.5 其他分析

- 辅助层选择：第 10 层最佳（过早语义不足，过晚已过平滑）。
    
- 局部裁剪尺寸：$96^2$ 最优。
    
- EMA momentum：0.9 最优。
    
- 在 ViT-S / ViT-L 上同样有效，证明方法通用。
    

---

## 6. 亮点、局限、适用边界

### 亮点

1. **精准定位问题**：首次系统指出并解决 ViT 在 WSSS 中的 over-smoothing 问题。
    
2. **轻量且有效**：不修改主干、不增加推理开销，仅通过中间层监督与 class token 对比即可大幅提升伪标签质量。
    
3. **单阶段竞争力强**：单阶段结果已接近甚至超过部分多阶段方法。
    
4. **源码完整**：官方实现清晰，PTC/CTC 损失与 EMA 机制可直接复现。
    

### 局限

1. 对辅助层位置敏感，需要针对不同 ViT 深度进行调参。
    
2. CTC 在多类别共存且局部裁剪只覆盖部分类别时，目标并非完美（论文已讨论，但依赖数据集统计中和）。
    
3. 仍依赖 PAR 与 CRF 等后处理才能达到最佳性能。
    
4. 主要在 ViT 系列验证，对其他 Transformer 变体（如 Swin、PVT）的迁移性未充分探索。
    

### 适用边界

- 适用于以 ViT 为骨干、仅有图像级标签的 WSSS 场景。
    
- 对需要高完整性激活的物体（大目标、非显著区域）提升明显。
    
- 小目标、严重遮挡或极端类别不平衡场景仍可能受限。
    

---

## 7. 对实际应用或研究延展的判断

**实际应用**：

- 在标注成本敏感的场景（医疗、遥感、自动驾驶预标注）中，ToCo 可作为高效伪标签生成器。
    
- 单阶段端到端训练降低了工程复杂度，更利于落地。
    

**研究延展方向**：

1. 将 PTC 思想迁移到其他需要保持 token 多样性的任务（如密集预测、自监督）。
    
2. 探索更自适应的中间层选择机制或动态对比策略。
    
3. 与更强的分割解码器（Mask2Former 等）结合，进一步缩小与全监督的差距。
    
4. 研究 over-smoothing 在更大 ViT（ViT-G/H）上的规律与缓解方法。
    
5. 将 CTC 的全局-局部对比思想扩展到半监督或跨域分割。
    

总体评价：ToCo 是一篇问题定位清晰、方法简洁有效、实验充分的优秀工作，对推动 ViT 在弱监督密集预测中的应用具有重要参考价值。

---

## 8. 术语解释

|术语|解释|
|---|---|
|**WSSS**|Weakly-Supervised Semantic Segmentation，仅使用弱标注（图像级、点、涂鸦、框）进行语义分割。|
|**CAM**|Class Activation Map，通过分类权重对特征图加权得到的类激活图，常用于生成伪标签。|
|**Over-smoothing**|ViT 中多层自注意力导致 patch token 表示趋于均一的现象。|
|**Patch Token**|ViT 将图像切分为固定大小 patch 后对应的 token 表示。|
|**Class Token**|ViT 中额外添加的可学习 token，用于聚合全局信息并完成分类。|
|**PTC**|Patch Token Contrast，用中间层伪关系监督最终层 patch token 的对比模块。|
|**CTC**|Class Token Contrast，对比全局与局部 class token 的模块。|
|**PAR**|Pixel-Adaptive Refinement，利用像素亲和力细化伪标签边界的模块（来自 AFA）。|
|**EMA**|Exponential Moving Average，用于更新 teacher 投影头参数。|
|**InfoNCE**|对比学习中常用的噪声对比估计损失。|
|**单阶段 / 多阶段**|单阶段：伪标签生成与分割网络端到端联合训练；多阶段：先生成伪标签，再单独训练分割网络。|

