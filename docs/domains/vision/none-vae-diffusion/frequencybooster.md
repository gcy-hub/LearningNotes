---
type: paper
tags: ['Diffusion', 'DiT', 'Flow Matching']
status: reading
summary: 'Unlike prior works that sacrifice global context for local refinement, FrequencyBooster leverages high-dimensional feature representations to maintain global structural integrity while achieving superior pixel-level precision.'
models: ['FrequencyBooster']
---

# FrequencyBooster: Advancing Pixel Diffusion for High-Fidelity Image Generation

> **参考来源** · NeurIPS 2026 poster 的正式题名如上。arXiv 题名为 *FrequencyBooster: Full-Frequency Modeling for High-Fidelity Pixel Diffusion*，2026 年 5 月 18 日首发，10 月 13 日修订为 v2。本笔记的章节、页码、公式、图表和数据均据 arXiv v2，其带署名的 LaTeX 主文件为 `camera.tex`。[NeurIPS 官方页](https://neurips.cc/virtual/2026/poster/150802) · [OpenReview 录用记录](https://openreview.net/forum?id=fHTKWgRoZq) · [arXiv v2](https://arxiv.org/abs/2605.17759v2) · [PDF](https://arxiv.org/pdf/2605.17759v2) · [LaTeX 源码](https://arxiv.org/src/2605.17759v2)
>
> **精读进度**
>
> - 🔄 §1 引言 · 任务、动机和贡献
> - 🔄 §2 方法 · Pipeline 与公式
> - 🔄 §3 对比实验
> - 🔄 §4 消融实验

::: tip 发表信息
- **预印本首发**　2026 年 5 月 18 日（[arXiv v1](https://arxiv.org/abs/2605.17759v1)）
- **会议录用**　NeurIPS 2026 Poster，题名 *FrequencyBooster: Advancing Pixel Diffusion for High-Fidelity Image Generation*（[官方会议议程](https://neurips.cc/virtual/2026/poster/150802)）

**BibTeX**

```bibtex
@inproceedings{ma2026frequencybooster,
    author    = {Ma, Lichen and Guo, Zipeng and He, Yu and Fu, Xiaolong and Liu, Luohang and Fu, Jingling and Huang, Junshi and Li, Yan},
    title     = {{FrequencyBooster}: Advancing Pixel Diffusion for High-Fidelity Image Generation},
    booktitle = {Neural Information Processing Systems},
    year      = {2026},
    url       = {https://neurips.cc/virtual/2026/poster/150802}
}
```
:::

## 1. 引言 · 任务、动机和贡献

**FrequencyBooster 是端到端的像素空间扩散模型。** 论文做的是 ImageNet 类别条件生成。采样从目标分辨率的 RGB 噪声起步，输入类别，逐步生成同样分辨率的 RGB 图像。模型无需单独预训练的 VAE。训练和采样均在像素空间进行。[论文 §1](https://arxiv.org/pdf/2605.17759v2#page=1)

![论文图 1。四列依次画出 VAE latent diffusion、RAE latent diffusion、常规像素扩散，以及并列绘出 DiT 与 FB-Decoder 的 FrequencyBooster。](/frequencybooster/fig1-architectures.png)

<p class="note-caption">图 1 · 引言的原架构对照图。看最右一列，DiT 与 FB-Decoder 都属于同一个像素去噪网络。论文 v2，第 2 页。</p>

VAE 将图片压缩成 latent，有利于控制计算，但独立的重建目标和下游生成目标并不完全一致，压缩时丢失的细节也受解码器重建能力限制。直接做像素扩散绕过了 VAE，细粒度 token 加全局注意力却会推高显存。DeCo 用局部调制传递语义，PixelDiT 先压缩像素分支 token 再做全局注意力。论文把这类取舍称为 *spectral compromise*。[论文 §1–2](https://arxiv.org/pdf/2605.17759v2#page=2)

<mark class="hl-key">FrequencyBooster 保持 patch 网格不变，把解码器的每个 token 加宽，让它用全局注意力同时建模整体结构和局部细节。</mark> 前段 DiT 为每块提供语义条件，后段 FB-Decoder 再读同一张带噪图。可选的末端 Fusion 给输出补上一条 DiT 路径，消融中它对 FID 的增益小于加宽。带引导的 ImageNet 像素模型比较中，256 分辨率 320 epoch 的 FID 为 **1.60**，512 分辨率 400 epoch 为 **1.69**。[论文 §1、表 1、3–4](https://arxiv.org/pdf/2605.17759v2#page=7)

## 2. 方法 · Pipeline 与公式

![论文图 2。带噪 RGB patch 同时进入上方的 DiT 和下方的宽 FB-Decoder。DiT 的语义经过线性层送给解码器，右侧两路投影通向 Fusion，输出 RGB patch。](/frequencybooster/fig2-pipeline.png)

<p class="note-caption">图 2 · 沿左侧的带噪图、绿色条件投影、右侧的输出投影和 Fusion 追踪一次网络前向。论文 v2，第 3 页。§3.1–3.2 的架构图引用写作图 12，实际架构见此图。</p>

1. **输入。** 训练时将干净图与噪声混合，得到带噪 RGB 图。切成互不重叠的 patch 后，同一序列经各自的线性嵌入进入两条支路。以 B/16 和 $256\times256$ RGB 为例，每块含 768 个 RGB 数值，共 256 个图像 token。
2. **中间形态。** 上方 DiT 处理时间和类别条件，输出 `256 × 768` 的图像语义序列。下方 FB-Decoder 将带噪 patch 独立投影到 `256 × 1536`。DiT 的语义也经线性层升到对应宽度，送入 FB-Decoder。这里的形状省略 batch 和额外的类别 token。
3. **输出。** 跟随图右侧的线性层，解码器特征回到 RGB patch 表示，可经 Fusion 加上 DiT 支路。按网格拼回 $256\times256$ RGB，得到本次前向的干净图预测。采样器把它换算成速度场，再更新整张带噪图。图画的是一次前向，DiT 和 FB-Decoder 都在每次去噪预测中运行。[论文图 2、§3、表 5](https://arxiv.org/pdf/2605.17759v2#page=3)

### 2.1 带噪输入、图像预测和速度换算 · 公式 (1)–(3)

**式 (1) 决定给网络看多少图、多少噪声。** $\mathbf{x}$ 是来自真实数据分布的干净 RGB 图。$\epsilon$ 是同形状的高斯噪声，正文用标准多元高斯。对采样时间 $t\in[0,1]$，逐元素插值得到 $\mathbf{z}_t$。$t=0$ 是噪声端，$t=1$ 是图像端。$\mathbf{z}_t$ 仍是像素图。[论文 §3.1](https://arxiv.org/pdf/2605.17759v2#page=4)

$$
\mathbf{z}_t = t\mathbf{x}+(1-t)\epsilon. \tag{1}
$$

**式 (2) 直接预测干净图。** $\operatorname{net}_\theta$ 是整套像素预测网络，$\theta$ 是模型参数。输入为带噪图 $\mathbf{z}_t$、时间 $t$ 和条件嵌入 $\mathbf{c}$。ImageNet 实验使用类别条件。$\mathbf{x}_\theta$ 和干净 RGB 图同形状，训练时会对照真实图 $\mathbf{x}$。[论文 §3.1](https://arxiv.org/pdf/2605.17759v2#page=4)

$$
\mathbf{x}_\theta = \operatorname{net}_\theta(\mathbf{z}_t,t,\mathbf{c}). \tag{2}
$$

**式 (3) 从图像预测得到流匹配速度。** 逐像素计算当前点到预测干净图的位移，再除以剩余时间 $1-t$。所得 $\mathbf{v}_\theta$ 用于速度监督和 ODE 积分。附录表 5 给出了除法中 $1-t$ 的下限裁剪 0.05，用于处理接近图像端时的小分母。[论文 §3.1、表 5](https://arxiv.org/pdf/2605.17759v2#page=12)

$$
\mathbf{v}_\theta=\frac{\mathbf{x}_\theta-\mathbf{z}_t}{1-t}. \tag{3}
$$

### 2.2 DiT 提取语义，FB-Decoder 保持网格并加宽 · 公式 (4)–(5)

**式 (4) 把带噪图变成按 patch 排列的语义条件。** $H,W,C$ 是图像高、宽和通道数，RGB 的 $C=3$。边长 $p$ 的 patch 展平后含 $p\times p\times3$ 个数，图像 token 数为 $L=(H/p)\times(W/p)$。线性嵌入加位置嵌入后，堆叠的 DiT block 根据 $t$ 与类别条件 $\mathbf{c}$ 生成宽度为 $D$ 的 $\mathbf{c}_s$。论文用粗结构和高层语义解释这份表示的作用。[论文 §3.2](https://arxiv.org/pdf/2605.17759v2#page=5)

$$
\mathbf{c}_s=\operatorname{DiT}(\mathbf{z}_t,t,\mathbf{c}). \tag{4}
$$

**式 (5) 让宽解码器同时利用原始输入和 DiT 语义。** FB-Decoder 用自己的线性层将同一组带噪 patch 重投影为 $\bar{\mathbf{z}}_t\in\mathbb{R}^{L\times nD}$，其中 $n\geq1$，代表宽度倍率。式中的 $\mathbf{c}_s$ 在实际送入解码器前经图 2 的 `Linear` 升维，$t$ 仍给出当前去噪位置。$\mathbf{x}_r$ 是解码支路的预测表示，右侧的输出投影和拼块才给出 RGB 图。两路使用相同 patch 尺寸，图像序列长度 $L$ 不变。更宽的通道会增加每块计算，但不增加参与全局注意力的图像位置数。[论文 §3.2、图 2](https://arxiv.org/pdf/2605.17759v2#page=5)

$$
\mathbf{x}_r=\operatorname{FB\text{-}Decoder}(\bar{\mathbf{z}}_t,t,\mathbf{c}_s). \tag{5}
$$

![论文图 4。(a) DeCo 降低特征维度，(b) PixelDiT 压缩像素 token 后做全局交互，(c) FrequencyBooster 保持 patch 网格并加宽特征。](/frequencybooster/fig4-features.png)

<p class="note-caption">图 4 · 比较三种解码设计改变的是特征宽度还是 token 表示。论文 v2，第 4 页。</p>

**条件与 Fusion 是两条边。** 中间的升维边负责把 $\mathbf{c}_s$ 送进 FB-Decoder，末端的 Fusion 将 DiT 支路与解码支路逐元素相加。移除末端 Fusion 时，解码器仍能读到前者。图 2 把两条 `Linear Embed` 画在 Fusion 前，§3.2 行文将 RGB 重投影描述在融合之后。论文没有给出逐层注入算子或独立的融合公式，图文不足以确定实际投影顺序。类别条件另走 AdaLN-Zero，并在表 5 指定的 block 前加入 32 个 in-context token。这些 token 复制同一个类别嵌入，配不同的位置嵌入。[论文图 2、§3.2、§4.1、附录 A](https://arxiv.org/pdf/2605.17759v2#page=12)

### 2.3 速度目标、感知和表示对齐 · 公式 (6)–(7)

**式 (6) 用预测速度和目标速度的平方差训练。** $\mathbf{v}$ 是式 (1) 直线路径的目标速度，方向从本次噪声样本指向干净图。计算时从同一张 $\mathbf{z}_t$ 换算预测速度，比较两者并对时间、数据、噪声取期望。右边是原文等价写法，$\|\cdot\|_2^2$ 衡量像素预测的平方误差，$1/(1-t)^2$ 随时间调整其权重。左边简写了 $\mathbf{v}_\theta$ 的条件，类别仍由式 (2) 进入网络。[论文 §3.3](https://arxiv.org/pdf/2605.17759v2#page=5)

$$
\mathcal{L}_{FM}=\mathbb{E}_{t,\mathbf{x},\epsilon}
\left[\left\|\mathbf{v}_\theta(\mathbf{z}_t,t)-\mathbf{v}\right\|_2^2\right]
=\mathbb{E}_{t,\mathbf{x},\epsilon}
\left[\frac{1}{(1-t)^2}\left\|\mathbf{x}_\theta-\mathbf{x}\right\|_2^2\right]. \tag{6}
$$

**式 (7) 将两种辅助监督与流匹配一起优化。** $\mathcal{L}_{iREPA}$ 对齐中间表示，以改善空间结构。附录说明其施加位置为 B 的第 4 个 DiT block，L、H 的第 10 个 block。$\mathcal{L}_{LPIPS}$ 从感知特征度量预测图与真实图的距离，目标是减少纹理和边缘的损失。$\lambda$ 与 $\beta$ 分别加权 iREPA 与 LPIPS，正文给出 0.05 和 0.1。原文对这两项仅给出用途、权重和 iREPA 的作用层，没有展开损失公式或给出 iREPA 对齐目标、LPIPS 特征网络及其调用细节。[论文 §3.3、§4.1、附录 A](https://arxiv.org/pdf/2605.17759v2#page=6)

$$
\mathcal{L}=\mathcal{L}_{FM}+\lambda\,\mathcal{L}_{iREPA}+\beta\,\mathcal{L}_{LPIPS}. \tag{7}
$$

### 2.4 附录的训练与采样计算

<p class="note-caption">表 5 · B、L、H 的结构、训练与采样配置。论文 v2，第 12 页。</p>

![论文表 5 原表。给出三种模型的 DiT 和解码器深度与宽度，以及优化器、时间采样、噪声尺度、分母裁剪和 Heun 采样配置。](/frequencybooster/table5-configurations.png)

- **结构。** 表 5 中 B、L、H 的 DiT/解码器层数依次为 10/2、20/4、28/4，宽度依次为 768/1536、1024/2048、1280/2048。注意力头数依次为 12、16、16，表中 bottleneck 一栏写 256。in-context token 从表中列出的 block 4、8、10 开始加入。正文 §4.1 将 L/H 的 $D$ 均写作 1024，本文列结构时沿用原表，并保留这处差异。[论文 §4.1、表 5](https://arxiv.org/pdf/2605.17759v2#page=12)
- **训练。** 表 5 用 $\operatorname{logit}(t)\sim\mathcal{N}(\mu,\sigma^2)$，$\mu=-0.8$、$\sigma=0.8$。做法是在 logit 空间抽正态样本，再用 sigmoid 转回 $t$。噪声尺度一栏为 $1.0\times\text{image\_size}/256$。附录 A.0.3 把 512 分辨率明确写成 $\epsilon\sim\mathcal{N}(0,2^2\mathbf{I})$，即标准差从 1 调到 2，作者用它调整分辨率变化下的信噪比。表 5 的优化器是 Adam，动量系数 0.9 和 0.95，固定学习率 $2\times10^{-4}$，权重衰减 0。[论文表 5、附录 A.0.3](https://arxiv.org/pdf/2605.17759v2#page=12)
- **采样。** 从高斯噪声端出发，依式 (2)–(3) 计算图像与速度，用 Heun 在 $[0,1]$ 的线性时间网格上积分。训练时以 0.1 的概率丢弃类别条件，使模型能同时给出有条件和无条件预测。采样时无分类器引导（CFG）利用二者的差放大类别信号，权重 1.0 对应无引导，推荐引导区间为 $[0.1,0.95]$。表 5 列 50 个 ODE 步，主表 NFE 写作 $100\times2$。论文未给出把这两个口径精确对应起来的采样循环。[论文表 1–3、表 5、附录 A.0.5](https://arxiv.org/pdf/2605.17759v2#page=12)

**实现来源。** NeurIPS 条目、OpenReview 公共元数据、arXiv 和 GitHub 检索中未核实到 FrequencyBooster 官方公开实现。附录所称沿用 DiT 与 JiT 官方实现是依赖线索。FB-Decoder、Fusion 与训练损失的描述以本论文为依据，缺少可对照的 FrequencyBooster 提交及行号。[NeurIPS 官方页](https://neurips.cc/virtual/2026/poster/150802) · [论文附录 A](https://arxiv.org/pdf/2605.17759v2#page=12)

## 3. 对比实验

### 3.1 任务、指标与比较口径

实验使用 ImageNet 做类别条件 RGB 生成，分辨率为 $256\times256$ 和 $512\times512$，每项评估使用 50,000 张生成图。主表按分辨率和是否启用 CFG 分组。基线覆盖 VAE latent 模型 DiT、SiT、REPA，表示空间模型 RAE、DDT，以及像素空间的 JiT、DeCo、DiP、PixelGen、PixelFlow、PixNerd 等。参数量、epoch、网络前向次数（NFE）按原表报告，各基线算力、训练长度和采样预算未统一。带 CFG 的比较还要看各模型所用的引导强度和区间。[论文 §4.1–4.2、表 1–3](https://arxiv.org/pdf/2605.17759v2#page=6)

- **gFID ↓** 比较生成图和真实图在全局 Inception 特征上的分布距离，越低越接近。**IS ↑** 同时奖励生成图的类别预测明确、生成集合的类别分布丰富。
- **Precision ↑** 衡量生成样本落在真实分布附近的程度，**Recall ↑** 衡量生成分布对真实样本的覆盖程度。§4.1 还提到衡量空间结构的 **sFID ↓**，但 v2 的三张主表未列 sFID 数值。

论文报告训练使用 16 张 NVIDIA B200，dropout 为 0.2。§4.1 写全局 batch size 256、EMA 衰减 0.9999。附录表 5 列 batch size 1024，并列出 0.9996、0.9998、0.9999 三个 EMA 衰减值，未标明各值对应哪些主表行。[论文 §4.1、表 5](https://arxiv.org/pdf/2605.17759v2#page=6)

### 3.2 ImageNet 256 · 有 CFG

<p class="note-caption">表 1 · 256 分辨率、带 CFG。上半是 latent 模型，下半是 pixel 模型。论文 v2，第 7 页。</p>

![论文表 1 原表。比较 256 分辨率的带 CFG 结果，FrequencyBooster-H/16 在 240 和 320 epoch 的 gFID 为 1.74 和 1.60。](/frequencybooster/table1-imagenet256-cfg.png)

FrequencyBooster-H/16（1.1B）从 240 到 320 epoch 的 gFID 从 **1.74 降至 1.60**，IS 从 **332 降至 321**，Precision/Recall 从 0.79/0.62 变为 0.80/0.63。320 epoch 的 gFID 低于同表像素基线 DeCo-XL/16（320 epoch 1.90，600 epoch 1.69）、DiP-XL/16（320 epoch 1.98，600 epoch 1.79）和 JiT-G/16（600 epoch 1.82）。latent 组中的 RAE-XL（1.13）、DDT-XL（1.26）、LightningDiT（1.35）、REPA（1.42）仍有更低 gFID。FrequencyBooster 的训练 epoch 少于表中多项基线，但比 DeCo、DiP 和 PixelGen 更大。[表 1](https://arxiv.org/pdf/2605.17759v2#page=7)

![论文图 3。横轴为训练 epoch，纵轴为 ImageNet 256 的 FID50K，FrequencyBooster-H 的 240 和 320 epoch 两个点在图左下。](/frequencybooster/fig3-epochs.png)

<p class="note-caption">图 3 · 图选取若干像素模型对比 epoch 与 FID50K，横轴是训练轮数。论文 v2，第 4 页。</p>

### 3.3 ImageNet 256 · 无 CFG

<p class="note-caption">表 2 · 保留类别条件，关闭 CFG 后比较生成。论文 v2，第 8 页。</p>

![论文表 2 原表。256 分辨率无 CFG 时，FrequencyBooster-H/16 的 gFID、IS、Precision、Recall 为 3.79、199.48、0.75、0.62。](/frequencybooster/table2-imagenet256-no-cfg.png)

FrequencyBooster-H/16 训练 320 epoch 后的 **gFID 3.79、IS 199.48、Precision 0.75** 在表 2 最好。gFID 低于像素基线 PixelGen-XL/16（5.11）、PixelFlow-XL（12.23）、DeCo-XL/16（14.88），也低于 latent 基线 REPA-XL-2（5.90）。Recall 为 **0.62**，低于 REPA-XL-2 的 0.69 及 DeCo 和 PixNerd 的 0.68。质量指标与分布覆盖有不同表现。这个跨模型比较无法单独量化去掉 VAE 的收益，FB-Decoder 的结构证据见 §4 的受控消融。[表 2](https://arxiv.org/pdf/2605.17759v2#page=8)

### 3.4 ImageNet 512 · 有 CFG

<p class="note-caption">表 3 · 512 分辨率、带 CFG。下方讨论模型名与附录配置的差异。论文 v2，第 8 页。</p>

![论文表 3 原表。512 分辨率使用 CFG 时，FrequencyBooster 训练 400 epoch 后报告 gFID 1.69 和 IS 332.6，Precision 和 Recall 留空。](/frequencybooster/table3-imagenet512-cfg.png)

FrequencyBooster（400 epoch，1.1B）报 **gFID 1.69、IS 332.6**，优于表内 JiT-H/16（600 epoch，1.94、309.1）、DeCo-XL/16（340 epoch，2.22、290.0）和 DiP-XL/32（2.31、291.7）。表 3 将 FrequencyBooster 标作 `H/16`，附录 A.0.3 则明写 512 分辨率使用 `/32`。附录方案保持 256 个图像 token，将每块输入和输出的 RGB 维数由 768 提到 3072。论文未给这项结果的 Precision、Recall 或同分辨率无 CFG 对照。[表 3、附录 A.0.3](https://arxiv.org/pdf/2605.17759v2#page=8)

![论文图 7。上两排为小幅 ImageNet 生成样本，下排放大展示建筑、虎、猫与蘑菇。](/frequencybooster/fig7-samples.png)

<p class="note-caption">图 7 · 256 和 512 分辨率的原生成样本。可观察虎纹、猫毛和菌盖纹理等细节。论文 v2，第 6 页。</p>

::: details 附录样本 · 图 11–12

![论文图 11。FrequencyBooster 在 ImageNet 512 分辨率生成的样本网格。](/frequencybooster/fig11-samples512.jpg)

<p class="note-caption">图 11 · 512 分辨率的补充生成样本。论文 v2，第 15 页。</p>

![论文图 12。FrequencyBooster 在 ImageNet 256 分辨率生成的样本网格。](/frequencybooster/fig12-samples256.jpg)

<p class="note-caption">图 12 · 256 分辨率的补充生成样本。论文 v2，第 16 页。</p>

:::

样本图可用于观察外观细节，同设置下的基线比较见表 1–3。

## 4. 消融实验

### 4.1 宽解码器与 Fusion · 两个增益有多大？

<p class="note-caption">表 4 · ImageNet 256、B/16、使用 CFG。(a) 逐项叠加组件，(b) 扫描两个辅助损失的权重。论文 v2，第 9 页。</p>

![论文表 4 原表。左半从 B/16 基线依次加入 iREPA、宽解码器、Fusion 和 LPIPS，右半单独列出损失权重组合与 FID、IS。](/frequencybooster/table4-components-loss.png)

表 4a 对比 200 epoch 各行。基线 FID/IS 为 **4.95/233.44**，加 iREPA 后为 **3.99/263.07**，再加 $2D$ 的宽 FB-Decoder 到 **3.55/287.34**。保留解码器语义输入并额外加上末端 Fusion 后变为 **3.50/296.22**。接着加 LPIPS 后为 **3.40/298.42**。C→D 的 FID 收益小于 B→C，IS 仍有可见提升。该结果支持宽解码器已经能利用前段语义的解释，Fusion 增益对应的是此组 B/16 设定。100 epoch 的同名基线为 7.32/176.48，叠加组件的收益应与 200 epoch 的基线比较。[表 4a](https://arxiv.org/pdf/2605.17759v2#page=9)

表 4b 在无 LPIPS 的三种 iREPA 权重中以 0.05 的 FID/IS **3.95/255.34** 最好。固定它再扫 LPIPS，0.5、0.1、0.01 对应 **3.85/247.71、3.72/258.24、3.81/256.55**。在这组实验内 0.1 最好，0.5 虽改善 FID 却降低 IS。表 4b 的调权实验与表 4a 的结构叠加分别读。[表 4b](https://arxiv.org/pdf/2605.17759v2#page=9)

### 4.2 加宽、分配深度、缩小 patch

<p class="note-caption">表 6 · 左为宽度，右为深度分配。两半的辅助损失和训练轮数按子表题注读取。论文 v2，第 13 页。</p>

![论文表 6 原表。左侧对比 12/0 层的纯 DiT、10/2 层的等宽结构、10/2 层的宽解码器，右侧对比 10/2、8/4、6/6 层。](/frequencybooster/table6-width-depth.png)

- **表 6a，改宽度。** B/16、200 epoch，按子表题注不使用辅助损失。宽度 768、总深度 12 时，把 12 层纯 DiT 分为 10/2 层后，FID 由 4.64 变为 4.95，IS 基本持平（233.40→233.44）。固定 10/2 并把解码器宽度翻倍，FID 降至 **4.05**，IS 升至 **278.33**。光把层拆开没有带来收益。表 6 总题注笼统写有 iREPA，左子表明确注明无辅助损失。[表 6a](https://arxiv.org/pdf/2605.17759v2#page=13)
- **表 6b，改深度。** B/16、100 epoch、有 iREPA。总深度固定 12，DiT/Decoder 分成 10/2、8/4、6/6，FID 分别为 **5.20、5.35、6.61**，IS 分别为 232.70、225.18、186.12。这里 10/2 最好，结论对应这三种深度分配。附录 B.0.2 与 B.0.3 的子表引用互换，以原表列名和子标题为准。[表 6b](https://arxiv.org/pdf/2605.17759v2#page=13)

<p class="note-caption">表 8 · ImageNet 256、B 模型、200 epoch。左两列分别改 patch 大小和隐藏宽度。论文 v2，第 14 页。</p>

![论文表 8 原表。宽度 768 时对比 patch 16 和 8，固定 patch 16 时对比 1.5 倍、2 倍与 3 倍宽度。](/frequencybooster/table8-patch-width.png)

固定宽度 768，将 patch 从 16 缩到 8，图像 token 数增为四倍，FID 从 **4.22 到 4.01**，IS 从 325.90 到 328.81。附录说 patch 4 在作者设置中触发 OOM。固定 patch 16，将宽度提到 $1.5D$、$2D$、$3D$ 后，FID 分别为 **3.80、3.46、3.53**，IS 分别为 313.76、314.25、315.22。加宽换来更低 FID，指标取舍体现在 IS 上。论文未给这组的峰值显存、FLOPs 或吞吐实测。[表 8、附录 B.0.4](https://arxiv.org/pdf/2605.17759v2#page=14)

![论文图 6。ImageNet 256 上，B/16 的 1D、1.5D、2D、3D 解码器在 80 至 200 epoch 的 FID 曲线。](/frequencybooster/fig6-decoder-width.png)

<p class="note-caption">图 6 · 在 120、160 epoch，3D 曲线低于 2D，到 200 epoch 顺序反转。论文 v2，第 5 页。</p>

### 4.3 模型规模与 CFG

![论文图 5。B、L、H 三种模型在相同训练轮数下的 FID50K 曲线，H 曲线整体最低。](/frequencybooster/fig5-model-scale.png)

<p class="note-caption">图 5 · B、L、H 三档模型的训练曲线。图注将第三档写作 XL，图例和正文写 H。论文 v2，第 5 页。</p>

ImageNet 256、使用 CFG、训练 280 epoch 时，B/L/H 的 FID 分别为 **3.17、2.58、1.65**。表 5 的三档结构同时改了 DiT 深度和宽度等配置。图 5 衡量整体规模的收益，解码宽度的独立对照见图 6 和表 6a。[论文 §4.3、图 5、表 5](https://arxiv.org/pdf/2605.17759v2#page=9)

![论文图 9。240 epoch 的 H 模型在 CFG 2.2 至 2.9 间，FID 曲线下降、IS 曲线上升。](/frequencybooster/fig9-cfg.png)

<p class="note-caption">图 9 · ImageNet 256 的 H 模型训练 240 epoch 后扫 CFG 强度。蓝线读左轴 FID，红线读右轴 IS。论文 v2，第 14 页。</p>

图 9 在可见的 2.2–2.9 范围内，FID 大致由 1.80 降到 1.74，IS 从约 309 升至约 330。这段曲线使用 240 epoch 的模型。[论文图 9](https://arxiv.org/pdf/2605.17759v2#page=14)

<p class="note-caption">表 7 · 320 epoch 的 H 模型联合比较 CFG 强度与生效区间。论文 v2，第 14 页。</p>

![论文表 7 原表。最优行是 CFG 3.1、区间 0.1 至 0.95，FID 为 1.602、IS 为 324.48。](/frequencybooster/table7-cfg-interval.png)

固定 CFG=3.1，把区间上界由 1.0 改到 0.95，FID **1.622→1.602**，IS **319.39→324.48**。继续缩到 0.90，FID 回到 1.616。附录 B.0.1 段落写最优强度 3.0，表 7 的最优行写 3.1。表 1 的 320 epoch 行报 IS 321，表 7 最优行报 324.48，论文未对齐两行的采样设置。[表 7、附录 B.0.1](https://arxiv.org/pdf/2605.17759v2#page=14)

### 4.4 表征证据 · 按类别看特征，按频段看能量

![论文图 8。左图为 DiT 特征的二维 t-SNE 投影，右图为 FB-Decoder 特征投影，颜色标记 10 个 ImageNet 类别。](/frequencybooster/fig8-tsne.png)

<p class="note-caption">图 8 · 10 个类别，每类抽 100 张图。颜色用于观察投影中的类别聚集。论文 v2，第 9 页。</p>

t-SNE 看的是两个模块的特征在二维空间中的类间布局。作者用它展示两路表征的差别。频带比例由附录的 2D 离散傅里叶变换分析直接测量。[论文图 8、附录 C](https://arxiv.org/pdf/2605.17759v2#page=14)

![论文图 10。JiT、FrequencyBooster DiT、FB-Decoder 的低频和高频能量比例。高频分别占 54.9%、34.6% 和 59.2%。](/frequencybooster/fig10-spectrum.png)

<p class="note-caption">图 10 · 比较 JiT、FrequencyBooster 的 DiT 与 FB-Decoder 在特征图上的频带占比。论文 v2，第 14 页。</p>

作者对空间特征图做 2D DFT，再在通道间平均幅度谱。归一化径向频率 $f\in[0,1]$ 按 $[0,0.6]$ 和 $(0.6,1.0]$ 分为低频、高频，报告两段能量比例。DiT 的低频/高频为 **65.4%/34.6%**，FB-Decoder 为 **40.8%/59.2%**，JiT 为 **45.1%/54.9%**。解码器在这项统计里的高频占比比本模型的 DiT 高 24.6 个百分点。图 10 衡量特征图内部的相对比例，原文没有给出绝对频带能量、同图像的像素频谱恢复误差或更换分界阈值后的结果。[论文附录 C、图 10](https://arxiv.org/pdf/2605.17759v2#page=14)
