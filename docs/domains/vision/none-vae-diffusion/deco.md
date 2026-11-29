---
type: paper
tags: ['Diffusion', 'DiT', 'Flow Matching', 'T2I']
status: reading
summary: 'With the intuition to decouple the generation of high and low frequency components, we leverage a lightweight pixel decoder to generate high-frequency details conditioned on semantic guidance from the DiT.'
models: ['DeCo']
---

# DeCo: Frequency-Decoupled Pixel Diffusion for End-to-End Image Generation

> **参考来源** · Zehong Ma、Longhui Wei、Shuai Wang、Shiliang Zhang、Qi Tian。[CVPR 2026 正式收录（pp. 43600–43610）](https://openaccess.thecvf.com/content/CVPR2026/html/Ma_DeCo_Frequency-Decoupled_Pixel_Diffusion_for_End-to-End_Image_Generation_CVPR_2026_paper.html) · [CVF 补充材料](https://openaccess.thecvf.com/content/CVPR2026/supplemental/Ma_DeCo_Frequency-Decoupled_Pixel_CVPR_2026_supplemental.pdf) · [arXiv:2511.19365v2（2026-04-08，含附录 PDF）](https://arxiv.org/pdf/2511.19365v2) · [官方代码 0792af0](https://github.com/Zehong-Ma/DeCo/tree/0792af05c9d8dce6c61e5636d136488f264065c7)。图表页码按 arXiv v2 的 PDF 页序标注。
>
> **精读进度**
>
> - 🔄 §1 引言 · 任务、动机和贡献
> - 🔄 §2 方法 · Pipeline、公式与官方实现
> - 🔄 §3 对比实验
> - 🔄 §4 消融实验
::: tip 发表信息
- **预印本首发**　2025 年 11 月 24 日（[arXiv v1](https://arxiv.org/abs/2511.19365v1)）
- **正式发表**　2026 年 6 月，CVPR 2026，pp. 43600–43610（[CVF 论文集](https://openaccess.thecvf.com/content/CVPR2026/html/Ma_DeCo_Frequency-Decoupled_Pixel_Diffusion_for_End-to-End_Image_Generation_CVPR_2026_paper.html)）

**BibTeX**

```bibtex
@InProceedings{Ma_2026_CVPR,
    author    = {Ma, Zehong and Wei, Longhui and Wang, Shuai and Zhang, Shiliang and Tian, Qi},
    title     = {DeCo: Frequency-Decoupled Pixel Diffusion for End-to-End Image Generation},
    booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
    month     = {June},
    year      = {2026},
    pages     = {43600-43610}
}
```
:::

## 1. 引言 · 任务、动机和贡献

DeCo 是一个端到端的 RGB 像素生成模型，支持按类别生成（class-to-image）和文生图（text-to-image）。采样从与目标图同尺寸的噪声出发，在像素网格上逐步去噪。论文首页展示的是 $512\times512$ 文生图。 [论文摘要、§1](https://arxiv.org/pdf/2511.19365v2#page=1)

![论文图 1，DeCo 生成的 512×512 文生图样本，包括卧室中的马、穿衣服的猫和近景人像。](/deco/fig1-teaser.jpg)

<p class="note-caption">图 1 · 首页 teaser 展示同一个文生图模型生成的角色、场景和纹理。对应提示词列在附录 C。<a href="https://arxiv.org/pdf/2511.19365v2#page=1">原文 p. 1</a></p>

潜空间扩散先通过 VAE 压缩图像，最终质量会受 VAE 还原能力影响。直接在像素空间训练省去这一步，但一个扩散 Transformer（DiT）既要组织物体和布局，又要处理纹理与高频噪声。作者将同一张带噪图分给两路。DiT 在较稀的 patch 网格上组织全图，轻量解码器拿到这份语义条件，并保留当前图像的逐像素输入。第二个改动发生在训练目标上。对速度场的频率误差，作者用 JPEG 量化表给更容易被人眼察觉的成分较高权重。 [论文 §1](https://arxiv.org/pdf/2511.19365v2#page=2)

![论文图 2，左边比较单路 DiT 基线和双尺度 DeCo，右边展示两者在四个采样步的 DiT 特征聚类与生成图。](/deco/fig2-decoupling.png)

<p class="note-caption">图 2 · 从左下两条输入线看分工。右侧的彩色块是对 DiT 特征做 8 类 K-Means 的结果。附录算法 2 对 1、34、67、100 四个采样步各自展平空间位置、聚类，再把标签映回图上。<a href="https://arxiv.org/pdf/2511.19365v2#page=2">原文 p. 2</a> · <a href="https://arxiv.org/pdf/2511.19365v2#page=14">算法 2，p. 14</a></p>

在 ImageNet 上，DeCo 达到 FID 1.62（256）和 2.22（512）。文生图在表 3 所列模型中以 GenEval 0.86 领先，DPG-Bench 得分 81.4。图 2 的聚类可视化说明作者想让主干学什么，频率分工的定量证据见图 4。 [论文 §3.4、§4](https://arxiv.org/pdf/2511.19365v2#page=5)

## 2. 方法 · Pipeline、公式与官方实现

![论文图 3，带噪 RGB 一路切成 patch 进入 DiT，另一路保留原像素进入解码器，预测速度在训练时分别计算像素和频域误差。](/deco/fig3-pipeline.png)

<p class="note-caption">图 3 · 左上追踪 DiT 的 patch 条件，左下追踪原像素，右侧追踪对同一张预测速度图的两种监督。<a href="https://arxiv.org/pdf/2511.19365v2#page=4">原文 p. 4</a></p>

以一张 $256\times256$ 带噪 RGB 图为例。左上分支把它切成 $16\times16$ 的不重叠 patch，得到 $16\times16$ 个 token 位置。DiT 读入时间 $t$ 和类别或文本 $y$，输出与 patch 网格对应的语义特征。左下分支保留每个像素的 RGB 值，拼上位置编码。解码器把每个 patch 的 DiT 条件展开到块内各像素，通过 AdaLN 调节逐像素特征，最后输出一张 $256\times256$ 的三通道速度图。训练时同时比较像素速度和它的频域系数，并对齐 DiT 中间特征。采样时只反复调用速度网络来推进像素状态。 [论文 §3.1–3.3、附录 E.1](https://arxiv.org/pdf/2511.19365v2#page=4)

### 2.1 条件流匹配与双尺度输入 · 式 (1)–(5)

**式 (1) 监督速度。** $v_\theta(x_t,t,y)$ 是参数为 $\theta$ 的网络读入当前像素状态、时间和条件后给出的预测。$v_t$ 是训练样本对应的真实速度。对同位置、同通道的误差平方求平均。 [论文 §3.1](https://arxiv.org/pdf/2511.19365v2#page=3)

$$
\mathcal L_{\mathrm{FM}}=\mathbb E_{x_t,t,y}\left[\left\|v_\theta(x_t,t,y)-v_t\right\|^2\right]. \tag{1}
$$

**式 (2) 构造输入，式 (3) 构造监督。** $x_0$ 是干净图，$x_1$ 是与图同形状的标准高斯噪声。用同一个 $t$ 对整张图做线性插值。沿这条直线，真实速度是两端逐像素相减，和取到的 $t$ 无关。按正文记号，$t=0$ 是图像端，$t=1$ 是噪声端，采样沿反方向积分。 [论文 §3.1、附录 E.1 算法 1](https://arxiv.org/pdf/2511.19365v2#page=3)

$$
x_t=(1-t)x_0+t x_1. \tag{2}
$$

$$
v_t=x'_t=x_1-x_0. \tag{3}
$$

**式 (4) 在 patch 网格上计算语义，式 (5) 在全分辨率上计算速度。** $\bar{x}_t$ 是 $x_t$ patchify 后的输入。$x_{\mathrm{low}}$ 是 DiT 输出的语义特征，正文也称为 $c$。这个特征在训练中通过两路分工形成。进入 DiT 前的 patchify 保留块内 RGB 值，再经线性嵌入把计算落到低空间分辨率的 token 网格。解码器 $\mathrm{Dec}$ 同时读原始 $x_t$、时间和 DiT 输出，预测包含全部频率成分的速度。 [论文 §3.1](https://arxiv.org/pdf/2511.19365v2#page=4)

$$
x_{\mathrm{low}}=\mathrm{DiT}(\bar{x}_t,t,y). \tag{4}
$$

$$
v_\theta(x_t,t,y)=\mathrm{Dec}(x_t,t,x_{\mathrm{low}}). \tag{5}
$$

**官方实现。** `LinearScheduler` 的时间从噪声端 $0$ 走向图像端 $1$，训练目标对应干净图减噪声。代码从标准正态采样后取 sigmoid 得到基础时间，可再做 `timeshift`。ImageNet-256 配置把类别和时间嵌入后相加并过 SiLU，以此调制 DiT。输入经 `unfold`，每块的 768 个值线性投影到 1152 维，XL 模型经过 28 个 DiT 块。配置键 `vae` 指向 `PixelAE`，在默认 scale、shift 下直接传递像素。Euler 采样代码在递增时间网格上用预测速度更新图像。 [日程](https://github.com/Zehong-Ma/DeCo/blob/0792af05c9d8dce6c61e5636d136488f264065c7/src/diffusion/flow_matching/scheduling.py#L6-L14) · [训练](https://github.com/Zehong-Ma/DeCo/blob/0792af05c9d8dce6c61e5636d136488f264065c7/src/diffusion/flow_matching/training_repa_DeCo.py#L195-L211) · [类别前向](https://github.com/Zehong-Ma/DeCo/blob/0792af05c9d8dce6c61e5636d136488f264065c7/src/models/transformer/dit_c2i_DeCo.py#L488-L510) · [XL 配置](https://github.com/Zehong-Ma/DeCo/blob/0792af05c9d8dce6c61e5636d136488f264065c7/configs_c2i/DeCo_XL.yaml#L39-L84) · [PixelAE](https://github.com/Zehong-Ma/DeCo/blob/0792af05c9d8dce6c61e5636d136488f264065c7/src/models/autoencoder/pixel.py#L4-L12) · [Euler](https://github.com/Zehong-Ma/DeCo/blob/0792af05c9d8dce6c61e5636d136488f264065c7/src/diffusion/flow_matching/sampling.py#L52-L104)

文生图实现用 Qwen3-1.7B 提取冻结的文本特征。去噪网络对文本做投影和位置编码，先走 4 个可训练的文本细化块，再让图像 patch token 在 16 个 DiT 块里与文本交互，最后进 3 层像素解码器。同一份 RGB 输入仍然走两个尺度。 [论文附录 B.3](https://arxiv.org/pdf/2511.19365v2#page=12) · [文生图配置](https://github.com/Zehong-Ma/DeCo/blob/0792af05c9d8dce6c61e5636d136488f264065c7/configs_t2i/sft_res512.yaml#L41-L62) · [文本编码](https://github.com/Zehong-Ma/DeCo/blob/0792af05c9d8dce6c61e5636d136488f264065c7/src/models/conditioner/qwen3_text_encoder.py#L20-L30) · [文生图前向](https://github.com/Zehong-Ma/DeCo/blob/0792af05c9d8dce6c61e5636d136488f264065c7/src/models/transformer/dit_t2i_DeCo.py#L408-L439)

### 2.2 逐像素解码与 AdaLN · 式 (7)–(9)

**式 (7) 构造每个像素的初始特征。** 按通道拼接当前像素的 RGB 和位置编码 $pos$，用线性层 $W_{\mathrm{in}}$ 投影到 $d$ 维。$h_0$ 的论文形状是 $B\times H\times W\times d$，其中 $B$ 是 batch 大小，$H,W$ 是原图高宽，默认 $d=32$。代码按 patch 打包为 `[B * patch数, 256, 32]`，第二轴仍逐一保留块内的 256 个像素。类别版用块内坐标的余弦基函数作为位置特征，文生图版用其二维旋转位置频率函数的输出。 [论文 §3.2](https://arxiv.org/pdf/2511.19365v2#page=4) · [类别位置编码](https://github.com/Zehong-Ma/DeCo/blob/0792af05c9d8dce6c61e5636d136488f264065c7/src/models/transformer/dit_c2i_DeCo.py#L212-L248) · [文本版位置编码](https://github.com/Zehong-Ma/DeCo/blob/0792af05c9d8dce6c61e5636d136488f264065c7/src/models/transformer/dit_t2i_DeCo.py#L83-L108)

$$
h_0=W_{\mathrm{in}}(\mathrm{Concat}(x_t,pos)). \tag{7}
$$

**式 (8) 把语义条件变成逐像素的调节参数。** 论文先用线性投影和 reshape 将 $x_{\mathrm{low}}$ 展到像素网格，记作 $x_{\mathrm{low}}^{\mathrm{up}}$，再加时间条件 $t$，过 SiLU（$\sigma$）和调制头（式中的 MLP）。结果 $\alpha,\beta,\gamma$ 分别控制残差门、平移量和缩放量。公开实现将 `SiLU(时间嵌入 + DiT 输出)` 放在 patch 级线性升维之前，`cond_embed` 把每个 1152 维条件展开成 256 组 32 维条件，三层解码块共享这份展开后的条件，各层用自己的 `SiLU → Linear` 生成调制参数。 [论文 §3.2](https://arxiv.org/pdf/2511.19365v2#page=4) · [官方条件展开](https://github.com/Zehong-Ma/DeCo/blob/0792af05c9d8dce6c61e5636d136488f264065c7/src/models/transformer/dit_c2i_DeCo.py#L355-L415) · [官方时间注入](https://github.com/Zehong-Ma/DeCo/blob/0792af05c9d8dce6c61e5636d136488f264065c7/src/models/transformer/dit_c2i_DeCo.py#L488-L506)

$$
\alpha,\beta,\gamma=\mathrm{MLP}\bigl(\sigma(x_{\mathrm{low}}^{\mathrm{up}}+t)\bigr). \tag{8}
$$

**式 (9) 更新像素特征。** 图 3 先对 $h_{N-1}$ 做 LayerNorm，式 (9) 省写了这一步。用 $1+\gamma$ 缩放并加上 $\beta$，送入两层线性层与中间的 SiLU，再乘 $\alpha$ 加回上一层的特征。$h_{N-1}$ 与 $h_N$ 是相邻块的输入和输出，星号是逐元素乘。代码把调制末层零初始化，使残差门从零开始。解码器无自注意力，跨位置的全局信息由 DiT 提供。最后逐像素归一化并投影到 3 通道，将块内结果 `fold` 回原图。 [论文 §3.2、图 3](https://arxiv.org/pdf/2511.19365v2#page=4) · [AdaLN 残差与输出层](https://github.com/Zehong-Ma/DeCo/blob/0792af05c9d8dce6c61e5636d136488f264065c7/src/models/transformer/dit_c2i_DeCo.py#L294-L332) · [零初始化](https://github.com/Zehong-Ma/DeCo/blob/0792af05c9d8dce6c61e5636d136488f264065c7/src/models/transformer/dit_c2i_DeCo.py#L378-L393)

$$
h_N=h_{N-1}+\alpha *\bigl(\mathrm{MLP}((1+\gamma)*h_{N-1}+\beta)\bigr). \tag{9}
$$

### 2.3 频率加权与联合训练 · 式 (10)–(12)、式 (6)

**式 (10) 将预测速度和目标速度变换到同一个频域。** $\mathcal T$ 先把每个位置的三通道 RGB 速度转成亮度 Y 和色差 Cb、Cr，再对每个通道分不重叠的 $8\times8$ 块做二维离散余弦变换（DCT）。$\mathbb V_\theta$ 和 $\mathbb V_t$ 分别是预测和真实速度的系数，每块每通道 64 个。实现用无偏移的线性颜色变换和正交归一的 DCT 矩阵，结果为 `[B, 3, 块行, 块列, 8, 8]`。 [论文 §3.3](https://arxiv.org/pdf/2511.19365v2#page=5) · [官方 RGB→YCbCr 和 DCT](https://github.com/Zehong-Ma/DeCo/blob/0792af05c9d8dce6c61e5636d136488f264065c7/src/diffusion/flow_matching/training_repa_DeCo.py#L75-L123)

$$
\mathbb V_\theta=\mathcal T(v_\theta(x_t,t,y)),\qquad \mathbb V_t=\mathcal T(v_t). \tag{10}
$$

**式 (11) 从 JPEG 基表生成当前量化表。** $Q_{\mathrm{base}}$ 有两张 $8\times8$ 表，Y 使用亮度表，Cb 和 Cr 共用色差表。$q$ 是质量参数，式 (11) 的范围是 $50\le q\le100$。对每个频率位置乘缩放因子并取整，下限为 1。接着用原文行内式 $w=\frac{1}{Q_{\mathrm{cur}}}/\mathbb E(\frac{1}{Q_{\mathrm{cur}}})$ 给出权重。量化间隔越小，倒数越大，再除以均值把平均权重拉回 1。算法 1 写成 `w / w.mean()`，代码分别对亮度表和色差表做均值归一，以默认 `inv_gamma` 和 `gamma=1` 得到各表内的归一化倒数。权重来自固定表，训练和推理图像都无需经过 JPEG 压缩。 [论文 §3.3、附录 D、算法 1](https://arxiv.org/pdf/2511.19365v2#page=5) · [官方权重](https://github.com/Zehong-Ma/DeCo/blob/0792af05c9d8dce6c61e5636d136488f264065c7/src/diffusion/flow_matching/training_repa_DeCo.py#L125-L174)

$$
Q_{\mathrm{cur}}=\max\!\left(1,\left\lfloor\frac{Q_{\mathrm{base}}\cdot(100-q)+25}{50}\right\rfloor\right). \tag{11}
$$

![论文图 8，上排为亮度与色差的 8×8 JPEG 基表，下排为质量因子 85 缩放后的两张表。](/deco/fig8-jpeg-tables.png)

<p class="note-caption">图 8 · 看质量 85 的两张量化表。低频位置通常取值较小，色差表的大部分高频位置为 30。图中是取倒数和归一化之前的数值。<a href="https://arxiv.org/pdf/2511.19365v2#page=14">原文 p. 14</a></p>

**式 (12) 计算加权系数误差。** 同一色彩通道、同一块、同一频率的预测与目标相减并平方，再乘该频率的 $w$，最后求均值。$w$ 在所有样本和空间块上复用。大权重放大对应频率的监督，小权重减轻对不易察觉的误差的惩罚。式 (1) 仍保留完整 RGB 速度监督。 [论文 §3.3](https://arxiv.org/pdf/2511.19365v2#page=5) · [官方损失归约](https://github.com/Zehong-Ma/DeCo/blob/0792af05c9d8dce6c61e5636d136488f264065c7/src/diffusion/flow_matching/training_repa_DeCo.py#L237-L252)

$$
\mathcal L_{\mathrm{FreqFM}}=\mathbb E_{x_t,t,y}\left[w\left\|\mathbb V_\theta-\mathbb V_t\right\|^2\right]. \tag{12}
$$

**式 (6) 合并三项监督。** 标准 FM 约束像素速度，FreqFM 用感知权重调整频域速度监督，REPA（表征对齐）监督 DiT 中间层。论文式 (6) 与算法 1 将 REPA 写成一项损失，未另给其计算式。公开代码在同一次去噪前向挂钩取 DiT 中间特征，经可训练投影后与冻结 DINOv2-B/14 从干净图提取的 patch 特征做余弦对齐（`1 - cos_sim`）。类别 XL 对齐第 8 层，文生图配置对齐第 6 层。DINOv2 输入先按 ImageNet 归一化，再缩放到使两边 patch 网格匹配的尺寸。实现默认 FreqFM 系数为 1、未加权余弦损失系数为 0.5，使用总损失共同更新 DiT、像素解码器与对齐投影。 [论文 §3.1](https://arxiv.org/pdf/2511.19365v2#page=4) · [算法 1，p. 14](https://arxiv.org/pdf/2511.19365v2#page=14) · [官方 REPA 与总损失](https://github.com/Zehong-Ma/DeCo/blob/0792af05c9d8dce6c61e5636d136488f264065c7/src/diffusion/flow_matching/training_repa_DeCo.py#L34-L80) · [特征与损失计算](https://github.com/Zehong-Ma/DeCo/blob/0792af05c9d8dce6c61e5636d136488f264065c7/src/diffusion/flow_matching/training_repa_DeCo.py#L215-L253) · [DINOv2](https://github.com/Zehong-Ma/DeCo/blob/0792af05c9d8dce6c61e5636d136488f264065c7/src/models/encoder.py#L18-L37) · [文生图 REPA 配置](https://github.com/Zehong-Ma/DeCo/blob/0792af05c9d8dce6c61e5636d136488f264065c7/configs_t2i/sft_res512.yaml#L63-L77)

$$
\mathcal L=\mathcal L_{\mathrm{FM}}+\mathcal L_{\mathrm{FreqFM}}+\mathcal L_{\mathrm{REPA}}. \tag{6}
$$

### 2.4 附录 A · JiT 与高频输入的捷径

![论文图 7，左边是 DiT 的低频成分，右边并排显示高频细节和带噪输入。](/deco/fig7-jit.png)

<p class="note-caption">图 7 · 把左侧的语义条件与右侧解码器能接触到的高频信息分开看。<a href="https://arxiv.org/pdf/2511.19365v2#page=12">原文附录 A，p. 12</a></p>

附录用 $x_0=x_{\mathrm{low}}+\Delta$ 表示干净图由低频成分与高频细节 $\Delta$ 组成。JiT 预测干净图，再使用当前带噪图换算速度。DeCo 的 DiT 学习低频语义条件，解码器可直接访问含有高频信号的 $x_t$。附录把这一路直觉写成下面的未编号式。括号里的量表示把高频细节与当前噪声状态的差交给轻量解码器处理，$t$ 是正文插值轨迹的时间量。 [论文附录 A](https://arxiv.org/pdf/2511.19365v2#page=12)

$$
v_\theta=\frac{x_{\mathrm{low}}+(\Delta-x_t)}{t}.
$$

这个解释式用朝向干净图的速度，方向与正文式 (3) 的前向导数相反。实际 DeCo 按式 (5) 由解码器直接输出速度，公开代码没有显式拆出 $\Delta$ 或用该式除以 $t$。仓库中的 `JiT+REPA` 训练器则用预测图减当前图，再除以截断过的噪声比例来算速度。 [DeCo 直接速度监督](https://github.com/Zehong-Ma/DeCo/blob/0792af05c9d8dce6c61e5636d136488f264065c7/src/diffusion/flow_matching/training_repa_DeCo.py#L226-L251) · [JiT 换算](https://github.com/Zehong-Ma/DeCo/blob/0792af05c9d8dce6c61e5636d136488f264065c7/src/diffusion/flow_matching/training_repa_JiT.py#L73-L101)

## 3. 对比实验

### 3.1 同预算比较 · ImageNet-256，不使用 CFG

所有模型在 ImageNet-1K 的 $256\times256$ 图像上按类别训练 200k 步，采用大号 DiT 级别的配置。Baseline 与 DeCo 的 DiT 都用边长 16 的 patch、SwiGLU、二维 RoPE、RMSNorm 和 REPA。作者将基线末尾两个 DiT 块换成像素解码器。公开的大号配置对应基线 24 个 DiT 块，DeCo 为 22 个 DiT 块加 3 个像素块。论文训练设全局 batch 256、AdamW 和恒定学习率 $10^{-4}$。附录表 5 写时间采样为 $\operatorname{logit}(t)\sim\mathcal N(\mu,\sigma^2)$，$\mu=0,\sigma=1$，即先采标准正态再用 sigmoid 得到 $t$。推理除 PixelFlow 用 100 步外，均用 50 步 Euler，无分类器引导（CFG）。训练显存及每步耗时按 8 张 A800、batch 256 测量，推理按单张 A800、batch 1 测量。 [论文 §4.1、附录 B.1](https://arxiv.org/pdf/2511.19365v2#page=12) · [Baseline 大号配置](https://github.com/Zehong-Ma/DeCo/blob/0792af05c9d8dce6c61e5636d136488f264065c7/configs_c2i/Baseline_DiT.yaml#L43-L79) · [DeCo 大号配置](https://github.com/Zehong-Ma/DeCo/blob/0792af05c9d8dce6c61e5636d136488f264065c7/configs_c2i/DeCo_large.yaml#L44-L83)

<p class="note-caption">表 5 · 附录模型与训练配置。采样区列的是类别生成默认设置，200k 步对照和文生图采用各自的设置。<a href="https://arxiv.org/pdf/2511.19365v2#page=13">原文附录 B.4，p. 13</a></p>

![论文表 5 的完整表格，列出 L、XL、XXL 三种模型的结构以及优化器、时间采样和 ODE 采样配置。](/deco/table5-config.png)

类别生成的指标从不同角度比较生成集与参考图像。**FID** 比较两组图像的 Inception 特征分布，**sFID** 用保留空间结构的特征比较，二者越低越好。**IS** 用分类器衡量单图可辨识程度和跨图的类别多样性。**Precision** 衡量生成样本落在真实分布附近的比例，**Recall** 衡量生成集对真实数据的覆盖，三者越高越好。官方 README 说明 FID 用 ADM 评测套件，公开的 ImageNet XL 配置生成 50,000 张图。 [论文 §4](https://arxiv.org/pdf/2511.19365v2#page=5) · [官方评测说明](https://github.com/Zehong-Ma/DeCo/blob/0792af05c9d8dce6c61e5636d136488f264065c7/README.md#-usages) · [ImageNet 评测配置](https://github.com/Zehong-Ma/DeCo/blob/0792af05c9d8dce6c61e5636d136488f264065c7/configs_c2i/DeCo_XL.yaml#L94-L117)

<p class="note-caption">表 1 · 200k 步对照。灰字 DiT-L/2 使用 VAE，PixDDT 是作者将 DDT 移到像素空间的对照，JiT+REPA 在同一基线中采用 JiT 的预测方式。† 表示 100 步。<a href="https://arxiv.org/pdf/2511.19365v2#page=6">原文 p. 6</a></p>

![论文表 1 的完整表格，包含基线、外部对照和 DeCo 变体的参数、显存、延迟与生成指标。](/deco/table1-controlled.png)

[查看表 1 原图](/deco/table1-controlled.png)

DeCo 的 FID 为 **31.35**，同表的 Baseline、JiT+REPA、PixNerd、PixDDT、PixelFlow 和 DiT-L/2 分别为 **61.10、39.06、37.49、46.37、54.33、41.93**。sFID 也从 Baseline 的 15.86 降至 9.34。DeCo 以 426M 参数对 Baseline 的 459M，单图均为 0.46 s。DeCo 训练为 0.24 s/步、27.5 GB，基线为 0.22 s/步、24.8 GB。这里的收益是同等训练步数下更好的生成质量，单步训练有额外开销。 [论文表 1](https://arxiv.org/pdf/2511.19365v2#page=6)

### 3.2 类别生成主结果 · ImageNet-256 和 512，使用 CFG

ImageNet-256 的 XL 模型从头训练。$512\times512$ 结果以 256 模型训练 320 epochs 的权重继续训练 20 epochs，表 2 记作 340。默认用 100 步 Euler，256 的 320/800 epoch 模型分别用 CFG 3.2/3.0，512 的 340 epoch 模型用 5.0。附录表 5 给出引导区间 $[0.1,1]$，公开配置中该区间按源码的时间方向解释。表 2 的 NFE 是网络求值次数，`×2` 区分有条件与无条件分支，蓝底的 50 步 Heun 每步有两次速度求值。延迟在单张 A800 测量。 [论文附录 B.2、表 5](https://arxiv.org/pdf/2511.19365v2#page=12) · [512 官方配置](https://github.com/Zehong-Ma/DeCo/blob/0792af05c9d8dce6c61e5636d136488f264065c7/configs_c2i/DeCo_XL_512.yaml#L62-L86) · [Euler 引导区间实现](https://github.com/Zehong-Ma/DeCo/blob/0792af05c9d8dce6c61e5636d136488f264065c7/src/diffusion/flow_matching/sampling.py#L66-L104)

<p class="note-caption">表 2 · ImageNet 类别生成的完整主表。先比较同分辨率且训练 epochs、NFE 接近的行，再看灰字潜空间模型和蓝底 Heun 对照。<a href="https://arxiv.org/pdf/2511.19365v2#page=7">原文 p. 7</a></p>

![论文表 2 的完整表格，分别列出 ImageNet 256 和 512 下各模型的训练轮数、模型调用次数、延迟与五项质量指标。](/deco/table2-imagenet.png)

[查看表 2 原图](/deco/table2-imagenet.png)

- **256，320 epochs。** 同为 `100×2` NFE，DeCo 的 FID 1.90 优于自家 Baseline 的 2.79 和 PixNerd 的 1.95。三者单图耗时分别 1.05、1.03、1.18 s。PixelFlow 的 FID 1.98 用了 `120×2` NFE 和 9.78 s。
- **256，长训与采样预算。** DeCo 训练 800 epochs，100 步时 FID 1.71、1.05 s，250 步时 FID **1.62**、2.63 s。同为 800 epochs、`250×2` 的潜空间 REPA-XL/2 的 FID 更低（1.42），单图 3.44 s。蓝底对照用 600 epochs、50 步 Heun，DeCo-XL/16 的 FID 1.69，JiT-H/16 为 1.86，两者模型规模分别为 682M 和 953M。
- **512，320 + 20 epochs。** 同为 340 epochs、`100×2` NFE，DeCo 与 PixNerd 的 FID 为 **2.22** 对 2.84，延迟为 2.25 对 2.47 s。DeCo 的 FID 与 IS 优于潜空间 SiT-XL/2（2.62、252.2 对 DeCo 的 2.22、290.0），SiT 的 sFID 和 Precision 更好（4.18、0.84 对 DeCo 的 4.67、0.80）。两者训练和采样预算不同。 [论文表 2](https://arxiv.org/pdf/2511.19365v2#page=7)

![论文图 5，横轴是训练步数，纵轴是 FID-50K。DeCo 在 400k 步达到 2.57，基线到 4M 步为 2.59。](/deco/fig5-fid-curve.png)

<p class="note-caption">图 5 · DeCo 在 400k 步（约 80 epochs）为 2.57，Baseline 在 4M 步（约 800 epochs）为 2.59。图注的 10× 指两点的迭代数之比。<a href="https://arxiv.org/pdf/2511.19365v2#page=5">原文 p. 5</a></p>

![论文图 6，ImageNet-256 类别生成的动物与风景样本。](/deco/fig6-imagenet256.jpg)

<p class="note-caption">图 6 · ImageNet-256 定性样本。动物的羽毛、毛发和背景纹理可与类别主体一起看。<a href="https://arxiv.org/pdf/2511.19365v2#page=6">原文 p. 6</a></p>

![论文图 10，附录的另一组 ImageNet-256 样本，包括鸟类、哺乳动物、食物和风景。](/deco/fig10-imagenet256-supplement.jpg)

<p class="note-caption">图 10 · 附录给出的 256 分辨率类别生成样本。<a href="https://arxiv.org/pdf/2511.19365v2#page=17">原文 p. 17</a></p>

![论文图 11，ImageNet-512 样本，包括动物、车辆、食物和山景。](/deco/fig11-imagenet512-supplement.jpg)

<p class="note-caption">图 11 · 512 分辨率类别生成样本。可放大看动物毛发和车辆轮廓。<a href="https://arxiv.org/pdf/2511.19365v2#page=18">原文 p. 18</a></p>

### 3.3 文生图 · GenEval 和 DPG-Bench

DeCo-XXL/16 用 BLIP3o 约 3600 万张图作预训练数据，先训练 256 分辨率 200k 步（全局 batch 1536），再训练 512 分辨率 80k 步（全局 batch 512）。最后使用 BLIP3o-60k 指令数据于 512 分辨率微调 40k 步。论文报告梯度裁剪，整段训练约用 8 张 H800 跑 6 天，默认采样是二阶 Adams、25 步、CFG 4.0。公开 SFT 配置也使用这三项采样设定，并将训练和采样的 `timeshift` 分别设为 4.0、3.0。 [论文附录 B.3](https://arxiv.org/pdf/2511.19365v2#page=12) · [官方 SFT 配置](https://github.com/Zehong-Ma/DeCo/blob/0792af05c9d8dce6c61e5636d136488f264065c7/configs_t2i/sft_res512.yaml#L63-L104)

GenEval 用物体检测等自动评测检查单物体、双物体、计数、颜色、空间位置和颜色归属，Overall 汇总六类。公开配置对元数据中的 553 条提示词各生成 4 张。DPG-Bench 通过视觉问答检查长提示词中不同对象、属性和关系是否出现在图中。两套评测分数均越高越好。该对比面向整套系统，各模型的训练量、文本编码器和采样预算未统一。公开仓库包含 DPG-Bench 提示词和拼图工具，SFT 配置只启用了 GenEval，论文也未给出对应 81.4 的完整评测命令。 [论文 §4.3、参考文献 14 与 21](https://arxiv.org/pdf/2511.19365v2#page=8) · [官方 GenEval 评测配置](https://github.com/Zehong-Ma/DeCo/blob/0792af05c9d8dce6c61e5636d136488f264065c7/configs_t2i/sft_res512.yaml#L114-L139) · [提示词元数据](https://github.com/Zehong-Ma/DeCo/blob/0792af05c9d8dce6c61e5636d136488f264065c7/evaluations/geneval/evaluation_metadata.jsonl) · [DPG-Bench 评测文件](https://github.com/Zehong-Ma/DeCo/tree/0792af05c9d8dce6c61e5636d136488f264065c7/evaluations/dpg)

<p class="note-caption">表 3 · 512 文生图主表。中间为 GenEval 六个子项和总分，最右为 DPG-Bench 均分。<a href="https://arxiv.org/pdf/2511.19365v2#page=7">原文 p. 7</a></p>

![论文表 3 的完整表格，包含两组文生图评测和各扩散模型的参数量。](/deco/table3-text-to-image.png)

[查看表 3 原图](/deco/table3-text-to-image.png)

1.1B 的 DeCo 在表 3 的 GenEval 总分 **0.86** 领先，同表 PixNerd、PixelFlow、BLIP3o、OmniGen2、SD3、FLUX.1-dev 依次为 0.73、0.60、0.81、0.80、0.68、0.67。DeCo 的位置 0.80、颜色归属 0.79 领先表内其他分数，双物体 0.92 低于 OmniGen2 的 0.95，计数 0.72 低于 FLUX.1-dev 的 0.79。DPG-Bench 的 **81.4** 高于 PixNerd 的 80.9 和同数据来源的 BLIP3o 的 79.4，低于 FLUX.1-dev 的 84.0、OmniGen2 的 83.6 和 DALL-E 3 的 83.5。 [论文表 3](https://arxiv.org/pdf/2511.19365v2#page=7)

![论文图 9，附录展示用中、日、英文提示词生成的 512×512 人像和场景。](/deco/fig9-t2i-supplement.jpg)

<p class="note-caption">图 9 · 多语言提示词的 512 文生图样本。附录 F 展示中、日、英文输入的生成效果，主表未分语言打分。<a href="https://arxiv.org/pdf/2511.19365v2#page=16">原文 p. 16</a></p>

## 4. 消融实验

### 4.1 架构、FreqFM 和 REPA · 表 1

在 ImageNet-256、训练 200k 步、无 CFG 的条件下，保留 REPA、仅把单路基线换成 DeCo 架构，FID 从 **61.10 降到 34.12**，sFID 从 15.86 到 10.41，IS 从 16.81 到 46.44。再加 FreqFM，FID 到 **31.35**，sFID 到 9.34，IS 到 48.35，Recall 从 0.64 到 0.65。去掉 REPA、保留 DeCo 架构和 FreqFM 的行得到 **67.55 FID** 和 **10.58 sFID**，说明在这组设置下，完整模型的指标依赖 REPA，且 FID 和 sFID 对移除 REPA 的响应幅度不同。表中缺少同时移除 REPA 与 FreqFM 的 DeCo，无法单独估计频率损失在无 REPA 时的增量。 [表 1 原图](/deco/table1-controlled.png) · [原文 p. 6](https://arxiv.org/pdf/2511.19365v2#page=6)

### 4.2 为什么保留逐像素输入和 AdaLN · 图 4、表 4

![论文图 4，四条曲线分别是 Baseline 与 DeCo 的 DiT 输出及像素速度的归一化对数能量。蓝色实线在高频段最低，两模型的速度曲线相近。](/deco/fig4-dct-energy.png)

<p class="note-caption">图 4 · 右端是高频。DeCo 的 DiT 输出在这段明显下降，最终 RGB 速度仍有与基线相近的归一化频谱。<a href="https://arxiv.org/pdf/2511.19365v2#page=5">原文 p. 5</a></p>

附录算法 3 取 10,000 张图的全部 100 个采样步。分别将 DiT 输出和像素速度切成 $8\times8$ 的块，做二维 DCT 并平方系数得到能量。按 zigzag 顺序把二维频率位置排成 64 个频点，同频点累加后除以块数。对特征分支，算法写成 `Feats_S = log(1 + F_energy / F_num_blocks)`，再用 `Feats_S / max(Feats_S)` 归一化到 $[0,1]$。`F_energy` 与 `F_num_blocks` 是各频点的能量累积和参与统计的块数，速度分支用自己的 `V_energy` 和 `V_num_blocks` 重复这两步。图 4 比的是频谱形状，绝对能量和各频率对最终生成质量的独立贡献没有测出。 [论文 §3.4、附录 E.3 算法 3](https://arxiv.org/pdf/2511.19365v2#page=14)

<p class="note-caption">表 4 · 同表 1 的 ImageNet-256 训练和采样口径，六个子表各改变一个结构或超参数。<a href="https://arxiv.org/pdf/2511.19365v2#page=8">原文 p. 8</a></p>

![论文表 4 的完整表格，六项分别比较像素解码器宽度、深度、patch 大小、DiT 交互方式、频率损失系数和 JPEG 质量因子。](/deco/table4-ablation.png)

[查看表 4 原图](/deco/table4-ablation.png)

- **(a)、(b) 解码器容量。** 宽度 16/32/64 的 FID 为 37.63/34.12/35.88，深度 1/3/6 的 FID 为 37.10/34.12/35.46。32 通道、3 层在两组已测点里最好，对应论文报告的 8.5M 参数轻量解码器。两组最优值与表 1 的去 FreqFM 行一致，表 4 没有单独注明 (a)、(b) 的频率损失开关。
- **(c) 解码器输入尺度。** 输入 patch 边长 1/4/16 的 FID 为 31.35/34.39/55.59，sFID 为 9.34/11.15/44.16。保持参数和计算量近似，给解码器保留逐像素输入的效果最好。边长 16 时解码器与 DiT 使用同尺度的输入。
- **(d) 语义交互。** 用 AdaLN 的 FID/sFID/IS 为 31.35/9.34/48.35，换成把上采样后的 DiT 特征直接加到解码器特征上，为 36.02/9.99/41.74。此对照衡量这两种条件注入方式。
- **(e) FreqFM 系数。** 取 0.5/1/2 的 FID 为 33.54/31.35/32.97，取 1 最好。系数 0 对应表 1 的 34.12。
- **(f) JPEG 质量因子。** 取 50/85/100 的 FID 为 31.54/31.35/33.84。质量 100 对应式 (11) 的全 1 量化表，仍计算颜色变换后的频域误差，只是各系数同权。选择 85 比 100 的改善更明显，与 50 的差距为 0.19 FID。论文在表 4 每格给一个结果，未报告跨种子方差。 [论文 §4.4、表 4](https://arxiv.org/pdf/2511.19365v2#page=8)

图 4 支持 DeCo 主干高频受抑、完整速度保留高频的观察。表 4(c)(d) 分别在相近成本的输入尺度对照和指定注入方式的对照中支持两项设计。解码宽深、损失权重、JPEG 质量因子的选择依据是这一套 ImageNet-256 消融，正文没有给这些配置在 ImageNet-512 或文生图上的独立消融。 [论文 §3.4、§4.4](https://arxiv.org/pdf/2511.19365v2#page=8)
