---
type: paper
tags: ['Diffusion', 'DiT', 'Flow Matching', 'T2I']
status: reading
summary: 'Motivated by the simple yet effective diffusion transformer architectures on the latent space, we propose to model pixel space diffusion using a large-patch diffusion transformer and employ neural fields to decode these large patches, resulting in a single-stage streamlined end-to-end solution.'
models: ['PixNerd']
---

# PixNerd: Pixel Neural Field Diffusion

> **参考来源** · Shuai Wang、Ziteng Gao、Chenhui Zhu、Weilin Huang、Limin Wang。[ICLR 2026 Poster](https://openreview.net/forum?id=BDnOrExHmt) · [正式论文 PDF](https://proceedings.iclr.cc/paper_files/paper/2026/file/47f8478e53a40b9ba830b113fea01fdf-Paper-Conference.pdf) · [arXiv:2507.23268v2](https://arxiv.org/abs/2507.23268v2)（2025-08-04，与本地 LaTeX 对应） · [官方代码 `6da060b`](https://github.com/MCG-NJU/PixNerd/tree/6da060bd4b11a4a0ac2443a31b79701090e23c23)
>
> **精读进度**
>
> - 🔄 §1 引言 · 任务、动机和贡献
> - 🔄 §2 方法 · Pipeline、公式与官方实现
> - 🔄 §3 对比实验
> - 🔄 §4 消融实验

::: tip 发表信息
- **预印本首发**　2025 年 7 月 31 日（[arXiv v1](https://arxiv.org/abs/2507.23268v1)）
- **正式发表**　2026 年 4 月 20 日，ICLR 2026 Poster，pp. 43559–43580（[ICLR 论文集](https://proceedings.iclr.cc/paper_files/paper/2026/hash/47f8478e53a40b9ba830b113fea01fdf-Abstract-Conference.html)）

**BibTeX**

```bibtex
@inproceedings{ICLR2026_47f8478e,
 author = {Wang, Shuai and Gao, Ziteng and Zhu, Chenhui and Huang, Weilin and Wang, Limin},
 booktitle = {International Conference on Learning Representations},
 editor = {C. Vondrick and B. Hariharan and C. Raffel and L. Pinto and D. Yang and A. Faust},
 pages = {43559--43580},
 title = {PixNerd: Pixel Neural Field Diffusion},
 url = {https://proceedings.iclr.cc/paper_files/paper/2026/file/47f8478e53a40b9ba830b113fea01fdf-Paper-Conference.pdf},
 volume = {2026},
 year = {2026}
}
```
:::

## 1. 引言 · 任务、动机和贡献

PixNerd 是直接在 RGB 像素空间里运行的扩散 Transformer，支持给定类别生成图像和给定文本生成图像。下图是同一架构分别在两个分辨率上训练后的 ImageNet 样本。 [论文 §1](https://proceedings.iclr.cc/paper_files/paper/2026/file/47f8478e53a40b9ba830b113fea01fdf-Paper-Conference.pdf#page=2)

![不同分辨率的 ImageNet 样本，包括鸟、花、昆虫和车辆。](/pixelnerd/fig2-teaser.png)

<p class="note-caption">图 2 · ICLR 2026 p. 2。样本来自 ImageNet 256 和 512 的 PixNerd-XL/16，CFG 为 3.5，使用 50 步 Euler。 <a href="https://proceedings.iclr.cc/paper_files/paper/2026/file/47f8478e53a40b9ba830b113fea01fdf-Paper-Conference.pdf#page=2">论文原图</a></p>

VAE 用压缩后的网格降低扩散 Transformer 的 token 数，但需要额外训练，编解码也可能损失细节。直接在 RGB 上沿用小 patch 会让 token 变多。把去噪拆到多个分辨率能减轻计算，却加长了训练和采样流程。PixNerd 选择在整个采样过程中用大 patch 处理同一个分辨率，难点在于最终如何从一个 token 得到块里各个像素的速度。

<mark class="hl-key">一个 patch token 生成一套局部 MLP 权重，同一块的像素用各自的坐标和带噪 RGB 查询这套权重。</mark> 全图布局由 patch Transformer 处理，局部速度由神经场逐点计算。类条件的 XL/16 在正式版 ImageNet 256 上达到 1.93 FID，附录 ImageNet 512 为 2.45。文生图 XXL/16 在 GenEval、DPG 上分别为 0.73、80.9。 [论文 §1、表 1–3、表 9](https://proceedings.iclr.cc/paper_files/paper/2026/file/47f8478e53a40b9ba830b113fea01fdf-Paper-Conference.pdf)

## 2. 方法 · Pipeline、公式与官方实现

![左侧比较 latent diffusion、分辨率级联与 PixNerd 的单尺度像素扩散。右侧从带噪图、时间及条件追到 Transformer、动态 MLP 权重和逐像素速度。](/pixelnerd/fig1-architecture.png)

<p class="note-caption">图 1 · ICLR 2026 p. 1。沿右图从顶部输入走到左下的坐标查询和右下的速度输出。左图比较每条路线的采样尺度。 <a href="https://proceedings.iclr.cc/paper_files/paper/2026/file/47f8478e53a40b9ba830b113fea01fdf-Paper-Conference.pdf#page=1">论文原图</a></p>

给模型一张当前的带噪 RGB 图 $x_t$、时刻 $t$ 和条件 $y$。Transformer 在不重叠的 patch 序列上交互，给每块输出一个含全图上下文的 token。这个 token 决定该块的局部 MLP 权重。局部查询还拿到原始带噪图中的对应 RGB 值，图 1 右侧省略了这条支路，正文式 (9) 给出了它。每块的速度按原位置拼回整张图，采样器沿速度更新像素，再把下一时刻的图送回模型。 [论文 §3.2](https://proceedings.iclr.cc/paper_files/paper/2026/file/47f8478e53a40b9ba830b113fea01fdf-Paper-Conference.pdf#page=5)

以公开 XL/16 类条件配置的单张 $256\times256$ RGB 图为例，`unfold` 产生 `[1, 256, 768]`，即 256 块各 768 个原始 RGB 数值；26 个 Transformer block 后是 `[1, 256, 1152]`。并行保留的 RGB 变成 `[256, 256, 3]`，逐点拼上 64 维局部坐标编码再投影到 `[256, 256, 64]`，经过 4 个 `NerfBlock` 后逐点投影回三通道，`fold` 输出 `[1, 3, 256, 256]`。配置虽把输入接口写作 `vae`，`PixelAE` 默认仅做单位缩放与零平移。 [XL 配置](https://github.com/MCG-NJU/PixNerd/blob/6da060bd4b11a4a0ac2443a31b79701090e23c23/configs_c2i/pix256std1_repa_pixnerd_xl.yaml#L39-L55) · [类条件 `forward`](https://github.com/MCG-NJU/PixNerd/blob/6da060bd4b11a4a0ac2443a31b79701090e23c23/src/models/transformer/pixnerd_c2i.py#L361-L384) · [`PixelAE`](https://github.com/MCG-NJU/PixNerd/blob/6da060bd4b11a4a0ac2443a31b79701090e23c23/src/models/autoencoder/pixel.py#L4-L12)

### 2.1 从带噪图到速度监督 · 公式 (1)–(3)

公式编号沿用 ICLR 2026 正式版。预印本的 (1)–(3) 同号，(5)–(12) 对应正式版的 (4)–(11)。

式 (1) 把真实样本 $\boldsymbol x_{\mathrm{real}}$ 和标准高斯噪声 $\boldsymbol\epsilon$ 按时刻 $t$ 混合。$\alpha_t$ 控制图像保留量，$\sigma_t$ 控制噪声强度。给定干净图，$\boldsymbol x_t$ 的条件分布以缩放后的干净图为均值，协方差为 $\sigma_t^2\boldsymbol I$，其中 $\boldsymbol I$ 是单位矩阵。 [论文 §3.1](https://proceedings.iclr.cc/paper_files/paper/2026/file/47f8478e53a40b9ba830b113fea01fdf-Paper-Conference.pdf#page=4)

$$
\boldsymbol x_t=\alpha_t\boldsymbol x_{\mathrm{real}}+\sigma_t\boldsymbol\epsilon. \tag{1}
$$

式 (2) 是连续时间正向随机微分方程（SDE）。$f(t)\boldsymbol x_t$ 是确定性漂移，$g(t)$ 决定布朗运动增量 $\mathrm d\boldsymbol w$ 的尺度。原文给出 $f(t)=\frac{\mathrm d\log\alpha_t}{\mathrm dt}$，并把 $g(t)$ 印为 $\frac{\mathrm d\sigma_t^2}{\mathrm dt}-(\frac{\mathrm d\log\alpha_t}{\mathrm dt}\sigma_t^2)$。式 (3) 在逆时间漂移中加入边缘密度 $p(\boldsymbol x_t)$ 的对数梯度，即 score。它描述在有噪分布上往哪个方向走会提高密度，随机项仍保留。两式是背景，PixNerd 的主实验直接学习速度。 [论文 §3.1](https://proceedings.iclr.cc/paper_files/paper/2026/file/47f8478e53a40b9ba830b113fea01fdf-Paper-Conference.pdf#page=4)

$$
\mathrm d\boldsymbol x_t=f(t)\boldsymbol x_t\,\mathrm dt+g(t)\,\mathrm d\boldsymbol w. \tag{2}
$$

$$
\mathrm d\boldsymbol x_t=[f(t)\boldsymbol x_t-g(t)^2\nabla_{\boldsymbol x}\log p(\boldsymbol x_t)]\,\mathrm dt+g(t)\,\mathrm d\boldsymbol w. \tag{3}
$$

arXiv v2 §3.1 还列出概率流 ODE，对应确定性漂移中的半倍 score 修正。它与相应 SDE 具有相同的逐时刻边缘密度。正式版删去了这条式子，下面保留预印本编号。 [arXiv v2 p. 4](https://arxiv.org/pdf/2507.23268v2#page=4)

$$
\mathrm d\boldsymbol x_t=[f(t)\boldsymbol x_t-\tfrac12 g(t)^2\nabla_{\boldsymbol x_t}\log p(\boldsymbol x_t)]\,\mathrm dt. \tag{预印本 4}
$$

Rectified Flow 用直线连接噪声端和数据端。正文把 $\boldsymbol v_t$ 写成 $\mathrm d\boldsymbol x_t$，这里指对时间的速度。公开实现的线性调度取 $\alpha_t=t$、$\sigma_t=1-t$，对二者求导取得正一和负一，所以监督信号是干净图减本次采样的噪声。训练的 `lognorm_t` 分支先采正态数再做 sigmoid，得到有界的 $t$，可再做 time shift。去噪器 $v_\theta$ 接收混合图和时刻（条件在记号中省略），回归同尺寸的 RGB 速度。 [线性调度](https://github.com/MCG-NJU/PixNerd/blob/6da060bd4b11a4a0ac2443a31b79701090e23c23/src/diffusion/flow_matching/scheduling.py#L6-L14) · [训练目标](https://github.com/MCG-NJU/PixNerd/blob/6da060bd4b11a4a0ac2443a31b79701090e23c23/src/diffusion/flow_matching/training_repa.py#L65-L80)

### 2.2 Patch Transformer · 公式 (4)–(5)

$\mathbf X_t$ 是这次带噪图的 patch 特征序列。式 (4) 让每块通过注意力读取其他块，式 (5) 让前馈网络 FFN 在各 token 内混合特征通道。两个式子里的等号表示按顺序写回残差，$y,t$ 经自适应归一化调制（AdaLN）控制两次更新。论文用 `AdaLN` 统称条件调制。代码分别用时间和类别嵌入得到 `c`，为 attention 和 SwiGLU FFN 各生成 shift、scale、gate。输入先做 RMSNorm 和缩放平移，分支结果乘 gate 再加回。图像 token 的注意力还用 2D RoPE 表示块在全图的位置。 [论文 §3.1](https://proceedings.iclr.cc/paper_files/paper/2026/file/47f8478e53a40b9ba830b113fea01fdf-Paper-Conference.pdf#page=4) · [类条件 DiT block](https://github.com/MCG-NJU/PixNerd/blob/6da060bd4b11a4a0ac2443a31b79701090e23c23/src/models/transformer/pixnerd_c2i.py#L174-L209) · [条件嵌入](https://github.com/MCG-NJU/PixNerd/blob/6da060bd4b11a4a0ac2443a31b79701090e23c23/src/models/transformer/pixnerd_c2i.py#L361-L372)

$$
\mathbf X_t=\mathbf X_t+\operatorname{AdaLN}(\boldsymbol y,\boldsymbol t,\operatorname{Attention}(\mathbf X_t)). \tag{4}
$$

$$
\mathbf X_t=\mathbf X_t+\operatorname{AdaLN}(\boldsymbol y,\boldsymbol t,\operatorname{FFN}(\mathbf X_t)). \tag{5}
$$

### 2.3 局部坐标查询 · 公式 (6)、(7)、(11)

式 (6) 是论文拿来比较的正余弦位置编码。$i,j$ 是块内两个坐标，$L$ 是最高频率档。分别对两个轴计算从 $2^0$ 到 $2^L$ 的正弦和余弦，把结果拼为位置向量 $\operatorname{PE}(i,j)$。式 (7) 给出普通神经场：用 $\theta=\{\mathbf W_1,\mathbf W_2\}$ 指定一个 `Linear → SiLU → Linear`，把坐标向量映射到位置特征 $\mathbf V^n(i,j)$。上标 $n$ 标记要查询的区域，固定权重时，同一网络可在不同坐标产生不同值。 [论文 §3.1](https://proceedings.iclr.cc/paper_files/paper/2026/file/47f8478e53a40b9ba830b113fea01fdf-Paper-Conference.pdf#page=4)

$$
\operatorname{PE}(i,j)=\sin(2^0\pi i),\cos(2^0\pi i),\ldots,\sin(2^L\pi i),\cos(2^L\pi i),\ldots,\sin(2^L\pi j),\cos(2^L\pi j). \tag{6}
$$

$$
\mathbf V^n(i,j)=\operatorname{MLP}_{\theta}(\operatorname{PE}(i,j)). \tag{7}
$$

式 (11) 的 DCT-Basis 把两个轴的余弦相乘。$k_1,k_2$ 枚举各自轴的频率，$K$ 是式子中的频率范围上界。一个频率对给一个特征，一个位置因此同时携带多个二维频率响应。附录 A.10 和类条件代码把坐标网格均匀取在 $[0,1]$，以 `linspace(0, max_freqs, max_freqs)` 取频率（含零频），乘 $\pi$ 再做余弦，并按 `1 / (1 + freqs_x * freqs_y)` 衰减频率对的幅度。`max_freqs=8` 时得到 64 维，和三个带噪 RGB 值拼接后做共享线性嵌入。这里 `max_freqs` 和 patch 边长是不同的代码参数。 [论文式 (11)、附录 A.10](https://proceedings.iclr.cc/paper_files/paper/2026/file/47f8478e53a40b9ba830b113fea01fdf-Paper-Conference.pdf#page=21) · [类条件 `NerfEmbedder`](https://github.com/MCG-NJU/PixNerd/blob/6da060bd4b11a4a0ac2443a31b79701090e23c23/src/models/transformer/pixnerd_c2i.py#L212-L248)

$$
\operatorname{DCT\text{-}PE}(i,j)=\{\cos(k_1 i)\cos(k_2 j)\}_{k_1,k_2\in(0,K]}. \tag{11}
$$

![SinCos 和 DCT 局部位置特征热图。纵轴枚举位置，横轴枚举编码通道。](/pixelnerd/fig12-coordinate-features.png)

<p class="note-caption">图 12 · ICLR 2026 p. 21。比较沿位置轴移动时两组通道的变化。图 6d 再检验编码差异是否对应生成指标改善。 <a href="https://proceedings.iclr.cc/paper_files/paper/2026/file/47f8478e53a40b9ba830b113fea01fdf-Paper-Conference.pdf#page=21">论文原图</a></p>

### 2.4 Patch token 生成神经场参数 · 公式 (8)–(10)、附录 A.9

式 (8) 取第 $n$ 块最后的 Transformer token $\mathbf X^n$，经过 SiLU 和线性投影，把输出拆成两个矩阵。$D_1$ 是神经场输入和返回的特征宽度，$D_2$ 是中间扩展宽度。$\mathbf W_1^n$ 把特征映到 $D_2$，$\mathbf W_2^n$ 映回 $D_1$。线性层的参数由训练学到，每块的 $\mathbf W_1^n,\mathbf W_2^n$ 则是随图、时刻和条件变化的网络输出。 [论文 §3.2](https://proceedings.iclr.cc/paper_files/paper/2026/file/47f8478e53a40b9ba830b113fea01fdf-Paper-Conference.pdf#page=5)

$$
\mathbf W_1^n,\mathbf W_2^n=\operatorname{Linear}(\operatorname{SiLU}(\mathbf X^n)). \tag{8}
$$

式 (9) 把块内坐标的编码与该位置的带噪值 $\boldsymbol x^n(i,j)$ 拼接，交给使用两组归一化权重的局部 MLP，得到逐点特征 $\mathbf V^n(i,j)$。每块各位置共享权重，查询向量随位置变化，局部 MLP 无需在像素之间做注意力。附录 A.9 的无编号公式给出逐行归一化，$\mathbf W=[\mathbf w_1,\mathbf w_2,\ldots,\mathbf w_n]^\top\in\mathbb R^{D_1\times D_2}$，每行 $\mathbf w_i$ 除以自身范数。下式按附录文字校正了末项重复写成 $\mathbf w_2$ 的排版。 [论文 §3.2、附录 A.9](https://proceedings.iclr.cc/paper_files/paper/2026/file/47f8478e53a40b9ba830b113fea01fdf-Paper-Conference.pdf#page=20)

$$
\mathbf V^n(i,j)=\operatorname{MLP}_{\theta^n}(\operatorname{Concat}([\operatorname{PE}(i,j),\boldsymbol x^n(i,j)])),\qquad
\theta^n=\left\{\frac{\mathbf W_1^n}{\lVert\mathbf W_1^n\rVert},\frac{\mathbf W_2^n}{\lVert\mathbf W_2^n\rVert}\right\}. \tag{9}
$$

$$
\mathbf W=\left[\frac{\mathbf w_1}{\lVert\mathbf w_1\rVert},\frac{\mathbf w_2}{\lVert\mathbf w_2\rVert},\ldots,\frac{\mathbf w_n}{\lVert\mathbf w_n\rVert}\right]^\top\in\mathbb R^{D_1\times D_2}.
$$

式 (10) 用共享线性读出将每个位置的神经场特征映射到 RGB 速度 $\boldsymbol v^n(i,j)$。公式写成一次线性投影，附录默认配置还对最终局部特征做归一化。 [论文式 (10)、附录 A.9](https://proceedings.iclr.cc/paper_files/paper/2026/file/47f8478e53a40b9ba830b113fea01fdf-Paper-Conference.pdf#page=20)

$$
\boldsymbol v^n(i,j)=\operatorname{Linear}(\mathbf V^n(i,j)). \tag{10}
$$

**公开类条件实现。** `s` 是已经与时间嵌入相加再过 SiLU 的 patch token。每个 `NerfBlock` 用自己的线性层从同一个 `s` 产生 FC1、FC2，供该块所有像素查询。C2I 的 L/16 和 XL/16 配置都先将像素特征从 64 维扩到 128 维，再映回 64 维。权重以输入通道在前、输出通道在后的布局参与 `bmm`，沿 `dim=-2` 归一化，等价于论文按输出神经元的权重行归一化。局部块还做输入 RMSNorm、SiLU 和特征残差，末尾是 `RMSNorm → Linear → fold`。官方 L/16 的 22 个 Transformer block 后接 2 个 `NerfBlock`，XL/16 则是 26 加 4。一个 `NerfBlock` 内部有两次线性变换。 [类条件权重生成与读出](https://github.com/MCG-NJU/PixNerd/blob/6da060bd4b11a4a0ac2443a31b79701090e23c23/src/models/transformer/pixnerd_c2i.py#L251-L287) · [类条件数据流](https://github.com/MCG-NJU/PixNerd/blob/6da060bd4b11a4a0ac2443a31b79701090e23c23/src/models/transformer/pixnerd_c2i.py#L361-L384) · [L 配置](https://github.com/MCG-NJU/PixNerd/blob/6da060bd4b11a4a0ac2443a31b79701090e23c23/configs_c2i/pix256std1_repa_pixnerd_large.yaml#L44-L55) · [XL 配置](https://github.com/MCG-NJU/PixNerd/blob/6da060bd4b11a4a0ac2443a31b79701090e23c23/configs_c2i/pix256std1_repa_pixnerd_xl.yaml#L44-L55)

附录 A.11 用 QK-Norm 作类比。位置编码类似 query，$\mathbf W_1$ 和 $\mathbf W_2$ 分别类似 key 和 value。实际局部计算仍是上述 MLP，作者借这个类比解释只归一化 FC1 在短训练中的效果，并报告长时间类条件训练时只归一化 FC1 会出现 loss spike。 [附录 A.11](https://proceedings.iclr.cc/paper_files/paper/2026/file/47f8478e53a40b9ba830b113fea01fdf-Paper-Conference.pdf#page=21)

### 2.5 文本条件与任意分辨率

冻结的 Qwen3-1.7B 把提示词编码为文本序列。公开实现投影文本、加入可学习位置嵌入，再用随时间调制的 text refine blocks 更新文本。图像 query 对拼接后的图像与文本 key/value 做注意力，输出图像 token。公开 demo 配置使用 4 个 text refine blocks、16 个图像 Transformer blocks 和 2 个局部神经场块。其局部坐标由 `precompute_freqs_cis_ex2d` 构造，与类条件的 DCT-Basis 实现不同，代码里的局部变量名仍叫 `dct`。文生图路径仅归一化 FC1，最终速度投影前没有类条件路径的 RMSNorm。 [论文 §4.5 与附录 A.9、A.11](https://proceedings.iclr.cc/paper_files/paper/2026/file/47f8478e53a40b9ba830b113fea01fdf-Paper-Conference.pdf#page=8) · [Qwen 特征](https://github.com/MCG-NJU/PixNerd/blob/6da060bd4b11a4a0ac2443a31b79701090e23c23/src/models/conditioner/qwen3_text_encoder.py#L8-L36) · [文生图注意力](https://github.com/MCG-NJU/PixNerd/blob/6da060bd4b11a4a0ac2443a31b79701090e23c23/src/models/transformer/pixnerd_t2i_heavydecoder.py#L40-L79) · [文生图坐标与局部 MLP](https://github.com/MCG-NJU/PixNerd/blob/6da060bd4b11a4a0ac2443a31b79701090e23c23/src/models/transformer/pixnerd_t2i_heavydecoder.py#L82-L140) · [频率实现](https://github.com/MCG-NJU/PixNerd/blob/6da060bd4b11a4a0ac2443a31b79701090e23c23/src/models/layers/rope.py#L22-L37) · [demo 配置](https://github.com/MCG-NJU/PixNerd/blob/6da060bd4b11a4a0ac2443a31b79701090e23c23/configs_t2i/inference_heavydecoder.yaml#L43-L61)

附录 A.5 从一张目标尺寸的带噪图分出两条路径。Transformer 输入重采样到预训练尺寸，保持 token 数；神经场仍读取目标网格上的带噪 RGB，并在每个对应块的局部坐标上计算目标尺寸速度。公开 demo 会把目标边长取到 32 的整数倍，再按相对于 512 的长宽比例确定局部 patch 网格。每个去噪步都走这两条路径。 [附录 A.5](https://proceedings.iclr.cc/paper_files/paper/2026/file/47f8478e53a40b9ba830b113fea01fdf-Paper-Conference.pdf#page=17) · [`app.py` 尺寸设置](https://github.com/MCG-NJU/PixNerd/blob/6da060bd4b11a4a0ac2443a31b79701090e23c23/app.py#L86-L103) · [可变解码网格与拼图](https://github.com/MCG-NJU/PixNerd/blob/6da060bd4b11a4a0ac2443a31b79701090e23c23/src/models/transformer/pixnerd_t2i_heavydecoder.py#L276-L317)

[![四组文本提示词各展示几种不同宽高或分辨率的生成图，例如雪屋、星云和水下场景。](/pixelnerd/fig9-resolution.png)](/pixelnerd/fig9-resolution.png)

<p class="note-caption">图 9 · ICLR 2026 p. 17。按组比较不同尺寸的展示样本。附录没有报告逐分辨率定量指标。 <a href="https://proceedings.iclr.cc/paper_files/paper/2026/file/47f8478e53a40b9ba830b113fea01fdf-Paper-Conference.pdf#page=17">论文原图</a></p>

### 2.6 训练与采样

正式版附录 A.4 报告默认启用表征对齐（REPA）。预印本 §4 和公开 C2I 配置用第 8 层对齐 DINOv2-Base，权重 0.5。训练时，冻结的 DINOv2 从干净图提取目标特征，去噪器从带噪图的中间层取特征，经可训练投影后做余弦对齐。优化目标由平均速度平方误差加上加权的平均余弦距离组成，反向更新去噪器和投影层。正式文生图训练说明冻结 Qwen，公开 T2I 配置将 REPA hook 放在第 6 层。C2I 论文训练设置为 EMA 0.9999，默认 8 张 A100，无梯度裁剪及学习率 warm-up。 [正式版 §4.4](https://proceedings.iclr.cc/paper_files/paper/2026/file/47f8478e53a40b9ba830b113fea01fdf-Paper-Conference.pdf#page=7) · [正式版附录 A.4](https://proceedings.iclr.cc/paper_files/paper/2026/file/47f8478e53a40b9ba830b113fea01fdf-Paper-Conference.pdf#page=17) · [arXiv v2 §4](https://arxiv.org/pdf/2507.23268v2#page=6) · [REPA 损失与 hook](https://github.com/MCG-NJU/PixNerd/blob/6da060bd4b11a4a0ac2443a31b79701090e23c23/src/diffusion/flow_matching/training_repa.py#L29-L112) · [冻结与训练入口](https://github.com/MCG-NJU/PixNerd/blob/6da060bd4b11a4a0ac2443a31b79701090e23c23/src/lightning_model.py#L54-L81) · [C2I 配置](https://github.com/MCG-NJU/PixNerd/blob/6da060bd4b11a4a0ac2443a31b79701090e23c23/configs_c2i/pix256std1_repa_pixnerd_xl.yaml#L60-L92) · [T2I 预训练配置](https://github.com/MCG-NJU/PixNerd/blob/6da060bd4b11a4a0ac2443a31b79701090e23c23/configs_t2i/pretraining_res256.yaml#L56-L76)

推理从纯噪声端 $t=0$ 到图像端 $t=1$。Euler 用当前预测速度推进一步。Adams 型线性多步法从已有时间节点预计算积分系数，再加权组合当前与过去的速度，低阶启动后使用指定阶数。分类器自由引导（CFG）用无条件速度加上放大后的条件差值，区间外在公开实现中取尺度 1，回到条件预测。两种采样器会成批计算条件和无条件速度，并在代码中用严格不等式判定区间内部。T2I demo 默认二阶、25 步、CFG 4.0、采样 time shift 3.0。论文使用求解器名称和配置，未展开相应公式。 [Euler](https://github.com/MCG-NJU/PixNerd/blob/6da060bd4b11a4a0ac2443a31b79701090e23c23/src/diffusion/flow_matching/sampling.py#L65-L104) · [Adams 多步法](https://github.com/MCG-NJU/PixNerd/blob/6da060bd4b11a4a0ac2443a31b79701090e23c23/src/diffusion/flow_matching/adam_sampling.py#L63-L120) · [CFG](https://github.com/MCG-NJU/PixNerd/blob/6da060bd4b11a4a0ac2443a31b79701090e23c23/src/diffusion/base/guidance.py#L3-L6) · [T2I 采样配置](https://github.com/MCG-NJU/PixNerd/blob/6da060bd4b11a4a0ac2443a31b79701090e23c23/configs_t2i/inference_heavydecoder.yaml#L77-L85)

## 3. 对比实验

### 3.1 ImageNet 类别条件生成

给定 ImageNet 类别，从高斯噪声生成 $256\times256$ 或 $512\times512$ 图像。FID 比较生成图与真实图在 Inception 特征空间中的分布距离，sFID 用空间特征衡量分布差异，两项越低越好。IS 看生成图的类别可辨识度与整体类别多样性。Precision 估计生成样本落入真实样本分布的程度，Recall 估计真实样本分布被生成样本覆盖的程度，三项越高越好。公开 C2I 配置生成 50,000 张样本，仓库使用 ADM evaluation suite。表中 NFE 是网络评估次数，`50×2` 分别计入 50 步中的有条件和无条件预测。 [论文 §4、表 1](https://proceedings.iclr.cc/paper_files/paper/2026/file/47f8478e53a40b9ba830b113fea01fdf-Paper-Conference.pdf#page=8) · [评测配置](https://github.com/MCG-NJU/PixNerd/blob/6da060bd4b11a4a0ac2443a31b79701090e23c23/configs_c2i/pix256std1_repa_pixnerd_xl.yaml#L99-L116) · [代码评测说明](https://github.com/MCG-NJU/PixNerd/blob/6da060bd4b11a4a0ac2443a31b79701090e23c23/README.md#L42-L58)

<p class="note-caption">表 1 · ICLR 2026 p. 8。ImageNet 256 的系统级比较，包含 latent 和像素模型。训练轮数、采样设置和模型不同，光看 FID 不能隔离任一因素。 <a href="https://proceedings.iclr.cc/paper_files/paper/2026/file/47f8478e53a40b9ba830b113fea01fdf-Paper-Conference.pdf#page=8">论文原表</a></p>

[![ImageNet 256 表，列有模型参数、训练 epoch、NFE、延迟及 FID、sFID、IS、Precision 和 Recall。](/pixelnerd/table1-imagenet256.png)](/pixelnerd/table1-imagenet256.png)

| 表 1 摘录 · 代表模型与 PixNerd 配置 | Epochs | 延迟（秒/图） | FID ↓ | sFID ↓ |
| --- | ---: | ---: | ---: | ---: |
| DiT-XL | 1400 | 2.82 | 2.27 | 4.60 |
| SiT-XL | 1400 | 2.82 | 2.06 | 4.50 |
| DDT-XL | 400 | 2.92 | 1.26 | 4.51 |
| RDM | — | — | 1.99 | 3.99 |
| PixelFlow-XL/4 | 320 | 10.1 | 1.98 | 5.83 |
| PixDiT-L/16（Euler 50） | 160 | 0.48 | 4.11 | 6.61 |
| PixNerd-L/16（Euler 50） | 160 | 0.51 | 2.64 | 5.25 |
| PixNerd-XL/16（Adams-2，50 步） | 160 | 0.64 | 2.16 | 4.93 |
| PixNerd-XL/16（Euler 100） | 160 | 1.28 | 2.15 | 4.55 |
| PixNerd-XL/16（Euler 100） | 320 | 1.28 | 1.93 | 4.50 |
| PixNerd-XL/8（Euler 100） | 160 | 1.98 | 1.87 | 4.36 |

同一 XL/16、同样 100 步 Euler 的两行从 2.15 到 1.93，训练从 800k 延长到 1600k 步，CFG 也从 3.5 改到 3.0。XL/8 在 800k 步达到 1.87，但比 XL/16 的 100 步设置多花约 0.70 秒。取 1.93 的 XL/16 与 PixelFlow 的 1.98 相比，表中延迟为 1.28 对 10.1 秒，约为后者的八分之一。DDT-XL 的 1.26 仍低于 PixNerd。正文还报告 XL/16 Euler-50 为 2.29，该行不在正式表 1。 [论文 §4.4、表 1、表 6](https://proceedings.iclr.cc/paper_files/paper/2026/file/47f8478e53a40b9ba830b113fea01fdf-Paper-Conference.pdf#page=8)

<p class="note-caption">表 9 · ICLR 2026 p. 20。ImageNet 512 由 256 权重初始化，列出三个微调步数与引导组合。 <a href="https://proceedings.iclr.cc/paper_files/paper/2026/file/47f8478e53a40b9ba830b113fea01fdf-Paper-Conference.pdf#page=20">论文原表</a></p>

[![ImageNet 512 表，含 latent 模型、像素模型和三组 PixNerd 微调结果。](/pixelnerd/table9-imagenet512.png)](/pixelnerd/table9-imagenet512.png)

正式版附录 A.8 用 100 步 Euler，列出 100k 微调下 CFG 3.5 的 FID 2.84，以及 CFG 4.5 的 2.56。延长到 200k、仍用 CFG 4.5 和区间 $[0.1,1]$ 后，FID 为 2.45、sFID 为 5.19。FID 优于表中的像素基线 SimpleDiffusion（3.54）和 ADM-G + ADM-U（3.85），与 FlowDCN-XL/2（2.44）接近，仍高于 DDT-XL/2（1.28）。公开 README 的 200k 微调权重另报 2.42。预印本只报 2.84，512 段落中的微调步数为占位文本，且正文区间 $[0.3,1]$ 与表注 $[0.1,1]$ 不一致。 [正式版附录 A.8](https://proceedings.iclr.cc/paper_files/paper/2026/file/47f8478e53a40b9ba830b113fea01fdf-Paper-Conference.pdf#page=20) · [arXiv v2 p. 9](https://arxiv.org/pdf/2507.23268v2#page=9) · [官方 checkpoint 表](https://github.com/MCG-NJU/PixNerd/blob/6da060bd4b11a4a0ac2443a31b79701090e23c23/README.md#L20-L29)

### 3.2 文本条件生成

正式版约用 4500 万张公开来源图片，附录 A.3 列出 ImageNet、JourneyDB、LAION（aes6+）、CC12M、SAM、MidJourney23M。LAION 和 CC12M 部分链接失效，实际只取得子集。Qwen2.5-VL-7B 为训练图生成不同长度的英文描述，图片裁成 256 或 512 的方形。总 batch 分别为 1536 和 512，各预训练 200k 和 80k 步，默认 16 张 A100，再用 BLIP-3o 数据在 512 做监督微调。数据源配比及正式实验的 SFT 步数未报告。公开 512 预训练 YAML 将 `max_steps` 设为 400k。 [论文 §4.5](https://proceedings.iclr.cc/paper_files/paper/2026/file/47f8478e53a40b9ba830b113fea01fdf-Paper-Conference.pdf#page=8) · [附录 A.3](https://proceedings.iclr.cc/paper_files/paper/2026/file/47f8478e53a40b9ba830b113fea01fdf-Paper-Conference.pdf#page=17) · [公开 512 配置](https://github.com/MCG-NJU/PixNerd/blob/6da060bd4b11a4a0ac2443a31b79701090e23c23/configs_t2i/pretraining_res512.yaml#L7-L26)

<p class="note-caption">表 2 · ICLR 2026 p. 8。GenEval 按目标有无、数量、颜色、位置和颜色属性等分项评估，† 表示重写 prompt。 <a href="https://proceedings.iclr.cc/paper_files/paper/2026/file/47f8478e53a40b9ba830b113fea01fdf-Paper-Conference.pdf#page=8">论文原表</a></p>

[![GenEval 表，比较单物体、双物体、计数、颜色、相对位置、颜色绑定与总体分数。](/pixelnerd/table2-geneval.png)](/pixelnerd/table2-geneval.png)

GenEval 用物体检测等检查图是否匹配可明确判断的提示要求。PixNerd 总分 0.73，PixelFlow 分别为 0.60 和 0.64（重写提示词），SD3 为 0.68。PixNerd 的位置项为 0.71，高于表中的 SD3（0.40），计数 0.44 低于 SD3（0.66）。参数口径含去噪器、文本编码器及适用时的 VAE，PixNerd 一行的 1.2B + 1.7B 分别是去噪器和 Qwen。公开仓库的未改写 GenEval 元数据有 553 条，demo 配置的 `eval_dataset` 每条四张，`pred_dataset` 指向改写版。该配置不足以确定论文得分的完整提交过程。 [论文表 2](https://proceedings.iclr.cc/paper_files/paper/2026/file/47f8478e53a40b9ba830b113fea01fdf-Paper-Conference.pdf#page=8) · [GenEval 元数据](https://github.com/MCG-NJU/PixNerd/blob/6da060bd4b11a4a0ac2443a31b79701090e23c23/evaluations/geneval/evaluation_metadata.jsonl#L1-L553) · [评测配置](https://github.com/MCG-NJU/PixNerd/blob/6da060bd4b11a4a0ac2443a31b79701090e23c23/configs_t2i/inference_heavydecoder.yaml#L104-L121)

<p class="note-caption">表 3 · ICLR 2026 p. 10。DPG 表还报告全局、实体、属性、关系和其他分项。 <a href="https://proceedings.iclr.cc/paper_files/paper/2026/file/47f8478e53a40b9ba830b113fea01fdf-Paper-Conference.pdf#page=10">论文原表</a></p>

[![DPG 表，比较文生图模型在全局、实体、属性、关系、其他和总体指标上的分数。](/pixelnerd/table3-dpg.png)](/pixelnerd/table3-dpg.png)

DPG 对长而细致的描述拆出问题，检查生成图是否满足相关语义。PixNerd 总分 80.9，高于 PixelFlow 77.90、SDXL 74.65，低于 DALL-E 3 的 83.50。PixNerd 的关系项 91.3、其他项 72.8，两个分项差距较大。GenEval 和 DPG 均是跨系统对比，数据与整体推理配置没有统一。公开仓库附带 1,065 条 DPG 提示词文件。作者预印本正文把 DPG 写作 0.82，正式版正文及表 3 都报 80.9。 [正式版 §4.5、表 3](https://proceedings.iclr.cc/paper_files/paper/2026/file/47f8478e53a40b9ba830b113fea01fdf-Paper-Conference.pdf#page=10) · [DPG 提示词目录](https://github.com/MCG-NJU/PixNerd/tree/6da060bd4b11a4a0ac2443a31b79701090e23c23/evaluations/dpg/prompts) · [arXiv v2 p. 11](https://arxiv.org/pdf/2507.23268v2#page=11)

[![文生图样例及英文提示词，包含极光冰洞、温泉旅馆和沙漠玻璃宫殿。](/pixelnerd/fig7-t2i.png)](/pixelnerd/fig7-t2i.png)

<p class="note-caption">图 7 · ICLR 2026 p. 9。512 方图样本使用二阶 Adams、25 步和 CFG 4.0。看多个对象和环境能否同时呈现。 <a href="https://proceedings.iclr.cc/paper_files/paper/2026/file/47f8478e53a40b9ba830b113fea01fdf-Paper-Conference.pdf#page=9">论文原图</a></p>

[![同一组文本的多种随机初始化结果，每一小组展示不同构图与外观。](/pixelnerd/fig10-seeds.png)](/pixelnerd/fig10-seeds.png)

<p class="note-caption">图 10 · ICLR 2026 p. 18。同一提示词组内变化噪声种子，对比样本外观和构图。附录 A.6 提到蒸汽朋克实验室等场景仍可能出现模糊或不自然的细节。 <a href="https://proceedings.iclr.cc/paper_files/paper/2026/file/47f8478e53a40b9ba830b113fea01fdf-Paper-Conference.pdf#page=18">论文原图</a></p>

### 3.3 计算开销与少步生成

<p class="note-caption">表 4 · ICLR 2026 p. 16。对照生成单张、单步和训练每步的时间与显存。PixelFlow 的单步列是跨阶段平均。 <a href="https://proceedings.iclr.cc/paper_files/paper/2026/file/47f8478e53a40b9ba830b113fea01fdf-Paper-Conference.pdf#page=16">论文原表</a></p>

[![计算开销表，含 SiT-L/2、线性头基线、PixNerd-L/16、ADM-G、PixelFlow 与 PixNerd-XL/16。](/pixelnerd/table4-resources.png)](/pixelnerd/table4-resources.png)

附录 A.1 给基线和 PixNerd 使用 `torch.compile`。50 步时 PixNerd-L/16 与线性头基线分别为 0.51 和 0.48 秒/图，推理显存都是 2.1 GB，训练每步 0.19 对 0.18 秒，训练显存 22 对 18 GB。相同表中带 VAE 的 SiT-L/2 为 0.51 秒/图、0.30 秒/训练步、18.4 GB 训练显存。PixNerd-L/16 的训练每步更短，训练显存更高。对 ADM-G，50 次评估为 4.21 秒、250 次为 21.3 秒。比较整图延迟时需带上采样配置。 [附录 A.1](https://proceedings.iclr.cc/paper_files/paper/2026/file/47f8478e53a40b9ba830b113fea01fdf-Paper-Conference.pdf#page=16)

<p class="note-caption">表 5 · ICLR 2026 p. 16。Batch size 为 2 的组件延迟，单位 ms。 <a href="https://proceedings.iclr.cc/paper_files/paper/2026/file/47f8478e53a40b9ba830b113fea01fdf-Paper-Conference.pdf#page=16">论文原表</a></p>

[![组件延迟表，Transformer 层、神经场 MLP、位置编码及 RGB 输出分别为 0.54、0.49、0.25、0.17 ms。](/pixelnerd/table5-component-latency.png)](/pixelnerd/table5-component-latency.png)

单个神经场 MLP 报 0.49 ms，与单 Transformer 层的 0.54 ms 接近。位置编码与 RGB 读出也各有开销。 [附录表 5](https://proceedings.iclr.cc/paper_files/paper/2026/file/47f8478e53a40b9ba830b113fea01fdf-Paper-Conference.pdf#page=16)

<p class="note-caption">表 8 · ICLR 2026 p. 19。少步生成额外比较，latent 方法的评估次数另带 VAE 解码。 <a href="https://proceedings.iclr.cc/paper_files/paper/2026/file/47f8478e53a40b9ba830b113fea01fdf-Paper-Conference.pdf#page=19">论文原表</a></p>

[![少步生成表，列有 GAN、latent 和像素模型的 FID、NFE 及参数量。](/pixelnerd/table8-few-step.png)](/pixelnerd/table8-few-step.png)

![蒸馏版 PixNerd 的三组 ImageNet 图像拼图，分别展示 1 次评估、2 次评估 ODE 和 2 次评估 SDE/CM。](/pixelnerd/fig11-distilled.png)

<p class="note-caption">图 11 · ICLR 2026 p. 19。比较一、两次评估下的蒸馏样本。 <a href="https://proceedings.iclr.cc/paper_files/paper/2026/file/47f8478e53a40b9ba830b113fea01fdf-Paper-Conference.pdf#page=19">论文原图</a></p>

作者报告在 10 个 epoch 内微调的蒸馏版 XL/16，1 NFE 的 FID 为 6.76，2 NFE 为 4.56。表 8 的 latent 基线如 IMM 为 8.05（1 NFE + VAE），GAN 基线如 StyleGAN-XL 为 2.30。图 11 将 2 NFE 样例分为 ODE 与 SDE/CM，表 8 没有分别报告两者的 FID。附录没有给出蒸馏目标或完整配置，公开仓库也未找到与表 8 对应的蒸馏训练入口。 [附录 A.7](https://proceedings.iclr.cc/paper_files/paper/2026/file/47f8478e53a40b9ba830b113fea01fdf-Paper-Conference.pdf#page=19)

## 4. 消融实验

### 4.1 改最后的预测头，收益在哪里

![在 patch 边长 16、32、64 下，对比线性头 PixDiT-L 与神经场头 PixNerd-L 训练 40k 步后的 FID。](/pixelnerd/fig3-patch-size.png)

<p class="note-caption">图 3 · ICLR 2026 p. 4。两条曲线对照同一 patch 边长，纵轴是 40k 训练步后的 FID50K。 <a href="https://proceedings.iclr.cc/paper_files/paper/2026/file/47f8478e53a40b9ba830b113fea01fdf-Paper-Conference.pdf#page=4">论文原图</a></p>

从图 3 读数，patch 边长 16、32、64 时，线性头的 FID50K 约为 120、285、281，神经场头约为 90、129、198。差距在 32 时最大，两个版本在最大 patch 下的 FID 都高于自身的 /16。这个实验给出大块场景下的短训练证据。 [论文 §3.2、图 3](https://proceedings.iclr.cc/paper_files/paper/2026/file/47f8478e53a40b9ba830b113fea01fdf-Paper-Conference.pdf#page=4)

![同一噪声下，线性头基线与 PixNerd-L/16 生成的六组狗图。](/pixelnerd/fig4-baseline-samples.png)

<p class="note-caption">图 4 · ICLR 2026 p. 5。训练均为 400k 步，采样固定同一起点噪声、Euler 50、CFG 4.0。按列比较脸部形状和毛发纹理。 <a href="https://proceedings.iclr.cc/paper_files/paper/2026/file/47f8478e53a40b9ba830b113fea01fdf-Paper-Conference.pdf#page=5">论文原图</a></p>

[![左侧是训练的 REPA 相似度和速度损失，右侧是无 CFG 的 FID50K，均比较线性头与神经场头。](/pixelnerd/fig5-baseline-metrics.png)](/pixelnerd/fig5-baseline-metrics.png)

<p class="note-caption">图 5 · ICLR 2026 p. 6。左图虚线读 REPA 相似度，实线读速度损失。右图明确关闭 CFG。 <a href="https://proceedings.iclr.cc/paper_files/paper/2026/file/47f8478e53a40b9ba830b113fea01fdf-Paper-Conference.pdf#page=6">论文原图</a></p>

这里的 `PixDiT-L/16` 是论文自建的像素线性头基线。两边都使用 SwiGLU、2D RoPE、RMSNorm、lognorm 时间采样，优化器配置一致。基线保留 24 个 Transformer 层，PixNerd 用 22 个加神经场头，宽度都为 1024，延迟接近。图 5 中神经场版本的 REPA 相似度更高，速度损失略低，400k 步的无 CFG FID50K 约为 28 对 42。表 1 的 160 epoch、50 步 Euler 与区间 CFG 对照则为 2.64 对 4.11。它们分别验证了无 CFG 和指定引导下的整体结构替换，替换中也调整了 Transformer 层数。 [论文 §4.1–4.2、表 1](https://proceedings.iclr.cc/paper_files/paper/2026/file/47f8478e53a40b9ba830b113fea01fdf-Paper-Conference.pdf#page=6)

### 4.2 神经场归一化、宽度、深度、位置编码

[![六张消融曲线，依次比较 FC1 和 FC2 的归一化、局部通道数、神经场深度、坐标编码、引导区间和 ODE 求解器。](/pixelnerd/fig6-ablations.png)](/pixelnerd/fig6-ablations.png)

<p class="note-caption">图 6 · ICLR 2026 p. 6。a–d 按训练步数读 FID50K，e 按 CFG 读 FID10K，f 按推理步数读 FID50K。 <a href="https://proceedings.iclr.cc/paper_files/paper/2026/file/47f8478e53a40b9ba830b113fea01fdf-Paper-Conference.pdf#page=6">论文原图</a></p>

下列数值由图 6 读出，精确的 FID50K 原始数据未随图报告。a–d 在 ImageNet 256 的 PixNerd-L/16 上比较，e–f 根据 §4.3 使用 XL/16。

| 图 6 分图 | 改动 | 结论与边界 |
| --- | --- | --- |
| a 归一化 | 仅 FC1、FC1+FC2、FC1+FC2+输出 | 400k 时三者约 29、29.5、28.5。加输出归一化的后段结果最低，前期的顺序会变化。附录 A.11 另报只归一化 FC1 在长时间类条件训练中出现 loss spike，文生图实验则可用仅 FC1 的配置。 |
| b 通道数 | 36、64、72 | 400k 时 36 约 30，64 和 72 均约 28–29，两条宽模型曲线已经很接近。72 的训练开销和参数更多，作者选 64。 |
| c 深度 | 1、2、4 个 MLP 层 | 400k 时约 29、28、27–28，四层最低。默认两层兼顾训练和推理耗时。 |
| d 坐标编码 | DCT-Basis 对比传统正余弦 | 400k 时约 28.5 对 30，DCT 曲线四个观察点均较低。图 12 展示的是编码特征，性能差距以图 6d 为准。 |

<p class="note-caption">表 7 · ICLR 2026 p. 17。ImageNet 256，训练 200k 步，batch size 256，比较三个 REPA 权重。 <a href="https://proceedings.iclr.cc/paper_files/paper/2026/file/47f8478e53a40b9ba830b113fea01fdf-Paper-Conference.pdf#page=17">论文原表</a></p>

[![REPA 表，比较关闭表征对齐和使用 0.1、0.5 两种权重时的五项指标。](/pixelnerd/table7-repa.png)](/pixelnerd/table7-repa.png)

关闭 REPA、使用权重 0.1、使用权重 0.5 的 FID 依次是 67.68、42.49、37.31，Recall 为 0.551、0.61、0.6275。sFID 则从 9.96 升到 10.19、10.44，Precision 以权重 0.1 的 0.448 最高。默认 0.5 在这一训练预算下改善 FID 和覆盖率，其他指标存在取舍。该表没有提供长训练或文生图下的无 REPA 对照。 [附录 A.4](https://proceedings.iclr.cc/paper_files/paper/2026/file/47f8478e53a40b9ba830b113fea01fdf-Paper-Conference.pdf#page=17)

### 4.3 引导与求解器

图 6e 改的是在哪些时刻放大条件速度，以及放大多少。XL/16 在 800k 步时，区间 $[0.1,1]$ 配 CFG 3.4 或 3.6 的最低 FID10K 约为 4.82。$[0.15,1]$ 的最低点约为 4.86（CFG 3.8）。两条曲线的最优引导强度不同。正式结果的区间都为 $[0.1,1]$，160 epoch 的 /16 用 3.5，320 epoch 的 /16 和 160 epoch 的 /8 用 3.0。 [论文 §4.3](https://proceedings.iclr.cc/paper_files/paper/2026/file/47f8478e53a40b9ba830b113fea01fdf-Paper-Conference.pdf#page=7) · [附录 A.2](https://proceedings.iclr.cc/paper_files/paper/2026/file/47f8478e53a40b9ba830b113fea01fdf-Paper-Conference.pdf#page=16)

<p class="note-caption">表 6 · ICLR 2026 p. 16。ImageNet 256 正式评测所用的引导区间与尺度。 <a href="https://proceedings.iclr.cc/paper_files/paper/2026/file/47f8478e53a40b9ba830b113fea01fdf-Paper-Conference.pdf#page=16">论文原表</a></p>

[![引导设置表，五组 ImageNet 256 模型均在 0.1 到 1 的区间采用 CFG。](/pixelnerd/table6-guidance.png)](/pixelnerd/table6-guidance.png)

图 6f 对比 Euler、Adams-2 和 Adams-4。6 步时三者 FID50K 约为 10.8、7.2、12.9，25 步时约为 3.1、2.5、2.7。图中二阶的 FID 始终低于 Euler，四阶在 6 步时的 FID 最高，到 16–20 步略低于二阶。图 8 的文生图轨迹比较的是 Euler、二阶和三阶，并展示中文、日文提示的样例，论文未给出量化的多语言或文生图求解器对照。 [论文 §4.3、§4.5](https://proceedings.iclr.cc/paper_files/paper/2026/file/47f8478e53a40b9ba830b113fea01fdf-Paper-Conference.pdf#page=9)

[![文生图求解器轨迹，按列显示采样进度，上方对比三种求解器，下方是中文、英文与日文提示样例。](/pixelnerd/fig8-solvers.png)](/pixelnerd/fig8-solvers.png)

<p class="note-caption">图 8 · ICLR 2026 p. 9。看同一鲨鱼提示下，各求解器在少步时恢复的轮廓。轨迹展示每步对干净图端的估计。 <a href="https://proceedings.iclr.cc/paper_files/paper/2026/file/47f8478e53a40b9ba830b113fea01fdf-Paper-Conference.pdf#page=9">论文原图</a></p>

作者在结论中把相对强 latent diffusion 模型的性能扩展性留作开放问题。 [论文 §5](https://proceedings.iclr.cc/paper_files/paper/2026/file/47f8478e53a40b9ba830b113fea01fdf-Paper-Conference.pdf#page=10)
