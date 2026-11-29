---
type: paper
tags: ['Diffusion', 'DiT', 'Flow Matching', 'T2I', 'Efficiency']
status: reading
summary: 'We propose BudgetPix, an adaptive tokenization framework that dynamically allocates compute based on visual complexity and spatial layout, enabling flexible computational budgeting at inference time.'
models: ['BudgetPix', 'JiT', 'MiniT2I', 'PixelDiT', 'pMF']
---

# BudgetPix: Compute-Adaptive Tokenization for Pixel-Space Image Diffusion

> **参考来源** · Ozgur Kara、Yujia Chen、Daniel Watson、David Forsyth、James Matthew Rehg、Wen-Sheng Chu、Du Tran（UIUC、Google）。[arXiv:2610.12307v1](https://arxiv.org/abs/2610.12307v1)，2026-10-08 · [论文 PDF](https://arxiv.org/pdf/2610.12307v1) · [论文所列项目页](https://karaozgur.com/BudgetPix/) · [公开复实现 `c1db395`](https://github.com/budgetpix/BudgetPix-public/tree/c1db395bcdc6227e68324ae5bd8c7131b2ede3f9)
>
> **精读进度**
>
> - 🔄 §1 引言 · 任务、动机和贡献
> - 🔄 §2 方法 · Pipeline 与公式
> - 🔄 §3 对比实验
> - 🔄 §4 消融实验

::: tip 发表信息
- **预印本首发**　2026 年 10 月 8 日（[arXiv v1](https://arxiv.org/abs/2610.12307v1)）
- **发表状态**　暂未查到正式发表记录。

**BibTeX**

```bibtex
@misc{kara2026budgetpix,
    author = {Kara, Ozgur and Chen, Yujia and Watson, Daniel and Forsyth, David and Rehg, James Matthew and Chu, Wen-Sheng and Tran, Du},
    title  = {{BudgetPix}: Compute-Adaptive Tokenization for Pixel-Space Image Diffusion},
    year   = {2026},
    note   = {arXiv:2610.12307v1},
    url    = {https://arxiv.org/abs/2610.12307v1}
}
```
:::

## 1. 引言 · 任务、动机和贡献

**BudgetPix 给已有的像素空间扩散 Transformer 加上推理时的 token 预算。** 它覆盖 ImageNet 类别条件生成和文生图，输出仍是原分辨率的 RGB 图像。每个主干微调一次，推理时可以调节图像 token 数，模型会按区域的视觉复杂度决定哪里用大块、哪里保留小块。 [论文 §1](https://arxiv.org/pdf/2610.12307v1#page=2)

![图 1。同一模型在不同 token 预算下生成图像。上方为 JiT，左下为 MiniT2I，右下为 PixelDiT。](/budgetpix/fig1-teaser.png)

<p class="note-caption">图 1 · 由高到低读各档 token 占比，看预算缩减后哪些内容与纹理先发生变化。<a href="https://arxiv.org/pdf/2610.12307v1#page=1">论文原图，p. 1</a></p>

固定网格给天空和物体纹理分配一样多的 token。图 2 的旗帜例子里，MiniT2I 固定用 1,024 个 token，BudgetPix 在约 30% 预算下用 307 个，把更多小块留给旗帜附近。同样是生成 $512^2$，JiT 的菠萝蜜例子从 256 个减到 127 个。生成任务的难点在于，布局必须在图像还没生成完时决定。BudgetPix 先沿原来的均匀网格去噪几步，再根据模型自己预测的干净图估计哪里值得细分。 [论文 §1、图 2](https://arxiv.org/pdf/2610.12307v1#page=2)

![图 2。旗帜与菠萝蜜样本分别展示固定网格和内容自适应网格，平坦处聚合较多，细节处保留小块。](/budgetpix/fig2-motivation.png)

<p class="note-caption">图 2 · 对照 (a)/(b) 与 (c)/(d) 的网格大小、位置和 token 总数。<a href="https://arxiv.org/pdf/2610.12307v1#page=2">论文原图，p. 2</a></p>

方法由三部分组成。**熵四叉树与多尺度编码器**决定怎么切图，并给每块生成一个同宽 token。**尺度感知解码器**把粗细不一的 token 还原到固定像素网格，并补偿粗块的纹理损失。**布局增强与动态采样**让同一套权重习惯不同长度和分块位置。论文在 25% token 档位测得 MiniT2I-L 和 PixelDiT 的 GenEval 为 0.874 和 0.725，各自的原始全网格基线为 0.882 和 0.721。预算百分比指图像 token 数的比例。实际加速随主干和计时设置而变。 [论文 §1、§3、表 1、表 5](https://arxiv.org/pdf/2610.12307v1#page=4)

## 2. 方法 · Pipeline 与公式

![图 3。带噪图和内容决定的布局进入编码器，预训练 Transformer 处理可变长 token，解码器写回全分辨率像素。](/budgetpix/fig3-overview.png)

<p class="note-caption">图 3 · 紫色是适配模块，蓝色 Transformer 从原模型初始化。<a href="https://arxiv.org/pdf/2610.12307v1#page=4">论文原图，p. 4</a></p>

![图 5。粗细两路先编码为同宽 token，再经过共享 Transformer。细块直接解码，粗块合并上采样结果和局部细化残差。](/budgetpix/fig5-pipeline.png)

<p class="note-caption">图 5 · 从左上带噪像素开始，沿细块和粗块两条路穿过中间主干，最后看右侧怎样写回原像素坐标。<a href="https://arxiv.org/pdf/2610.12307v1#page=6">论文原图，p. 6</a></p>

一次前向接收全分辨率带噪 RGB 状态 $z_t$，以及覆盖同一张图的布局 $L$。$L$ 记录每个块的位置与边长。训练用干净图 $x$ 构造内容布局，推理用中间预测 $\hat{x}$。真正被切块、编码的是 $z_t$。每块经编码变成一个 $D$ 维 token，平坦区域可以用一个 token 表示多个基础块。主干在这条变长序列上处理时间条件 $t$ 与文本或类别 $y$。每个输出 token 按 $L$ 还原成对应的像素块，拼成同分辨率预测，采样器再更新全分辨率状态。图 5 画的是像素重建的通用路径，PixelDiT 在 §2.4 有单独的解码路径。 [论文 §3.1–3.3、附录 C.1](https://arxiv.org/pdf/2610.12307v1#page=4)

**代码来源。** 项目页现指向 BudgetAny 的仓库，其 README 将代码标为公开复实现，并注明来自 `BudgetPix-public`。该复实现明确说明论文原始实现未公开。下文代码定位均固定在 `BudgetPix-public` 的 `c1db395`，用于对照机制与版本差异。 [项目页](https://budgetany.github.io/budgetpix/) · [复实现声明](https://github.com/budgetpix/BudgetPix-public/blob/c1db395bcdc6227e68324ae5bd8c7131b2ede3f9/README.md#L55-L61)

### 2.1 熵四叉树 · 布局和预算

![图 4。四叉树从最粗网格开始计算局部亮度直方图熵，保留低熵块，递归切分高熵块。](/budgetpix/fig4-quadtree.png)

<p class="note-caption">图 4 · 每次只细分超过阈值的块，细分后的子块重新计算或查对应尺度的熵。<a href="https://arxiv.org/pdf/2610.12307v1#page=5">论文原图，p. 5</a></p>

令 $p$ 为基础块的边长，共 $N$ 个尺度，$s=2^j p$，$j\in\{0,1,\ldots,N-1\}$。从第 $N-1$ 层的粗网格开始。对其中的一个区域 $R$，把像素亮度做成 $K$ 桶直方图，$q_k(R)$ 是落在第 $k$ 桶里的像素比例。原文按 Shannon 熵计算局部亮度的分散程度，单位是 bit。亮度集中到少数桶时熵较低。 [论文 §3.2](https://arxiv.org/pdf/2610.12307v1#page=4)

$$
H(R)=-\sum_{k=1}^{K} q_k(R)\log_2 q_k(R).
$$

正文以 $H(R)\le\tau_s+\delta$ 为保留粗块的条件。$\tau_s$ 是该尺度的阈值，$\delta$ 同时平移所有尺度的阈值。超过阈值的块分成四个子块，在下一级重复判断，直到最细的 $p\times p$，所得叶子不重叠地铺满整张图。附录使用 $K=512$ 的亮度直方图，熵范围 $[0,9]$，$\tau_{2p}=6.0$、$\tau_{4p}=4.0$。图 4 的图注和复实现以严格小于判断合并，与正文的等号约定有一处差异。 [论文 §3.2、附录 C.4](https://arxiv.org/pdf/2610.12307v1#page=46) · [复实现 `detail_pyramid`、`_leaf_masks`](https://github.com/budgetpix/BudgetPix-public/blob/c1db395bcdc6227e68324ae5bd8c7131b2ede3f9/jit/layout.py#L50-L88)

**阈值模式**固定 $\delta$，token 数随图像内容而变。**预算模式**给每图 token 上限 $B$。增大 $\delta$ 会让更多粗块可直接保留，token 数不会上升，所以可以二分寻找 $\delta^*$，尽量接近且不超过可达的预算。树的切分使 token 数离散，实际块数可低于目标。正文主结果使用预算模式，训练用逐样本随机偏移。 [论文附录 B.5](https://arxiv.org/pdf/2610.12307v1#page=41) · [复实现 `layouts_for_budget`](https://github.com/budgetpix/BudgetPix-public/blob/c1db395bcdc6227e68324ae5bd8c7131b2ede3f9/jit/layout.py#L109-L121)

### 2.2 多尺度编码 · 公式 (1)

每个图像块 $P_i$ 的边长为 $s=np$，其中 $n=2^j$，最终只占一个 $D$ 维 token $\mathbf x_i$。$E$ 是沿用的基础块 embedder，$\mathbf e_{\mathrm{scale}}(s)$ 让模型知道当前块覆盖多大范围。细块直接走 $E$。粗块把下采样后的整体轮廓与子块中保留下来的局部信息加在一起。 [论文 §3.2](https://arxiv.org/pdf/2610.12307v1#page=5)

$$
\mathbf{x}_i =
\begin{cases}
E(P_i)+\mathbf{e}_{\mathrm{scale}}(s), & n=1,\\[2pt]
E\big(\mathrm{resize}_p(P_i)\big)+\mathbf{e}_{\mathrm{scale}}(s)
+\mathrm{PA}_s\big(\mathrm{split}(P_i)\big), & n>1.
\end{cases}
\tag{1}
$$

粗块主路的 $\mathrm{resize}_p$ 是双线性下采样，先把 $np\times np$ 缩成 $p\times p$，再用 $E$。Patch Aggregator（$\mathrm{PA}_s$）把原粗块切成 $n^2$ 个 $p\times p$ 子块，各用一次 $E$，加上块内相对位置 $\mathbf e_{\mathrm{pos}}$，再用尺度专属 mixer 把它们合成一个 $D$ 维补偿向量。以 JiT 为例，mixer 先用 $1\times1$ 卷积压到 256 通道，做 GELU、覆盖整个子块网格的逐通道 $n\times n$ 卷积、$1\times1$ 卷积和 GELU，最后线性投影回 $D$。局部坐标只用于当前大块内部，主干的位置编码另用整图坐标。 [论文 §3.2、表 16](https://arxiv.org/pdf/2610.12307v1#page=43) · [复实现 `ScaleEncoder`、`PatchEmbed`](https://github.com/budgetpix/BudgetPix-public/blob/c1db395bcdc6227e68324ae5bd8c7131b2ede3f9/jit/model.py#L198-L236)

### 2.3 多尺度解码 · 公式 (2)

主干在较短的 token 序列上完成图像范围的交互。输出 $\mathbf h_i$ 仍对应布局里的第 $i$ 个块。原预测头先把它映射为 $p\times p\times C$ 的像素预测 $\hat P_i$，$C=3$。细块直接用这份预测，粗块的主路先双线性放大到 $np\times np$，再加一个专门补局部纹理的残差。 [论文 §3.3](https://arxiv.org/pdf/2610.12307v1#page=6)

$$
\hat{P}^{(s)}_i = \mathrm{resize}_{np}\big(\hat{P}_i\big)
+\mathrm{PR}_s\big(\mathrm{split}(\hat{P}_i),\mathbf{h}_i\big).
\tag{2}
$$

Patch Refiner（$\mathrm{PR}_s$）切的是 **预测头输出 $\hat P_i$**，每片为 $4\times4$ 像素。因此 $p=16$ 有 16 片，$p=32$ 有 64 片。小片经线性嵌入并加局部位置，通过两个宽度 64、4 头的 Transformer 块。AdaLN 以 $\mathbf h_i$ 为条件，让每个大块用自己从主干获得的上下文来指导局部修正。每片线性输出 $4\cdot4\cdot3\,n^2$ 个值，再用倍率 $n$ 的 pixel shuffle 整成 $np\times np$ RGB 残差，与上采样结果相加。细块的 resize 是恒等操作，且无残差。注意力只在单个粗块内部计算，所以**单个粗 token** 的细化成本不随整图尺寸增长。 [论文 §3.3、表 16](https://arxiv.org/pdf/2610.12307v1#page=43) · [复实现 `PixelDiTRefineHead`](https://github.com/budgetpix/BudgetPix-public/blob/c1db395bcdc6227e68324ae5bd8c7131b2ede3f9/jit/model.py#L273-L302) · [复实现 `assemble`](https://github.com/budgetpix/BudgetPix-public/blob/c1db395bcdc6227e68324ae5bd8c7131b2ede3f9/jit/model.py#L367-L386)

### 2.4 四类主干的接法

<p class="note-caption">表 16 · 逐列对比粗块的输入主路、主干位置坐标、残差写入位置和新增参数。<a href="https://arxiv.org/pdf/2610.12307v1#page=43">论文原表，p. 43</a></p>

[![表 16。列出 JiT、pMF、MiniT2I 和 PixelDiT 的多尺度模块细节。](/budgetpix/tab16-architecture.png)](/budgetpix/tab16-architecture.png)

- **JiT** 按公式 (1)–(2) 的两条像素路径走。主干在每个 token 的中心坐标取全图 sin–cos 位置和 RoPE。复实现中，同批的变长序列先打包，再送入注意力。 [复实现 `BudgetPixJiT.forward`](https://github.com/budgetpix/BudgetPix-public/blob/c1db395bcdc6227e68324ae5bd8c7131b2ede3f9/jit/model.py#L338-L368)
- **MiniT2I、pMF 与 PixelDiT** 的粗块都用覆盖的 $n^2$ 个基础块 embedding 的均值加 mixer，省去粗块 RGB 缩小路径和显式 scale embedding。mixer 使用 $1\times1$ 降维、逐通道 $n\times n$ 卷积、线性投影，表 16 标注无激活。MiniT2I 的中心坐标用 sin–cos 和 RoPE。pMF 对覆盖块的已学习位置取均值，RoPE 仍取中心。MiniT2I 像 JiT 一样把像素预测上采样再加残差。pMF 分别在 $u$ 与训练时的辅助 $v$ 输出支路加 refiner。 [论文表 16](https://arxiv.org/pdf/2610.12307v1#page=43) · [复实现 MiniT2I `ScaleMixer`](https://github.com/budgetpix/BudgetPix-public/blob/c1db395bcdc6227e68324ae5bd8c7131b2ede3f9/minit2i/model.py#L109-L123) · [复实现 MiniT2I `embed`、`assemble`、`forward`](https://github.com/budgetpix/BudgetPix-public/blob/c1db395bcdc6227e68324ae5bd8c7131b2ede3f9/minit2i/model.py#L205-L263) · [复实现 pMF 的位置、输入与输出支路](https://github.com/budgetpix/BudgetPix-public/blob/c1db395bcdc6227e68324ae5bd8c7131b2ede3f9/pmf/model_pmf_apt.py#L123-L204)
- **PixelDiT** 的缩短发生在 patch Transformer。粗 token 的位置用中心 RoPE，输出状态复制回它覆盖的所有基础格。`CellRefine` 给每个基础格一个可学习 slot，用粗 token 的状态生成各格的 1536 维条件修正。原 pixel stage 接收带噪全图与这些条件，照常计算所有像素位置，输出与拼回仍是全分辨率。这条路径限制了实际加速。 [论文附录 C.1](https://arxiv.org/pdf/2610.12307v1#page=43) · [复实现 `ScaleMixer`](https://github.com/budgetpix/BudgetPix-public/blob/c1db395bcdc6227e68324ae5bd8c7131b2ede3f9/pixeldit/apt/model_apt.py#L53-L70) · [复实现 `CellRefine`](https://github.com/budgetpix/BudgetPix-public/blob/c1db395bcdc6227e68324ae5bd8c7131b2ede3f9/pixeldit/apt/model_apt.py#L99-L117) · [复实现整图 pixel stage](https://github.com/budgetpix/BudgetPix-public/blob/c1db395bcdc6227e68324ae5bd8c7131b2ede3f9/pixeldit/apt/model_apt.py#L279-L312)

### 2.5 微调目标 · 未编号损失与附录公式 (3)

训练时从干净图 $x$ 与噪声 $\boldsymbol\epsilon$ 构造带噪图。正文时间方向是 $t=0$ 为噪声端，$t=1$ 为干净端。整网 $f_\theta$ 接收图像、时间、条件与布局，并在整图像素网格上交付预测 $\hat x$。在训练时对图像、条件、布局、时间和噪声取期望，用主干自己的 $w(t)$ 给误差加权。 [论文 §3.4](https://arxiv.org/pdf/2610.12307v1#page=6)

$$
 z_t=t\,x+(1-t)\,\boldsymbol\epsilon,
 \qquad \hat{x}=f_\theta(z_t,t,y,L).
$$

$$
\mathcal L(\theta)=\mathbb E_{x,y,L,t,\boldsymbol\epsilon}\big[w(t)\lVert x-\hat{x}\rVert_2^2\big].
$$

对于输出 $x$ 预测、沿用速度回归的主干，把目标 $x$ 和预测 $\hat x$ 各减去当前状态 $z_t$，除以同一个时变分母，得到目标速度和预测速度。$t_\epsilon$ 是原主干的裁剪值，让 $t$ 接近 1 时权重仍有限。这也说明为什么平方像素误差前面会出现分母的平方。 [论文附录 C.2](https://arxiv.org/pdf/2610.12307v1#page=44) · [复实现 JiT `loss`](https://github.com/budgetpix/BudgetPix-public/blob/c1db395bcdc6227e68324ae5bd8c7131b2ede3f9/jit/diffusion.py#L15-L25)

$$
\mathcal{L}(\theta) = \mathbb{E}\Big\lVert
\frac{x-z_t}{\max(1-t,t_\epsilon)}-
\frac{\hat{x}-z_t}{\max(1-t,t_\epsilon)}
\Big\rVert_2^2
=\mathbb{E}\Big[\frac{1}{\max(1-t,t_\epsilon)^2}\lVert x-\hat{x}\rVert_2^2\Big].
\tag{3}
$$

原文写出的权重是 $w(t)=\max(1-t,t_\epsilon)^{-2}$。PixelDiT 用噪声水平 $\sigma=1-t$，直接回归 $\boldsymbol\varepsilon-x$ 的速度目标，附录给出的等效 $x$ 预测权重为 $w=\sigma^{-2}$，并沿用其 logit-normal 噪声采样与 shift 4.0。pMF 沿用自己的 MeanFlow 目标与前向模式导数，guidance 写入目标，同时训练辅助 $v$，并在 pMF 的 $t<0.8$ 使用 LPIPS 与 ConvNeXt-V2 感知项。这里 pMF 的 $t=1$ 是噪声端，同一个训练步中的各次网络调用共享布局。论文仅用文字描述 pMF 损失。 [论文附录 C.2、C.4](https://arxiv.org/pdf/2610.12307v1#page=44) · [复实现 `PMFLoss` 的导数和损失聚合](https://github.com/budgetpix/BudgetPix-public/blob/c1db395bcdc6227e68324ae5bd8c7131b2ede3f9/pmf/loss_pmf_apt.py#L103-L135) · [复实现 PixelDiT `training_loss`](https://github.com/budgetpix/BudgetPix-public/blob/c1db395bcdc6227e68324ae5bd8c7131b2ede3f9/pixeldit/apt/diffusion_apt.py#L81-L98)

新增路径的**输出**在初始化时为零。表 16 细化了哪些投影、AdaLN 与 JiT 的尺度嵌入做零初始化。附录 C.3 验证七个主干在相同全网格输入上的初始化偏差最大介于 $1.6\times10^{-6}$ 和 $9.6\times10^{-4}$，评估的 FID 到表中精度一致。各主干从发布权重开始微调（JiT 从 EMA 开始），更新主干和新增模块，T2I 的文本编码器保持冻结。 [论文附录 C.3–C.4](https://arxiv.org/pdf/2610.12307v1#page=45)

<p class="note-caption">表 17 · 看同输入的最大输出差和初始化前后的全网格 FID。<a href="https://arxiv.org/pdf/2610.12307v1#page=45">论文原表，p. 45</a></p>

[![表 17。七个主干的输出偏差、发布权重 FID、初始化 FID 与训练后 FID。](/budgetpix/tab17-zero-init.png)](/budgetpix/tab17-zero-init.png)

### 2.6 布局增强、推理重排与单步路径

设 $Q(\cdot,\tau+\delta)$ 为上一节的四叉树操作，$H(x)$ 为干净图各尺度的熵图。原文 §3.4 用 $a,b,1-a-b$ 表示三种训练布局的概率。**均匀布局** $L_{\mathrm{uniform}}$ 的概率为 $a$，保留发布模型的全网格行为。**随机布局** $Q(\tilde H,\tau+\delta)$ 的概率为 $b$，用 $[0,\log_2 K]$ 内的逐格均匀随机值 $\tilde H$ 代替真实熵，让粗块也会覆盖复杂区域。**内容布局** $Q(H(x),\tau+\delta)$ 的概率为 $1-a-b$。后两者都逐图抽 $\delta$，总体覆盖约 25% 到 100% 的 dense token 数。 [论文 §3.4](https://arxiv.org/pdf/2610.12307v1#page=6)

具体运行以附录 C.4 为准。七个常规模型用 15% 全网格，对剩余样本的 10% 用随机布局，也就是全量的 8.5%，其余走真实熵，偏移为 $\delta\sim\mathcal U(0,2)$。pMF 则用 30% 全网格，剩余的 10% 用随机熵，即全量 7%。公开 JiT 复实现的随机分支同样在排除均匀样本后抽取。 [论文附录 C.4](https://arxiv.org/pdf/2610.12307v1#page=46) · [复实现 `training_layouts`](https://github.com/budgetpix/BudgetPix-public/blob/c1db395bcdc6227e68324ae5bd8c7131b2ede3f9/jit/layout.py#L124-L142)

推理中，$i$ 是采样步，$\hat x_i$ 是该步的干净图预测。前 $n_w$ 步保持 $L_i=L_{\mathrm{uniform}}$，先让大结构浮现。之后取最近一次重建布局的步号 $i'$，以当时的预测 $\hat x_{i'}$ 计算熵，按给定 token 预算 $B$ 二分求偏移 $\delta^*(\hat x_{i'},B)$，并在接下来 $m$ 步复用得到的布局。 [论文 §3.4](https://arxiv.org/pdf/2610.12307v1#page=7)

$$
L_i=Q\big(H(\hat{x}_{i'}),\tau+\delta^*(\hat{x}_{i'},B)\big),
\qquad i'=n_w+m\left\lfloor\frac{i-n_w}{m}\right\rfloor.
$$

常规生成按附录设 $m=5$。JiT 在 $256^2$ 预热 10 步，在 $512^2$ 预热 5 步。两种文生图主干均预热 5 步。公开 JiT 复实现会在换布局的步做一次额外的条件 $x$ 前向，再用新布局计算速度进行 Heun 更新，末步用 Euler。 [论文附录 C.4](https://arxiv.org/pdf/2610.12307v1#page=46) · [复实现 `sample`](https://github.com/budgetpix/BudgetPix-public/blob/c1db395bcdc6227e68324ae5bd8c7131b2ede3f9/jit/diffusion.py#L28-L71) · [复实现 MiniT2I `sample`](https://github.com/budgetpix/BudgetPix-public/blob/c1db395bcdc6227e68324ae5bd8c7131b2ede3f9/minit2i/diffusion.py#L31-L58)

**pMF 单步评测**只有一次网络求值，提前依据类别选布局。附录 B.6 的实际协议是每类准备 20 张训练图，按生成样本索引取其中一张图的熵四叉树，然后二分到当前预算。正文 §4.3 笼统写可用随机布局，以附录为表 15 的读数依据。公开复实现示例的 `--layout self` 默认先额外生成一张同噪声的全网格草稿，再生成预算版。示例也支持外部图像与随机布局。复实现的评测入口支持 `self`、`random` 和 `dense`，其中 `self` 同样多一次草稿求值。 [论文附录 B.6](https://arxiv.org/pdf/2610.12307v1#page=42) · [复实现 pMF 的布局选项](https://github.com/budgetpix/BudgetPix-public/blob/c1db395bcdc6227e68324ae5bd8c7131b2ede3f9/pmf/sample_pmf_apt.py#L46-L59) · [复实现 pMF 的采样分支](https://github.com/budgetpix/BudgetPix-public/blob/c1db395bcdc6227e68324ae5bd8c7131b2ede3f9/pmf/sample_pmf_apt.py#L72-L97) · [复实现 pMF 的评测选项](https://github.com/budgetpix/BudgetPix-public/blob/c1db395bcdc6227e68324ae5bd8c7131b2ede3f9/pmf/eval_pmf_apt.py#L156-L165)

## 3. 对比实验

### 3.1 任务、数据与控制设置

**类别条件生成**用 ImageNet-1k。JiT-B/L 在 $256^2$ 用 $16\times16$ patch，在 $512^2$ 用 $32\times32$ patch，密集网格均为 256 个图像 token。另测 pMF-L/16 的 $256^2$ 单步生成。主结果每类生成 50 张，共 50,000 张，以对应分辨率的 ImageNet 训练集 Inception-v3 统计为参考。FID-50k 越低越好，比较生成集与参考集的特征分布。Inception Score（IS）用 10 个 split，衡量分类器预测的单图明确性与总体类别多样性，越高越好。 [论文 §4.1–4.2、附录 B.6、C.5](https://arxiv.org/pdf/2610.12307v1#page=48)

**文生图**用 $512^2$ 的 MiniT2I-B/L 与 $1024^2$ 的 PixelDiT，dense 网格分别是 1,024 和 4,096 个图像 token。GenEval 用 553 个 prompt、每个生成 4 张，由六类任务检查物体、计数、位置或属性等要求是否满足。DPG-Bench 用 1,065 个 prompt、每个 4 张，通过 mPLUG-large 的问答检查图文对应。PartiPrompts 有 1,632 个 prompt、每个 1 张，用 CLIP（图文对齐）与 PickScore、ImageReward（偏好评分）评估。上述五项均越高越好。 [论文附录 C.5](https://arxiv.org/pdf/2610.12307v1#page=48)

**配对保真度**把同方法、同噪声、同条件的缩减预算图和 100% 图配对。PSNR 衡量逐像素差异、SSIM 衡量结构相似度、CLIP/DINOv2 余弦相似度比较图像特征，均越高越好。LPIPS 是感知距离，越低越好。这组指标回答低预算结果保留了多少原场景。MiniT2I-L 用 553 个 GenEval prompt、每个一张，JiT 用 2,000 张类别均衡样本。 [论文附录 C.5](https://arxiv.org/pdf/2610.12307v1#page=48)

**基线**共有四条缩减预算路线。Base model 把未经适配的发布权重直接放到同预算的 BudgetPix 采样器上。ToMe 在多层按注意力 key 的相似性做二分图匹配与合并。FeatSim 在早期层一次合并到指定预算，MiniT2I 取第 3 块。两种合并法保持采样状态在 dense 网格，MiniT2I 最后两块回到 dense 序列。RTI 是已训练的区域 token 适配器，使用发布的 40k 步 checkpoint，只覆盖 MiniT2I。PixelDiT 只与 Base model 对照。另以原始发布模型的 dense 网格为全预算或墙钟参照。同一主干内共享 prompt/标签、初始噪声、采样器、步数、guidance 和注意力算术。 [论文 §4.2、附录 C.5](https://arxiv.org/pdf/2610.12307v1#page=48)

<p class="note-caption">表 18 · JiT 在 ImageNet-1k 的训练与基准采样设置。<a href="https://arxiv.org/pdf/2610.12307v1#page=46">论文原表，p. 46</a></p>

[![表 18。四个 JiT 主干的尺度、训练步数、batch、优化器与采样设置。](/budgetpix/tab18-jit-settings.png)](/budgetpix/tab18-jit-settings.png)

<p class="note-caption">表 19 · 文生图的训练集、训练设置与基准采样设置。<a href="https://arxiv.org/pdf/2610.12307v1#page=46">论文原表，p. 46</a></p>

[![表 19。MiniT2I-B/L 与 PixelDiT 的训练数据、文本编码器、优化器及采样设置。](/budgetpix/tab19-t2i-settings.png)](/budgetpix/tab19-t2i-settings.png)

JiT 四个主干的全局 batch 皆为 896，B 训练 100 epochs、L 训练 50 epochs，主干及新增模块学习率分别为 $3.5\times10^{-5}$ 和 $2.8\times10^{-4}$。基准用 50 步 Heun、guidance 3.0。MiniT2I-B 用 CC12M 中经 LLaVA 重标注的 100 万张图训练 100k 步。L 先以 CC12M 训 24k 步，再用约 120k 图的混合数据训 16k 步，混合数据包括 BLIP3o-60k、DALL-E 3 与 ShareGPT-4o-Image，另留出 1,024 张。MiniT2I 全局 batch 256，基准用 100 步 Euler、guidance 5.0。PixelDiT 从 PD12M 中取 20 万图，训 30k 步，batch 32，基准用 25 步 DPM-Solver++(2M)、guidance 4.5。这些设置与附录的 held-out FID 和墙钟测试各有不同口径。pMF 训练 64k 步、约 510 万张训练图曝光，采样沿用原模型在 $t\in[0.2,0.7]$ 的 guidance 7.0。 [论文附录 C.4–C.5](https://arxiv.org/pdf/2610.12307v1#page=46)

### 3.2 ImageNet 类别生成与单步生成

![图 8。JiT-L/32 的 FID 和 IS 随预算变化，BudgetPix 在低预算处劣化慢于三条基线。](/budgetpix/fig8-jit.png)

<p class="note-caption">图 8 · 左图 FID 纵轴截在 40，超过图域的点看表 3。<a href="https://arxiv.org/pdf/2610.12307v1#page=8">论文原图，p. 8</a></p>

<p class="note-caption">表 3 · 四个 JiT 版本的 FID-50k 与 IS，按各自 dense token 数归一预算。<a href="https://arxiv.org/pdf/2610.12307v1#page=34">论文原表，p. 34</a></p>

[![表 3。JiT-L/B 的 512 和 256 分辨率在各预算上的完整 FID 与 IS 结果。](/budgetpix/tab3-jit.png)](/budgetpix/tab3-jit.png)

JiT-L/32 在 100% 下 BudgetPix FID 为 2.71，Base 为 2.66。到 60%，两者为 4.41 和 15.51，ToMe 为 28.40、FeatSim 为 47.19。到 50%，BudgetPix 为 5.57，其他三者为 31.57、49.16、110.60。此时 IS 分别为 281、127、78、16。可见分布质量也随预算下降，但下降速度明显不同。正文 §4.3 对 60% 仍保持 dense FID 的表述，以表 3 的 2.71 到 4.41 为准。 [论文 §4.3、表 3](https://arxiv.org/pdf/2610.12307v1#page=34)

<p class="note-caption">表 4 · JiT-B 的配对指标还将 PSNR 拆成粗块覆盖区域和保留细块的区域。<a href="https://arxiv.org/pdf/2610.12307v1#page=35">论文原表，p. 35</a></p>

[![表 4。两种尺寸 JiT-B 的配对指标，含细块与粗块区域分开的 PSNR。](/budgetpix/tab4-jit-faithfulness.png)](/budgetpix/tab4-jit-faithfulness.png)

以 $512^2$ JiT-B 为例，25% 时 BudgetPix/基线的整图 PSNR 为 22.1/16.0 dB，LPIPS 为 0.450/0.822。细块保留区也从 15.2 提高到 21.0 dB。90% 时 Base 的整图 PSNR 为 29.4，高于 BudgetPix 的 27.8。优势主要出现在削减较多的区间。 [论文附录 B.2](https://arxiv.org/pdf/2610.12307v1#page=35)

![图 10。pMF-L/16 单步类别生成在不同预算下的 FID 与 IS。](/budgetpix/fig10-pmf.png)

<p class="note-caption">图 10 · 单步比较的布局在生成前选定，低预算数值见表 15。<a href="https://arxiv.org/pdf/2610.12307v1#page=9">论文原图，p. 9</a></p>

<p class="note-caption">表 15 · 单次网络求值的 256² pMF-L/16，FID-50k 与 IS。<a href="https://arxiv.org/pdf/2610.12307v1#page=42">论文原表，p. 42</a></p>

[![表 15。pMF 的四种方法在 100% 到 25% 预算的 FID 和 IS。](/budgetpix/tab15-pmf.png)](/budgetpix/tab15-pmf.png)

pMF 在 100% 时 BudgetPix 自身的 FID 为 2.65，发布模型为 2.54。BudgetPix 在 60%、50% 和 25% 分别为 3.46、3.94、5.44，IS 从 271 降至 241、238、224。未经适配的同布局 Base 在 80% 已升到 FID 118.76，ToMe 和 FeatSim 在同档位为 5.93、20.44。60% 的 0.81 点增量以 BudgetPix 自己的 2.65 为基准。 [论文表 15](https://arxiv.org/pdf/2610.12307v1#page=42)

### 3.3 文生图、保真度与计时

![图 7。MiniT2I-L 五项文本指标随实测加速变化，以及五项配对保真度指标随 token 预算变化。](/budgetpix/fig7-t2i.png)

<p class="note-caption">图 7 · (a) 横轴是相对发布全网格的墙钟加速，(b) 横轴是 token 预算。<a href="https://arxiv.org/pdf/2610.12307v1#page=8">论文原图，p. 8</a></p>

<p class="note-caption">表 5 · MiniT2I-B 与 L 的五项文生图指标。以原表区分不同主干和预算。<a href="https://arxiv.org/pdf/2610.12307v1#page=36">论文原表，p. 36</a></p>

[![表 5。MiniT2I-B/L 的 Base、ToMe、FeatSim、RTI 和 BudgetPix 的五项指标。](/budgetpix/tab5-minit2i.png)](/budgetpix/tab5-minit2i.png)

MiniT2I-L 的 25% token 档位，BudgetPix 的 GenEval/DPG 为 **0.874/84.3**，接近 Base 在 100% 时的 0.882/84.7。25% 的 Base 降至 0.017/8.0，RTI 仍有 0.859/83.0。同时 RTI 的 25% PickScore 为 22.39，高于 BudgetPix 的 22.33。MiniT2I-B 的 25% GenEval 则为 0.866，RTI 为 0.856，Base 为 0.006。图 7(b) 用同方法的全预算输出作为自己的参照，BudgetPix 在多数预算和指标上更接近自己的参考。 [论文图 7、表 5](https://arxiv.org/pdf/2610.12307v1#page=36)

![图 6。同 prompt 和起始噪声生成的 MiniT2I-L 对照，横向预算从 100% 缩到 10%。](/budgetpix/fig6-comparison.png)

<p class="note-caption">图 6 · 横向看同一方法的预算变化，纵向比较各法是否保留同一场景。<a href="https://arxiv.org/pdf/2610.12307v1#page=7">论文原图，p. 7</a></p>

<p class="note-caption">表 1 · PixelDiT 在 1024² 的文本遵循评估。<a href="https://arxiv.org/pdf/2610.12307v1#page=8">论文原表，p. 8</a></p>

[![表 1。PixelDiT 的 GenEval 与 DPG-Bench，BudgetPix 与 Base model 对照。](/budgetpix/tab1-pixeldit.png)](/budgetpix/tab1-pixeldit.png)

PixelDiT 在 25% 时 BudgetPix 的 GenEval/DPG 为 **0.725/83.7**，对照 Base 的 0.323/55.1。Base 在 100% 时为 0.721/84.8，BudgetPix 自己的 100% 为 0.741/85.2。25% 的 GenEval 略高于全预算 Base，DPG 则低 1.1 点。 [论文表 1](https://arxiv.org/pdf/2610.12307v1#page=8)

<p class="note-caption">表 6 · 相对原发布模型的全网格速度。0.79× 等值表示跑得比全网格慢。<a href="https://arxiv.org/pdf/2610.12307v1#page=38">论文原表，p. 38</a></p>

[![表 6。MiniT2I、PixelDiT 和 JiT 在不同预算下的墙钟加速比。](/budgetpix/tab6-speedup.png)](/budgetpix/tab6-speedup.png)

墙钟以单张 H100、各主干内相同设置测量，文生图用已编码文本。计时为便于 CUDA graph 重放，布局在预热后建一次并固定，不同于主质量评估的周期重建。PixelDiT 不用 CUDA graph，计时跑 50 步。25% 时 MiniT2I-L 达 3.59×，RTI 2.16×，Base 同为 3.59×，所以收益体现在**同样快时输出质量较稳**。PixelDiT 和 JiT-L/32 达 1.95×，JiT-B/32 为 1.36×。PixelDiT 的 90% 和 80% 分别只有 0.79×、0.88×，体现了布局开销和保持全分辨率的 pixel stage。论文未给 pMF 墙钟加速值。 [论文附录 B.4、C.7](https://arxiv.org/pdf/2610.12307v1#page=52)

### 3.4 人类评价与 VLM 裁判

![图 9。人评和 VLM 对 MiniT2I-L 的首次可见变化阈值与同预算保真胜率。](/budgetpix/fig9-judges.png)

<p class="note-caption">图 9 · 左侧给每种方法自己的 full-budget 图作参考，右侧用原发布模型的 full-budget 图作共同参考。<a href="https://arxiv.org/pdf/2610.12307v1#page=9">论文原图，p. 9</a></p>

<p class="note-caption">表 20 · 人评与 VLM 的预算缩减幅度和对 RTI 的保真偏好，方括号为按 prompt bootstrap 的 95% 区间。<a href="https://arxiv.org/pdf/2610.12307v1#page=51">论文原表，p. 51</a></p>

[![表 20。可接受的预算缩减比例，以及在人类和 VLM 判断下 BudgetPix 对 RTI 的保真偏好。](/budgetpix/tab20-judges.png)](/budgetpix/tab20-judges.png)

人评取 20 个 GenEval prompt、每份表取前 50 位参与者，VLM 用 Gemini 3.8 Flash 在 100 个 prompt 上评判。首次可见差异前的平均预算可削减幅度，BudgetPix 对最好的基线 RTI 为 **51.8% 对 38.0%**（人评）、**36.2% 对 21.1%**（全部 VLM prompt）。正面对照以原发布模型 dense 图为共同参考，人评将平票按半票计，在 80%、60%、40%、20% 对 RTI 的偏好率为 63.5%、63.4%、57.2%、62.3%。其中 40% 的区间为 45.3%–69.5%，跨过 50%。此处判断的是同一场景、布局和对象细节的保留程度。 [论文附录 C.6](https://arxiv.org/pdf/2610.12307v1#page=49)

## 4. 消融实验

### 4.1 Patch Aggregator 与 Patch Refiner

<p class="note-caption">表 2 · JiT-B 在两种分辨率的组件累加对照，指标为 FID-50k。<a href="https://arxiv.org/pdf/2610.12307v1#page=9">论文原表，p. 9</a></p>

[![表 2。JiT-B 在 512 和 256 分辨率下从 Base 到加 Aggregator 再加 Refiner 的 FID-50k。](/budgetpix/tab2-components.png)](/budgetpix/tab2-components.png)

**512²、50% 预算**从 Base 的 60.61 到 `+ Patch Aggregator` 的 11.58，再加 Refiner 到 8.30。25% 时是 **190.71 → 25.07 → 16.71**。**256²、25%** 时是 **145.46 → 16.90 → 13.05**。粗 token 能携带更多区域信息解释了 Aggregator 的主要作用，Refiner 在粗块较多时仍能进一步降低 FID。$256^2$ 全预算时，Aggregator 单独一行的 3.57 略低于完整方法的 3.60。表中 Base 使用发布权重，第一步对照包含适配训练的变化。表中只给累加的 Refiner，没有在同样微调下的纯 resize 行或仅 Refiner 行。 [论文 §4.2–4.3、表 2](https://arxiv.org/pdf/2610.12307v1#page=9)

### 4.2 熵布局、预热与重排

<p class="note-caption">表 27 · 最终 JiT-B/32 的单因素布局与采样实验。各行用相同的 10,000 张样本和起始噪声，seed 行除外。<a href="https://arxiv.org/pdf/2610.12307v1#page=54">论文原表，p. 54</a></p>

[![表 27。对照熵、随机、oracle 布局及预热步数、重排间隔、总步数和噪声 seed。](/budgetpix/tab27-sampler-layout.png)](/budgetpix/tab27-sampler-layout.png)

在 50% / 25% 两档，默认熵布局的 FID-10k 为 **10.99/19.79**。把熵图置乱以尽量保留相同 token 数，改为随机摆放后变成 **19.51/23.41**。oracle 从同噪声的 50 步 dense 草稿读布局，为 **11.30/19.58**，在这组设置下与在线布局接近，还多跑了一张 dense 草稿。去掉预热使 FID 变为 12.44/20.41，预热 20 步则到 9.68/15.73，更多前段步骤要用全网格。每步、每 5 步、只在预热后重排一次的 FID 很接近，25% 时分别是 19.76、19.79、19.76。改变噪声种子时默认 25% FID 在 19.36–19.79 间变动，解读小差距时可参照这组波动。 [论文附录 D.6](https://arxiv.org/pdf/2610.12307v1#page=54)

![图 41。对比有无五步 dense 预热的逐步去噪图和布局，右侧统计布局与最终尺度的差异。](/budgetpix/fig41-layout-evolution.png)

<p class="note-caption">图 41 · 左看 128 token 的单个样本，右看八个固定噪声样本中，像素所在块尺度与最终布局不同的面积比例。灰带为默认预热。<a href="https://arxiv.org/pdf/2610.12307v1#page=55">论文原图，p. 55</a></p>

图 41 说明布局在语义尚未成形时怎么变。无预热时第一张熵图来自纯噪声的预测，有预热时首次布局已有画面结构。这是八个类别样本的轨迹诊断。重排频率对分布质量的作用以表 27 的 FID-10k 对照为准。 [论文附录 D.6、D.8](https://arxiv.org/pdf/2610.12307v1#page=55)

<p class="note-caption">表 29 · 在约 128 token 下改变 2p 和 4p 之间的份额，尽量保持总体 token 数。<a href="https://arxiv.org/pdf/2610.12307v1#page=55">论文原表，p. 55</a></p>

[![表 29。不同阈值偏移方向下的 JiT-B/32 FID-10k 与 IS。](/budgetpix/tab29-thresholds.png)](/budgetpix/tab29-thresholds.png)

论文取 APT 的基础阈值，对 $2p$ 加 $\kappa$、对 $4p$ 减 $\kappa$，随后二分全局 $\delta$。负 $\kappa$ 更偏向最大块。$\kappa=-1.5$ 时实际约 124 token，FID/IS 为 15.79/152。默认是 10.99/175，$\kappa=+0.5$ 是 10.95/176。在该预算下偏向最大块的代价更明显，正向小幅调整收益很小。 [论文附录 D.7](https://arxiv.org/pdf/2610.12307v1#page=55)

### 4.3 预算分配规则

<p class="note-caption">表 14 · JiT-L/32 比较逐图 token 上限与共享熵阈值，两种模式应按实际平均 token 数对齐。<a href="https://arxiv.org/pdf/2610.12307v1#page=41">论文原表，p. 41</a></p>

[![表 14。预算模式和阈值模式的实际 token 占比、波动、FID 与 IS。](/budgetpix/tab14-budget-modes.png)](/budgetpix/tab14-budget-modes.png)

逐图上限的 20% 档实际平均 19.1%、FID-50k 18.12。阈值模式 $\delta=+2.7$ 实际平均 18.8%、FID 18.04，但逐图 token 占比标准差为 4.7 个百分点。在这一段平均质量接近，逐图成本保证由预算模式提供。 [论文附录 B.5](https://arxiv.org/pdf/2610.12307v1#page=41)

<p class="note-caption">表 30 · 最终 JiT-B/32 比较逐图固定预算和每批共享偏移的 pooled budget。<a href="https://arxiv.org/pdf/2610.12307v1#page=56">论文原表，p. 56</a></p>

[![表 30。批次平均预算与逐图固定预算的 FID-10k、PSNR 和 LPIPS。](/budgetpix/tab30-pooled.png)](/budgetpix/tab30-pooled.png)

![图 42。八个样本按 pooled 模式实际得到的 token 数排列，对照 dense 图、pooled 输出、固定预算输出和 base 输出。](/budgetpix/fig42-pooled.png)

<p class="note-caption">图 42 · 横向读图中实际 token 数与场景复杂度，纵向对比固定和共享预算对同图的影响。<a href="https://arxiv.org/pdf/2610.12307v1#page=56">论文原图，p. 56</a></p>

批次共享 $\delta$ 让简单图少拿 token、复杂图多拿。平均 128 token 时单图可用 16 至 253 个 token，FID-10k 从固定预算的 10.99 到 10.82，配对 PSNR 从 23.22 到 23.49 dB。70% 时 FID 为 8.20 对 7.79，25% 时则是固定 19.79、共享 20.39。共享有助于按图重新分配开销，最低的测试档位下未见 FID 收益。 [论文附录 D.9](https://arxiv.org/pdf/2610.12307v1#page=56)

### 4.4 采样器与解码路径的对照

<p class="note-caption">表 22 · 开发版 JiT-B 的参考点，后续同组表用此作比较。附录 D 各表均用 FID-10k。<a href="https://arxiv.org/pdf/2610.12307v1#page=53">论文原表，p. 53</a></p>

[![表 22。开发版 JiT-B 的各预算参考 FID。](/budgetpix/tab22-reference.png)](/budgetpix/tab22-reference.png)

<p class="note-caption">表 23 · 早期的并行 pixel stream 随训练轮数的表现。<a href="https://arxiv.org/pdf/2610.12307v1#page=53">论文原表，p. 53</a></p>

[![表 23。并行 pixel stream 解码器在 10、20、30 和 50 轮的 FID。](/budgetpix/tab23-pixel-stream.png)](/budgetpix/tab23-pixel-stream.png)

早期并行 pixel stream 训 50 epochs 后，50% 和 30% 的 FID 是 15.17、24.96。50-epoch 开发版 BudgetPix 参考点是 11.18、17.33。这个开发记录比较的是两条解码方案。 [论文附录 D.1–D.2](https://arxiv.org/pdf/2610.12307v1#page=53)

<p class="note-caption">表 24 · 开发版固定 128 token 与 guidance 6.0，比较步数和时间步分布。<a href="https://arxiv.org/pdf/2610.12307v1#page=53">论文原表，p. 53</a></p>

[![表 24。开发版三个时间步计划在 10 到 50 个采样步下的 FID。](/budgetpix/tab24-steps.png)](/budgetpix/tab24-steps.png)

<p class="note-caption">表 25 · 开发版在不同预算的 guidance 扫描。<a href="https://arxiv.org/pdf/2610.12307v1#page=54">论文原表，p. 54</a></p>

[![表 25。开发版 cosine schedule 下的 guidance 扫描及默认 uniform 对照。](/budgetpix/tab25-development-guidance.png)](/budgetpix/tab25-development-guidance.png)

固定 128 token、guidance 6.0 时，开发版 cosine 的 10/25/50 步 FID 为 10.02/9.01/8.82，uniform 为 12.14/10.42/9.10。Cosine 50 步下，40% 预算把 guidance 由 3.0 调至 6.0，FID 从 14.50 到 9.66，90% 档则从 7.19 到 8.93。 [论文附录 D.3–D.4](https://arxiv.org/pdf/2610.12307v1#page=53)

<p class="note-caption">表 26 · 开发版采样不变，只改输出端的细节，用来验证该口径下的解码上限。<a href="https://arxiv.org/pdf/2610.12307v1#page=54">论文原表，p. 54</a></p>

[![表 26。参考、Lanczos 往返重采样和 oracle fine 细节替换三条输出对照。](/budgetpix/tab26-decoder-oracle.png)](/budgetpix/tab26-decoder-oracle.png)

输出端实验给粗区域替换真实细节（oracle-fine），或把整张输出经 Lanczos 下采样至 $256^2$ 再放回原尺寸。30% 时参考、Lanczos、oracle 的 FID 分别是 11.69、11.14、11.56，50% 时为 9.10、8.92、9.34。在该开发版和 FID 口径下，单纯改最终图的高频细节带来的变化有限。这项探针固定生成轨迹，而表 2 的 refiner 从训练到各去噪步都可发挥作用。 [论文附录 D.5、表 2](https://arxiv.org/pdf/2610.12307v1#page=54)

<p class="note-caption">表 28 · 最终 JiT-B/32 固定 token 档，对照 guidance 与时间步分布。<a href="https://arxiv.org/pdf/2610.12307v1#page=55">论文原表，p. 55</a></p>

[![表 28。最终 JiT-B/32 在 50% 和 25% 预算的 guidance 与采样计划对照。](/budgetpix/tab28-guidance-schedule.png)](/budgetpix/tab28-guidance-schedule.png)

最终版 25% 下，guidance 3.0、6.0 的 FID 是 19.79、13.20。默认 guidance 下的 Karras 调度为 17.72，cosine 则为 20.40。50% 时最好的 guidance 是 5.0，对应 8.67。附录的调参结果限于给定 JiT-B/32，主报告沿用默认采样设置。 [论文附录 D.6](https://arxiv.org/pdf/2610.12307v1#page=55)

**局限。** 亮度熵依据当前能看见的细节作决定，尚未显现的结构可能被分进粗块。低预算仍可能改变内容，且主干之外的全分辨率运算会限制加速。组件和 sampler 消融集中在 JiT-B，原文给出的主质量数字与计时使用了各自的采样设置。 [论文 §5、附录 C.7、D](https://arxiv.org/pdf/2610.12307v1#page=10)
