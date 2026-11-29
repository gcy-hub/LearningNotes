---
type: paper
tags: ['Diffusion', 'DiT', 'Flow Matching']
status: reading
summary: 'We show that simple, large-patch Transformers on pixels can be strong generative models: using no tokenizer, no pre-training, and no extra loss.'
models: ['JiT']
---

# Back to Basics: Let Denoising Generative Models Denoise

> **参考来源** · Tianhong Li、Kaiming He（MIT），arXiv 技术报告，2026-01-07 v2。本地 LaTeX 与 v2 源包一致。本文图表取自该版，以源图转存或从原 PDF 裁切。[arXiv:2511.13720v2](https://arxiv.org/abs/2511.13720v2) · [论文 PDF](https://arxiv.org/pdf/2511.13720v2) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) · [官方代码 `cbc743a`](https://github.com/LTH14/JiT/tree/cbc743a2ada5e9762697da2c83f8c4f8379e8c17)
>
> **精读进度**
>
> - 🔄 §1 引言 · 任务、动机和贡献
> - 🔄 §2 方法 · Pipeline 与公式
> - 🔄 §3 对比实验
> - 🔄 §4 消融实验

::: tip 发表信息
- **预印本首发**　2025 年 11 月 17 日（[arXiv v1](https://arxiv.org/abs/2511.13720v1)）
- **正式发表**　2026 年 6 月，CVPR 2026，pp. 36115–36125（[CVF 论文集](https://openaccess.thecvf.com/content/CVPR2026/html/Li_Back_to_Basics_Let_Denoising_Generative_Models_Denoise_CVPR_2026_paper.html)）

**BibTeX**

```bibtex
@InProceedings{Li_2026_CVPR,
    author    = {Li, Tianhong and He, Kaiming},
    title     = {Back to Basics: Let Denoising Generative Models Denoise},
    booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
    month     = {June},
    year      = {2026},
    pages     = {36115-36125}
}
```
:::

## 1. 引言 · 任务、动机和贡献

**JiT 做 ImageNet 类别条件图像生成。** 给模型一个类别和一张随机噪声图，采样得到该类的 RGB 图像。模型在原始像素空间训练和采样，把不重叠的像素块直接交给 Transformer。论文的主模型从头训练，无需预训练 tokenizer、感知损失或特征对齐。 [论文 §1、§4](https://arxiv.org/pdf/2511.13720v2#page=1)

![图 1。带噪输入经两种预测路径分别指向图像流形上的干净图像和流形外的含噪速度。](/jit/fig1-manifold.png)

<p class="note-caption">图 1 · 流形假设。上方是同一带噪输入，向下看网络直接输出落在哪里。右侧的速度含有噪声成分，左侧的干净图像落在图示的自然图像流形上。</p>

[论文 p. 1](https://arxiv.org/pdf/2511.13720v2#page=1) · [查看原图](/jit/fig1-manifold.png)

一块自然图像包含许多像素，但相邻像素往往有结构和相关性。按作者采用的流形假设，只要保留较少的有效信息，网络就有机会重建这些结构。随机噪声分布在整个像素空间，预测噪声或含噪速度则要求网络保留更多高维细节。低维 latent、小 patch 或更宽的网络可以缓解容量压力。JiT 检验的是另一个选择，即让网络直接预测干净图像 $\mathbf x$。 [论文 §1、§3](https://arxiv.org/pdf/2511.13720v2#page=3)

论文的主要贡献是把**网络预测什么**和**训练用什么量算误差**分开检验，并给出一个自包含的像素生成配方。大 patch 下，直接预测干净像素，再换算成速度做回归和采样。ImageNet 256 和 512 的 JiT-G 分别达到 FID 1.82 和 1.78，512 配置仍只需 256 个图像 token。 [论文 §4–5](https://arxiv.org/pdf/2511.13720v2#page=5)

## 2. 方法 · Pipeline 与公式

![图 3。带噪 RGB 图切成像素块，依次经线性嵌入、多层 Transformer 和线性预测头，拼回干净 RGB 图。](/jit/fig3-architecture.png)

<p class="note-caption">图 3 · 原论文最直接的数据流图，展示一次 JiT 前向。加噪、损失与采样循环见原文算法 1、2。</p>

[论文 p. 5](https://arxiv.org/pdf/2511.13720v2#page=5) · [查看原图](/jit/fig3-architecture.png) · [算法 1、2，p. 7](https://arxiv.org/pdf/2511.13720v2#page=7)

沿图从上往下走，训练时先把真实 RGB 图与高斯噪声混合，得到当前带噪图。以 JiT-B/16 为例，$256\times256$ RGB 图切成 256 块，每块含 768 个像素分量。线性嵌入把每块变成一个 token，Transformer 在时间和类别条件下处理整条序列，最后每个图像 token 投影回 768 个分量并拼成一张干净图预测。训练用这张预测和当前带噪图换算速度，与目标速度比误差。采样从纯噪声起步，每次重复图 3 的前向，按当前速度更新整张图，最终直接得到 RGB 图。 [论文 §3.1、§4.1、§4.3](https://arxiv.org/pdf/2511.13720v2#page=3)

### 2.1 像素加噪与生成轨迹 · 公式 (1)–(4)

选一张真实图 $\mathbf x\sim p_{\mathrm{data}}$，再采一个同形状的噪声张量 $\boldsymbol\epsilon\sim p_{\mathrm{noise}}$。原文先写一般形式 $\mathbf z_t=a_t\mathbf x+b_t\boldsymbol\epsilon$，其中 $a_t,b_t$ 是预设的信号和噪声系数。JiT 取 $a_t=t$、$b_t=1-t$，按样本抽取标量 $t\in[0,1]$ 并广播到整张图。$t=0$ 对应纯噪声，$t=1$ 对应干净图。 [论文 §3.1](https://arxiv.org/pdf/2511.13720v2#page=3)

$$
\mathbf z_t=t\,\mathbf x+(1-t)\,\boldsymbol\epsilon. \tag{1}
$$

速度是沿这条插值路径对时间求导。原文的一般形式为 $\mathbf v_t=\mathbf z'_t=a'_t\mathbf x+b'_t\boldsymbol\epsilon$。在线性日程下，给定这一对图与噪声，目标速度在所有时间相同。 [论文 §3.1](https://arxiv.org/pdf/2511.13720v2#page=3)

$$
\mathbf v=\mathbf x-\boldsymbol\epsilon. \tag{2}
$$

训练用均方误差拟合速度。$\mathbf v_\theta$ 是参数为 $\theta$ 的模型给出的速度估计，$\mathbf v$ 是式 (2) 的监督，期望对时间、真实图与噪声取样。式 (3) 规定**算误差的空间**，速度可以由网络输出换算得到。采样的常微分方程（ODE）在每个时间从当前 $\mathbf z_t$ 估计速度，用它推动图像向干净端移动。这里的 $\mathbf v_\theta$ 随当前状态和时间而变。 [论文 §3.1–3.2](https://arxiv.org/pdf/2511.13720v2#page=3)

$$
\mathcal L=\mathbb E_{t,\mathbf x,\boldsymbol\epsilon}
\left\|\mathbf v_\theta(\mathbf z_t,t)-\mathbf v\right\|^2. \tag{3}
$$

$$
\frac{d\mathbf z_t}{dt}=\mathbf v_\theta(\mathbf z_t,t). \tag{4}
$$

附录 A 的时间采样先取 $s\sim\mathcal N(\mu,\sigma^2)$，再令 $t=\operatorname{sigmoid}(s)$，即 $\operatorname{logit}(t)\sim\mathcal N(\mu,\sigma^2)$。$\mu$ 控制中心位置，越小通常抽到越小的 $t$，式 (1) 里噪声比重越大。默认 $\mu=-0.8$，$\sigma=0.8$。表 9 的噪声幅度按 `image_size / 256` 调整，256、512、1024 分别用 1、2、4 倍高斯噪声。512 对应 $\boldsymbol\epsilon\sim\mathcal N(0,2^2\mathbf I)$，$\mathbf I$ 是单位协方差矩阵。作者用这项缩放近似维持跨分辨率的信噪比。 [论文附录 A](https://arxiv.org/pdf/2511.13720v2#page=9) · [代码 `denoiser.py` L45–55](https://github.com/LTH14/JiT/blob/cbc743a2ada5e9762697da2c83f8c4f8379e8c17/denoiser.py#L45-L55)

### 2.2 网络输出空间、损失空间和生成空间 · 公式 (5) 与表 1

分别训练输出干净图、噪声或速度的网络。以干净图网络为例，把 $\mathrm{net}_\theta(\mathbf z_t,t)$ 记作 $\mathbf x_\theta$。因为当前状态与时间已知，可用插值和速度的定义确定另外两个预测量。下标 $\theta$ 表示它们都依赖这一次网络输出。 [论文 §3.2](https://arxiv.org/pdf/2511.13720v2#page=4)

$$
\left\{
\begin{aligned}
\mathbf x_\theta &= \mathrm{net}_\theta,\\
\mathbf z_t &= t\,\mathbf x_\theta+(1-t)\,\boldsymbol\epsilon_\theta,\\
\mathbf v_\theta &= \mathbf x_\theta-\boldsymbol\epsilon_\theta.
\end{aligned}
\right. \tag{5}
$$

<p class="note-caption">表 1 · 列指定网络直接输出，行指定计算平方误差的空间。彩色项是网络直接输出，其余预测由当前带噪图与时间换算得到。</p>

![表 1。九种预测空间与损失空间组合，含三种损失和全部六种跨空间换算公式。](/jit/table1-spaces.png)

[论文 p. 4](https://arxiv.org/pdf/2511.13720v2#page=4) · [查看原表](/jit/table1-spaces.png)

| 损失行 | 网络直接输出 $\mathbf x_\theta$ | 网络直接输出 $\boldsymbol\epsilon_\theta$ | 网络直接输出 $\mathbf v_\theta$ |
| --- | --- | --- | --- |
| $\mathbb E\lVert\mathbf x_\theta-\mathbf x\rVert^2$ | 直接用 $\mathbf x_\theta$ | $(\mathbf z_t-(1-t)\boldsymbol\epsilon_\theta)/t$ | $(1-t)\mathbf v_\theta+\mathbf z_t$ |
| $\mathbb E\lVert\boldsymbol\epsilon_\theta-\boldsymbol\epsilon\rVert^2$ | $(\mathbf z_t-t\mathbf x_\theta)/(1-t)$ | 直接用 $\boldsymbol\epsilon_\theta$ | $\mathbf z_t-t\mathbf v_\theta$ |
| $\mathbb E\lVert\mathbf v_\theta-\mathbf v\rVert^2$ | $(\mathbf x_\theta-\mathbf z_t)/(1-t)$ | $(\mathbf z_t-\boldsymbol\epsilon_\theta)/t$ | 直接用 $\mathbf v_\theta$ |

表 1 摘表覆盖全部九格。固定一列就固定了网络任务，固定一行就固定了监督量。两者不同时，从已知的当前图和时间换算。

- **干净图列。** 从当前图扣掉权重为 $t$ 的预测干净图，再除以噪声比例 $1-t$，得到噪声。以预测干净图为终点，从当前图沿剩余时间计算速度。
- **噪声列。** 从当前图扣掉权重为 $1-t$ 的预测噪声，再除以信号比例 $t$，得到干净图。以预测噪声为起点，用当前图与起点之差除以已用时间，得到速度。
- **速度列。** 从当前图沿预测速度向前走剩余时间得到干净图，沿反方向走已用时间得到噪声。

采样统一用第三行给式 (4) 提供速度。 [论文 §3.2、表 1](https://arxiv.org/pdf/2511.13720v2#page=4)

在干净图列，原文将 $\mathbf v=(\mathbf x-\mathbf z_t)/(1-t)$ 和对应的预测代入式 (3)，写成带时间权重的像素误差。三个损失行相对像素误差的权重分别为 $1$、$t^2/(1-t)^2$、$1/(1-t)^2$。换损失行会偏重不同时间点，换输出列会改变网络需表达的量。是否能稳定生成由 §4 的交叉消融检验。 [论文 §3.2、§4.2 脚注](https://arxiv.org/pdf/2511.13720v2#page=6)

$$
\mathcal L=\mathbb E\left\|\mathbf v_\theta(\mathbf z_t,t)-\mathbf v\right\|^2
=\mathbb E\frac{1}{(1-t)^2}\left\|\mathbf x_\theta(\mathbf z_t,t)-\mathbf x\right\|^2.
$$

### 2.3 逐块读图 3 · 像素嵌入、条件和输出头

**Patch 嵌入。** 对 $H\times W\times C$ 的图像，论文取 $C=3$、patch 边长 $p$，序列有 $(H/p)\times(W/p)$ 个 token，每块含 $p\times p\times3$ 个分量。加大分辨率时同时加大 patch，256/16、512/32、1024/64 都维持 $16\times16$ 的空间网格。原文的基础设计用单个线性投影。正式配置采用线性瓶颈，先降到 $d'$，再升到 Transformer 隐藏宽度，两层之间无激活。公开实现用步幅等于 patch 边长的卷积完成第一个投影，再接 $1\times1$ 卷积。`pca_dim` 是中间层宽度，权重随模型训练。 [论文 §4.1–4.2、表 9](https://arxiv.org/pdf/2511.13720v2#page=5) · [代码 `model_jit.py` L17–37](https://github.com/LTH14/JiT/blob/cbc743a2ada5e9762697da2c83f8c4f8379e8c17/model_jit.py#L17-L37) · [位置嵌入](https://github.com/LTH14/JiT/blob/cbc743a2ada5e9762697da2c83f8c4f8379e8c17/model_jit.py#L236-L250)

**Transformer 主干。** 给图像 token 加固定的二维正弦余弦位置向量。时间经正弦嵌入和 MLP，类别经查表，两者相加得到调制向量。adaLN-Zero 用它产生注意力和前馈分支的平移、缩放和残差门，调制头零初始化。增强配置用 RMSNorm、SwiGLU，在注意力中对查询和键做归一化后再施加 RoPE。H/G 的论文配方在中间一半的块使用 dropout 0.2，作用于注意力和前馈分支。 [论文 §4.4、附录 A](https://arxiv.org/pdf/2511.13720v2#page=9) · [代码 `model_jit.py` L40–91](https://github.com/LTH14/JiT/blob/cbc743a2ada5e9762697da2c83f8c4f8379e8c17/model_jit.py#L40-L91) · [L107–159](https://github.com/LTH14/JiT/blob/cbc743a2ada5e9762697da2c83f8c4f8379e8c17/model_jit.py#L107-L159) · [L183–202](https://github.com/LTH14/JiT/blob/cbc743a2ada5e9762697da2c83f8c4f8379e8c17/model_jit.py#L183-L202) · [L266–315](https://github.com/LTH14/JiT/blob/cbc743a2ada5e9762697da2c83f8c4f8379e8c17/model_jit.py#L266-L315)

**类 token 与输出头。** 论文在保留 adaLN-Zero 的同时尝试 in-context 条件，把同一个类别嵌入复制 32 份，加上各自的位置向量，在中途插到图像 token 序列前。表 9 给出的起始块配置为 B/L/H/G 的 4/8/10/10，代码用从 0 开始的循环下标判断插入点。最后移除类 token，逐块线性投影回 RGB 分量，按原网格拼接成 $\mathbf x_\theta$。类条件在训练时以 0.1 的概率替换为空类，空类使用专门的可学习嵌入。 [论文附录 A、表 9](https://arxiv.org/pdf/2511.13720v2#page=9) · [代码 `model_jit.py` L162–180](https://github.com/LTH14/JiT/blob/cbc743a2ada5e9762697da2c83f8c4f8379e8c17/model_jit.py#L162-L180) · [L317–384](https://github.com/LTH14/JiT/blob/cbc743a2ada5e9762697da2c83f8c4f8379e8c17/model_jit.py#L317-L384) · [代码 `denoiser.py` L40–50](https://github.com/LTH14/JiT/blob/cbc743a2ada5e9762697da2c83f8c4f8379e8c17/denoiser.py#L40-L50)

### 2.4 训练目标与采样 · 公式 (6)、算法 1–2

<mark class="hl-key">JiT 直接输出干净图，训练的误差在速度空间计算。</mark> 原文省略了公式中的类别条件。式 (6) 只执行一次网络前向。用预测终点减当前带噪图，再除以剩余时间，得到预测速度。算法 1 对真值也用同一换算。实现对两侧除法的分母取下限 `0.05`，避免接近 $t=1$ 时除数太小。对每个像素、通道和样本求平方误差均值，只对这一项反传。 [论文 §4.3、算法 1](https://arxiv.org/pdf/2511.13720v2#page=7) · [代码 `denoiser.py` L49–65](https://github.com/LTH14/JiT/blob/cbc743a2ada5e9762697da2c83f8c4f8379e8c17/denoiser.py#L49-L65) · [代码 `engine_jit.py` L28–51](https://github.com/LTH14/JiT/blob/cbc743a2ada5e9762697da2c83f8c4f8379e8c17/engine_jit.py#L28-L51)

$$
\begin{gathered}
\mathcal L=\mathbb E_{t,\mathbf x,\boldsymbol\epsilon}
\left\|\mathbf v_\theta(\mathbf z_t,t)-\mathbf v\right\|^2,\\
\text{where:}\quad
\mathbf v_\theta(\mathbf z_t,t)=\frac{\mathrm{net}_\theta(\mathbf z_t,t)-\mathbf z_t}{1-t}.
\end{gathered} \tag{6}
$$

```python
v = (x - z) / (1 - t).clamp_min(self.t_eps)
x_pred = self.net(z, t.flatten(), labels_dropped)
v_pred = (x_pred - z) / (1 - t).clamp_min(self.t_eps)
loss = (v - v_pred) ** 2
loss = loss.mean(dim=(1, 2, 3)).mean()
```

算法 2 用 Euler 展示单步更新，原伪代码为 `z_next = z + (t_next - t) * v_pred`。把当前状态 `z` 沿估计速度 `v_pred` 推进一个时间差。论文默认把 $[0,1]$ 等分成 50 步并用 Heun。公开实现的 Heun 先做一次 Euler 试探，在试探终点再估速度，平均两端速度更新原状态，最后一步用 Euler。初始噪声幅度与训练相同。输出还原到 RGB 数值范围后即可保存。 [论文算法 2、表 9](https://arxiv.org/pdf/2511.13720v2#page=7) · [代码 `denoiser.py` L67–88](https://github.com/LTH14/JiT/blob/cbc743a2ada5e9762697da2c83f8c4f8379e8c17/denoiser.py#L67-L88) · [L107–122](https://github.com/LTH14/JiT/blob/cbc743a2ada5e9762697da2c83f8c4f8379e8c17/denoiser.py#L107-L122) · [代码 `engine_jit.py` L109–125](https://github.com/LTH14/JiT/blob/cbc743a2ada5e9762697da2c83f8c4f8379e8c17/engine_jit.py#L109-L125)

**无分类器引导（CFG）。** 分别用真类别和空类别前向，把两张干净图预测各自换成速度。实现从无条件速度出发，加上按引导强度缩放的条件与无条件之差。论文的可选 CFG interval 为 $[0.1,1]$，实现用严格上下界，且下界设为 0 时允许 $t=0$。区间外权重回到 1，即使用条件速度。原文算法 1、2 省略了 CFG 和类别条件。 [论文 §4.3、附录 A](https://arxiv.org/pdf/2511.13720v2#page=9) · [代码 `denoiser.py` L90–105](https://github.com/LTH14/JiT/blob/cbc743a2ada5e9762697da2c83f8c4f8379e8c17/denoiser.py#L90-L105)

### 2.5 附录方法变体 · 预条件公式 (7)–(8) 与额外分类头

附录 B.2 用预条件器检验「最终能输出干净图」与「网络直接输出干净图」的区别。把带噪输入绕过网络，乘 $c_{\mathrm{skip}}$ 加到经 $c_{\mathrm{out}}$ 缩放的网络输出上，得到干净图估计。再用表 1 的干净图列换算另外两个量。 [论文附录 B.2](https://arxiv.org/pdf/2511.13720v2#page=10)

$$
\left\{
\begin{aligned}
\mathbf x_\theta &= c_{\mathrm{skip}}\cdot\mathbf z_t+c_{\mathrm{out}}\cdot\mathrm{net}_\theta,\\
\boldsymbol\epsilon_\theta &= (\mathbf z_t-t\,\mathbf x_\theta)/(1-t),\\
\mathbf v_\theta &= (\mathbf x_\theta-\mathbf z_t)/(1-t).
\end{aligned}
\right. \tag{7}
$$

$$
\begin{gathered}
\mathcal L=\mathbb E_{t,\mathbf x,\boldsymbol\epsilon}
\left\|\mathbf v_\theta(\mathbf z_t,t)-\mathbf v\right\|^2,\\
\text{where:}\quad \mathbf v_\theta(\mathbf z_t,t)=(\mathbf x_\theta(\mathbf z_t,t)-\mathbf z_t)/(1-t),\\
\text{and}\quad \mathbf x_\theta(\mathbf z_t,t)=c_{\mathrm{skip}}\cdot\mathbf z_t+c_{\mathrm{out}}\cdot\mathrm{net}_\theta(\mathbf z_t,t).
\end{gathered} \tag{8}
$$

式 (8) 与式 (6) 回归同一个速度目标，改变的是得到 $\mathbf x_\theta$ 的第一步。为借用 EDM 的 $\mathbf z_t=\mathbf x+\sigma_t\boldsymbol\epsilon$ 形式，附录把 JiT 的日程写成 $\mathbf z_t/t=\mathbf x+(1-t)\boldsymbol\epsilon/t$，取 $\sigma_t=(1-t)/t$ 表示以未缩放图像为参照的噪声幅度。随后用 $c_{\mathrm{in}}=t=1/(1+\sigma_t)$ 把送进网络的输入恢复为 $\mathbf z_t$。EDM-style 的预设数据标准差 $\sigma_{\mathrm{data}}=0.5$，$c_{\mathrm{skip}}$ 给原输入赋权，$c_{\mathrm{out}}$ 调整网络输出尺度。另一个变体按 $t$ 线性混合。两种变体及直接预测的系数均摘自附录与表 10。 [论文附录 B.2、表 10](https://arxiv.org/pdf/2511.13720v2#page=11)

| 形式 | $c_{\mathrm{skip}}$ | $c_{\mathrm{out}}$ |
| --- | --- | --- |
| 直接 $\mathbf x$-pred | $0$ | $1$ |
| EDM-style | $\frac{1}{t}\frac{\sigma_{\mathrm{data}}^2}{\sigma_{\mathrm{data}}^2+\sigma_t^2}$ | $\frac{\sigma_{\mathrm{data}}\sigma_t}{\sqrt{\sigma_{\mathrm{data}}^2+\sigma_t^2}}$ |
| 线性 | $t$ | $1-t$ |

::: warning 附录 B.2 的极限表述
原文说 $t\to0$ 时 EDM-style 有 $\sigma_t\to+\infty$、$c_{\mathrm{skip}}\to0$、$c_{\mathrm{out}}\to1$。按表 10 所列系数，最后一项趋向给定的 $\sigma_{\mathrm{data}}=0.5$。原文未说明额外归一化。两种写法都指向同一个现象，即高噪声端的输入跳接趋于消失。 [论文 p. 11](https://arxiv.org/pdf/2511.13720v2#page=11)
:::

附录 B.3 另试一个分类辅助头。JiT-B 在第 4 个块后接头，JiT-L 在第 8 个块后接头。图像 token 做全局平均池化，经线性层预测 1000 类，再用交叉熵得到 $\mathcal L_{\mathrm{cls}}$。论文描述把它乘以 $\lambda$（示例为 100），加到逐元素平方误差求和的回归损失上，分类头之前关闭类别条件以免标签泄漏。这一探索直接训练分类头，其余 JiT 实验仅用扩散回归。公开提交的训练目标固定为式 (6)，不含附录的预条件器和分类头，也没有表 2 的损失/预测切换入口。 [论文附录 B.3](https://arxiv.org/pdf/2511.13720v2#page=11) · [代码 `denoiser.py` L49–65](https://github.com/LTH14/JiT/blob/cbc743a2ada5e9762697da2c83f8c4f8379e8c17/denoiser.py#L49-L65) · [代码 `model_jit.py` L331–359](https://github.com/LTH14/JiT/blob/cbc743a2ada5e9762697da2c83f8c4f8379e8c17/model_jit.py#L331-L359)

## 3. 对比实验

### 3.1 任务、指标与设置

真实数据来自 ImageNet 训练集。评测给 1000 个类别各生成 50 张图，共 50,000 张，以同分辨率训练集为真实图参考。**FID-50K** 比较真实与生成图像在 Inception 特征空间里的分布统计，越低越好。**IS** 偏好单张图类别预测集中、整批图类别覆盖分散，越高越好。同一批样本计算两项指标。附录还在 256 分辨率测 **precision** 和 **recall**，分别看生成特征落在真实分布支持域内的比例，以及生成分布对真实特征的覆盖，两项均越高越好。 [论文 §5、附录 A、B.5](https://arxiv.org/pdf/2511.13720v2#page=9)

<p class="note-caption">表 9 · 论文配置。上半部列出各规模的深度、宽度和类 token 注入点，下半部列出训练与采样参数。</p>

![表 9。JiT-B/L/H/G 的网络规格，以及训练轮数、批量、优化器、EMA、时间采样与 ODE 采样设置。](/jit/table9-config.png)

[论文 p. 9](https://arxiv.org/pdf/2511.13720v2#page=9) · [查看原表](/jit/table9-config.png)

论文用 Adam（两个动量系数 0.9、0.95）、全局 batch 1024、5 epoch warmup、学习率 $2\times10^{-4}$、恒定日程与零权衰减。消融通常训练 200 epoch，主结果配方标作 600 epoch，附录说明 G/16 和 G/32 因 FID 开始退化在约 320 epoch 早停。作者为各模型和消融设置用 8K 样本选 EMA（参数指数移动平均）衰减与 CFG 强度，再用 50K 图片评估。EMA 候选是 0.9996、0.9998、0.9999，CFG 候选为 1.0 至 4.0、间隔 0.1。对比表 7、8 是各工作的参考成绩，训练预算、模型大小、预训练组件和采样设置不同。本文内部对照以各图表指定的训练轮数和 CFG 口径为准。 [论文 §5、附录 A](https://arxiv.org/pdf/2511.13720v2#page=9)

**公开 PyTorch 配方。** 代码用 `ImageFolder` 读训练集，中心裁剪、随机水平翻转并把像素缩放到 $[-1,1]$。README 示例为 8 卡、每卡 batch 128。代码按全局 batch 线性缩放基准学习率，得到表 9 的学习率，并使用零权衰减的 `AdamW`。实现维护两份 EMA，评估使用第一份。README 给出现成的引导参数，代码用 256/512 的参考统计和 `torch-fidelity` 计算 FID、IS。论文的完整 EMA/CFG 扫描、G 容量、/64 配置和 1024 参考统计未出现在这个提交的训练与评估入口。 [代码 `README.md` L54–141](https://github.com/LTH14/JiT/blob/cbc743a2ada5e9762697da2c83f8c4f8379e8c17/README.md#L54-L141) · [`main_jit.py` L139–187](https://github.com/LTH14/JiT/blob/cbc743a2ada5e9762697da2c83f8c4f8379e8c17/main_jit.py#L139-L187) · [`denoiser.py` L124–130](https://github.com/LTH14/JiT/blob/cbc743a2ada5e9762697da2c83f8c4f8379e8c17/denoiser.py#L124-L130) · [`engine_jit.py` L86–110](https://github.com/LTH14/JiT/blob/cbc743a2ada5e9762697da2c83f8c4f8379e8c17/engine_jit.py#L86-L110) · [L133–153](https://github.com/LTH14/JiT/blob/cbc743a2ada5e9762697da2c83f8c4f8379e8c17/engine_jit.py#L133-L153) · [`model_jit.py` L362–394](https://github.com/LTH14/JiT/blob/cbc743a2ada5e9762697da2c83f8c4f8379e8c17/model_jit.py#L362-L394)

### 3.2 ImageNet 256 与 512 的主结果

<p class="note-caption">表 7 · ImageNet 256。按潜空间扩散、非扩散像素生成、像素扩散分组。预训练列依次表示 tokenizer、感知损失和自监督模型。</p>

![表 7。ImageNet 256 上的各类基线与 JiT 的预训练组件、参数、单次前向 Gflops、FID 和 IS。](/jit/table7-imagenet256.png)

[论文 p. 8](https://arxiv.org/pdf/2511.13720v2#page=8) · [查看原表](/jit/table7-imagenet256.png)

<p class="note-caption">表 8 · ImageNet 512 的参考对比。和表 7 一起读，可以看到同一型号在分辨率翻倍时的单次前向开销。</p>

![表 8。ImageNet 512 上的潜空间与像素扩散基线，以及 JiT-B/L/H/G 的模型规格和分数。](/jit/table8-imagenet512.png)

[论文 p. 8](https://arxiv.org/pdf/2511.13720v2#page=8) · [查看原表](/jit/table8-imagenet512.png)

在 **256** 上，JiT-G/16 的 FID/IS 是 1.82/292.6，单次前向 383 Gflops。潜空间 DiT-XL/2 与 SiT-XL/2 的 FID 分别是 2.27 与 2.06，均依赖 SD-VAE 和 VGG。带自监督预训练的 REPA、LightningDiT、DDT 与 RAE 达到 1.42、1.35、1.26、1.13。像素基线中，PixelFlow 的 FID 是 1.98，表中最细尺度的前向是 2909 Gflops。PixNerd 使用 DINOv2，FID 是 2.15。SiD2 UViT/2 做到 1.73、137 Gflops，UViT/1 做到 1.38、653 Gflops。 [论文表 7](https://arxiv.org/pdf/2511.13720v2#page=8)

在 **512** 上，JiT-G/32 的 FID/IS 是 1.78/306.8，单次前向 384 Gflops。对照中的 DiT、SiT、PixNerd 的 FID 分别是 3.04、2.62、2.84。SiD2 UViT/2 的 FID 更低（1.48），前向为 653 Gflops。潜空间 RAE 的 FID 为 1.13。JiT 的特点是结构简单、无额外预训练组件，而且同一规模下升分辨率几乎保持原来的单次前向开销。表中的参数包含生成器和推理所用的 tokenizer 解码器，Gflops 只统计生成器一次前向。实际端到端成本还受采样步数、每步网络调用数与 tokenizer 开销影响。 [论文表 7、8](https://arxiv.org/pdf/2511.13720v2#page=8)

<p class="note-caption">表 13 · ImageNet 256 的 precision 和 recall，用来补充 FID、IS 无法单独说明的保真度与覆盖率。</p>

![表 13。JiT 各型号和 DiT、SiT、RAE 的 FID、IS、precision 和 recall。](/jit/table13-precision-recall.png)

[论文 p. 11](https://arxiv.org/pdf/2511.13720v2#page=11) · [查看原表](/jit/table13-precision-recall.png)

B/16 的 precision 为 0.82、recall 为 0.50，G/16 为 0.79、0.62。模型做大后覆盖率上升，precision 在表中没有同步上升。DiT 是 0.83/0.57，SiT 是 0.82/0.59，RAE 是 0.78/0.67。 [论文附录 B.5](https://arxiv.org/pdf/2511.13720v2#page=11)

![图 5。JiT-H/32 在 512 分辨率生成的选样，包括多类动物、植物和物体。](/jit/fig5-samples512.png)

<p class="note-caption">图 5 · JiT-H/32 的 ImageNet 512 选样，展示类别外观和局部纹理。</p>

[论文 p. 8](https://arxiv.org/pdf/2511.13720v2#page=8) · [查看原图](/jit/fig5-samples512.png)

![图 8。JiT-G/16 的 ImageNet 256 未筛选样本网格，按给定类别分组。](/jit/fig8-uncurated256.jpg)

<p class="note-caption">图 8 · 附录未筛选样本之一。JiT-G/16 按类别批量生成，取达到 FID 1.82 所用的 CFG 强度 2.2。</p>

[论文 p. 15](https://arxiv.org/pdf/2511.13720v2#page=15) · [查看原图](/jit/fig8-uncurated256.jpg)

### 3.3 固定序列长度的分辨率扩展

<p class="note-caption">表 5 · 固定 JiT-B 的隐藏宽度与图像 token 数，用更大的 patch 覆盖更高分辨率。统一 200 epoch 并使用 CFG interval。</p>

![表 5。256、512、1024 上 JiT-B 的序列长度都为 256，patch 向量从 768 维增至 12288 维。](/jit/table5-resolution.png)

[论文 p. 7](https://arxiv.org/pdf/2511.13720v2#page=7) · [查看原表](/jit/table5-resolution.png)

同为 256 个图像 token、隐藏宽度 768，JiT-B 的 patch 向量从 768 维扩大到 3072、12288 维。三个尺寸参数为 131M、133M、141M，单次前向约 25、26、30 Gflops，FID 为 4.37、4.64、4.82。比较同时改变了 patch 大小和噪声幅度，检验的是这套整体配方能否跨分辨率工作。1024 只报告 B/64 这一尺寸配置。 [论文表 5、附录 A](https://arxiv.org/pdf/2511.13720v2#page=7)

<p class="note-caption">表 6 · 256 和 512 上的容量与训练轮数对比。表头长训档写为 600 epoch，G 型按附录约 320 epoch 早停。</p>

![表 6。四种模型规模在 ImageNet 256 与 512 的 200 epoch 和长训 FID。](/jit/table6-scaling.png)

[论文 p. 7](https://arxiv.org/pdf/2511.13720v2#page=7) · [查看原表](/jit/table6-scaling.png)

两个分辨率上，同训练档内 B→L→H→G 的 FID 都有改善。长训档从 B 的 3.66/4.02 到 G 的 1.82/1.78，256 与 512 的数值差距随模型增大而缩小。FID 的真实图参考随分辨率变化，接着看表 12 在同一目标分辨率上评测的结果。 [论文表 6、附录 B.4](https://arxiv.org/pdf/2511.13720v2#page=7)

<p class="note-caption">表 12 · 先让模型在各自训练分辨率生成，再把成图缩放到评测分辨率。灰底为跨分辨率结果。</p>

![表 12。512 图下采样到 256 的 FID 为 1.84，256 图上采样到 512 的 FID 为 2.45。](/jit/table12-cross-resolution.png)

[论文 p. 11](https://arxiv.org/pdf/2511.13720v2#page=11) · [查看原表](/jit/table12-cross-resolution.png)

512 图下采样到 256，FID 1.84，接近原生 256 的 1.82。256 图上采样到 512，FID 变为 2.45，原生 512 为 1.78。作者把后者的差距归因于普通上采样缺失高频细节。这项实验测的是采样后的图像缩放。 [论文附录 B.4](https://arxiv.org/pdf/2511.13720v2#page=11)

## 4. 消融实验

### 4.1 预测什么与用什么做监督 · 图 2、表 2、图 7

![图 2。把二维螺旋嵌入不同维度后训练，观察三种预测方式生成的样本投回二维时的形状。](/jit/fig2-toy.png)

<p class="note-caption">图 2 · 固定真实结构和模型，增加观测维数。由上往下看各列在 D=2、8、16、512 时保留了多少螺旋结构。</p>

[论文 p. 4](https://arxiv.org/pdf/2511.13720v2#page=4) · [查看原图](/jit/fig2-toy.png)

这个受控实验把真实低维数据放进更宽的观测空间。$\hat{\mathbf x}\in\mathbb R^d$ 是二维原始点，$P\in\mathbb R^{D\times d}$ 是随机生成后固定的矩阵，满足 $P^\top P=I_{d\times d}$。实际训练数据为 $\mathbf x=P\hat{\mathbf x}\in\mathbb R^D$。模型看不到 $P$，作者只用它把生成样本投回二维显示。固定 5 层、隐藏宽度 256 的 ReLU MLP 和速度损失，改变 $D$ 与直接预测量。$D=16$ 时两种含噪预测已出现明显偏离，$D=512$ 时无法恢复螺旋，干净数据列仍保留结构。该实验验证的是固定容量、低维结构和受控的嵌入条件。 [论文 §3.3](https://arxiv.org/pdf/2511.13720v2#page=4)

<p class="note-caption">表 2 · 同一分辨率内逐项改变网络直接输出或损失空间，均为 JiT-B、200 epoch、带 CFG。两组图像 token 数相同。</p>

![表 2。JiT-B/16 在 256 分辨率的三乘三 FID 表与 JiT-B/4 在 64 分辨率的对应结果。](/jit/table2-prediction.png)

[论文 p. 6](https://arxiv.org/pdf/2511.13720v2#page=6) · [查看原表](/jit/table2-prediction.png)

**768 维 patch**（256、B/16）下，三种损失配干净图预测分别为 10.14、10.45、8.62。同样的三种损失配噪声预测为 379.21、394.58、372.38，配速度预测为 107.55、126.88、96.53。换监督空间与相应时间权重都没有挽救后两列。**48 维 patch**（64、B/4）下，隐藏宽度仍为 768，所有组合 FID 落在 3.46 至 6.20，最佳是速度预测配速度损失的 3.46。结果支持大 patch 与有限宽度组合下的输出选择。两组同时改变图像分辨率和 patch 维度。 [论文 §4.2、表 2](https://arxiv.org/pdf/2511.13720v2#page=6)

![图 7。上方比较同一速度损失下按像素和通道平均的训练曲线，下方展示同一带噪图在不同时间点的单步去噪结果。](/jit/fig7-loss-denoising.png)

<p class="note-caption">图 7 · 只换直接预测量，速度损失保持相同。上图读训练拟合，下图读带噪程度不同的单步图像瑕疵。</p>

[论文 p. 10](https://arxiv.org/pdf/2511.13720v2#page=10) · [查看原图](/jit/fig7-loss-denoising.png)

同在表 2(a) 的速度损失行，速度预测的训练损失约高 25%。附录还报告噪声预测损失约为 3 倍且不稳定，曲线未画出。去噪图的干净图预测直接取网络输出，速度预测则用表 1 的 $\mathbf x_\theta=(1-t)\mathrm{net}_\theta+\mathbf z_t$ 还原。图中显示的是单步瑕疵，作者指出误差还会在多步 ODE 中累积。 [论文附录 B.1](https://arxiv.org/pdf/2511.13720v2#page=10)

### 4.2 噪声时移与线性瓶颈 · 表 3、图 4

<p class="note-caption">表 3 · JiT-B/16、ImageNet 256、200 epoch、带 CFG。移动 logit-normal 时间分布的中心，观察三种直接预测是否受益。</p>

![表 3。四个 μ 值下干净图、噪声和速度预测的 FID，干净图预测在 μ 为负 0.8 时最低。](/jit/table3-noise.png)

[论文 p. 6](https://arxiv.org/pdf/2511.13720v2#page=6) · [查看原表](/jit/table3-noise.png)

$\mu$ 从 0 调至 $-0.4$、$-0.8$、$-1.2$，干净图列从 14.44 变为 9.79、8.62、8.99。增噪有益，但过了表中最优点会回退。噪声列最低仍为 355.25，速度列最低 96.53。表 3 的噪声列在 $\mu=-0.8$ 为 372.36，表 2(a) 的速度损失行同列为 372.38，沿用各表读数。 [论文表 2、3](https://arxiv.org/pdf/2511.13720v2#page=6)

![图 4。瓶颈宽度从 16 增至 512 时，FID 先下降再上升，64 维最低。无瓶颈参考为 8.62。](/jit/fig4-bottleneck.png)

<p class="note-caption">图 4 · 将一个线性 patch 投影换成两个线性投影。横轴为中间宽度，黑点是单层无瓶颈参照。</p>

[论文 p. 6](https://arxiv.org/pdf/2511.13720v2#page=6) · [查看原图](/jit/fig4-bottleneck.png)

在同一 JiT-B/16 配方下，无瓶颈 FID 8.62，中间宽度 16、32、64、128、256、512 分别是 9.40、8.38、7.35、7.48、7.89、8.15。32 至 512 的采样点均优于无瓶颈，最窄的 16 维略差但仍能生成。这组结果只测输入嵌入的低秩约束，Transformer 隐藏宽度保持 768。64 维在此组最佳，表 9 的 B/L 正式配置取 128。 [论文 §4.2、表 9](https://arxiv.org/pdf/2511.13720v2#page=6)

### 4.3 通用 Transformer 组件与引导区间 · 表 4、图 6

<p class="note-caption">表 4 · ImageNet 256、128 维线性瓶颈、200 epoch。括号外是全程 CFG，括号内使用 CFG interval。</p>

![表 4。JiT-B 逐步加上 RoPE 和 qk-norm，再加 in-context 类 token，并报告最终 JiT-L 配方。](/jit/table4-architecture.png)

[论文 p. 7](https://arxiv.org/pdf/2511.13720v2#page=7) · [查看原表](/jit/table4-architecture.png)

JiT-B 的 SwiGLU + RMSNorm 基线为 7.48（6.32），加入 RoPE + qk-norm 后为 6.69（5.44），再加类 token 后为 5.49（4.37）。JiT-L 只给最终组合 3.39（2.79）。正文脚注另报移除 SwiGLU + RMSNorm 时 FID 从 7.48 到 7.89。表 4 是累加式对照，RoPE 和 qk-norm 的独立增益未拆开。 [论文 §4.4、表 4](https://arxiv.org/pdf/2511.13720v2#page=7)

![图 6。使用和不使用 CFG interval 的 FID 随引导强度变化，两条曲线的最优点不同。](/jit/fig6-cfg.png)

<p class="note-caption">图 6 · JiT-L/16、ImageNet 256、600 epoch。灰线全程引导，蓝线限定在后段引导，读各自最低点。</p>

[论文 p. 9](https://arxiv.org/pdf/2511.13720v2#page=9) · [查看原图](/jit/fig6-cfg.png)

这一个模型上，全程 CFG 在强度约 1.6 时最佳，FID 2.88。采用区间后，最佳点移至约 2.5，FID 2.36。相同强度下未必总有改善，例如较小强度时灰线优于蓝线。 [论文附录 A、图 6](https://arxiv.org/pdf/2511.13720v2#page=9)

### 4.4 附录对照 · 预条件与分类辅助损失

<p class="note-caption">表 10 · JiT-B/16、ImageNet 256，设置同表 2(a)。比较干净像素直出、EDM-style 包装与线性包装，三种损失空间分别评估。</p>

![表 10。直接干净图预测在三种损失下均优于两个预条件变体，并列出三组预条件系数。](/jit/table10-preconditioner.png)

[论文 p. 11](https://arxiv.org/pdf/2511.13720v2#page=11) · [查看原表](/jit/table10-preconditioner.png)

用速度损失时，直接预测 8.62，EDM-style 35.49，线性 46.25。用干净图损失时三者为 10.14、28.94、39.50，用噪声损失时为 10.45、72.05、67.56。带跳接的两种预测均明显落后于直接预测，其 FID 仍优于表 2(a) 的噪声、速度直出。这里测的是改写到 JiT 线性插值日程、保持网络输入为 $\mathbf z_t$ 的 EDM-style 形式，与原版 EDM 的日程不同。 [论文附录 B.2、表 10](https://arxiv.org/pdf/2511.13720v2#page=10)

<p class="note-caption">表 11 · ImageNet 256、200 epoch、带 CFG interval。在同一 JiT 尺寸内比较速度回归和加入分类头的训练。</p>

![表 11。加入分类损失，JiT-B/16 的 FID 从 4.37 到 4.14，JiT-L/16 从 2.79 到 2.50。](/jit/table11-classification.png)

[论文 p. 11](https://arxiv.org/pdf/2511.13720v2#page=11) · [查看原表](/jit/table11-classification.png)

B/16 从 4.37 到 4.14，L/16 从 2.79 到 2.50。分类头自行训练，分类前屏蔽类别条件。两项结果只对应本表设置，主结果沿用速度回归单目标。 [论文附录 B.3、表 11](https://arxiv.org/pdf/2511.13720v2#page=11)
