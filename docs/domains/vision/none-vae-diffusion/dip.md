---
type: paper
tags: ['Diffusion', 'DiT', 'Flow Matching', 'Representation Alignment', 'VAE', 'Efficiency']
status: reading
summary: 'DiP decouples generation into a global and a local stage: a Diffusion Transformer (DiT) backbone operates on large patches for efficient global structure construction, while a co-trained lightweight Patch Detailer Head leverages contextual features to restore fine-grained local details.'
models: ['DiP']
---

# DiP: Taming Diffusion Models in Pixel Space

> **参考来源** · Zhennan Chen、Junwei Zhu、Xu Chen、Jiangning Zhang、Xiaobin Hu、Hanzhen Zhao、Chengjie Wang、Jian Yang、Ying Tai。[CVPR 2026 正式收录（pp. 36136–36146）][cvf] · [论文 PDF][paper] · [CVF 补充材料][supp] · [arXiv:2511.18822v3（2026-03-26）][arxiv] · [官方源码 `949294f`][repo]。本地 `paper/vision/None-VAE-Diffusion/DiP/latex/` 的主入口、摘要、引言、方法、实验和附录源文件与 arXiv v3 一致。下文按 CVF 主文及独立补充材料的 PDF 页序标注，两份 PDF 各自编号。
>
> **精读进度**
>
> - 🔄 §1 引言 · 任务、动机和贡献
> - 🔄 §2 方法 · Pipeline 与公式
> - 🔄 §3 对比实验
> - 🔄 §4 消融实验

::: tip 发表信息
- **预印本首发**　2025 年 11 月 24 日（[arXiv v1](https://arxiv.org/abs/2511.18822v1)）
- **正式发表**　2026 年 6 月，CVPR 2026，pp. 36136–36146（[CVF 论文集][cvf]）

**BibTeX**

```bibtex
@InProceedings{Chen_2026_CVPR,
    author    = {Chen, Zhennan and Zhu, Junwei and Chen, Xu and Zhang, Jiangning and Hu, Xiaobin and Zhao, Hanzhen and Wang, Chengjie and Yang, Jian and Tai, Ying},
    title     = {DiP: Taming Diffusion Models in Pixel Space},
    booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
    month     = {June},
    year      = {2026},
    pages     = {36136-36146}
}
```
:::

## 1. 引言 · 任务、动机和贡献

DiP 做的是 **类别条件图像生成**。给定 ImageNet 类别，从一张与目标图同尺寸的 RGB 噪声出发，逐步生成图像。论文主要测试 $256\times256$ 和 $512\times512$，训练和采样里的图像状态都留在像素空间。 [论文摘要、§1][p1]

![图 1。上方是 VAE 潜空间扩散，中间是小 patch 的像素扩散，下方是大 patch DiT 加局部细节头。](/dip/fig1-teaser.png)

<p class="note-caption">图 1 · 先看每一行进入 DiT 的序列。上方用 VAE 缩小网格，中间直接切小块，下方增大 patch 并在同一次前向里接上细节头。<a href="https://openaccess.thecvf.com/content/CVPR2026/papers/Chen_DiP_Taming_Diffusion_Models_in_Pixel_Space_CVPR_2026_paper.pdf#page=1">论文原图，p. 1</a></p>

潜空间模型用预训练 VAE 压缩图像，去噪计算更省，成图却受 VAE 重建能力约束。直接做像素扩散时，若用小 patch 保留细节，分辨率越高就有越多 token 要做全局注意力。改用大 patch 后，DiT 能以较短序列组织场景和颜色，但单个 token 要描述一整块像素，边缘与细纹理更难恢复。 [论文 §1、§3.2][p3]

DiP 把每步去噪分给两部分。<mark class="hl-key">大 patch DiT 负责跨块布局，Patch Detailer Head（PDH）同时读取同位置的全局特征和原始带噪像素，负责块内细节。</mark> 两者共同训练，PDH 每个采样步都运行。论文还比较了头的结构、插入位置、宽深和 patch 尺寸。ImageNet-256 中，加入卷积头的内部对照由 629M 增至 631M，FID 从 5.28 降到 2.16。长训版本达到 1.79，75 步版本则在与 PixelFlow-XL/4 同为 1.98 FID 时将单图延迟从 7.50 s 降至 0.70 s。 [论文 §1][p2] · [表 1][p5] · [表 2][p7]

## 2. 方法 · Pipeline 与公式

### 2.1 沿图 5(a) 走一遍去噪网络

![图 5。三条路径分别把 PDH 接在 DiT 末端、中间、或中间和末端。每条线都示出原始 patch 怎样进入局部头。](/dip/fig5-placement.png)

<p class="note-caption">图 5 · 论文用三种插入位置的对照图展示数据流。读默认的 (a)，再用图 6 细看灰色头内部。右侧用图块画出细化结果，具体回归量见 §2.4。<a href="https://openaccess.thecvf.com/content/CVPR2026/papers/Chen_DiP_Taming_Diffusion_Models_in_Pixel_Space_CVPR_2026_paper.pdf#page=4">论文原图，p. 4</a></p>

给定时间 $t$ 的带噪 RGB 图 $x_t\in\mathbb R^{H\times W\times3}$，切成边长为 $P$ 的无重叠块。论文记块数为 $N=(H\times W)/P^2$。ImageNet-256 用 $P=16$，一张图有 $16\times16=256$ 块。每块的 768 个数走两条路。主路投影为一个 token，DiT 结合时间、位置与类别处理整个序列，得到 $S_{\mathrm{global}}\in\mathbb R^{N\times D}$，其中 $D$ 是主干隐藏宽度。旁路保留原始带噪 patch $p_i\in\mathbb R^{3\times P\times P}$。PDH 对第 $i$ 块取同位置的 DiT 输出 $s_i\in\mathbb R^{D\times1\times1}$，和 $p_i$ 一起变成三通道预测块。所有块独立并行处理，再按原位置拼回与 $x_t$ 同尺寸的预测图。采样器用这张图推进当前像素状态。 [论文 §3.3][p4]

官方 XL 将 RGB 图以 `[B,3,H,W]` 输入。`unfold` 的步幅等于块边长，`s_embedder` 将展平 patch 线性投影到 1152 维。类别嵌入和时间嵌入相加经 SiLU，调制注意力与前馈残差。二维旋转位置编码（RoPE）施加到注意力的 Q、K。末层 token 加时间嵌入并过 SiLU 后，重排为 `[B*N,1152,1,1]`，原像素为 `[B*N,3,16,16]`。PDH 一次处理这些块，`fold` 拼回整图。配置虽同时写 `num_blocks: 30`，前向实际建并跑 `num_cond_blocks: 26` 个 Transformer 块。配置中的 `vae` 字段指 `PixelAE`，这里 scale 为 1、shift 默认 0，编码和解码都是恒等。 [官方 DiT 条件与 RoPE][blocks] · [前向数据流][forward] · [建层][init] · [XL 配置][xl-model] · [PixelAE][pixel]

### 2.2 局部头和插入位置

![图 6。PDH 的四次下采样和四次上采样通过跳连配对，同位置的全局 token 只在瓶颈拼入。](/dip/fig6-pdh.png)

<p class="note-caption">图 6 · 从左侧带噪像素块开始。四条下方黑线保留各尺度的局部特征，上方的 $s_i$ 送入中央瓶颈，右端输出同尺寸预测块。<a href="https://openaccess.thecvf.com/content/CVPR2026/papers/Chen_DiP_Taming_Diffusion_Models_in_Pixel_Space_CVPR_2026_paper.pdf#page=4">论文原图，p. 4</a></p>

下采样从 `16 → 8 → 4 → 2 → 1`，通道依次为 `3 → 64 → 128 → 256 → 512`。瓶颈把 512 个局部通道与 1152 个全局通道拼接，投回 512 通道。上采样走 `1 → 2 → 4 → 8 → 16`，通道为 `512 → 256 → 128 → 64 → 64`，最后投到 3 通道。浅层跳连绕开最窄处，把边缘和纹理的空间位置送回对称尺度。卷积让近邻共享同一套滤波器，而语义条件帮助局部头判断该保留或生成什么。附录表 1 给出尺寸，公开代码将下采样具体实现为 `3×3 Conv → SiLU → MaxPool2d`，上采样为 `2×2 ConvTranspose2d → 拼接同尺度跳连 → 3×3 Conv → SiLU`，瓶颈与输出均用 $1\times1$ 卷积。 [论文 §3.4][p4] · [补充材料表 1][s7] · [官方层定义及前向][decoder]

![附录图 3。左为展平后拼接的 MLP，中为由 DiT token 生成权重的逐像素 MLP，右为拥有块内注意力的头。](/dip/supp-fig3-alternatives.png)

<p class="note-caption">补充材料图 3 · 比较三种头在哪里使用 $s_i$、有没有显式位置编码，以及是否让块内不同像素直接交互。<a href="https://openaccess.thecvf.com/content/CVPR2026/supplemental/Chen_DiP_Taming_Diffusion_CVPR_2026_supplemental.pdf#page=8">补充材料原图，p. 8</a></p>

标准 MLP 将原块展平后与 $s_i$ 拼接，缺少显式邻域结构。坐标 MLP 给每个像素加归一化二维坐标，附录图还标出 DCT 位置编码，再用 $s_i$ 生成逐像素 MLP 的动态权重。块内注意力把每块看作 $P^2$ 个像素 token，图中用可学习位置编码、跨注意力接语义条件和块内自注意力做像素交互。默认卷积 U-Net 的细节见图 6，三种替代头的定量比较见表 2。 [论文 §3.4][p4] · [补充材料 §E][s8]

图 5(a) 只在最后一个 DiT 块后接头。图 5(b) 把细化结果投回 token，供后续 DiT 块使用。图 5(c) 在中间和末尾都接头。论文选择 (a)，因为它保留主干内部结构且在图 8 的对照中获得最低 FID。固定提交中 `DiP.forward` 对应 (a)，替代头和中间注入没有对应发布实现。 [论文 §3.4][p5] · [位置对照][p7] · [官方前向][forward]

### 2.3 正文预备知识 · 公式 (1)–(5)

**式 (1) 构造离散带噪状态。** $x_0$ 来自真实数据分布 $q(x_0)$，$\epsilon$ 是同形状的标准高斯噪声。方差表 $\{\beta_t\}$ 控制每一步的噪声强度。先算 $\alpha_t=1-\beta_t$，再累乘 $\bar\alpha_t=\prod_{i=1}^t\alpha_i$，用两个平方根系数混合干净图和噪声。靠近末步 $T$ 时 $\bar\alpha_t\to0$，状态近似标准高斯。 [论文 §3.1][p3]

$$
\mathbf x_t=\sqrt{\bar\alpha_t}\,\mathbf x_0+\sqrt{1-\bar\alpha_t}\,\epsilon,
\qquad\epsilon\sim\mathcal N(0,\mathbf I). \tag{1}
$$

**式 (2) 与 (3) 描述连续轨迹。** 式 (2) 的 $f(\mathbf x,t)$ 是确定性漂移，$g(t)$ 缩放维纳过程增量 $d\mathbf w$，$dt$ 是时间增量。式 (3) 将随机项换成由当前边际密度 $p_t(\mathbf x)$ 的对数梯度修正的确定性向量场。梯度 $\nabla_{\mathbf x}\log p_t(\mathbf x)$ 才是 score。式 (3) 保留论文写法。原文将它称为 probability-flow ODE，但在式 (2) 的标准约定下，给出的 $g(t)^2$ 系数属于反向 SDE 的漂移，标准 probability-flow ODE 的 score 项带半系数。DiP 的实际采样路径见 §2.4。 [论文 §3.1][p3]

$$
d\mathbf x=f(\mathbf x,t)\,dt+g(t)\,d\mathbf w. \tag{2}
$$

$$
d\mathbf x=\big[f(\mathbf x,t)-g(t)^2\nabla_{\mathbf x}\log p_t(\mathbf x)\big]\,dt. \tag{3}
$$

**式 (4) 回归噪声，式 (5) 回归速度。** DDPM 先按式 (1) 造输入，令参数为 $\theta$ 的网络 $\epsilon_\theta$ 从 $(\mathbf x_t,t)$ 预测抽到的 $\epsilon$，对平方误差取期望。Flow Matching（FM）改用条件路径 $p_t(\mathbf x\mid\mathbf x_0)$，采样时间和路径上的状态，让 $v_\theta$ 回归在该状态上的目标场 $u_t$。这让训练能直接配对状态与目标速度，无需求解整条 ODE。 [论文 §3.1][p3]

$$
\mathcal L_{\mathrm{DDPM}}=\mathbb E_{t,\mathbf x_0,\epsilon}
\big[\|\epsilon-\epsilon_\theta(\mathbf x_t,t)\|^2\big]. \tag{4}
$$

$$
\mathcal L_{\mathrm{FM}}=\mathbb E_{t,p_t(\mathbf x\mid\mathbf x_0)}
\big[\|u_t(\mathbf x)-v_\theta(\mathbf x,t)\|^2\big]. \tag{5}
$$

### 2.4 训练与采样 · 论文与公开实现

正文 §3.3 把头的输出记成各块噪声 $\epsilon_i$，附录 §C 则明确说 DiP 用 DDT 的 FM 加表征对齐正则。按附录 §A 式 (1)，$t\in[0,1]$、$\mathbf x_0$ 为干净图、$\epsilon\sim\mathcal N(0,\mathbf I_d)$ 为高斯噪声。路径从 $t=0$ 的图像走向 $t=1$ 的噪声。实际训练先合成带噪输入，再回归这条插值路径的速度。附录写出的未编号损失把目标取为 $\epsilon-\mathbf x_0$，$f$ 表示预测网络。 [论文 §3.3][p4] · [补充材料 §A、§C][s1] · [实现细节][s7]

$$
\mathbf x_t=(1-t)\mathbf x_0+t\epsilon. \tag{1}
$$

$$
\mathcal L_{\mathrm{FM}}=\mathbb E_{t,\mathbf x_0,\epsilon}
\left[\left\|f(\mathbf x_t,t)-(\epsilon-\mathbf x_0)\right\|^2\right].
$$

**公开代码的时间方向相反。** `LinearScheduler` 令干净图权重为 `t`，噪声权重为 `1-t`，因此 `v_t` 的监督方向是干净图减噪声。每张训练图独立采一个时间，XL 配置用标准正态经 sigmoid 采样。训练输入是类别和当前 RGB 状态，类别以默认 0.1 概率换成空条件，供无分类器引导（CFG）使用。 [官方 LinearScheduler][schedule] · [时间采样和速度目标][repa-fm] · [空类别训练][null] · [XL 训练配置][xl-train]

表征对齐（REPA）在同一次网络前向取 DiT 第 8 块输出，经过三层线性投影对齐通道。干净图经 ImageNet 归一化和缩放，从冻结的 DINOv2 ViT-B/14 取 patch token，256 输入缩放到 224，使两边都是 $16\times16$ 网格。按位置做余弦相似度后，训练器用 `1 - cos_sim` 的均值作为正则，默认系数 0.5，与 FM 均方误差相加。最终损失更新主干、局部头和可训练投影。附录 §C 只命名对齐正则，计算细节来自发布代码。 [官方投影与冻结][repa-init] · [前向挂钩及总损失][repa-loss] · [DINOv2 特征][encoder] · [优化参数组][optim]

采样从高斯 RGB 开始。公开 `EulerSampler` 按代码时间从 0 积分到 1，每步重复成有类别、无类别两份，合批跑网络。区间内按配置的 CFG scale 加权两路速度差，区间外 scale 为 1，等于有类别预测。发布配置的步进函数是确定性 `x + v * dt`。附录 §C 称其为 “Euler-Maruyama ODE”，表 1 统称 Euler。论文给 DiP 的引导尺度为 2.9、区间 $[0.11,0.97]$，而发布 XL YAML 写的是 1.0、`0.1` 到 `1.0`，Euler 源码用严格区间比较。论文附录的 AdamW weight decay 为 0，公开 XL YAML 为 `1e-3`。README 提供 ImageNet-256 XL/16 权重入口，仓库没有表 3 对应的 512 XL/32 配置或主表逐行的完整运行参数。 [补充材料 §C][s7] · [官方采样配置][xl-sample] · [CFG 合并][guidance] · [Euler 步进与区间][euler] · [官方 README][readme] · [公开配置目录][configs]

### 2.5 附录 A · 有效信息与频谱解释，式 (2)–(11)

附录用高斯模型说明观察到的信息会怎样改变速度估计。沿补充材料式 (1) 的插值，把图像展平为 $d$ 维向量并按 patch 排列。$N$ 个块各有 $p$ 个标量，$Np=d$。$\mathbf P^{(s)}\in\mathbb R^{p\times d}$ 取出第 $s$ 块，满足 $\mathbf P^{(s)}(\mathbf P^{(s)})^\top=\mathbf I_p$ 和 $\mathbf x_0^{(s)}=\mathbf P^{(s)}\mathbf x_0$。按同一索引取出 $\epsilon^{(s)}=\mathbf P^{(s)}\epsilon$ 后，块的插值为 $\mathbf x_t^{(s)}=(1-t)\mathbf x_0^{(s)}+t\epsilon^{(s)}$，其中 $\epsilon^{(s)}\sim\mathcal N(0,\mathbf I_p)$。如果各块独立，平方误差下只观察当前块就足够，最优预测是当前块的条件均值。实际图像邻块相关，作者记估计时能用到的信息集合为 $\mathrm{EI}^{(s)}$，把条件均值的右侧换成相应模型的 EI。 [补充材料 §A][s1]

$$
\hat v^{(s),*}=\mathbb E\!\left[\epsilon^{(s)}-\mathbf x_0^{(s)}\mid\mathbf x_t^{(s)}\right].
$$

**式 (2)–(3) 拆开信号。** 假设 $\mathbf x_0\sim\mathcal N(\mu,\mathbf\Sigma)$，$\mathbf\Sigma=\mathbf U\mathbf\Lambda\mathbf U^\top$，$\mathbf U$ 的列 $\mathbf u_i$ 是协方差特征向量，$\mathbf\Lambda$ 的对角是特征值 $\lambda_i$，按 $\lambda_i\asymp i^{-a}$ 衰减，$a>1$。给定阈值 $b$，原文以 $\lambda_r>b\ge\lambda_{r+1}$ 分界，$\mathbf\Sigma_{\rm low}=\sum_{i=1}^r\lambda_i\mathbf u_i\mathbf u_i^\top$，其余为 $\mathbf\Sigma_{\rm high}=\mathbf\Sigma-\mathbf\Sigma_{\rm low}$。低、高两个零均值高斯成分分别使用这两份协方差。这里的高低频是协方差谱的解释，未规定图像做 Fourier 或 DCT 分解。式 (3) 对均值、两段信号和噪声分别切块，再乘该成分的插值权重。 [补充材料 §A][s2]

$$
\mathbf x_0=\mu+\mathbf x_{0,\rm low}+\mathbf x_{0,\rm high}. \tag{2}
$$

$$
\begin{aligned}
\mathbf x_t^{(s)}={}&\underbrace{(1-t)\mathbf P^{(s)}\mu}_{\mathrm{Mean}^{(s)}}
+\underbrace{(1-t)\mathbf P^{(s)}\mathbf x_{0,\rm low}}_{\mathrm{Low}^{(s)}}\\
&+\underbrace{(1-t)\mathbf P^{(s)}\mathbf x_{0,\rm high}}_{\mathrm{High}^{(s)}}
+\underbrace{t\mathbf P^{(s)}\epsilon}_{\mathrm{Noise}^{(s)}}.
\end{aligned} \tag{3}
$$

**式 (4)–(6) 比较可见范围。** 附录假设 DiT 对预测目标块 $s$ 能看到其完整带噪输入，对别的块 $l$ 只看到保留均值、低频和噪声的版本。DiP 的分析则给估计器所有带噪块，集合索引用 $j$ 区分目标块 $s$。这一假设让两个估计器分别在部分与完整观测上对同一个速度目标取条件期望。实际 PDH 的直接 RGB 输入仅来自当前块，其他块经 DiT 上下文影响预测，所以式 (6) 是整套模型的理想观测设定。 [补充材料假设 A.5、式 (6)][s2] · [论文 §3.3][p4]

$$
\mathrm{EI}^{(s)}\!\left(\mathrm{DiT};\{\mathbf x_t^{(j)}\}_{j=1}^N\right)
=\{\mathbf x_t^{(s)}\}\cup\{\mathbf x_{t,\rm low}^{(l)}\}_{l\ne s}. \tag{4}
$$

$$
\mathbf x_{t,\rm low}^{(l)}=\mathrm{Mean}^{(l)}+\mathrm{Low}^{(l)}+\mathrm{Noise}^{(l)}. \tag{5}
$$

$$
\begin{aligned}
\mathrm{EI}^{(s)}\!\left(\mathrm{DiP};\{\mathbf x_t^{(j)}\}_{j=1}^N\right)
&=\mathrm{EI}^{(s)}\!\left(\mathrm{DiT};\{\mathbf x_t^{(j)}\}_{j=1}^N\right)
\cup\{\mathbf x_t^{(j)}\}_{j=1}^N\\
&=\{\mathbf x_t^{(j)}\}_{j=1}^N.
\end{aligned} \tag{6}
$$

**式 (7)–(9) 把条件均值写成线性估计。** 对输入减去带噪分布均值 $(1-t)\mu$，先用观测协方差的逆 $\widehat{\mathbf M}$ 或 $\mathbf M$ 校正，再乘噪声与干净信号的交叉协方差之差 $\widehat{\mathbf B}$ 或 $\mathbf A$，按 $\mathbf P^{(s)}$ 截取目标块，再减去干净块均值。式 (9) 中 $\mathbf B$ 只在观测端保留当前块的高频，$\widehat{\mathbf M}$ 则在协方差两侧都按当前块截取。式 (7) 按原文写作 $\mathbf x_t$，附录 B 构造的部分观测实际是 $\widehat{\mathbf x}_t$，见下节。 [补充材料定理 A.6][s2]

$$
\hat v^{(s)}_{\rm DiT}=\mathbf P^{(s)}\widehat{\mathbf B}\widehat{\mathbf M}
\big(\mathbf x_t-(1-t)\mu\big)-\mathbf P^{(s)}\mu. \tag{7}
$$

$$
\hat v^{(s)}_{\rm DiP}=\mathbf P^{(s)}\mathbf A\mathbf M
\big(\mathbf x_t-(1-t)\mu\big)-\mathbf P^{(s)}\mu. \tag{8}
$$

$$
\begin{aligned}
\widehat{\mathbf M}&=\Big[(1-t)^2\mathbf\Sigma_{\rm low}+t^2\mathbf I_d+(1-t)^2
(\mathbf P^{(s)})^\top\mathbf P^{(s)}\mathbf\Sigma_{\rm high}(\mathbf P^{(s)})^\top\mathbf P^{(s)}\Big]^{-1},\\
\widehat{\mathbf B}&=t\mathbf I_d-(1-t)\mathbf B,\qquad
\mathbf B=\mathbf\Sigma_{\rm low}+\mathbf\Sigma_{\rm high}(\mathbf P^{(s)})^\top\mathbf P^{(s)},\\
\mathbf M&=\big[(1-t)^2\mathbf\Sigma+t^2\mathbf I_d\big]^{-1},\qquad
\mathbf A=t\mathbf I_d-(1-t)\mathbf\Sigma.
\end{aligned} \tag{9}
$$

**式 (10)–(11) 逐谱方向比较。** $\mathbf v_i=\mathbf P^{(s)}\mathbf u_i$ 是第 $i$ 个谱方向在当前块的分量，$\mathbf u_i^\top$ 取出输入沿该方向的坐标。DiP 理想算子的每个方向都用同时依赖 $t$ 和 $\lambda_i$ 的系数。DiT 的近似式则在 $i>r$ 换成 $\lambda_i/t$ 并另计两项耦合。$\mathcal I_1$ 从低频方向 $j$ 耦合到高频 $i$，$\mathcal I_2$ 从高频耦合到高频。方括号衡量两个方向截到同一块后的内积。作者据此解释，小 $\lambda_i$ 方向在纯 DiT 的近似中早期修正较弱，到 $t\to0$ 时带 $1/t$ 或 $1/t^2$ 的项又可能变大。 [补充材料 §A，p. 3][s3]

$$
\mathbf P^{(s)}\widehat{\mathbf B}\widehat{\mathbf M}
\asymp \sum_{i=1}^r \frac{t-(1-t)\lambda_i}{(1-t)^2\lambda_i+t^2}\mathbf v_i\mathbf u_i^\top
+\sum_{i=r+1}^d\frac{\lambda_i}{t}\mathbf v_i\mathbf u_i^\top+\mathcal I_1+\mathcal I_2. \tag{10}
$$

$$
\mathbf P^{(s)}\mathbf A\mathbf M
=\sum_{i=1}^d\frac{t-(1-t)\lambda_i}{(1-t)^2\lambda_i+t^2}\mathbf v_i\mathbf u_i^\top. \tag{11}
$$

$$
\begin{aligned}
\mathcal I_1&=-\sum_{i=r+1}^d\sum_{j=1}^r\frac{(1-t)\lambda_i}{(1-t)^2\lambda_j+t^2}
\big[\mathbf u_i^\top(\mathbf P^{(s)})^\top\mathbf P^{(s)}\mathbf u_j\big]\mathbf v_i\mathbf u_j^\top,\\
\mathcal I_2&=-\sum_{i=r+1}^d\sum_{j=r+1}^d\frac{(1-t)\lambda_i}{t^2}
\big[\mathbf u_i^\top(\mathbf P^{(s)})^\top\mathbf P^{(s)}\mathbf u_j\big]\mathbf v_i\mathbf u_j^\top.
\end{aligned}
$$

### 2.6 附录 B · 定理 A.6 的计算，式 (12)–(30)

**完整观测的噪声估计，式 (12)–(15)。** 给定 $t$，式 (12) 求噪声块和整张带噪图的均值，供回归时居中。式 (13) 用高斯噪声单位协方差以及噪声与图像独立，得到噪声块与带噪图的交叉协方差。式 (14) 把干净图和噪声的协方差按各自系数平方相加。将三者代进原文的联合高斯条件均值公式 $\mathbb E[Y\mid X]=\mathbb E Y+\operatorname{Cov}(Y,X)\operatorname{Cov}(X,X)^{-1}(X-\mathbb E X)$，就得到式 (15)。以下重复出现的矩阵用式 (9) 中的符号写回。 [补充材料 §B，pp. 3–4][s4]

$$
\mathbb E[\epsilon^{(s)}]=0,\qquad\mathbb E[\mathbf x_t]=(1-t)\mu. \tag{12}
$$

$$
\operatorname{Cov}(\epsilon^{(s)},\mathbf x_t)=t\mathbf P^{(s)}. \tag{13}
$$

$$
\operatorname{Cov}(\mathbf x_t)=(1-t)^2\mathbf\Sigma+t^2\mathbf I_d. \tag{14}
$$

$$
\mathbb E[\epsilon^{(s)}\mid\mathbf x_t]
=t\mathbf P^{(s)}\mathbf M\big(\mathbf x_t-(1-t)\mu\big). \tag{15}
$$

**完整观测的干净块与速度，式 (16)–(19)。** 式 (16) 换成原图块与整张带噪图的协方差。式 (17) 仍对居中观测做线性估计，并把块均值加回。式 (18) 从噪声条件均值减去干净块条件均值，对应由干净走向噪声的训练目标。式 (19) 将 $\mathbf P^{(s)}$ 和共享特征基的 $\mathbf A\mathbf M$ 分解，再合并同一谱方向，得式 (11)。 [补充材料 §B，p. 4][s4]

$$
\operatorname{Cov}(\mathbf x_0^{(s)},\mathbf x_t)=(1-t)\mathbf P^{(s)}\mathbf\Sigma. \tag{16}
$$

$$
\mathbb E[\mathbf x_0^{(s)}\mid\mathbf x_t]
=\mathbf P^{(s)}\mu+(1-t)\mathbf P^{(s)}\mathbf\Sigma\mathbf M\big(\mathbf x_t-(1-t)\mu\big). \tag{17}
$$

$$
\begin{aligned}
\hat v^{(s)}_{\rm DiP}&=\mathbb E[\epsilon^{(s)}\mid\mathbf x_t]-\mathbb E[\mathbf x_0^{(s)}\mid\mathbf x_t]\\
&=\mathbf P^{(s)}\big[t\mathbf I_d-(1-t)\mathbf\Sigma\big]\mathbf M\big(\mathbf x_t-(1-t)\mu\big)-\mathbf P^{(s)}\mu.
\end{aligned} \tag{18}
$$

$$
\begin{aligned}
\mathbf P^{(s)}\mathbf A\mathbf M
&=\left(\sum_{j=1}^d\mathbf v_j\mathbf u_j^\top\right)
\left(\sum_{i=1}^d\frac{t-(1-t)\lambda_i}{(1-t)^2\lambda_i+t^2}\mathbf u_i\mathbf u_i^\top\right)\\
&=\sum_{i=1}^d\frac{t-(1-t)\lambda_i}{(1-t)^2\lambda_i+t^2}\mathbf v_i\mathbf u_i^\top.
\end{aligned} \tag{19}
$$

**部分观测与噪声，式 (20)–(23)。** 式 (20) 把式 (4) 的集合拼回一个整图向量 $\widehat{\mathbf x}_t$。$(\mathbf P^{(s)})^\top\mathbf P^{(s)}$ 将非目标块的高频置零。这个操作不改变噪声，所以式 (21) 的交叉协方差和式 (13) 一样。式 (22) 的观测协方差则改变了，取逆后得到式 (9) 的 $\widehat{\mathbf M}$。式 (23) 把对带噪图的条件改成对这一份部分观测的条件。 [补充材料 §B，p. 4][s4]

$$
\widehat{\mathbf x}_t=(1-t)\mu+(1-t)\mathbf x_{0,\rm low}+t\epsilon
+(1-t)(\mathbf P^{(s)})^\top\mathbf P^{(s)}\mathbf x_{0,\rm high}. \tag{20}
$$

$$
\operatorname{Cov}(\epsilon^{(s)},\widehat{\mathbf x}_t)
=\operatorname{Cov}(\mathbf P^{(s)}\epsilon,t\epsilon)=t\mathbf P^{(s)}. \tag{21}
$$

$$
\operatorname{Cov}(\widehat{\mathbf x}_t)=(1-t)^2\mathbf\Sigma_{\rm low}+t^2\mathbf I_d
+(1-t)^2(\mathbf P^{(s)})^\top\mathbf P^{(s)}\mathbf\Sigma_{\rm high}(\mathbf P^{(s)})^\top\mathbf P^{(s)}. \tag{22}
$$

$$
\mathbb E[\epsilon^{(s)}\mid\widehat{\mathbf x}_t]
=t\mathbf P^{(s)}\widehat{\mathbf M}\big(\widehat{\mathbf x}_t-(1-t)\mu\big). \tag{23}
$$

**部分观测的干净块与速度，式 (24)–(26)。** 式 (24) 将干净块与观测的协方差拆成低频项和受块选择约束的高频项，合为 $(1-t)\mathbf P^{(s)}\mathbf B$。式 (25) 用该交叉协方差和式 (22) 的逆估计干净块，式 (26) 再将两个条件均值相减。原文式 (25)–(26) 的等式右侧出现 $\mathbf x_t$，而条件均值和式 (20)、(23) 用的是 $\widehat{\mathbf x}_t$。按证明中的观测定义理解时，右侧的居中量也应取部分观测。 [补充材料 §B，p. 5][s5]

$$
\operatorname{Cov}(\mathbf x_0^{(s)},\widehat{\mathbf x}_t)
=(1-t)\mathbf P^{(s)}\big[\mathbf\Sigma_{\rm low}+\mathbf\Sigma_{\rm high}(\mathbf P^{(s)})^\top\mathbf P^{(s)}\big]. \tag{24}
$$

$$
\mathbb E[\mathbf x_0^{(s)}\mid\widehat{\mathbf x}_t]
=\mathbf P^{(s)}\mu+(1-t)\mathbf P^{(s)}\mathbf B\widehat{\mathbf M}\big(\mathbf x_t-(1-t)\mu\big). \tag{25}
$$

$$
\begin{aligned}
\hat v^{(s)}_{\rm DiT}&=\mathbb E[\epsilon^{(s)}\mid\widehat{\mathbf x}_t]-\mathbb E[\mathbf x_0^{(s)}\mid\widehat{\mathbf x}_t]\\
&=\mathbf P^{(s)}\big[t\mathbf I_d-(1-t)\mathbf B\big]\widehat{\mathbf M}\big(\mathbf x_t-(1-t)\mu\big)-\mathbf P^{(s)}\mu.
\end{aligned} \tag{26}
$$

**部分观测算子的谱近似，式 (27)–(30)。** 式 (27) 按原文将算子拆成三部分，目标块投影、低高频的交叉协方差组合、观测协方差的逆。式 (28) 中 $\widehat{\mathbf C}_1$ 处理低频，$\widehat{\mathbf C}_2$ 处理高频和块选择，$\widehat{\mathbf D}$ 在协方差特征基下是对角项，$\widehat{\mathbf E}$ 是保留目标块高频后的补项。式 (29) 在 $\widehat{\mathbf D}^{-1}\widehat{\mathbf E}$ 可视作小扰动时按一阶近似处理矩阵逆，最后只保留主项。式 (30) 展开与投影相关的两类耦合，得到式 (10)。 [补充材料 §B，pp. 5–6][s5] · [式 (30)][s6]

$$
\mathbf P^{(s)}\widehat{\mathbf B}\widehat{\mathbf M}
=\left(\sum_{j=1}^{d}\mathbf v_j\mathbf u_j^\top\right)
(\widehat{\mathbf C}_1+\widehat{\mathbf C}_2)(\widehat{\mathbf D}+\widehat{\mathbf E})^{-1}. \tag{27}
$$

$$
\begin{aligned}
\widehat{\mathbf C}_1&=\sum_{i=1}^r(t-(1-t)\lambda_i)\mathbf u_i\mathbf u_i^\top,\\
\widehat{\mathbf C}_2&=t\sum_{i=r+1}^d\lambda_i\mathbf u_i\mathbf u_i^\top
-(1-t)\sum_{i=r+1}^d\lambda_i\mathbf u_i\mathbf u_i^\top(\mathbf P^{(s)})^\top\mathbf P^{(s)},\\
\widehat{\mathbf D}&=\sum_{i=1}^r((1-t)^2\lambda_i+t^2)\mathbf u_i\mathbf u_i^\top
+\sum_{i=r+1}^d t^2\mathbf u_i\mathbf u_i^\top,\\
\widehat{\mathbf E}&=(1-t)^2\sum_{i=r+1}^d\lambda_i(\mathbf P^{(s)})^\top\mathbf P^{(s)}\mathbf u_i\mathbf u_i^\top(\mathbf P^{(s)})^\top\mathbf P^{(s)}.
\end{aligned} \tag{28}
$$

$$
\begin{aligned}
(\widehat{\mathbf D}+\widehat{\mathbf E})^{-1}
&=(\mathbf I_d+\widehat{\mathbf D}^{-1}\widehat{\mathbf E})^{-1}\widehat{\mathbf D}^{-1}\\
&\approx(\mathbf I_d-\widehat{\mathbf D}^{-1}\widehat{\mathbf E})\widehat{\mathbf D}^{-1}\\
&=\widehat{\mathbf D}^{-1}-\widehat{\mathbf D}^{-1}\widehat{\mathbf E}\widehat{\mathbf D}^{-1}
\asymp\widehat{\mathbf D}^{-1}.
\end{aligned} \tag{29}
$$

$$
\begin{aligned}
\mathbf P^{(s)}\widehat{\mathbf B}\widehat{\mathbf M}
&\asymp\left(\sum_{j=1}^d\mathbf v_j\mathbf u_j^\top\right)(\widehat{\mathbf C}_1+\widehat{\mathbf C}_2)\widehat{\mathbf D}^{-1}\\
&=\sum_{i=1}^r\frac{t-(1-t)\lambda_i}{(1-t)^2\lambda_i+t^2}\mathbf v_i\mathbf u_i^\top
+\sum_{i=r+1}^d\frac{\lambda_i}{t}\mathbf v_i\mathbf u_i^\top+\mathcal I_1+\mathcal I_2.
\end{aligned} \tag{30}
$$

::: warning 谱分析的边界
式 (28) 的 $\widehat{\mathbf C}_2$ 在第一项用 $t\lambda_i$，而式 (9) 的 $\widehat{\mathbf B}$ 在 $t\mathbf I_d$ 上未对高频乘 $\lambda_i$。原文从 (27) 到 (30) 的这一处系数不能由 (9) 直接对应。式 (29) 的小扰动还依赖 $t$，当 $t\to0$，$\widehat{\mathbf D}$ 在高频的对角项 $t^2$ 变小，特征值衰减假设本身未给出全时段近似保证。附录提供了理解结构分工的高斯模型，真实网络的收益以实验为证据。 [补充材料 §A–B][s2] · [式 (27)–(29)][s5]
:::

## 3. 对比实验

### 3.1 数据、训练与评测口径

任务是 ImageNet 类别条件生成。正文将原图中心裁剪并缩放到 $256\times256$，另在 $512\times512$ 评估。公开数据代码从 ImageNet 训练目录读取 RGB 和类别，缩放短边后中心裁剪，将 RGB 归一化到 $[-1,1]$，并保留归一化前的原图供 REPA 使用。论文报告全局 batch 256、AdamW 学习率 $10^{-4}$、EMA 衰减 0.9999。主干是 DDT 风格的 DiT，256 配置有 26 层、16 个注意力头、隐藏维度 1152。 [论文 §4.1][p5] · [补充材料 §C][s7] · [官方数据预处理][dataset] · [官方 XL 配置][xl-data]

<p class="note-caption">补充材料表 1 · ImageNet-256 的模型、优化与采样配置。对照公开 YAML 时留意 weight decay 和 CFG 的口径。<a href="https://openaccess.thecvf.com/content/CVPR2026/supplemental/Chen_DiP_Taming_Diffusion_CVPR_2026_supplemental.pdf#page=7">补充材料原表，p. 7</a></p>

![补充材料表 1。图中列出 26 层的 DiT、四级 U-Net、AdamW 与 100 步 Euler 设置。](/dip/supp-table1-config.png)

论文沿用 ADM 评测协议，每组指标用 50,000 张生成图。**FID** 衡量生成集与真实集的 Inception 特征分布差距，**sFID** 用保留空间位置的信息比较分布，两者越低越好。**IS** 奖励单图类别易辨识和整批类别多样，**Precision** 关注生成样本落在真实分布附近的比例，**Recall** 看生成集能覆盖多少真实分布，三者越高越好。NFE 是网络求值次数，DiP 的 `×2` 对应 CFG 的两路预测。主表比较整个系统的质量和成本，各基线的参数、epochs、NFE 不统一。内部 DiT-only 与 DiP 依附录共用推理超参数。 [论文 §4.1–4.2][p6] · [补充材料 §C][s7]

### 3.2 ImageNet-256 · 质量和单图延迟

<p class="note-caption">表 1 · 完整 256 主表，包括潜空间、像素空间和三档 DiP。比较等 FID 延迟时看 PixelFlow-XL/4 和 DiP 的 320-epoch 行。<a href="https://openaccess.thecvf.com/content/CVPR2026/papers/Chen_DiP_Taming_Diffusion_Models_in_Pixel_Space_CVPR_2026_paper.pdf#page=5">论文原表，p. 5</a></p>

![表 1。ImageNet-256 的 FID、sFID、IS、Precision、Recall、延迟、训练轮数、网络求值数和参数量。](/dip/table1-imagenet-256.png)

[放大表 1](/dip/table1-imagenet-256.png)

潜空间对照包括 DiT-XL（FID 2.27）、SiT-XL（2.06）和 FlowDCN-XL（2.00）。像素对照中，ADM 为 3.94，VDM++ 为 2.12，PixelFlow-XL/4 为 1.98。DiP-XL/16 的 **160 epoch / 100 步** 得 2.16 FID 和 0.92 s，**320 epoch / 75 步** 得 1.98 FID 和 0.70 s，**600 epoch / 100 步** 得 1.79 FID 和 0.92 s。600-epoch 行有表内最低 FID 和最高 Recall（0.63）。320-epoch 行的 IS 282.9 为表内最高。表中 FlowDCN-XL 的 sFID 4.33 低于 DiP，ADM 的 Precision 0.83 也高于两条长训 DiP 行的 0.80。§4.2 的成本段将 320 epochs 写成达到最好表现，按表 1，320 epochs 对应的是与 PixelFlow 持平的档位，最低 FID 出现在 600 epochs。 [表 1][p5] · [论文 §4.2][p6]

![图 2。FID 与单图延迟的比较。DiP 两档在左上，PixelFlow-XL 与 75 步 DiP 的 FID 同为 1.98。](/dip/fig2-efficiency.png)

<p class="note-caption">图 2 · 两轴都越低越好。虚线圈对应作者根据各论文采样方案给出的延迟估值，其余点在相同硬件环境实测，潜空间延迟含 VAE。<a href="https://openaccess.thecvf.com/content/CVPR2026/papers/Chen_DiP_Taming_Diffusion_Models_in_Pixel_Space_CVPR_2026_paper.pdf#page=2">论文原图，p. 2</a></p>

100 步 DiP 的 0.92 s 对比 DiT-XL 和 SiT-XL 的 2.09 s 约快 2.27 倍，对比 PixelFlow 的 7.50 s 约快 8.15 倍。同为 320 epochs 且 FID 都是 1.98 的两行，DiP 用 `75×2`、PixelFlow 用 `120×2` 次求值，墙钟相差约 10.7 倍。这个数字涵盖架构、采样预算和完整系统开销。图 2 将 ADM 点画在 FID 4.59，表 1 给出 3.94，表内对比分数取后者。图注没有给出延迟测试的具体 GPU 型号。 [图 2][p2] · [表 1][p5] · [论文 §4.2][p6]

![图 7。DiP 在 ImageNet-256 上生成的多类样本，包含动物的毛发、羽毛和物体表面纹理。](/dip/fig7-samples-256.png)

<p class="note-caption">图 7 · ImageNet-256 定性样本使用 CFG 4.0。可放大比较局部纹理和整图结构。<a href="https://openaccess.thecvf.com/content/CVPR2026/papers/Chen_DiP_Taming_Diffusion_Models_in_Pixel_Space_CVPR_2026_paper.pdf#page=6">论文原图，p. 6</a></p>

### 3.3 ImageNet-512 · 保持全局网格大小

<p class="note-caption">表 3 · 完整 512 主表。重点看最后一行的 XL/32 和潜空间 SiT-XL 的 sFID。<a href="https://openaccess.thecvf.com/content/CVPR2026/papers/Chen_DiP_Taming_Diffusion_Models_in_Pixel_Space_CVPR_2026_paper.pdf#page=7">论文原表，p. 7</a></p>

![表 3。DiP-XL/32 与潜空间和像素基线比较，报告 FID 2.31、sFID 4.48、Recall 0.58。](/dip/table3-imagenet-512.png)

512 的 DiP-XL/32 仍以 $16\times16$ 的 patch 网格建模全局布局。表中报 631M、FID **2.31**、sFID 4.48、Precision 0.84、Recall 0.58、IS 291.68。FID 优于潜空间 FlowDCN-XL（2.44）和像素模型 VDM++（2.65）。SiT-XL 的 sFID 为 4.18，Precision 最高值 0.84 有多行并列。表 3 未列 epochs、NFE、延迟，也未交代从 256 权重切换到 512 的训练日程。 [表 3][p7] · [论文 §4.4][p8]

![图 9。DiP 在 ImageNet-512 生成的类别样本，提供更大图幅下的细节示例。](/dip/fig9-samples-512.png)

<p class="note-caption">图 9 · ImageNet-512 定性样本使用 CFG 4.0。<a href="https://openaccess.thecvf.com/content/CVPR2026/papers/Chen_DiP_Taming_Diffusion_Models_in_Pixel_Space_CVPR_2026_paper.pdf#page=8">论文原图，p. 8</a></p>

附录 F 进一步展示同一类别的多张样本，256 和 512 均用 CFG 4.0。论文在 ImageNet 类别条件任务上验证方法，结尾将文生图和文生视频列为后续方向。 [补充材料 §F][s9] · [论文 §5][p8]

## 4. 消融实验

### 4.1 加局部头还是扩大 DiT

<p class="note-caption">表 2 · 完整 ImageNet-256 架构对照。上半段改变纯 DiT 的深宽，下半段比较不同 PDH。加粗来自原表，sFID 最小值以数字为准。<a href="https://openaccess.thecvf.com/content/CVPR2026/papers/Chen_DiP_Taming_Diffusion_Models_in_Pixel_Space_CVPR_2026_paper.pdf#page=7">论文原表，p. 7</a></p>

![表 2。纯 DiT 扩大深宽，以及标准 MLP、块内注意力、坐标 MLP、卷积 U-Net 的质量和开销。](/dip/table2-architecture.png)

[放大表 2](/dip/table2-architecture.png)

- **主干扩大。** 26 层、1152 维基线为 5.28 FID、629M、0.88 s、$84\times8$ GPU 小时。只把深度升到 32 层，FID 4.91，体量 772M。固定 26 层加宽到 1280、1536，FID 分别为 4.28、2.83。1536 维需要 1.1B、1.49 s 和 $149\times8$ GPU 小时。 [表 2][p7]
- **更换局部头。** 标准 MLP 得 6.92 FID，劣于无头基线。块内注意力得 2.98，正文称实际显存约为卷积头的两倍，表中未列显存数值。坐标 MLP 得 2.20，sFID 4.49、IS 284.6 都优于卷积头，代价为 700M 和 $123\times8$ GPU 小时。卷积 U-Net 得最低 FID **2.16**、Recall 0.61，开销 631M、0.92 s、$92\times8$ GPU 小时。与无头基线相比，约 0.3% 的总参数增量带来了更大的 FID 收益，超过表里更深或更宽的纯 DiT。这是该组结构和配置下的比较。 [表 2][p7] · [论文 §4.3][p8]

### 4.2 单图重建与特征分布

![图 3。用一张猫图过拟合。上下分别为纯 DiT 和 DiP，显示初始到 100k 步的重建。](/dip/fig3-overfit.png)

<p class="note-caption">图 3 · 看 20k 步是否出现轮廓，再在 60k 和 100k 步比较胡须、眼睛轮廓和毛发。右侧是训练用的原图。<a href="https://openaccess.thecvf.com/content/CVPR2026/papers/Chen_DiP_Taming_Diffusion_Models_in_Pixel_Space_CVPR_2026_paper.pdf#page=3">论文原图，p. 3</a></p>

单张图的过拟合试验显示，带 PDH 的模型在 20k 步已有轮廓，60k、100k 步可见更多细纹理。纯 DiT 后期能恢复布局和色调，但细节较软。图 4 从 ImageNet 验证集的 10 类中各随机取 100 张图做 t-SNE，DiP 的类内簇在图上更紧。同图过拟合和二维嵌入都是诊断性可视化，论文未给对应的重建误差或可分性统计量。 [论文 §3.2][p3]

![图 4。纯 DiT 和 DiP 在 10 类 ImageNet 验证样本上的 t-SNE 散点图，颜色区分类别。](/dip/fig4-features.png)

<p class="note-caption">图 4 · 对照同色点在各自二维投影里的聚集程度。<a href="https://openaccess.thecvf.com/content/CVPR2026/papers/Chen_DiP_Taming_Diffusion_Models_in_Pixel_Space_CVPR_2026_paper.pdf#page=3">论文原图，p. 3</a></p>

### 4.3 PDH 放在哪里

![图 8。后置、中间和混合三种位置的 t-SNE 特征与 FID 分别为 2.16、2.24、3.53。](/dip/fig8-placement-results.png)

<p class="note-caption">图 8 · FID 印在每个散点子图内，三种结构位置对应图 5 的 (a)–(c)。<a href="https://openaccess.thecvf.com/content/CVPR2026/papers/Chen_DiP_Taming_Diffusion_Models_in_Pixel_Space_CVPR_2026_paper.pdf#page=7">论文原图，p. 7</a></p>

三种放置的 FID 均低于 DiT-only 的 5.28。后置 2.16，中间 2.24，混合 3.53。正文据 t-SNE 观察混合方案聚类较差，并猜测重复注入可能打扰原主干表征。实验未单独操纵注入强度验证原因，也未给三种位置各自的训练和延迟成本或跨种子方差。后置头既有最低观测 FID，也使主干内部保持简单。 [论文 §3.4][p5] · [图 8][p7] · [论文 §4.3][p8]

### 4.4 PDH 的宽深和全局 patch 尺寸

![图 10。左为 PDH 深度和宽度与 FID 的柱状图，右为两种分辨率下面向 patch 尺寸的 FID 和训练成本曲线。](/dip/fig10-ablation.png)

<p class="note-caption">图 10 · 左边橙柱是上下采样级数，紫柱是基础通道数。右边实线读左轴 FID-50k，虚线读右轴 GPU 小时，红方块按图例是 ImageNet-256 的 DiT-only。<a href="https://openaccess.thecvf.com/content/CVPR2026/papers/Chen_DiP_Taming_Diffusion_Models_in_Pixel_Space_CVPR_2026_paper.pdf#page=8">论文原图，p. 8</a></p>

[放大图 10](/dip/fig10-ablation.png)

图 10(a) 把 PDH 深度改为 2、3、4 级，FID 依次 2.21、2.17、2.16，收益递减。基础宽度改为 32、64、128，FID 为 2.33、2.16、2.18，继续加宽没有改善这一组结果。差别较小，原图没有误差条。 [图 10(a)][p8]

图 10(b) 的 patch 依次取 32、16、8。256 的 FID 为 **89.25、67.70、30.48**，训练代价为 $0.36\times8$、$5.75\times8$、$92\times8$ GPU 小时。512 的 FID 为 **110.82、74.89、32.55**，训练代价为 $5.75\times8$、$92\times8$、$1472\times8$ GPU 小时。小 patch 在此图上更贵但 FID 更低。图中红色基线只有 256 标签，点在 patch 16、FID 131.00。正文提到在 512 下对比使用更小 patch 的纯 DiT，图中没有单列这条 512 基线。图 10(b) 的 FID 与表 1、表 3 相差很大，原文未给出足以对齐训练预算和引导设置的逐点口径。 [图 10(b)、论文 §4.4][p8]

### 4.5 PDH 看当前块还是整图

![补充材料图 1。左侧让局部头读取原始带噪块，右侧把像素输入扩展到整张图。](/dip/supp-fig1-inputs.png)

<p class="note-caption">补充材料图 1 · 沿两条进入 PDH 的像素线，区分局部块输入和整图输入。<a href="https://openaccess.thecvf.com/content/CVPR2026/supplemental/Chen_DiP_Taming_Diffusion_CVPR_2026_supplemental.pdf#page=8">补充材料原图，p. 8</a></p>

![补充材料图 2。左为真实分叉分布，中为块输入拟合结果，右为整图输入拟合结果。](/dip/supp-fig2-toy.png)

<p class="note-caption">补充材料图 2 · 比较黑灰色拟合点在橙色分叉末端附近的散布。整图输入在枝条之间更分散。<a href="https://openaccess.thecvf.com/content/CVPR2026/supplemental/Chen_DiP_Taming_Diffusion_CVPR_2026_supplemental.pdf#page=8">补充材料原图，p. 8</a></p>

附录 D 用玩具流形试验对照输入范围。块级输入更贴近细枝，整图输入更易过度平滑。它提供局部头容量应该用在哪里的直观证据。原文未报告 ImageNet 上等容量整图头与块级头的 FID 或成本。 [补充材料 §D][s7] · [补充材料图 1–2][s8]

[cvf]: https://openaccess.thecvf.com/content/CVPR2026/html/Chen_DiP_Taming_Diffusion_Models_in_Pixel_Space_CVPR_2026_paper.html
[paper]: https://openaccess.thecvf.com/content/CVPR2026/papers/Chen_DiP_Taming_Diffusion_Models_in_Pixel_Space_CVPR_2026_paper.pdf
[p1]: https://openaccess.thecvf.com/content/CVPR2026/papers/Chen_DiP_Taming_Diffusion_Models_in_Pixel_Space_CVPR_2026_paper.pdf#page=1
[p2]: https://openaccess.thecvf.com/content/CVPR2026/papers/Chen_DiP_Taming_Diffusion_Models_in_Pixel_Space_CVPR_2026_paper.pdf#page=2
[p3]: https://openaccess.thecvf.com/content/CVPR2026/papers/Chen_DiP_Taming_Diffusion_Models_in_Pixel_Space_CVPR_2026_paper.pdf#page=3
[p4]: https://openaccess.thecvf.com/content/CVPR2026/papers/Chen_DiP_Taming_Diffusion_Models_in_Pixel_Space_CVPR_2026_paper.pdf#page=4
[p5]: https://openaccess.thecvf.com/content/CVPR2026/papers/Chen_DiP_Taming_Diffusion_Models_in_Pixel_Space_CVPR_2026_paper.pdf#page=5
[p6]: https://openaccess.thecvf.com/content/CVPR2026/papers/Chen_DiP_Taming_Diffusion_Models_in_Pixel_Space_CVPR_2026_paper.pdf#page=6
[p7]: https://openaccess.thecvf.com/content/CVPR2026/papers/Chen_DiP_Taming_Diffusion_Models_in_Pixel_Space_CVPR_2026_paper.pdf#page=7
[p8]: https://openaccess.thecvf.com/content/CVPR2026/papers/Chen_DiP_Taming_Diffusion_Models_in_Pixel_Space_CVPR_2026_paper.pdf#page=8
[supp]: https://openaccess.thecvf.com/content/CVPR2026/supplemental/Chen_DiP_Taming_Diffusion_CVPR_2026_supplemental.pdf
[s1]: https://openaccess.thecvf.com/content/CVPR2026/supplemental/Chen_DiP_Taming_Diffusion_CVPR_2026_supplemental.pdf#page=1
[s2]: https://openaccess.thecvf.com/content/CVPR2026/supplemental/Chen_DiP_Taming_Diffusion_CVPR_2026_supplemental.pdf#page=2
[s3]: https://openaccess.thecvf.com/content/CVPR2026/supplemental/Chen_DiP_Taming_Diffusion_CVPR_2026_supplemental.pdf#page=3
[s4]: https://openaccess.thecvf.com/content/CVPR2026/supplemental/Chen_DiP_Taming_Diffusion_CVPR_2026_supplemental.pdf#page=4
[s5]: https://openaccess.thecvf.com/content/CVPR2026/supplemental/Chen_DiP_Taming_Diffusion_CVPR_2026_supplemental.pdf#page=5
[s6]: https://openaccess.thecvf.com/content/CVPR2026/supplemental/Chen_DiP_Taming_Diffusion_CVPR_2026_supplemental.pdf#page=6
[s7]: https://openaccess.thecvf.com/content/CVPR2026/supplemental/Chen_DiP_Taming_Diffusion_CVPR_2026_supplemental.pdf#page=7
[s8]: https://openaccess.thecvf.com/content/CVPR2026/supplemental/Chen_DiP_Taming_Diffusion_CVPR_2026_supplemental.pdf#page=8
[s9]: https://openaccess.thecvf.com/content/CVPR2026/supplemental/Chen_DiP_Taming_Diffusion_CVPR_2026_supplemental.pdf#page=9
[arxiv]: https://arxiv.org/abs/2511.18822v3
[repo]: https://github.com/NJU-PCALab/DiP/tree/949294f290f2380a7767649f343679e24dab4410
[configs]: https://github.com/NJU-PCALab/DiP/tree/949294f290f2380a7767649f343679e24dab4410/configs_c2i
[readme]: https://github.com/NJU-PCALab/DiP/blob/949294f290f2380a7767649f343679e24dab4410/README.md#L18-L27
[blocks]: https://github.com/NJU-PCALab/DiP/blob/949294f290f2380a7767649f343679e24dab4410/src/models/transformer/dip.py#L174-L209
[init]: https://github.com/NJU-PCALab/DiP/blob/949294f290f2380a7767649f343679e24dab4410/src/models/transformer/dip.py#L333-L355
[forward]: https://github.com/NJU-PCALab/DiP/blob/949294f290f2380a7767649f343679e24dab4410/src/models/transformer/dip.py#L380-L409
[decoder]: https://github.com/NJU-PCALab/DiP/blob/949294f290f2380a7767649f343679e24dab4410/src/models/transformer/dip.py#L212-L310
[pixel]: https://github.com/NJU-PCALab/DiP/blob/949294f290f2380a7767649f343679e24dab4410/src/models/autoencoder/pixel.py#L4-L12
[xl-model]: https://github.com/NJU-PCALab/DiP/blob/949294f290f2380a7767649f343679e24dab4410/configs_c2i/dip_xl.yaml#L40-L60
[xl-train]: https://github.com/NJU-PCALab/DiP/blob/949294f290f2380a7767649f343679e24dab4410/configs_c2i/dip_xl.yaml#L61-L73
[xl-sample]: https://github.com/NJU-PCALab/DiP/blob/949294f290f2380a7767649f343679e24dab4410/configs_c2i/dip_xl.yaml#L74-L93
[xl-data]: https://github.com/NJU-PCALab/DiP/blob/949294f290f2380a7767649f343679e24dab4410/configs_c2i/dip_xl.yaml#L94-L121
[schedule]: https://github.com/NJU-PCALab/DiP/blob/949294f290f2380a7767649f343679e24dab4410/src/diffusion/flow_matching/scheduling.py#L6-L14
[repa-fm]: https://github.com/NJU-PCALab/DiP/blob/949294f290f2380a7767649f343679e24dab4410/src/diffusion/flow_matching/training_repa.py#L65-L80
[repa-init]: https://github.com/NJU-PCALab/DiP/blob/949294f290f2380a7767649f343679e24dab4410/src/diffusion/flow_matching/training_repa.py#L29-L63
[repa-loss]: https://github.com/NJU-PCALab/DiP/blob/949294f290f2380a7767649f343679e24dab4410/src/diffusion/flow_matching/training_repa.py#L82-L112
[null]: https://github.com/NJU-PCALab/DiP/blob/949294f290f2380a7767649f343679e24dab4410/src/diffusion/base/training.py#L7-L28
[encoder]: https://github.com/NJU-PCALab/DiP/blob/949294f290f2380a7767649f343679e24dab4410/src/models/encoder.py#L18-L43
[optim]: https://github.com/NJU-PCALab/DiP/blob/949294f290f2380a7767649f343679e24dab4410/src/lightning_model.py#L71-L81
[euler]: https://github.com/NJU-PCALab/DiP/blob/949294f290f2380a7767649f343679e24dab4410/src/diffusion/flow_matching/sampling.py#L52-L106
[guidance]: https://github.com/NJU-PCALab/DiP/blob/949294f290f2380a7767649f343679e24dab4410/src/diffusion/base/guidance.py#L3-L6
[dataset]: https://github.com/NJU-PCALab/DiP/blob/949294f290f2380a7767649f343679e24dab4410/src/data/dataset/imagenet.py#L66-L93
