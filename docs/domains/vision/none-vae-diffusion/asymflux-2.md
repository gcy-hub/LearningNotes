---
type: paper
tags: ['Diffusion', 'DiT', 'Flow Matching', 'Fine-tuning', 'T2I']
status: reading
summary: 'We present Asymmetric Flow Modeling (AsymFlow), a rank-asymmetric velocity parameterization that restricts noise prediction to a low-rank subspace while keeping data prediction full-dimensional.'
models: ['AsymFlow', 'AsymFLUX.2 klein']
---

# Asymmetric Flow Models

> **参考来源** · Hansheng Chen、Jan Ackermann、Minseo Kim、Gordon Wetzstein、Leonidas Guibas，Stanford University。NeurIPS 2026。[arXiv:2605.12964v3][arxiv]（2026-10-29） · [论文 PDF][paper] · [官方项目页](https://hanshengchen.com/asymflow) · [官方代码 LakonLab `2ee2b33`][code]。本地 LaTeX 对应 [arXiv v2](https://arxiv.org/abs/2605.12964v2)，正文、编号和图表按 v3。
>
> **精读进度**
>
> - 🔄 §1 引言 · 任务、动机和贡献
> - 🔄 §2 方法 · 数据流、公式与官方实现
> - 🔄 §3 对比实验
> - 🔄 §4 消融实验

::: tip 发表信息
- **预印本首发**　2026 年 5 月 13 日（[arXiv v1](https://arxiv.org/abs/2605.12964v1)）
- **会议录用**　NeurIPS 2026 Poster（[官方会议议程](https://neurips.cc/virtual/2026/poster/156075)）

**BibTeX**

```bibtex
@inproceedings{chen2026asymmetric,
    author    = {Chen, Hansheng and Ackermann, Jan and Kim, Minseo and Wetzstein, Gordon and Guibas, Leonidas},
    title     = {Asymmetric Flow Models},
    booktitle = {Neural Information Processing Systems},
    year      = {2026},
    url       = {https://neurips.cc/virtual/2026/poster/156075}
}
```
:::

## 1. 引言 · 任务、动机和贡献

**AsymFlow 是像素空间生成的速度参数化。** 论文用它从头训练 ImageNet 类别条件模型，也用它把预训练的 FLUX.2 klein Base 9B 改成直接在像素上去噪的文生图模型 AsymFLUX.2 klein。

![图 1。AsymFLUX.2 klein 的文生图样例展示多种视觉风格及局部纹理。](/asymflux-2/fig1-teaser.png)

<p class="note-caption">图 1 · AsymFLUX.2 klein 的原论文 teaser，观察不同风格下的细节。该图展示生成样例，受控比较见图 8 和表 3。</p>

[论文原图，p. 1][p1]

潜空间 flow 将一块图像压成较窄的向量，在生成阶段省下计算，最后的图像细节则由固定解码器补出。换到像素空间后，一个 patch 里可能有数百个独立噪声值。直接预测速度需要网络一路携带这部分噪声信息。JiT 这类直接预测干净图像的方法省去了噪声回归，但在采样末端，把预测换算回速度时要除以很小的噪声量，误差容易被放大。 [论文 §1、§3][p2]

作者让同一个网络输出承担两种任务。<mark class="hl-key">噪声只在少数方向上预测，干净数据仍保留全部维度。</mark> 有了网络输出和当前带噪图像，就能解析恢复完整速度，交给原有的 flow matching 目标和采样器。对预训练 latent 模型，作者再用对应的 latent token 和像素 patch 选出这些方向，把现成模型的输入、输出投影接到像素上。初始化能继承原模型的构图和语义，微调再补上线性映射难以还原的细节。

ImageNet-256 上，同一 JiT-H/16 主干的 AsymFlow 达到 1.76 FID，加入 REPA 后为 1.57。文生图模型的 HPSv3、DPG-Bench、GenEval 都超过 FLUX.2 klein Base。受控微调中则呈现取舍，像素版提升了偏好分数，latent 版仍有更好的分布距离和 VQAScore。 [论文表 1–4][p7]

## 2. 方法 · 数据流、公式与官方实现

![图 2。左边比较完整速度和非对称速度的目标，右边演示把网络输出投到低秩子空间及其补空间并恢复每部分速度。](/asymflux-2/fig2-parameterization-recovery.png)

<p class="note-caption">图 2 · 论文没有独立的端到端 Pipeline 图。右半是最直接的计算图，跟着带噪 patch 和网络输出的两条支路读。左半展示目标里哪些噪声被保留。</p>

[论文原图，p. 4][p4]

生成一张图时，采样器从全维高斯噪声开始。每一步把当前带噪图 $\mathbf x_t$ 按 patch 送入主干，同时给定时间和条件。主干输出同样全维的非对称预测 $\hat{\mathbf u}_{\mathrm A}$。图 2 右边一路从预测直接取出子空间中的速度，另一路用当前带噪 patch 和预测的干净数据补回正交方向上的速度。两路相加，拼回图像网格，供采样器推进到下一噪声水平。训练走同一条恢复路径，把预测速度与样本真实速度计算平方误差。

对 **AsymFLUX.2 klein**，条件是文本编码，图像状态是归一化 Oklab 像素。以 $1024\times1024$ 为例，$16\times16$ patch 给出 `64×64` 个图像 token，每个向量有 768 个像素分量。128 维是每个 patch 的投影秩，token 网格保持与原 FLUX.2 对齐。输入在进主干前缩放，时间也重标定。输出头给出 768 维校准后的非对称预测，恢复为全图速度。UniPC 逐步推进，最终 Oklab 图转回 RGB。训练额外用同一真实图像对应的 VAE latent 构造低秩参考分支，供减方差损失使用。 [论文 §5、附录 A–B][p5] · [官方前向输入][flux-input] · [官方前向输出][flux-output]

![图 9。AsymFLUX.2 klein 的采样中间步依次展示带噪输入、非对称预测、低秩噪声估计、干净图像估计和恢复的完整速度。](/asymflux-2/fig9-timesteps.png)

<p class="note-caption">图 9 · 从左至右噪声降低。逐列对照带噪输入、网络输出和恢复的速度。图中展示施加 CFG 前的有条件分支，速度相关行反号显示，且换回式 (3) 的未校准表示。</p>

[论文原图，p. 22][p22]

### 2.1 Flow matching 与非对称速度 · 式 (1)–(5)

令 $\mathbf x_0\in\mathbb R^D$ 是一个干净数据向量，$D$ 在这里对应每块的像素维数。$\boldsymbol\epsilon\sim\mathcal N(\mathbf 0,\mathbf I)$ 是同形状的标准高斯噪声。$t\in(0,1]$，线性日程取 $\alpha_t=1-t$ 和 $\sigma_t=t$，$\mathbf x_t=\alpha_t\mathbf x_0+\sigma_t\boldsymbol\epsilon$。高噪声端是 $t=1$。式 (1) 给出一组干净数据、噪声配对的速度，式 (2) 对采样的时间、数据和噪声做平均。平方损失下，给定 $\mathbf x_t,t$ 的最佳预测是样本速度的条件均值。生成从终端噪声反向求解由预测速度定义的 ODE。 [论文 §3][p3] · [官方加噪][gaussian-noise] · [官方 FM 目标][gaussian-loss]

$$
\mathbf u\coloneqq\frac{\mathbf x_t-\mathbf x_0}{\sigma_t}=\boldsymbol\epsilon-\mathbf x_0. \tag{1}
$$

$$
\mathcal L_{\mathrm{FM}}=\mathbb E_{t,\mathbf x_0,\boldsymbol\epsilon}\!\left[\lVert\mathbf u-\hat{\mathbf u}\rVert^2\right]. \tag{2}
$$

$\mathbf A\in\mathbb R^{D\times r}$ 的 $r$ 列是选定的正交单位基，$\mathbf P=\mathbf A\mathbf A^\mathsf{T}$ 把向量投影到它们张成的子空间，$\mathbf I-\mathbf P$ 取剩余方向。所有 patch 共用同一个 $\mathbf P$。式 (3) 只投影噪声项，保留全部干净像素。$G_\theta(\mathbf x_t,t)$ 预测 $\hat{\mathbf u}_{\mathrm A}$，最终仍用恢复后速度计算式 (2)。即使 $r$ 很小，模型看到的带噪输入依然含全维噪声。 [论文 §4][p4]

$$
\mathbf u_{\mathrm A}\coloneqq\mathbf P\boldsymbol\epsilon-\mathbf x_0. \tag{3}
$$

$$
\mathbf P\mathbf u_{\mathrm A}=\mathbf P\boldsymbol\epsilon-\mathbf P\mathbf x_0=\mathbf P\mathbf u,
\qquad
(\mathbf I-\mathbf P)\mathbf u_{\mathrm A}=-(\mathbf I-\mathbf P)\mathbf x_0. \tag{4}
$$

式 (4) 拆开同一个网络输出。第一项已是子空间中的速度。第二项只有干净像素在剩余方向上的分量，且带负号。式 (5) 把它与带噪输入相加，取正交部分并除以 $\sigma_t$，得到剩余方向的速度。第一个分支直接用速度，避开了这一步除法。实际计算用 $\hat{\mathbf u}_{\mathrm A}$ 代入，并可对分母取下限。官方 `orthogonal_decomposition` 对行向量连乘基矩阵和它的转置，再用原值减投影得到补空间，不需要显式存储 $D\times D$ 投影矩阵。 [论文 §4.2][p5] · [官方投影与速度恢复][common-recover]

$$
\mathbf u=\mathbf P\mathbf u_{\mathrm A}+(\mathbf I-\mathbf P)\frac{\mathbf x_t+\mathbf u_{\mathrm A}}{\sigma_t}. \tag{5}
$$

![图 3。随着 patch 投影秩增大，预测从全维的负干净数据，经过子空间速度与正交空间干净数据的组合，变成全维速度。](/asymflux-2/fig3-components.png)

<p class="note-caption">图 3 · 看两端。秩为零时完全预测干净数据（差一个负号），满秩时就是完整速度预测。中间秩在两个互补方向采用不同目标。</p>

[论文原图，p. 5][p5]

### 2.2 选哪些方向 · 附录 A.1，式 (8)–(10)

正交基保证 $\mathbf A^\mathsf T\boldsymbol\epsilon\sim\mathcal N(\mathbf 0,\mathbf I_r)$，所以全维标准高斯投到低维坐标后仍是标准高斯。从头训练时，把 $N$ 个归一化像素 patch 放进 $\mathbf X\in\mathbb R^{D\times N}$ 的列，做奇异值分解（SVD）。$\mathbf U,\mathbf V$ 是左右奇异向量，$\boldsymbol\Sigma$ 存奇异值。式 (8) 取前 $r$ 个左奇异向量，也就是样本变化最主要的方向。官方代码累加 Gram 矩阵再用 `eigh` 取最大的 $r$ 个特征向量。发布的 AsymJiT 实现还用这组基初始化第一层 patch bottleneck 的前 $r$ 个卷积输出通道，保留其余通道原有初始化。这是代码版的初始化细节。 [论文附录 A.1][p15] · [官方 PCA 累加][pca-gram] · [官方 PCA 取基][pca-eigh] · [官方 JiT 输入初始化][jit-init]

$$
\mathbf X=\mathbf U\boldsymbol\Sigma\mathbf V^\mathsf T,\qquad
\mathbf A=\mathbf U_r,\qquad \mathbf P=\mathbf A\mathbf A^\mathsf T. \tag{8}
$$

迁移时需要低维坐标和已有 latent 对应。对同一位置，把像素 patch 放进 $\mathbf X$，把其 VAE latent token 放进 $\mathbf Z\in\mathbb R^{d\times N}$。每个 latent token 有 $d$ 个分量。式 (9) 用 Frobenius 范数把全部配对的平方误差加起来，并要求 $\mathbf A$ 列正交。它也可以理解为最大化 $\operatorname{Tr}(\mathbf A^\mathsf T\mathbf X\mathbf Z^\mathsf T)$，即使抬升后的 latent 与成对像素内积尽量大。式 (10) 对交叉统计 $\mathbf X\mathbf Z^\mathsf T$ 做紧致 SVD，$\mathbf U\mathbf V^\mathsf T$ 给出从 latent 到像素的正交列基。官方脚本用行 token 累积方向相反的 $\mathbf Z\mathbf X^\mathsf T$，因此取 SVD 因子时顺序与论文转置对应。 [论文附录 A.1][p15] · [官方配对和归一化][pro-pairs] · [官方交叉统计及分解][pro-svd]

$$
\mathbf A^\star=\mathop{\arg\min}_{\mathbf A\in\mathbb R^{D\times d},\ \mathbf A^\mathsf T\mathbf A=\mathbf I_d}
\lVert\mathbf X-\mathbf A\mathbf Z\rVert_{\mathrm F}^2. \tag{9}
$$

$$
\mathbf X\mathbf Z^\mathsf T=\mathbf U\boldsymbol\Sigma\mathbf V^\mathsf T,
\qquad \mathbf A^\star=\mathbf U\mathbf V^\mathsf T,
\qquad \mathbf P=\mathbf A^\star(\mathbf A^\star)^\mathsf T. \tag{10}
$$

### 2.3 把 latent 流接到像素上 · 式 (6)

先看未校准的情形。$\mathbf z_0$ 是原模型的干净 latent token，$\mathbf x_0^{\mathrm L}=\mathbf A\mathbf z_0$ 是线性抬升的低秩像素。$\mathbf x_t^{\mathrm L}$ 是对它加入**全维**像素噪声后的状态，$\mathbf u_\mathbf z$ 是配对 latent 的速度，$\mathbf u^{\mathrm L}$ 是低秩干净目标所对应的全维像素速度。输入端用 $\mathbf A^\mathsf T$ 投影后，得到原模型能处理的 $\mathbf z_t$。输出端先将 latent 速度抬升为 $\mathbf A\mathbf u_\mathbf z$，替代式 (5) 的非对称预测，再补上正交方向的速度。

$$
\text{input:}\quad\mathbf z_t=\mathbf A^\mathsf T\mathbf x_t^{\mathrm L},
\qquad\text{output:}\quad\mathbf u^{\mathrm L}=\mathbf P\mathbf A\mathbf u_\mathbf z
+(\mathbf I-\mathbf P)\frac{\mathbf x_t^{\mathrm L}+\mathbf A\mathbf u_\mathbf z}{\sigma_t}. \tag{6}
$$

<mark class="hl-trick">把 $\mathbf A^\mathsf T$ 乘进第一层权重，把 $\mathbf A$ 乘进输出层权重。</mark> 原先输入和输出是 128 维，现在接收和预测 768 维。中间的图文 Transformer 留在原 token 网格上。初始化时输出只含低秩方向，训练后输出头可预测完整的干净数据分量。附录 C.2 证明了成对噪声下的连续 ODE 轨迹关系。图 4 的低秩线性生成保留了对应的语义和结构，单靠初始化还会丢失局部颜色和纹理。 [论文 §5.1][p5] · [官方折叠输入输出权重][flux-init]

![图 4。成对样本比较 FLUX.2 klein 的 latent 解码图与线性抬升得到的低秩像素图。两组保留近似构图，局部颜色与细节不同。](/asymflux-2/fig4-initialization.png)

<p class="note-caption">图 4 · 比较对应位置的物体轮廓和布局，再看局部颜色与纹理。低秩像素一侧是微调前的初始化结果。</p>

[论文原图，p. 6][p6]

### 2.4 让信号量和时间对上 · 附录 A.2，式 (11)–(17)

Procrustes 给出方向，初始化还需要校准像素幅度。式 (11) 的 $s$ 是一个正标量，固定的投影基及其正交补保持原定义。式 (12) 用成对统计估计 $s$，匹配 $s\mathbf A\mathbf Z$ 与子空间内真实像素 $\mathbf P\mathbf X$ 的 Frobenius 范数。这里分子只统计子空间内的像素能量。 [论文附录 A.2][p15] · [官方尺度拟合][pro-scale]

$$
\mathbf x_0^{\mathrm L}=s\mathbf A\mathbf z_0,\quad \mathbf A^\mathsf T\mathbf A=\mathbf I_d,\quad \mathbf P=\mathbf A\mathbf A^\mathsf T. \tag{11}
$$

$$
s=\frac{\lVert\mathbf A^\mathsf T\mathbf X\rVert_{\mathrm F}}{\lVert\mathbf Z\rVert_{\mathrm F}}. \tag{12}
$$

像素时间 $t$ 下，投影低秩图得到的信号系数是 $s(1-t)$，噪声系数是 $t$。式 (13) 先选原 latent 模型的内部时间 $\tau$，使两侧信号与噪声的系数比一致。式 (14) 再用 $k$ 同时缩放输入两部分，让噪声幅度也匹配到 $\sigma_\tau$。式 (15) 说明用 $k\mathbf x_t^{\mathrm L}$ 投影能精确得到 $\mathbf z_\tau$，用真实带噪像素 $k\mathbf x_t$ 则有成对投影误差。$\boldsymbol\epsilon_\mathbf z$ 是像素噪声投出的 latent 噪声，$\alpha_\tau,\sigma_\tau$ 是 latent 时间对应的线性系数。采样器仍沿像素时间 $t$ 走。 [论文附录 A.2][p15] · [官方输入、时间校准][common-cal]

$$
\frac{1-\tau}{\tau}=\frac{s(1-t)}{t}\quad\Longrightarrow\quad\tau=\frac{t}{s(1-t)+t}. \tag{13}
$$

$$
k=\frac{\tau}{t}=\frac{1}{s(1-t)+t}. \tag{14}
$$

$$
\mathbf A^\mathsf T(k\mathbf x_t)\approx\mathbf A^\mathsf T(k\mathbf x_t^{\mathrm L})
=\alpha_\tau\mathbf z_0+\sigma_\tau\boldsymbol\epsilon_\mathbf z=\mathbf z_\tau. \tag{15}
$$

输出也要换回像素坐标。式 (16) 的校准目标将干净数据除以 $s$，低秩噪声项维持原幅度。式 (17) 在子空间内混合 $sk$ 倍预测和当前带噪投影的校正量，在补空间把预测中的干净数据乘 $s$ 后再恢复速度。使用网络预测 $G_\theta(k\mathbf x_t,kt)$ 代入。$s=k=1$ 时回到式 (5)。代码对恢复运算用 FP32，校准分支中两路除法都用加下限后的分母。ImageNet 的推理 clamp 消融对应未做尺度校准的公式里直接保留子空间速度的情形。 [论文附录 A.2][p16] · [官方校准与恢复][common-recover]

$$
\mathbf u_{\mathrm A}^{\mathrm{cal}}\coloneqq\mathbf P\boldsymbol\epsilon-\frac{\mathbf x_0}{s}. \tag{16}
$$

$$
\mathbf u=\underbrace{\mathbf P\!\left(sk\,\mathbf u_{\mathrm A}^{\mathrm{cal}}+(1-sk)\frac{\mathbf x_t}{\sigma_t}\right)}_{\text{低秩子空间}}
+\underbrace{(\mathbf I-\mathbf P)\!\left(\frac{\mathbf x_t+s\mathbf u_{\mathrm A}^{\mathrm{cal}}}{\sigma_t}\right)}_{\text{正交补空间}}. \tag{17}
$$

### 2.5 用成对低秩样本减方差 · 式 (7)、(18)

从同一张图得到全维像素 $\mathbf x_0$ 和线性抬升的 $\mathbf x_0^{\mathrm L}$，用相同的 $t$ 和全维噪声 $\boldsymbol\epsilon$ 分别加噪。待微调模型看 $\mathbf x_t$，冻结的初始化模型看 $\mathbf x_t^{\mathrm L}$。两个速度输出按式 (1) 换成干净图预测 $\hat{\mathbf x}_0$ 和 $\hat{\mathbf x}_0^{\mathrm L}$。这样每个训练样本有两个前向，只有全维分支反向更新。冻结模型提供的是同一位置的低秩预测误差，供全维模型从监督残差里去掉一部分共享波动。 [论文 §5.2][p6] · [官方配对加噪和两路前向][vr-forward] · [官方速度转干净图][gaussian-noise]

$$
\begin{aligned}
&\mathbb E_{t,\mathbf x_0,\boldsymbol\epsilon}\!\left[
\frac{\lVert\mathbf x_0-\hat{\mathbf x}_0-\lambda(\mathbf x_0^{\mathrm L}-\mathbb E[\mathbf x_0^{\mathrm L}\mid\mathbf x_t])\rVert^2}{\sigma_t^2}\right]\\
&\qquad\approx\mathbb E_{t,\mathbf x_0,\boldsymbol\epsilon}\!\left[
\frac{\lVert\mathbf x_0-\hat{\mathbf x}_0-\lambda(\mathbf x_0^{\mathrm L}-\hat{\mathbf x}_0^{\mathrm L})\rVert^2}{\sigma_t^2}\right]\eqqcolon\mathcal L_{\mathrm{VR}}.
\end{aligned}\tag{7}
$$

式 (7) 左边把低秩真实目标与其条件均值之差当作控制变量。右边使用冻结模型的预测近似该均值。$\lambda$ 决定减去多大比例的低秩残差。除以 $\sigma_t^2$ 把干净像素残差的平方换回速度尺度。固定或给定条件后为常数的系数、精确条件均值下的无偏性质见附录 C.3。实际训练使用样本级自适应系数与近似的参考预测。

对每个 patch，令 $\mathbf d^{\mathrm L}=\mathbf x_0^{\mathrm L}-\hat{\mathbf x}_0^{\mathrm L}$，$\mathbf d=\mathbf x_0-\operatorname{stopgrad}(\hat{\mathbf x}_0)$。式 (18) 将 $\mathbf d$ 投到 $\mathbf d^{\mathrm L}$ 的方向，用残差内积除以低秩残差的平方范数，得到让平方残差最小的系数。实际把它截断到 $[0,1]$。对预测停止梯度后，模型只通过损失中显式的预测项接收梯度。代码版按 patch **和颜色通道** 分别对空间位置求均值，等价于通道内计算该投影系数，并给分母加下限。论文式 (18) 写的是整块向量。 [论文附录 A.3][p16] · [官方拆 patch 形状][flux-patches] · [官方投影权重与 MSE][vr-weight]

$$
\lambda^\star=\mathop{\arg\min}_{\lambda}\lVert\mathbf d-\lambda\mathbf d^{\mathrm L}\rVert^2
=\frac{\langle\mathbf d,\mathbf d^{\mathrm L}\rangle}{\lVert\mathbf d^{\mathrm L}\rVert^2}. \tag{18}
$$

### 2.6 低噪声阶段改用感知纠正 · 附录 A.4，式 (19)–(22)

高噪声时，全维和低秩输入主要由同一份噪声决定。噪声越小，低秩干净目标和真实像素的差异越可能让冻结模型看到不同的子空间成分，减方差的近似误差会随之显现。作者在低噪声处减弱这一项，改用 LPIPS 比较模型预测与真实图的感知特征。 [论文附录 A.4、C.3][p16]

$$
\mathcal L_{\mathrm{VR}}=\mathbb E_{t,\mathbf x_0,\boldsymbol\epsilon}\!\left[
\frac{\lVert\mathbf x_0-\hat{\mathbf x}_0-(1-\omega_t)\lambda(\mathbf x_0^{\mathrm L}-\hat{\mathbf x}_0^{\mathrm L})\rVert^2}{\sigma_t^2}\right]. \tag{19}
$$

$$
\mathcal L_{\mathrm P}=\mathbb E_{t,\mathbf x_0,\boldsymbol\epsilon}\!\left[
\frac{\omega_t\lambda}{\sigma_t^2}\operatorname{LPIPS}(\hat{\mathbf x}_0,\mathbf x_0)\right]. \tag{20}
$$

式 (19) 乘 $1-\omega_t$ 的是减方差残差，主预测误差始终留在 MSE 中。式 (20) 用 $\omega_t$ 开启感知项，并沿用 $\lambda$ 作局部门控。代码将两张干净图由 Oklab 转回 RGB，使用空间 LPIPS，并把各色彩通道的 $\lambda$ 取均方根后展开为像素门控图。 [官方 MSE 与 LPIPS 路径][vr-weight] · [官方感知门控][vr-lpips]

$$
\omega_t=\frac{\alpha_t^2}{\alpha_t^2+(\kappa\sigma_t)^2}. \tag{21}
$$

$$
\mathcal L=\mathcal L_{\mathrm{VR}}+\omega_{\mathrm P}\mathcal L_{\mathrm P}. \tag{22}
$$

式 (21) 的 $\kappa=0.3$ 控制低噪声和高噪声间的过渡。信号强时 $\omega_t$ 接近 1，纯噪声时为 0。式 (22) 用 $\omega_{\mathrm P}=0.2$ 设置感知项相对权重。代码配置中的有效 MSE 权重为 5，LPIPS 为 1，相对权重同为 0.2。发布没有对应的系统超参数扫描。 [官方时间权重][vr-ratio] · [官方训练配置][flux-loss-config]

### 2.7 附录 C · 投影、轨迹与控制变量的证明

**C.1 · 分解与恢复，式 (23)–(31)。** 式 (23) 列出正交投影的幂等性，以及两个投影相乘为零。式 (24) 重申两个目标，对非对称目标分别应用两种投影，就得到式 (25) 的速度和式 (26) 的负干净像素。此处 $\mathbf O$ 与 $\mathbf 0$ 分别表示零矩阵和零项。 [论文附录 C.1][p19]

$$
\mathbf A\in\mathbb R^{D\times r},\quad \mathbf A^\mathsf T\mathbf A=\mathbf I_r,\quad
\mathbf P=\mathbf A\mathbf A^\mathsf T,\quad \mathbf P^2=\mathbf P,\quad (\mathbf I-\mathbf P)\mathbf P=\mathbf 0. \tag{23}
$$

$$
\mathbf u\coloneqq\boldsymbol\epsilon-\mathbf x_0,\qquad \mathbf u_{\mathrm A}\coloneqq\mathbf P\boldsymbol\epsilon-\mathbf x_0. \tag{24}
$$

$$
\mathbf P\mathbf u_{\mathrm A}=\mathbf P(\mathbf P\boldsymbol\epsilon-\mathbf x_0)
=\mathbf P\boldsymbol\epsilon-\mathbf P\mathbf x_0=\mathbf P(\boldsymbol\epsilon-\mathbf x_0)=\mathbf P\mathbf u. \tag{25}
$$

$$
(\mathbf I-\mathbf P)\mathbf u_{\mathrm A}=(\mathbf I-\mathbf P)(\mathbf P\boldsymbol\epsilon-\mathbf x_0)=-(\mathbf I-\mathbf P)\mathbf x_0. \tag{26}
$$

恢复时，式 (27) 直接取低秩速度，式 (28) 翻转正交分量的符号得到干净数据，式 (29) 把它代入速度定义。式 (30) 相加两路，式 (31) 将 $\mathbf P$ 换成零矩阵或单位矩阵，得到参数化的两个端点。

$$
\mathbf P\mathbf u=\mathbf P\mathbf u_{\mathrm A}. \tag{27}
$$

$$
(\mathbf I-\mathbf P)\mathbf x_0=-(\mathbf I-\mathbf P)\mathbf u_{\mathrm A}. \tag{28}
$$

$$
(\mathbf I-\mathbf P)\mathbf u=(\mathbf I-\mathbf P)\frac{\mathbf x_t-\mathbf x_0}{\sigma_t}
=(\mathbf I-\mathbf P)\frac{\mathbf x_t+\mathbf u_{\mathrm A}}{\sigma_t}. \tag{29}
$$

$$
\mathbf u=\mathbf P\mathbf u_{\mathrm A}+(\mathbf I-\mathbf P)\frac{\mathbf x_t+\mathbf u_{\mathrm A}}{\sigma_t}. \tag{30}
$$

$$
r=0\ \Longrightarrow\ \mathbf P=\mathbf O,\ \mathbf u_{\mathrm A}=-\mathbf x_0,
\qquad r=D\ \Longrightarrow\ \mathbf P=\mathbf I,\ \mathbf u_{\mathrm A}=\boldsymbol\epsilon-\mathbf x_0=\mathbf u. \tag{31}
$$

**C.2 · 初始化的 latent–pixel 耦合，式 (32)–(48)。** 原文用未校准版本写证明。式 (32) 固定抬升坐标和成对噪声。式 (33) 在像素端加全维噪声，式 (34) 左乘 $\mathbf A^\mathsf T$，正交性留下原 latent 信号和标准高斯 latent 噪声。式 (35) 抬升的 latent 速度恰好是低秩干净目标的 AsymFlow 目标。式 (36) 套用恢复规则，式 (37) 利用初始化输出全在 $\mathrm{Im}(\mathbf P)$ 中，把正交速度化为带噪像素正交分量除以时间。训练后预测允许有非零的正交分量，使用通用恢复式。 [论文附录 C.2][p20]

$$
\mathbf A\in\mathbb R^{D\times d},\quad \mathbf A^\mathsf T\mathbf A=\mathbf I_d,\quad \mathbf P=\mathbf A\mathbf A^\mathsf T,\quad
\mathbf x_0^{\mathrm L}\coloneqq\mathbf A\mathbf z_0,\quad \boldsymbol\epsilon_\mathbf z\coloneqq\mathbf A^\mathsf T\boldsymbol\epsilon. \tag{32}
$$

$$
\mathbf x_t^{\mathrm L}\coloneqq\alpha_t\mathbf x_0^{\mathrm L}+\sigma_t\boldsymbol\epsilon=\alpha_t\mathbf A\mathbf z_0+\sigma_t\boldsymbol\epsilon. \tag{33}
$$

$$
\mathbf A^\mathsf T\mathbf x_t^{\mathrm L}=\alpha_t\mathbf A^\mathsf T\mathbf A\mathbf z_0+\sigma_t\mathbf A^\mathsf T\boldsymbol\epsilon
=\alpha_t\mathbf z_0+\sigma_t\boldsymbol\epsilon_\mathbf z=\mathbf z_t. \tag{34}
$$

$$
\mathbf A\mathbf u_\mathbf z=\mathbf A(\boldsymbol\epsilon_\mathbf z-\mathbf z_0)
=\mathbf A\mathbf A^\mathsf T\boldsymbol\epsilon-\mathbf A\mathbf z_0=\mathbf P\boldsymbol\epsilon-\mathbf x_0^{\mathrm L}. \tag{35}
$$

$$
\mathbf u^{\mathrm L}=\mathbf P\mathbf A\mathbf u_\mathbf z+(\mathbf I-\mathbf P)\frac{\mathbf x_t^{\mathrm L}+\mathbf A\mathbf u_\mathbf z}{\sigma_t}. \tag{36}
$$

$$
\mathbf u^{\mathrm L}=\mathbf A\mathbf u_\mathbf z+\frac{(\mathbf I-\mathbf P)\mathbf x_t^{\mathrm L}}{\sigma_t}. \tag{37}
$$

式 (38) 和 (39) 分别从 latent 噪声和全维像素噪声反向求解，两个初值使用同一份像素噪声配对。$G_\phi$ 是原预训练 latent 速度网络。式 (40) 说整条像素轨迹都可写作 latent 轨迹抬升加正交噪声项，正交噪声随 $\sigma_t$ 衰减，在终点消失。

$$
\frac{\mathrm d\mathbf z_t}{\mathrm dt}=G_\phi(\mathbf z_t,t),\qquad \mathbf z_1=\boldsymbol\epsilon_\mathbf z. \tag{38}
$$

$$
\frac{\mathrm d\mathbf x_t^{\mathrm L}}{\mathrm dt}=\mathbf A G_\phi(\mathbf A^\mathsf T\mathbf x_t^{\mathrm L},t)
+\frac{(\mathbf I-\mathbf P)\mathbf x_t^{\mathrm L}}{\sigma_t},\qquad \mathbf x_1^{\mathrm L}=\boldsymbol\epsilon. \tag{39}
$$

$$
\mathbf x_t^{\mathrm L}=\mathbf A\mathbf z_t+\sigma_t(\mathbf I-\mathbf P)\boldsymbol\epsilon\qquad (t\in(0,1]). \tag{40}
$$

证明用 $\boldsymbol\epsilon^\perp\coloneqq(\mathbf I-\mathbf P)\boldsymbol\epsilon$ 表示初始正交噪声。式 (41) 将像素噪声拆成抬升的 latent 噪声和正交余量，式 (42) 对上两条轨迹的初值。式 (43) 先定义候选轨迹 $\tilde{\mathbf x}_t^{\mathrm L}$。式 (44) 投回 latent 得到 $\mathbf z_t$，式 (45) 取正交部分仅留下按 $\sigma_t$ 缩放的初始余量。 [论文附录 C.2][p21]

$$
\boldsymbol\epsilon=\mathbf P\boldsymbol\epsilon+(\mathbf I-\mathbf P)\boldsymbol\epsilon
=\mathbf A\mathbf A^\mathsf T\boldsymbol\epsilon+\boldsymbol\epsilon^\perp
=\mathbf A\boldsymbol\epsilon_\mathbf z+\boldsymbol\epsilon^\perp. \tag{41}
$$

$$
\mathbf x_1^{\mathrm L}=\mathbf A\mathbf z_1+\sigma_1\boldsymbol\epsilon^\perp. \tag{42}
$$

$$
\tilde{\mathbf x}_t^{\mathrm L}\coloneqq\mathbf A\mathbf z_t+\sigma_t\boldsymbol\epsilon^\perp. \tag{43}
$$

$$
\mathbf A^\mathsf T\tilde{\mathbf x}_t^{\mathrm L}=\mathbf A^\mathsf T\mathbf A\mathbf z_t+\sigma_t\mathbf A^\mathsf T\boldsymbol\epsilon^\perp=\mathbf z_t. \tag{44}
$$

$$
(\mathbf I-\mathbf P)\tilde{\mathbf x}_t^{\mathrm L}=\sigma_t\boldsymbol\epsilon^\perp. \tag{45}
$$

式 (46) 把候选轨迹代入像素速度场。式 (47) 直接对候选轨迹求导，由 $\sigma_t=t$ 得到同一速度。初值和微分方程相同，式 (48) 由解的唯一性给出轨迹等式。原文也指出共享时间网格的 Euler 步进保持该未校准关系。这里的终点是线性抬升的 $\mathbf A\mathbf z_0$，图 4 比较的另一侧使用原 VAE decoder。

$$
\mathbf A G_\phi(\mathbf A^\mathsf T\tilde{\mathbf x}_t^{\mathrm L},t)
+\frac{(\mathbf I-\mathbf P)\tilde{\mathbf x}_t^{\mathrm L}}{\sigma_t}
=\mathbf A G_\phi(\mathbf z_t,t)+\boldsymbol\epsilon^\perp. \tag{46}
$$

$$
\frac{\mathrm d\tilde{\mathbf x}_t^{\mathrm L}}{\mathrm dt}=\mathbf A\frac{\mathrm d\mathbf z_t}{\mathrm dt}+
\frac{\mathrm d\sigma_t}{\mathrm dt}\boldsymbol\epsilon^\perp=\mathbf A G_\phi(\mathbf z_t,t)+\boldsymbol\epsilon^\perp. \tag{47}
$$

$$
\mathbf x_t^{\mathrm L}=\tilde{\mathbf x}_t^{\mathrm L}=\mathbf A\mathbf z_t+\sigma_t(\mathbf I-\mathbf P)\boldsymbol\epsilon\qquad (t\in(0,1]). \tag{48}
$$

**C.3 · 控制变量与参考预测，式 (49)–(52)。** 式 (49) 从低秩目标里减去它在给定带噪图下的均值，所以这个残差在同一条件下均值为零。式 (50) 的系数能够移出条件期望时，修正前后有同一个条件均值，平方损失的最优回归目标相同。式 (18) 的系数随样本残差计算，停止梯度只阻断梯度路径，不能单独保证这一无偏条件。 [论文附录 C.3][p21]

$$
\mathbb E\!\left[\mathbf x_0^{\mathrm L}-\mathbb E[\mathbf x_0^{\mathrm L}\mid\mathbf x_t]\,\middle|\,\mathbf x_t\right]=\mathbf 0. \tag{49}
$$

$$
\mathbb E\!\left[\mathbf x_0-\lambda\big(\mathbf x_0^{\mathrm L}-\mathbb E[\mathbf x_0^{\mathrm L}\mid\mathbf x_t]\big)\,\middle|\,\mathbf x_t\right]
=\mathbb E[\mathbf x_0\mid\mathbf x_t]. \tag{50}
$$

式 (51) 先用低秩图和同一噪声构造参考输入，再用冻结模型估计其条件均值。未校准写法里，用 $\mathbf A^\mathsf T$ 把它投回 latent，抬升网络输出，并从输入的低秩部分减去按 $\sigma_t$ 缩放的速度。式 (52) 表明，若输入差仅在正交补空间，参考网络看到的低秩坐标相同。在 $t=1$ 两端使用同一噪声，天然满足这一条件。$t<1$ 时，VAE 的非线性使干净目标的差通常带有低秩分量，实际参考预测只是近似。 [论文附录 C.3][p21]

$$
\begin{aligned}
\mathbf x_t^{\mathrm L}&=\alpha_t\mathbf x_0^{\mathrm L}+\sigma_t\boldsymbol\epsilon,\\
\mathbb E[\mathbf x_0^{\mathrm L}\mid\mathbf x_t]&\approx\mathbb E[\mathbf x_0^{\mathrm L}\mid\mathbf x_t^{\mathrm L}]
\approx\hat{\mathbf x}_0^{\mathrm L}=\mathbf P\mathbf x_t^{\mathrm L}-\sigma_t\mathbf A G_\phi(\mathbf A^\mathsf T\mathbf x_t^{\mathrm L},t).
\end{aligned}\tag{51}
$$

$$
\mathbf x_t-\mathbf x_t^{\mathrm L}\in\mathrm{Im}(\mathbf I-\mathbf P)\ \Longrightarrow\ \mathbf A^\mathsf T\mathbf x_t=\mathbf A^\mathsf T\mathbf x_t^{\mathrm L}. \tag{52}
$$

### 2.8 公开采样实现

LakonLab 的 `PixelFlux2KleinPipeline` 从三通道的全尺寸噪声张量开始。正向和负向提示词各调用一次 Transformer，恢复的速度经过 APG 引导，再计算当前干净图估计。`clamp_denoised` 路径先将该估计转到 RGB 裁剪至有效范围，再转回 Oklab、重新换成速度，交给调度器。最后用 `OklabColorEncoder.decode` 转 RGB，推理路径的 `vae` 是颜色转换接口。训练中另有冻结的 FLUX.2 VAE 编码器 `vae_2`，为参考目标获取配对 latent。评测配置用 32 步 UniPC、引导强度 4.0，仓库的演示另有分辨率和步数设置。 [官方噪声张量][pipe-init] · [官方去噪循环与引导][pipe-step] · [官方输出颜色转换][pipe-out] · [官方 Oklab 变换][color-code] · [官方训练编码支路][data-encode] · [官方评测配置][flux-eval]

## 3. 对比实验

### 3.1 ImageNet-256 · 从头训练的类别条件生成

AsymFlow 与官方 JiT-H/16 checkpoint 共用 JiT-H/16 主干和训练设置，主要改变预测参数化。AsymFlow 用秩 8 的 patch PCA 子空间，JiT 对应 $r=0$。训练 600 epoch 约需 1,750 H100 GPU 小时。两者用 ADM 口径评估，按类别均衡采样，采用 50 步 Heun、BF16、注意力升精度，并分别按 FID 网格搜索 CFG 强度和启用区间，步长为 0.1 和 0.02。标准 AsymFlow 结果用 CFG 2.3，加入 REPA 的版本用 2.2，二者区间都是 $[0,0.88]$。发布的普通 AsymFlow 评测配置采样 50,000 张。 [论文 §6.1、附录 B.1][p7] · [评测规则][p17] · [官方评测配置][jit-eval]

<p class="note-caption">表 2 · ImageNet 256×256 像素生成。FID 比较生成图和真实图的特征分布，越低越好。星号表示 JiT 评测协议，按作者测试可比 ADM 低至多 0.08。原表见 v3 p. 7。</p>

![表 2 原表。比较 U-Net、U-ViT、带解码头 Transformer 和普通 Transformer 的预测目标、参数量、GFLOPs 和 FID。](/asymflux-2/table2.png)

[打开原表裁图](/asymflux-2/table2.png) · [PDF p. 7][p7]

同主干、同 ADM 口径的直接对照在表 1，最优 clamp 下 AsymFlow 1.76 对 JiT 1.90。表 2 的 1.57 来自 **AsymFlow + REPA**，把第 8 个 Transformer block 的输出用 REPA 对齐，权重 0.5。论文报 AsymFlow-H/16 为 953M 参数、364 GFLOPs，同表 PixelREPA-H/16 为 1.81*，层次化 PixelDiT-XL/16 为 1.61、311 GFLOPs。SiD2 UViT/1 的 FID 更低（1.38，1306 GFLOPs）。表 2 比较的是不同架构、不同配方的系统，REPA 增益应结合 AsymFlow 自身的 1.76 → 1.57 一起读。 [论文表 1–2][p7] · [官方 REPA 配置][jit-repa]

### 3.2 1024×1024 文生图 · 从 FLUX.2 klein Base 9B 迁移

微调数据是经过安全与审美过滤的 300 万张 LAION-Aesthetics 图像，调整到约 1MP、保留混合宽高比，由 Qwen2.5-VL 生成描述。训练更新 `x_embedder`、`proj_out`、`norm_out` 和 rank-256 LoRA，主干原权重冻结。LoRA 加在双流前馈层、时间嵌入和单流注意力输出等位置，dropout 0.05。论文正文提到初步实验中 LoRA 接近全量微调，未列独立对照结果。系统表使用 15K 次迭代的动态 EMA（$\gamma=7.0$），训练约 1,100 H100 GPU 小时。 [论文 §6.2、附录 B.2][p9] · [公开训练配置][flux-train]

<p class="note-caption">表 6 · 原文的文生图配置。留意训练分辨率、时间采样、微调参数和系统表对应的 15K 步。原表见 v3 p. 18。</p>

![表 6 原表。列出 Oklab、投影秩、LoRA、flow shift、优化器和 32 步 UniPC 推理设置。](/asymflux-2/table6.png)

[打开原表裁图](/asymflux-2/table6.png) · [PDF p. 18][p18]

训练时间先按 $\mathrm{LogitNormal}(0,1)$ 取样，再用 17.0 的 flow shift。8-bit Adam 的 batch size 为 256，betas 为 $(0.9,0.95)$，权重衰减为 0。`proj_out` 学习率为 $10^{-3}$，其余可训练参数为 $10^{-4}$。评测用 UniPC 32 步、APG 引导强度 4.0，每一步按 §2.8 裁剪重建 RGB。作者指出主干和 token 数相同，逐步开销与 latent 版相同，省去最终 VAE decoder 后总耗时略减，未提供逐项延迟实测表。 [论文附录 B.2][p18]

<p class="note-caption">表 4 · 1024×1024 文生图的系统级横向比较。三个指标越高越好。注意 FLUX.2 klein Base 是原始 latent 基座，同数据微调基线见表 3。原表见 v3 p. 9。</p>

![表 4 原表。包括 SDXL、PixArt-Σ、Hunyuan-DiT、FLUX.1 dev、Qwen-Image、FLUX.2 klein Base、PixelDiT-T2I 和 AsymFLUX.2 klein 的三项成绩。](/asymflux-2/table4.png)

[打开原表裁图](/asymflux-2/table4.png) · [PDF p. 9][p9]

HPSv3 是人类偏好代理分，兼顾真实感、风格和提示词遵循。DPG-Bench 看复杂描述里的实体、属性和关系，GenEval 看对象、数量、位置与组合是否命中。AsymFLUX.2 klein 的 **10.66 / 86.8 / 0.82** 高于原始 FLUX.2 klein Base 的 **9.50 / 85.2 / 0.80** 和 PixelDiT-T2I 的 **8.95 / 83.5 / 0.74**。Qwen-Image 仍在 DPG 与 GenEval 领先（87.8、0.86）。开源配置对 DPG 和 GenEval 各 prompt 采样 4 张。论文未列各系统的采样配方或绝对样本数，表 4 是系统级对比，数据和微调预算的控制见表 3。 [论文 §6.2][p9] · [官方评测数据配置][flux-eval-data]

![图 7。相同提示词下比较 Qwen-Image、FLUX.2 klein Base、PixelDiT-T2I 与 AsymFLUX.2 klein。](/asymflux-2/fig7-t2i.png)

<p class="note-caption">图 7 · 按列读同一提示词，留意人像、植物和物体表面的局部纹理。最底行为 AsymFLUX.2 klein。</p>

[打开原图](/asymflux-2/fig7-t2i.png) · [PDF p. 8][p8]

![图 10。附录图像组 A，按列显示 AsymFLUX.2 klein、PixelDiT-T2I、FLUX.2 klein Base 和 Qwen-Image 的生成结果。](/asymflux-2/fig10-more-t2i-a.png)

<p class="note-caption">图 10 · 附录对照 A。同一行对应同一提示词，每列为一个模型。</p>

[打开原图](/asymflux-2/fig10-more-t2i-a.png) · [PDF p. 23][p23]

![图 11。附录图像组 B，对同一组提示词展示四个文生图系统的更多结果。](/asymflux-2/fig11-more-t2i-b.png)

<p class="note-caption">图 11 · 附录对照 B。结合原 prompt 看场景布局，再比较纹理和风格。</p>

[打开原图](/asymflux-2/fig11-more-t2i-b.png) · [PDF p. 24][p24]

## 4. 消融实验

### 4.1 ImageNet · 秩、子空间、收敛和分母下限

![图 5。横轴为 patch 投影秩，纵轴为 guided FID。PCA 曲线在秩 8 最低，另有秩 8 的随机子空间结果。](/asymflux-2/fig5-rank-pca.png)

<p class="note-caption">图 5 · 训练 160 epoch 后的 guided FID。比较 PCA 曲线最低点，以及相同秩的随机子空间散点。</p>

[论文原图，p. 7][p7]

在 JiT-H/16 上，$r=0,2,4,8,16,32$ 的 PCA FID 依次为 **2.68、2.41、2.37、2.34、2.35、2.36**。相同 $r=8$ 改用随机子空间，FID 为 **2.63**，接近 JiT 的 2.68。可见数据相关的方向选择影响结果，最佳秩附近差距很小。v3 正文另报 JiT-B/16（133M）训练 160 epoch 的秩 4、8、16，FID 分别为 4.81、4.78、4.80，未另设原表。证据覆盖这两个 ImageNet 主干及测试范围。文生图的 $r=128$ 由原模型的 latent 维数决定。 [论文 §6.1][p7]

<p class="note-caption">表 5 · 图 5 的每个点单独以 FID 选 CFG 强度。引导区间均为 [0, 0.82]。原表见 v3 p. 17。</p>

![表 5 原表。列出各投影秩和随机子空间对照的 CFG 强度与使用区间。](/asymflux-2/table5.png)

[打开原表裁图](/asymflux-2/table5.png) · [PDF p. 17][p17]

![图 6。无引导 FID 随训练 epoch 下降，秩 8 的 AsymFlow 曲线低于秩 0 的 JiT 曲线。](/asymflux-2/fig6-convergence.png)

<p class="note-caption">图 6 · 这张图使用无引导 FID。横向观察两条曲线何时达到相近 FID。</p>

[论文原图，p. 7][p7]

作者据图 6 报告达到相近 FID 约快 40%。横轴是训练 epoch，对比的是相同主干和训练配方下的收敛进度。两条曲线用无引导成绩，图 5 则分别调过 CFG。 [论文 §6.1][p7]

<p class="note-caption">表 1 · 600 epoch 的同主干对照。FID 越低越好，IS 越高越好。两组分别保留或关闭采样阶段的速度恢复分母下限。原表见 v3 p. 7。</p>

![表 1 原表。比较 AsymFlow 和 JiT 在分母下限 0.04 或 0.00 时的 FID 与 IS。](/asymflux-2/table1.png)

[打开原表裁图](/asymflux-2/table1.png) · [PDF p. 7][p7]

下限设 0.04 时，AsymFlow 的 FID / IS 为 **1.76 / 312.0**，JiT 为 **1.90 / 300.8**。关闭后分别为 **2.28 / 306.2** 与 **3.27 / 286.7**。IS 衡量分类器对样本的预测置信度与跨样本类别多样性。去掉下限，两者都退化，FID 增量为 0.52 与 1.37。式 (5) 的子空间分支直接预测速度，结果与降低低噪声端除法敏感性的设计一致。 [论文表 1、附录 B.1][p7]

### 4.2 文生图 · 转换、减方差和感知纠正

<p class="note-caption">表 3 · 同一 LAION-Aesthetics 数据、微调 10K 次，用 COCO 2014 验证集的 10K 条 captions 生成 1024×1024 图进行对照。原表见 v3 p. 8。</p>

![表 3 原表。比较同数据微调的 latent 基线、DDT 基线、标准 FM、减方差和加感知纠正的五组成绩。](/asymflux-2/table3.png)

[打开原表裁图](/asymflux-2/table3.png) · [PDF p. 8][p8]

HPSv3 与 HPSv2.1 衡量偏好，VQAScore 与 CLIP 衡量文本和图像对齐，四项越高越好。VQAScore 用视觉问答判断图是否符合描述，CLIP 用图文表示相似度。FID 与 pFID 衡量分布距离，后者在图像 patch 上算，两项越低越好。latent 基线保留原生 flow shift 7.0。DDT 改用完整速度预测和一个额外像素解码头，头部是两个 Transformer blocks，每层 32 个注意力头、每头 192 维。主干输入也用相同 $\mathbf A$ 初始化，DDT 头、出入投影和 LoRA 共用 $10^{-4}$ 学习率。 [论文 §6.2、附录 B.2][p18]

- **转换方式。** 标准 FM 的 AsymFLUX.2 对同数据 latent 微调，HPSv3 为 **12.03 vs. 10.70**，HPSv2.1 为 **0.293 vs. 0.290**。latent 版的 VQA（0.936）、FID（15.0）、pFID（18.8）仍更好。与 DDT 相比，标准 FM 的 HPSv3 12.03 vs. 10.33，FID / pFID 20.2 / 25.4 vs. 20.4 / 26.0，VQA 同为 0.922。表中偏好收益超出了使用同一数据微调带来的改善。
- **减方差。** 保留 AsymFlow 初始化，替换标准 FM 监督。HPSv3 从 **12.03 升到 12.99**，FID 从 **20.2 降到 18.5**。VQA 和 CLIP 上升，pFID 从 **25.4 恶化到 27.8**。作者把局部噪声归因于低噪声时参考预测的近似误差。
- **感知纠正。** 在减方差上加入式 (19)–(22) 的切换与 LPIPS，pFID **27.8 → 22.5**，HPSv3 **12.99 → 13.06**，HPSv2.1 **0.296 → 0.297**。VQA 保持 0.925，CLIP 0.280 → 0.278，FID 18.5 → 19.1。改善集中在局部统计与偏好，整体分布距离仍以 latent 对照最好。

![图 8。按行比较 DDT、标准 FM、减方差、减方差加 LPIPS 的眼部与材质放大图。](/asymflux-2/fig8-loss-ablation.png)

<p class="note-caption">图 8 · 观察第二、三、四行的相同局部，减方差带来更清楚的细节，也加重细碎噪声。加入 LPIPS 后噪声有所减弱。</p>

[打开原图](/asymflux-2/fig8-loss-ablation.png) · [PDF p. 9][p9]

### 4.3 文生图 · 尺度校准

<p class="note-caption">表 7 · v3 附录新增的尺度校准消融。两组都用标准 FM 训练 10K 次，继续沿用表 3 的 LAION-Aesthetics → COCO-10K 协议。原表见 v3 p. 18。</p>

![表 7 原表。在相同标准 FM 训练条件下，对比有无尺度校准的偏好、对齐和分布指标。](/asymflux-2/table7.png)

[打开原表裁图](/asymflux-2/table7.png) · [PDF p. 18][p18]

有校准和无校准的六项分数依表头顺序分别为 **12.03 / 0.293 / 0.922 / 0.277 / 20.2 / 25.4** 和 **11.82 / 0.295 / 0.923 / 0.275 / 20.4 / 25.2**，差异小，方向不一致。作者保留校准以匹配初始化的输入方差。此次比较只测试了 FLUX.2 klein 的标准 FM，结论限于这个配置。论文明确指出，若预训练 latent 难以通过 patch 级线性映射保留像素结构，如 RAE 类表示，迁移可能效果较差。 [论文表 7][p18] · [论文局限][p10]

[arxiv]: https://arxiv.org/abs/2605.12964v3
[paper]: https://arxiv.org/pdf/2605.12964v3
[p1]: https://arxiv.org/pdf/2605.12964v3#page=1
[p2]: https://arxiv.org/pdf/2605.12964v3#page=2
[p3]: https://arxiv.org/pdf/2605.12964v3#page=3
[p4]: https://arxiv.org/pdf/2605.12964v3#page=4
[p5]: https://arxiv.org/pdf/2605.12964v3#page=5
[p6]: https://arxiv.org/pdf/2605.12964v3#page=6
[p7]: https://arxiv.org/pdf/2605.12964v3#page=7
[p8]: https://arxiv.org/pdf/2605.12964v3#page=8
[p9]: https://arxiv.org/pdf/2605.12964v3#page=9
[p10]: https://arxiv.org/pdf/2605.12964v3#page=10
[p15]: https://arxiv.org/pdf/2605.12964v3#page=15
[p16]: https://arxiv.org/pdf/2605.12964v3#page=16
[p17]: https://arxiv.org/pdf/2605.12964v3#page=17
[p18]: https://arxiv.org/pdf/2605.12964v3#page=18
[p19]: https://arxiv.org/pdf/2605.12964v3#page=19
[p20]: https://arxiv.org/pdf/2605.12964v3#page=20
[p21]: https://arxiv.org/pdf/2605.12964v3#page=21
[p22]: https://arxiv.org/pdf/2605.12964v3#page=22
[p23]: https://arxiv.org/pdf/2605.12964v3#page=23
[p24]: https://arxiv.org/pdf/2605.12964v3#page=24
[code]: https://github.com/Lakonik/LakonLab/blob/2ee2b334374ec91b7cee371a85a524bf4ba644d3/docs/AsymFlow.md
[flux-input]: https://github.com/Lakonik/LakonLab/blob/2ee2b334374ec91b7cee371a85a524bf4ba644d3/lakonlab/models/architectures/asymflow/asymflux2.py#L303-L334
[flux-output]: https://github.com/Lakonik/LakonLab/blob/2ee2b334374ec91b7cee371a85a524bf4ba644d3/lakonlab/models/architectures/asymflow/asymflux2.py#L410-L430
[flux-init]: https://github.com/Lakonik/LakonLab/blob/2ee2b334374ec91b7cee371a85a524bf4ba644d3/lakonlab/models/architectures/asymflow/asymflux2.py#L527-L549
[flux-patches]: https://github.com/Lakonik/LakonLab/blob/2ee2b334374ec91b7cee371a85a524bf4ba644d3/lakonlab/models/architectures/asymflow/asymflux2.py#L159-L173
[common-cal]: https://github.com/Lakonik/LakonLab/blob/2ee2b334374ec91b7cee371a85a524bf4ba644d3/lakonlab/models/architectures/asymflow/common.py#L29-L50
[common-recover]: https://github.com/Lakonik/LakonLab/blob/2ee2b334374ec91b7cee371a85a524bf4ba644d3/lakonlab/models/architectures/asymflow/common.py#L52-L85
[gaussian-noise]: https://github.com/Lakonik/LakonLab/blob/2ee2b334374ec91b7cee371a85a524bf4ba644d3/lakonlab/models/diffusions/gaussian_flow.py#L101-L118
[gaussian-loss]: https://github.com/Lakonik/LakonLab/blob/2ee2b334374ec91b7cee371a85a524bf4ba644d3/lakonlab/models/diffusions/gaussian_flow.py#L178-L193
[pca-gram]: https://github.com/Lakonik/LakonLab/blob/2ee2b334374ec91b7cee371a85a524bf4ba644d3/tools/fitting/asymflow_subspace_pca_dit.py#L89-L100
[pca-eigh]: https://github.com/Lakonik/LakonLab/blob/2ee2b334374ec91b7cee371a85a524bf4ba644d3/tools/fitting/asymflow_subspace_pca_dit.py#L118-L137
[jit-init]: https://github.com/Lakonik/LakonLab/blob/2ee2b334374ec91b7cee371a85a524bf4ba644d3/lakonlab/models/architectures/asymflow/asymjit.py#L98-L135
[pro-pairs]: https://github.com/Lakonik/LakonLab/blob/2ee2b334374ec91b7cee371a85a524bf4ba644d3/tools/fitting/asymflow_subspace_procrustes.py#L69-L80
[pro-scale]: https://github.com/Lakonik/LakonLab/blob/2ee2b334374ec91b7cee371a85a524bf4ba644d3/tools/fitting/asymflow_subspace_procrustes.py#L48-L50
[pro-svd]: https://github.com/Lakonik/LakonLab/blob/2ee2b334374ec91b7cee371a85a524bf4ba644d3/tools/fitting/asymflow_subspace_procrustes.py#L140-L182
[vr-forward]: https://github.com/Lakonik/LakonLab/blob/2ee2b334374ec91b7cee371a85a524bf4ba644d3/lakonlab/models/diffusions/asymflow.py#L65-L95
[vr-weight]: https://github.com/Lakonik/LakonLab/blob/2ee2b334374ec91b7cee371a85a524bf4ba644d3/lakonlab/models/diffusions/asymflow.py#L97-L117
[vr-lpips]: https://github.com/Lakonik/LakonLab/blob/2ee2b334374ec91b7cee371a85a524bf4ba644d3/lakonlab/models/diffusions/asymflow.py#L125-L144
[vr-ratio]: https://github.com/Lakonik/LakonLab/blob/2ee2b334374ec91b7cee371a85a524bf4ba644d3/lakonlab/models/diffusions/asymflow.py#L12-L15
[flux-loss-config]: https://github.com/Lakonik/LakonLab/blob/2ee2b334374ec91b7cee371a85a524bf4ba644d3/configs/asymflow/asymflux2_klein_32gpus.py#L60-L94
[flux-train]: https://github.com/Lakonik/LakonLab/blob/2ee2b334374ec91b7cee371a85a524bf4ba644d3/configs/asymflow/asymflux2_klein_32gpus.py#L10-L72
[flux-eval]: https://github.com/Lakonik/LakonLab/blob/2ee2b334374ec91b7cee371a85a524bf4ba644d3/configs/asymflow/asymflux2_klein_test.py#L109-L118
[flux-eval-data]: https://github.com/Lakonik/LakonLab/blob/2ee2b334374ec91b7cee371a85a524bf4ba644d3/configs/asymflow/asymflux2_klein_test.py#L68-L101
[pipe-init]: https://github.com/Lakonik/LakonLab/blob/2ee2b334374ec91b7cee371a85a524bf4ba644d3/lakonlab/pipelines/pipeline_pixelflux2_klein.py#L59-L83
[pipe-step]: https://github.com/Lakonik/LakonLab/blob/2ee2b334374ec91b7cee371a85a524bf4ba644d3/lakonlab/pipelines/pipeline_pixelflux2_klein.py#L230-L282
[pipe-out]: https://github.com/Lakonik/LakonLab/blob/2ee2b334374ec91b7cee371a85a524bf4ba644d3/lakonlab/pipelines/pipeline_pixelflux2_klein.py#L299-L311
[color-code]: https://github.com/Lakonik/LakonLab/blob/2ee2b334374ec91b7cee371a85a524bf4ba644d3/lakonlab/models/architectures/autoencoders/color_encoders.py#L78-L116
[data-encode]: https://github.com/Lakonik/LakonLab/blob/2ee2b334374ec91b7cee371a85a524bf4ba644d3/lakonlab/models/latent_diffusion_text_image.py#L146-L170
[jit-eval]: https://github.com/Lakonik/LakonLab/blob/2ee2b334374ec91b7cee371a85a524bf4ba644d3/configs/asymflow/asymflow_h_16_r8_imagenet_test.py#L78-L95
[jit-repa]: https://github.com/Lakonik/LakonLab/blob/2ee2b334374ec91b7cee371a85a524bf4ba644d3/configs/asymflow/asymflow_h_16_r8_repa_imagenet_8gpus.py#L54-L67
