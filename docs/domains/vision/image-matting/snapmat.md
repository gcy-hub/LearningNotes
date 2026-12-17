---
type: paper
tags: ['Efficiency', 'Data-centric', 'Benchmark']
status: reading
summary: 'We propose Sparse Native-resolution Alpha Prediction, a sparse refinement framework that separates target propagation from detail recovery.'
models: ['SnapMat', 'SAM2.1 Hiera-L', 'DICE', 'SHARP', 'REALM']
---

# SnapMat（首帧掩码引导的原分辨率视频抠图）

> [arXiv v1][abs] · [v1 全文及附录][paper] · [作者项目页][project] · [REALM 数据页][realm]
>
> **精读进度**
>
> - 🔄 §1 引言
> - 🔄 §2 方法
> - 🔄 §3 对比实验
> - 🔄 §4 消融实验
> - 🔄 §5 局限性

::: tip 发表信息
- **预印本首发**　2026 年 11 月 27 日（[arXiv v1][abs]）。本笔记采用该版，全文含附录共 21 页。
- **发表状态**　暂未查到正式发表记录或公开录用记录。

```bibtex
@misc{li2026snapmat,
  title         = {{SnapMat}: Native-Resolution Video Matting via Context-Guided Sparse Refinement},
  author        = {Li, Shijun and Yang, Yixin and Lin, Yiheng and Jiao, Siyu and Ma, Zixin and Zhao, Yao and Wei, Yunchao},
  year          = {2026},
  eprint        = {2611.37667v1},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV},
  url           = {https://arxiv.org/abs/2611.37667v1}
}
```
:::

## §1 引言

给一段 RGB 视频，在第一帧用二值掩码圈出要保留的人和物体。SnapMat 要跟住这个目标，并告诉我们后续每一帧的每个像素有多不透明。完全不透明的前景接近 1，背景接近 0，发丝、半透明材料和模糊边缘会出现中间值。把逐帧得到的 alpha matte 用在换背景上，细发之间、球拍网线之间就该露出新背景。[原文 §1][p2]

![左侧展示抠出金发人物后换背景的效果，右侧对比发丝预测并给出连续视频帧的合成结果](/snapmat/fig1.jpg)

<p class="note-caption">图 1 · SnapMat 在原始分辨率下恢复精细结构。图中展示图像抠图和合成（左）、与现有方法的比较（右上），以及视频多帧抠图结果（右下）。</p>

放大图 1 左上方卷发边缘，能看到半透明发丝覆盖在新背景上。右下依次换到不同帧，模型还得维持同一人物的前景范围。

SAM2 预训练已经学会根据提示找目标并跨帧传播。SAM2Matting 保留分割主干，再逐步预测 alpha，其固定处理网格会限制细节。VideoMaMa 的 SAM2-Matte 直接用连续 alpha 适配 SAM2，可继续借用传播能力，但缩小图像时丢掉的细线很难靠放大预测找回来。若在 4K 网格上密集提取每个位置的特征，显存和计算会一起涨。原图中的大部分确定前景和背景只需沿用粗预测，需要额外预算的是轮廓、细线和过渡像素。[原文 §1–2][p2]

SnapMat 让适配后的 SAM2 负责低分辨率传播，再由 DICE 整合「这帧跟的是谁」，由 SHARP 到原图对应位置检查「边缘该怎么改」。REALM（Reference-guided Alpha Layer Matting）用真实场景作参考，生成指定前景的 RGBA 图层和配套背景，以同一前景层的颜色、alpha 合成训练图，再复核目标、透明度和短片的跨帧一致性。YouTubeMatte 1080p 上，SnapMat 的 Grad 为 **3.58**，三种基线为 **7.32–13.01**。RTX 5090 的 4K 单视频基准为 **21.76 FPS、2.11 GB** 峰值已分配显存。[表 1][p6] · [表 2][p7]

- **上下文引导的原分辨率稀疏细化。** 在 SAM2 网格保留目标和时间状态，把原图的二维稀疏计算留给局部 alpha 残差。表 3、4 分别检验模块组成和输入分辨率。[原文 p. 8][p8]
- **真实参考引导的抠图数据构建。** 由 RGBA 图层、合成和定向修订得到 10,054 个图像样本和 1,007 个四帧片段。表 5 检验两类数据对完整模型的作用，表 6 在源帧数相同的条件下测试短片监督。[原文 p. 8][p8]

## §2 方法

### Pipeline 总览

![SAM2 在左上完成逐帧跟踪和粗 alpha 预测，左下 DICE 汇合图像、掩码和记忆特征，右下 SHARP 从选中位点读取原图与上下文、回写 alpha 残差](/snapmat/fig2.png)

<p class="note-caption">图 2 · SnapMat 总览。SAM2 提供粗 alpha 和时间上下文。DICE 融合低分辨率上下文，SHARP 在根据粗 alpha 选择的稀疏位置预测原分辨率残差。</p>

1. **SAM2 先跟住目标。** 第一帧接收二值目标掩码，后续帧依赖记忆传播。遮挡过后要跟回同一个人，靠的是这条低分辨率路径。主干用连续 alpha 监督，给细化分支提供每帧粗 alpha 和上下文。
2. **粗 alpha 决定去哪儿看。** 取粗预测的过渡像素和二值目标轮廓，膨胀成允许更新 alpha 的门控区域。再向外取一圈计算邻域，供稀疏卷积参考前后景。
3. **DICE 提供上下文，SHARP 看原图。** DICE 在较小的网格上融合当前图像和历史特征。SHARP 把选中位置的 DICE 特征和原图颜色对齐，做二维稀疏卷积，预测每个活跃位置该加多少 alpha。最终只有门控区域内的残差能改动细化网格上的 matte。
4. **训练和推理走同一条粗到细的数据流。** 训练先适配主干，再冻结主干学局部残差，最后联合微调。推理时可直接返回粗预测，也可加回原图残差。两种路径都由粗预测更新记忆。[原文 §3][p3] · [附录 A.1][p9]

### SAM2 适配与粗 alpha

SAM2 的掩码解码器为当前帧输出 logits。改用连续 alpha 真值后，同一个解码路径可以学到前景像素的不透明度。细化分支要在 RGB 的像素位置做事，先把粗预测对齐到那张 RGB 图。[原文 §3.2][p4]

$$
\alpha_t^c=\mathcal R_t\bigl(\sigma(Z_t)\bigr).
\tag{1}
$$

$t$ 是帧索引，$Z_t$ 是掩码解码器的 logits，$\sigma$ 是 sigmoid，把每个 logit 变成连续的不透明度。$\mathcal R_t$ 将其缩放到细化 RGB 网格，输出粗 alpha $\alpha_t^c$。缩放让两者坐标对齐，已在低分辨率预测中丢失的发丝仍要到原图上找。算法 A1 另用 $\alpha^b$ 表示 SAM2 路径可以直接输出的粗 matte，$\alpha^c$ 则是细化画布上的版本。

### 粗 alpha 引导的稀疏区域

如果只挑 alpha 介于 0 和 1 的像素，粗预测已经变成硬切边的地方反而会被漏掉。式（2）同时纳入中间值区域和二值轮廓。[原文 §3.3][p4]

$$
\begin{aligned}
U&=\mathbf 1[0.05<\alpha^c<0.95],\\
G&=\mathcal D_r\bigl(U\cup\partial\mathbf 1[\alpha^c\geq 0.5]\bigr).
\end{aligned}
\tag{2}
$$

这里省去帧索引。指示函数 $\mathbf 1[\cdot]$ 在条件成立时取 1。$U$ 拾取粗 matte 的不确定过渡像素，$\partial$ 拾取以 0.5 阈值二值化后的目标轮廓，$\cup$ 取两者并集。$\mathcal D_r$ 以半径 $r$ 膨胀这个区域，得到允许写入残差的门控 $G$。算法 A1 取 $r=4$。

$$
\Omega=\operatorname{supp}\bigl(\mathcal D_h(G)\bigr).
\tag{3}
$$

$h$ 是额外的膨胀半径，$\operatorname{supp}$ 提取非零位置的坐标集合。算法 A1 取 $h=2$，SHARP 在 $\Omega$ 上计算，给卷积补齐门控附近的前景和背景信息。<mark class="hl-key">$G$ 决定哪些位置能改 alpha，$\Omega$ 决定哪些位置参与稀疏计算。</mark>

### DICE 与 SHARP

<span class="note-caption">表 A1 · 细化模块架构。只有 DICE 使用带上限的参考网格。除非长边超过 1920 像素或面积超过 $1920\times1088$ 像素（1080p 填充到 16 的倍数），否则使用填充后输入的尺寸。对 $3840\times2160$ 输入，DICE 使用 $1920\times1088$ 的网格，在 $1/4$ 尺度输出 $480\times272$ 的上下文特征图。SHARP 保留完整的 $3840\times2160$ 细化网格，只在 $\Omega$ 上运算。$F_4$、$F_8$ 和 $F_M$ 分别有 48、96 和 256 个通道。`cond.` 表示以粗 alpha 和门控为条件。特征块使用 GroupNorm 和 GELU，预测头使用零初始化。见算法 A1。</span>

![DICE 五级编码解码的尺度、操作与通道数，以及 SHARP 两路投影、两层稀疏卷积和单通道残差头的配置](/snapmat/tab-a1.png)

**DICE（Dense Image-Context Encoding，密集图像上下文编码）。** 参考网格上的 RGB 和粗 alpha 共 4 通道，编码器在 $1/4$ 尺度得到 64 通道。接入 SAM2 的 $F_4$（48 通道），降到 $1/8$ 尺度得到 192 通道。再融合 $F_8$（96 通道）并降到 $1/16$ 尺度得到 384 通道，接入历史记忆特征 $F_M$（256 通道）后仍输出 384 通道。解码器依次上采样到 $1/8$、$1/4$，加上编码器跳连并用粗 alpha、门控作条件，最后得到 96 通道的 $D_{1/4}$。表 A1 的尺度相对于 DICE 参考网格。对 4K 输入，$D_{1/4}$ 为 $480\times272$，原图的 $3840\times2160$ 网格留给 SHARP。[附录 A.1][p9]

**SHARP（Sparse High-resolution Alpha Residual Prediction，稀疏高分辨率 alpha 残差预测）。** 在每个活跃坐标，把它映射到 $D_{1/4}$ 取上下文，经投影从 96 通道压到 32。原图同一位置的 RGB、粗 alpha、门控一共 5 个值，投影成另一组 32 通道。两组拼成 64 通道，经过两层 $3\times3$ 子流形稀疏卷积（SubMConv），特征块使用 GroupNorm 和 GELU，再用一个 $3\times3$ SubMConv 头输出标量残差。SubMConv 保持活跃坐标集合，计算几层也不会把区域扩成整帧。卷积只沿图像的两个空间维度进行，时间信息由 SAM2 的上下文带入。[原文 §3.3][p4] · [表 A1][p9]

残差先写回图像网格，再用门控决定它是否生效。

$$
\alpha^r=\operatorname{clip}\bigl(\alpha^c+G\odot\Delta\alpha,0,1\bigr).
\tag{4}
$$

$\Delta\alpha$ 是散射后的预测残差，$\odot$ 表示逐像素相乘。$G$ 为 1 的地方可以增加或减少 alpha，$G$ 为 0 的地方保持粗预测。$\operatorname{clip}$ 把加完的结果限制在合法的不透明度区间 $[0,1]$，输出 $\alpha^r$。

![两组人像和局部 alpha 对照，细化后粗 matte 边缘附近出现更清楚的细发](/snapmat/fig3.jpg)

<p class="note-caption">图 3 · 粗 alpha matte 与细化 alpha matte 的比较。</p>

图 3 的上方裁剪中，粗预测留下较整块的浅灰过渡，细化后增加了可分辨的发丝。下方裁剪展示肩侧发尾与背景之间更分明的过渡。[原文图 3][p4]

### 逐帧推理（算法 A1）

<span class="note-caption">算法 A1 · SnapMat 视频推理。$\alpha^b$ 是粗输出，$F$ 是图像／记忆特征，$\mathcal D_r$ 是膨胀，$\partial$ 是轮廓。`Prepare` 将 RGB 和粗 alpha 对齐至边长填充到 16 的倍数的画布，作为 DICE 的参考网格。`Sample` 在活跃位置读取对应的 DICE 特征，SHARP 将它们与原分辨率 RGB 结合以预测残差。`Scatter` 用零填充其他位置，`Resize` 恢复输出尺寸。`SAM2Step` 使用 $1024\times1024$ 输入。**只有粗预测路径更新记忆。**</span>

![算法 A1 原文，从空记忆和首帧提示开始，逐帧运行 SAM2，按开关返回粗预测或应用稀疏残差](/snapmat/alg-a1.png)

算法输入 $I_{1:T}$（共 $T$ 帧）、首帧目标掩码 $P$ 和细化开关 $e$，输出 $A_{1:T}$。记忆 $M$ 初始化为空 $\varnothing$，$P_t$ 只在 $t=1$ 时取 $P$。第 4 行 `SAM2Step` 从 $I_t$、$P_t$ 和旧记忆返回 logits $Z$、特征 $F$、粗输出 $\alpha^b$ 及更新后的 $M$。$e=\mathrm{false}$ 时直接令 $A_t\gets\alpha^b$，进入下一帧。[附录 A.1][p9]

开启细化时，第 8 行 `Prepare` 用 $I_t$ 与 $\sigma(Z)$ 得到配准的 $(X,\alpha^c)$。$X$ 是填充后供细化用的 RGB。第 9–11 行对应式（2）、（3）。第 12 行 `DICE` 读取 $X,\alpha^c,F,G$，得到上下文 $D$。`Sample` 在 $\Omega$ 的坐标上读取 $D$ 得到上下文 $C$，`Gather` 在同一坐标从 $[X,\alpha^c,G]$ 收集局部输入 $L$。`SHARP` 由 $C,L$ 预测稀疏残差 $\delta_\Omega$，`Scatter` 把它写成稠密 $\delta$，其余位置填零。第 17 行用式（4）得到细化画布上的 $\alpha^r$。

第 18–19 行把**实际生效的改动量**搬回输出网格。先从细化结果减去配准的粗 alpha，再去掉填充得到 $d$。将 $d$ 缩放到输出尺寸后，加到原有的 $\alpha^b$ 并裁剪。

$$
\begin{aligned}
d&\gets\operatorname{Unpad}(\alpha^r-\alpha^c),\\
A_t&\gets\operatorname{clip}\bigl(\alpha^b+\operatorname{Resize}(d),0,1\bigr).
\end{aligned}
$$

### 分阶段训练与损失

三个阶段都约束像素数值、多尺度结构和局部梯度。$a$ 为当前被监督的预测，$\alpha^*$ 为真值，$M$ 为此次损失的监督区域（和算法 A1 的记忆符号同名）。[原文 §3.4][p4] · [附录 A.2][p9]

$$
\mathcal L_{\mathrm{mat}}(a,\alpha^*;M)
=5\mathcal L_1+2\mathcal L_{\mathrm{lap}}+\mathcal L_{\mathrm{grad}}.
\tag{5}
$$

$\mathcal L_1$ 衡量逐像素 alpha 的绝对偏差。$\mathcal L_{\mathrm{lap}}$ 在五层拉普拉斯金字塔上累加绝对误差，从细到粗分别乘 1、2、4、8、16。主干适配用 $5\times5$ 高斯平滑核（标准差 $\sigma=1$，此处的 $\sigma$ 与式（1）的 sigmoid 同符号），后两阶段用一维核 $[1,4,6,4,1]/16$ 与自身的外积。$\mathcal L_{\mathrm{grad}}$ 将未归一化的 $3\times3$ Sobel 响应在横、纵两个方向分别计算平均绝对误差并相加，惩罚边缘变化与真值不一致。[附录 A.2][p10]

1. **主干适配。** 从公开的 SAM2.1 Hiera-L 权重初始化，微调 SAM2 全部参数。像素绝对误差按真值过渡区 $0.05<\alpha^*<0.95$ 及其补集分别取均值再相加，使少量过渡像素也能得到单独监督。任一区域为空时，该项计零。这个划分由训练真值决定，式（2）的门控由模型粗预测决定。
2. **细化模块训练。** 冻结适配后的 SAM2，训练 DICE 和 SHARP。用 $\mathcal L_{\mathrm{mat}}(\alpha_t^r,\alpha_t^*;G_t)$ 监督第 $t$ 帧门控内的细化结果。预测头的零初始化使训练起点等于粗 matte。
3. **联合优化。** 接续已训练的模块，更新图像编码器、特征融合 neck、掩码解码器、DICE 和 SHARP，冻结提示与记忆相关模块。逐帧定义 $\ell_t(a;M)=\mathcal L_{\mathrm{mat}}(a,\alpha_t^*;M)$，即式（5）在第 $t$ 帧真值上的写法，再给粗、细两路损失同等权重。

$$
\mathcal L_{\mathrm{joint}}
=\sum_t\bigl[\ell_t(\alpha_t^c;V_t)+\ell_t(\alpha_t^r;G_t)\bigr].
\tag{6}
$$

$V_t$ 是第 $t$ 帧的有效区域，供粗预测 $\alpha_t^c$ 使用。$G_t$ 是同一帧细化预测 $\alpha_t^r$ 的监督区域。后两阶段的像素误差在各自区域内平均。附录 A.2 说明结构误差在有效图像内容上计算，再按监督区平均，监督区为空时对整张有效图平均。填充区始终排除。记忆特征停止梯度，门控和坐标选择也不参与梯度计算。[原文式（6）][p5] · [附录 A.2][p10]

<p class="note-caption">表 A2 · 训练超参数。LR 是初始或峰值学习率，短横线表示不优化。联合训练时，SAM2 的学习率分别用于主干与 neck／掩码解码器。</p>

![三个训练阶段分别更新 32400、30000、10000 步，表格列出编码器、其他 SAM2 参数和细化器的学习率、权重衰减、梯度裁剪与预热步数](/snapmat/tab-a2.png)

三阶段在 **8 张 24 GB RTX 4090** 上使用 AdamW，全局 batch 为 8 个帧对。适配、细化、联合各更新 **32,400、30,000、10,000 步**，预热为 **0、500、300 步**。适配时编码器与其余 SAM2 参数的学习率分别为 $3\times10^{-5}$、$5\times10^{-5}$。细化阶段的细化器学习率为 $5\times10^{-4}$，联合阶段编码器、neck／掩码解码器、细化器学习率分别为 $2\times10^{-7}$、$10^{-6}$、$2\times10^{-5}$。权重衰减从 0.1 降到 $10^{-4}$，SAM2 和细化器梯度裁剪值分别为 0.1、4.5（只在相应模块更新时使用）。总训练约 11 小时 3 分钟（88.4 GPU 时），阶段耗时约 6 小时、3 小时 4 分钟、1 小时 59 分钟。[表 A2][p9] · [附录 A.2][p10]

**监督来源。** 主干适配使用 VideoMatte240K、CRGNN、VM108 三类视频源，以及 RefMatte、AM-2K、AIM-500、Adobe Image Matting、PhotoMatte85、Transparent-460、RealWorldPortrait-636、PPM-100、Human2K、P3M-10K 和 Distinctions-646 人像子集。细化及联合阶段改用 RealWorldPortrait-636、Human2K、P3M-10K、Distinctions-646 人像子集、AM-2K、REALM-Image10K 图像和 VideoMatte240K、CRGNN、REALM-Video1K 视频。[附录 A.2][p9]

**采样与输入。** 每对样本来自同一视频的两帧，或同一张静态图及 alpha 的两个副本，只给第一帧目标掩码。适配阶段每轮抽 14,400 对，后两阶段各 16,000 对。在线合成用 BG20K 背景，VM108 用自带背景，REALM 图像保留存储的合成图。帧对共享翻转、缩放、裁剪和颜色扰动，适配还用仿射、灰度变换。SAM2 的输入为 $1024\times1024$，细化及联合阶段用 $1024\times1024$、$864\times1152$、$832\times1248$、$720\times1280$ 裁剪及三个矩形设置的宽高互换版本。训练通常使用 BF16，稀疏卷积和细化损失用 FP32。[原文 §5.1][p6] · [附录 A.2][p10]

### REALM 的前景层、背景层与合成

![REALM 从图像和视频参考出发，经目标定义、图层生成、配对检查、人工验证及定向返工后接受样本](/snapmat/fig4.png)

<p class="note-caption">图 4 · REALM 数据构建。真实参考和目标约束引导图层生成，随后进行合成、质量审查和有针对性的图层修正，最终接受合格样本。</p>

**定义目标。** 同一场景可以有多种合理的前景。REALM 的目标清单指明哪些人物和穿戴、手持、附着物需要保留，地面和支撑家具默认属于背景。列入前景但部分被遮挡的物体只保留可见部分。作者使用 Pexels 官方 API 做非商业学术研究，图层生成与视觉模型审核涉及第三方服务。[原文 §4][p5] · [附录 C.1][p11] · [附录 C.1 目标定义][p16]

**成对生成。** 前景分支生成透明 RGBA，背景分支处理同一场景，移除清单中的目标并补全遮挡区域。附录对图像说明，背景生成器同时看参考照片和生成的前景，借此移除同一批目标。提示需要区分阴影与透明度。阴影下的皮肤和不透明衣物仍不透明，发丝间的空隙可见背景，透明伞面可透出替换背景，伞骨和把手保留不透明。[附录 C.1][p11] · [提示示例][p12]

对应位置的 RGB 和 alpha 必须来自同一个前景层，之后才与背景合成。

$$
I=\alpha\odot F+(1-\alpha)\odot B.
\tag{7}
$$

$F$ 是未经 alpha 预乘的前景颜色，$B$ 是背景颜色，$\alpha$ 是 RGBA 的 A 通道。$\odot$ 表示逐元素相乘，同一像素的不透明度用于三个颜色通道。$\alpha$ 越大，合成 RGB $I$ 越接近前景。训练对 $(I,\alpha)$ 的像素严格配准。附录 C.3 在更正标签时把同一关系简写作 $I=\alpha F+(1-\alpha)B$，要求更正后的图层仍能重合成出存储的 $I$。[原文式（7）][p5] · [附录 C.3][p18]

<p class="note-caption">表 C1 · 图像与视频的生成设置。</p>

![REALM 静态图与四帧视频的样本数、生成模型、参考帧间隔、输出尺寸和存储图层](/snapmat/tab-c1.png)

静态图使用 GPT Image 2.5，要求输出透明 PNG 并读取 A 通道，输出多为 $1536\times1024$。视频用 GPT Image 2.5 或 Qwen-Image-2.1，长边 1536 像素，保留原始宽高比。`QwenImage21Pipeline` 使用四通道 VAE 解码器输出 RGBA，设置为 BF16、40 步、guidance 1.0。论文没有给 GPT Image 2.5 对应的采样超参数。两种数据都存前景、背景、alpha 和合成 RGB。[表 C1][p11]

**四帧片段。** 从同一镜头以约 0.2 秒间隔取四帧，共用场景描述和目标清单。每帧仍独立生成和合成，所以验收要把四帧一起看。图 5 右侧每行按时间排布，原参考之外，还能逐帧对照生成前景和 alpha。训练从短片中取两帧，四帧这一单位对应短间隔监督。[原文 §4][p5] · [原文图 5][p6]

![左边为逐张展示的静态参考和生成图层，右边为按时间并排的四帧参考、前景和 alpha](/snapmat/fig5.jpg)

<p class="note-caption">图 5 · REALM 图像样本（左）与四帧视频片段（右），以及各自生成的图层。</p>

<details>
<summary>图 C1 · 四帧瑜伽样本的提示与图层</summary>

![瑜伽例子中前景生成保留人物与服装，背景生成保留垫子与环境，最后得到前景、透明度和背景](/snapmat/fig-c1.png)

<p class="note-caption">图 C1 · 提示将人物和她的服装保留在前景，将瑜伽垫保留在背景。</p>

示例四帧来自 0.08、0.28、0.48 和 0.68 秒。即使脚接触垫子，也按清单将垫子留在背景。前景指令保持当前帧的姿势、裁剪和人物尺度，背景只重建人物遮住的内容，并维持视角和光照。每帧产物为 $1536\times864$ 的透明前景和配套不透明背景。[附录 C 提示示例][p15]

</details>

### REALM 的复核、修订与数据规模

配准只保证图与标签同坐标。目标本身可能缺件，背景可能在前景周围留下杂色，透明网孔也可能被填实。程序检查尺寸和 RGBA 格式，拒绝退化 matte，逐像素对齐独立 alpha 与 A 通道，并确认同一套图层能重合成存储的 RGB。视觉模型检查目标完整性和透明度是否合理。复杂材料与歧义交给人工。黑白背景用来检查边缘污染，单看 alpha 能发现填孔或透明度丢失，单看背景能发现合成图中被前景遮住的重复物体。[附录 C.2][p16]

**预测辅助复核。** 用未接触 REALM 的 SnapMat 和 MatAnyone 2 在相同合成图、相同目标掩码上预测，掩码来自候选 alpha $>0.05$。图像按 SnapMat 与候选 matte 的原尺寸 MAD 从大到小排，差异图定位疑点，第二个模型用于对照。视频用首帧候选 matte 阈值化所得掩码初始化 SnapMat，推理四帧，按帧均值 MAD 排片段。复核人员看各图层、逐帧图像和慢放，检查归属、结构、尺度或透明度是否突变。模型预测是人工修订的候选。[附录 C.2][p18]

**定向修订。** 图像初审后允许一次重生，前景重生后要配套修订背景。视频只修受影响的帧与图层，之后整段重审。对远离主体且结构不相连的低 alpha 残留有针对性地清理，保留相连的细发、细线和半透明材料。改 alpha 要同步更新 RGBA 的 A 通道、独立 matte 和合成图，保留前一版本与修订记录。轻微自然软边可保留，仍有重大缺陷的版本丢弃。[附录 C.3][p18]

<details>
<summary>图 C2–C4 · 多视图检查、修改前后与最终样本</summary>

![手持植物、球拍网、镂空阳伞与透明伞的合成图、alpha 和对应局部裁剪](/snapmat/fig-c2.jpg)

<p class="note-caption">图 C2 · 关联物体、精细结构和半透明材料的审查示例，包括手持植物、球拍网、镂空阳伞和透明雨伞。橙色方框标出放大区域。比较 RGB 和 alpha 裁剪，可以看出手持物体是否完整、孔洞是否保持敞开，以及透明材料的不透明度是否合理。</p>

手持植物要检查是否整株归入目标。球拍和镂空阳伞的空隙应露出背景，透明伞检查的是伞面和伞骨之间的不透明度差异。这些问题单看目标二值掩码容易漏掉。[原文图 C2][p16]

![四组生成层的修订前后，分别修背景漏入、目标漏件、远处低 alpha 残留和被堵住的透明间隙](/snapmat/fig-c3.jpg)

<p class="note-caption">图 C3 · 修正前后的生成图层。示例展示了从前景中去除背景内容、找回遗漏的关联物体、清理低 alpha 残留，以及恢复被填实的透明间隙。</p>

第一、三组都在去除多余内容，第一组是误留的背景结构，第三组是 alpha 中的弱残留。第二组补入遗漏目标，第四组恢复本应透出背景的间隙。修订后仍要检查各层能否重合成最终 RGB。[原文图 C3][p17]

![左侧静态样本展示原图、绿幕前景与 alpha，右侧对齐显示两个片段的四帧 RGB 及各自的 alpha](/snapmat/fig-c4.jpg)

<p class="note-caption">图 C4 · REALM 示例。（a）每张图显示叠在绿色背景上的前景及其 alpha matte。（b）每段片段显示四张采样 RGB 帧，每帧正下方是对应的 alpha matte。</p>

图 C4 展示验收后的两种监督。静态图能逐张检查发丝与附属物，四帧片段还可沿同一行检查前景定义是否连续。[原文图 C4][p17]

</details>

<span class="note-caption">表 C2 · 抠图数据集的规模与组织。HHM50K 作为训练集发布，作者因其未达到数据质量要求而未用于训练 SnapMat。REALM 图像每个样本计一个参考单位。$F$、$B$、$\alpha$ 和 $I$ 分别表示前景颜色、背景、alpha 和合成 RGB。</span>

![HHM50K、HHM2K、VideoMatte240K 及 REALM 两部分的数据用途、来源单位、样本数、构建方法和可用图层](/snapmat/tab-c2.png)

表 C2 区分源单位和样本量。REALM-Image10K 有 10,054 个图像参考单位、10,054 个样本。REALM-Video1K 有 360 个源视频、1,007 个四帧片段（4,028 帧）。对照训练及评测用的 VideoMatte240K 有 484 个视频、240,709 帧。HHM2K 的 2,000 张图用于评测。累计接受 **14,082 对** RGB–alpha，API 花费平均为 **0.099 元／对**，不计本地算力与人工。8,598 张图初审通过（85.52%），1,456 张有重生记录（14.48%）。所有验收片段均人工逐帧查看，覆盖率 100%。[表 C2、附录 C.3–C.4][p18]

<p class="note-caption">表 C3 · REALM 图像和视频片段的内容覆盖。类别可重叠。比例以全部图像或全部四帧片段为分母，每个片段在每个类别中计一次。最后一行报告记录的组合标签。</p>

![REALM 对照图像和四帧片段中多人、持物、交互、遮挡、配件、细绳、镂空织物与半透明材料等标签的数量和比例](/snapmat/tab-c3.png)

视频片段中人与物交互、手持物分别占 44.69%、41.91%，图像中分别为 28.62%、27.74%。图像的穿戴配件占 63.10%，视频为 40.02%。半透明材料见于 989 张图（9.84%）和 29 个片段（2.88%）。最后一行的「交互＋配件」是单独记录的组合标签，各行可以重叠。[表 C3][p18]

### 公开代码范围

作者项目页的 GitHub 链接进入账号主页，公开的 `snapmat-site` 提供论文结果展示。固定版本的 `content.js` 将 `code` 留空，`app.js` 根据这一字段生成资源链接，没有地址时显示 `Coming soon`。公开页面的门控浏览器接收预先导出的图块。点击样例触发 `select(row)`，加载 RGB 概览和门控图，再由 `paint()` 选取局部区域，调用 `getTile` 读入粗 alpha、修正量、细化 alpha 和 RGB 图块。[页面入口][site-html] · [链接配置][site-content] · [资源链接处理][site-app] · [门控浏览器][site-gate]

```js
pending=Promise.all(["rgb.jpg","coarse.png","delta.png","refined.png"].map(n=>load(asset(row.id,key+"-"+n))));
```

这段是网页按坐标读图块的逻辑。SnapMat 的训练和模型推理代码暂未公开，算法 A1 与表 A1 给出论文可核对的逐帧运行步骤和网络配置。[原代码行][site-tile] · [附录 A.1][p9]

## §3 对比实验

### 数据、提示与计分

- **YouTubeMatte、VideoMatte240K（VM240K）。** 分别取 64、50 个视频序列，每段取连续 100 帧。同一批视频分别在 $512\times288$ 和 $1920\times1080$ 评估，使用基准提供的 RGB、alpha 和首帧掩码。[附录 B.1][p10]
- **VM4K。** 取 VM240K 测试集的 5 个前景，各与 5 张固定 BG20K 背景合成，得到 25 段 $3840\times2160$ 视频，每段 100 帧。背景保持宽高比缩放，再中心裁剪。首帧真值 matte 取 $\alpha>0.5$，用 $15\times15$ 椭圆核做形态学闭运算得到目标掩码。MatAnyone 2 在 $2560\times1440$ 推理，放大到 4K 评分。[附录 B.1][p10]
- **HHM2K。** 2,000 张图独立推理。真值 matte 以 $\alpha>0$ 取掩码，宽高分别降为原图的四分之一，用最近邻插值恢复原尺寸，再以 $15\times15$ 椭圆核做闭运算。各方法共用来源相同的提示，对可变尺寸输入统一限制长边 1920 像素。[附录 B.1][p10]

<span class="note-caption">表 B1 · 定量评估的输入设置。在原始分辨率下，HHM2K 尺寸最大的图像会超出 MatAnyone 2 和 MaGGIe + SAM2 的 GPU 显存。因此 HHM2K 的所有可变尺寸输入都将长边限制在 1920 像素，各方法都在原始标注大小计分。SnapMat 在 $512\times288$ 使用粗输出。MatAnyone 2 在第一帧额外执行 10 次迭代。MaGGIe 使用 SAM2 传播的掩码，按三帧窗口运行。</span>

![SnapMat、SAM2Matting、MatAnyone 2 与 MaGGIe + SAM2 分别在视频和 HHM2K 采用的输入尺寸或协议](/snapmat/tab-b1.png)

所有视频只给首帧提示。SAM2Matting 视频沿用官方协议，HHM2K 处理网格固定为 $1008\times1008$。MaGGIe 通过 SAM2 提供后续帧的掩码。SnapMat 各设定用同一最终检查点，两个低分辨率视频设定只返回粗 alpha，1080p、4K 和 HHM2K 启用细化。各方法的提示来源相同，内部输入尺寸和迭代策略依各自协议。[原文 §5.2][p6] · [表 B1][p10]

将预测恢复到标注尺寸并限制在 $[0,1]$ 后，在整张标注网格上计分。视频先在段内平均，再让每段等权。首帧参加空间指标，dtSSD 计零但仍在帧数分母中。HHM2K 每张图等权。**五项误差都越低越好。** MAD 看逐像素绝对误差，MSE 看平方误差，对较大的偏差更敏感。Grad 比较边缘的梯度结构，Conn 比较前景的连通性。dtSSD 看预测和真值的逐帧 alpha 变化是否相符，只报告于视频。[附录 B.1][p10]

### 定量对比和细节表现

<span class="note-caption">表 1 · 定量对比。按四舍五入前的数值选出最优结果，以粗体显示。所有 HHM2K 输入的长边限制为 1920 像素，输出上采样到原始图像大小计分。VideoMatte240K（$3840\times2160$）块报告 VM4K 结果，构建和推理设置见原文 §5.2。</span>

![六种评估设定下四个方法的 MAD、MSE、Grad、Conn 与视频 dtSSD，1080p VM240K 和 VM4K 有指标由 MatAnyone 2 领先](/snapmat/tab1.png)

- **YouTubeMatte $512\times288$。** SnapMat 的五项均最低。MAD 为 1.91，SAM2Matting、MaGGIe + SAM2、MatAnyone 2 分别为 3.74、3.46、2.30。Grad 为 0.33，基线分别为 1.46、0.88、0.78。dtSSD 为 1.00，基线为 2.01、1.53、1.45。这组结果来自粗路径。[表 1][p6]
- **YouTubeMatte 1080p。** SnapMat 的 MAD、MSE、Grad、Conn、dtSSD 为 1.27、0.28、3.58、2.22、1.22，仍全部最低。对 SAM2Matting 和 MaGGIe + SAM2，MAD 分别从 3.13、2.73 降到 1.27。MatAnyone 2 的 MAD 为 1.68、dtSSD 为 1.55。三种基线中 MaGGIe 的 Grad 最低（7.32），另外两者为 13.01、7.46。[表 1][p6]
- **VM240K $512\times288$。** SnapMat 五项最低（4.24、0.19、0.18、0.11、0.80）。MatAnyone 2 的 MAD 和 Conn 是基线中最低的 4.73、0.20，MaGGIe + SAM2 的 MSE、Grad、dtSSD 是基线中最低的 0.36、0.35、1.08。SAM2Matting 的 MAD 为 4.94、dtSSD 为 1.52。[表 1][p6]
- **VM240K 1080p。** SnapMat 的 MSE、Grad、dtSSD 为 0.21、2.88、1.11，略优于 MatAnyone 2 的 0.22、2.96、1.13，也低于 MaGGIe + SAM2 的 0.29、3.71、1.23 和 SAM2Matting 的 0.50、6.77、1.74。MAD、Conn 则由 MatAnyone 2 的 4.02、1.47 领先，SnapMat 为 4.08、1.52。[表 1][p6]
- **VM4K。** SnapMat 的 MAD、MSE、Conn、dtSSD 为 3.81、0.15、4.49、1.04，MatAnyone 2 为 3.84、0.19、4.84、1.07。Grad 排名反过来，MatAnyone 2 的 7.69 低于 SnapMat 的 8.05。MaGGIe + SAM2 与 SAM2Matting 的 Grad 分别为 14.13、22.18，MAD 为 4.25、4.60。此处比较的是同一标注网格上的输出，MatAnyone 2 实际在 1440p 推理。[表 1][p6]
- **HHM2K，长边限制 1920。** SnapMat 的 MAD、MSE、Grad、Conn 为 3.19、0.79、22.44、39.25，四项均最低。SAM2Matting 为 4.32、1.27、34.18、56.37，是 MAD、MSE、Conn 的第二名。MatAnyone 2 为 8.87、5.52、31.35、108.63，Grad 排第二。MaGGIe + SAM2 为 10.66、6.76、36.86、148.55。[表 1][p6]

![发丝、人物与手持物、球拍网线三组对比，图中并列 SAM2Matting、MaGGIe、MatAnyone 2、SnapMat 和真值](/snapmat/fig6.jpg)

<p class="note-caption">图 6 · 精细结构与目标完整性的定性比较。嵌入的小图和箭头标出细节。</p>

图 6 的第一组看细发有没有粘成整片，第二组看指定的关联物是否仍完整，第三组看球拍线条和网孔能否同时保留。右列真值能区分完整保留目标和单纯增加边缘纹理这两种现象。[原文图 6][p7]

<details>
<summary>图 B3、B5、B6 · 高分辨率细节与跨帧结果</summary>

![HHM2K 的眼睫毛和散飞发丝对照，由同一原图位置裁出 SnapMat、SAM2Matting、MatAnyone 2 和 MaGGIe 的预测](/snapmat/fig-b3.jpg)

<p class="note-caption">图 B3 · HHM2K 上的睫毛（上）和散飞发丝（下）。红框标出右侧放大的 RGB 区域。每个网格的上排展示 SnapMat 和 SAM2Matting 的 alpha 裁剪，下排展示 MatAnyone 2 和 MaGGIe + SAM2（标为 MaGGIe）的 alpha 裁剪。</p>

裁剪坐标、放大倍率和灰度范围一致。上排可比较是否保留独立的睫毛突起，下排可比较散发与大块前景之间的间隔是否仍透出背景。[附录 B.3][p12]

![两段 YouTubeMatte 视频各展示四个时刻，四个模型逐行对照头部细结构及遮挡附近的 matte](/snapmat/fig-b5.jpg)

<p class="note-caption">图 B5 · YouTubeMatte 采样帧对比。虚线分隔两个视频示例，每组四列分别对应四个采样时刻。各行展示 RGB 以及 MaGGIe + SAM2、MatAnyone 2、SAM2Matting 和 SnapMat 的 alpha。上方示例展示头部附近的细结构，下方示例的绿框标出遮挡附近的局部细节。</p>

上半看头部附近的细结构在不同帧是否仍可辨认。下半沿四列看人物与遮挡物相接处的局部取舍。图中只抽了四个时刻，完整视频的时间变化误差见表 1。[原文图 B5][p14]

![两段生成的百帧视频分别包含户外拉伸和室内跳舞，按时间采样展示 RGB 与 SnapMat alpha](/snapmat/fig-b6.jpg)

<p class="note-caption">图 B6 · SnapMat 在生成的 100 帧视频上的预测。上方为户外拉伸，下方为室内跳舞。每组从左到右为四个采样时刻，上排是输入 RGB，下排是对应的预测 alpha。这些视频仅用于展示推理，不用于训练。</p>

把拉伸人物从站姿到贴近地面的几个时刻连起来看，前景仍跟着人体轮廓。舞蹈样例可以对照大幅变姿时四肢是否跟住。这两段是长序列推理示例，训练用的 REALM 片段每段四帧。[原文图 B6][p15]

</details>

### 推理速度与显存

<span class="note-caption">表 2 · 推理效率和显存使用。灰色值表示 SAM2Matting 在固定 $1008\times1008$ 网格推理后缩放输出，并非原分辨率推理。OOM 表示该分辨率下 GPU 显存不足。</span>

![RTX 4090 与 5090 上，四个方法在四档分辨率的稳态 FPS 和峰值已分配显存](/snapmat/tab2.png)

<p class="note-caption">表 D1 · 速度评估的运行设置。</p>

![SnapMat 和 MaGGIe + SAM2 采用混合精度，SAM2Matting 使用 BF16 与固定方形网格，MatAnyone 2 使用 FP16](/snapmat/tab-d1.png)

两张卡上各方法跑同一个 100 帧视频和首帧掩码，不使用模型编译。计时从准备好的 GPU 输入开始，包含推理、更新记忆和恢复输出尺寸，排除加载模型、解码、输入准备与文件写入。每次重置视频状态并给首帧掩码，共跑三次，在第 33–96 帧（64 帧）测速，取第 2、3 次的 FPS 算术平均。SnapMat 在 $1024\times1024$ 走粗路径，更高档启用细化且稀疏卷积用 FP32。SAM2Matting 用固定网格和 BF16，MatAnyone 2 不限输入尺寸、用 FP16，MaGGIe + SAM2 在原尺寸用 FP32／BF16。[原文 §5.3][p7] · [附录 D.1][p19]

RTX 5090 上，SnapMat 在 $1024\times1024$ 为 34.43 FPS，低于 MatAnyone 2 的 43.00 FPS。到 1080p，SnapMat 为 24.16 FPS、1.78 GB，MatAnyone 2 为 18.82 FPS、5.82 GB，MaGGIe + SAM2 为 7.86 FPS、4.65 GB。到 4K，SnapMat 为 21.76 FPS、2.11 GB，MaGGIe + SAM2 为 2.40 FPS、14.50 GB，MatAnyone 2 在 1440p 已达到 17.35 GB，4K 两卡均 OOM。SAM2Matting 的 4K 输出在 5090 上为 17.46 FPS、3.00 GB，模型输入仍是固定网格。4090 上的 4K 对照为 SnapMat 16.57 FPS、SAM2Matting 12.91 FPS、MaGGIe + SAM2 1.69 FPS。表中 GB 为峰值已分配显存。[表 2][p7]

<details>
<summary>表 D2、D3 与图 D1、D2 · 多视频、稀疏负载及模块计时</summary>

<span class="note-caption">表 D2 · RTX 4090 上测得 SnapMat 在 50 段 YouTubeMatte 视频中的吞吐和延时。推理前将 1080p 视频上采样到 $3840\times2160$。</span>

![50 段视频的稳态与全帧吞吐、平均和分位延时、峰值已分配及峰值保留显存](/snapmat/tab-d2.png)

每段 100 帧，完整模型各跑三次。第 2、3 次共 $50\times2\times64=6400$ 个稳态帧，用总帧数除以总时间得 16.73 FPS，单视频为 16.57 FPS。包含启动帧后，用这两轮全部 10,000 帧计算得 16.55 FPS，三轮全部 15,000 帧则为 15.28 FPS。稳态 P95 延时在第 2–3 次为 61.30 ms，合并三次后为 76.64 ms。峰值分配、保留显存分别为 2.31、3.28 GB，和表 2 的单视频峰值有不同计量范围。[附录 D.2][p19]

![随机活跃点比例从百分之十增到百分之百时，4K 稀疏细化的显存曲线比 1080p 上升更快](/snapmat/fig-d1.png)

<p class="note-caption">图 D1 · 1080p 和 4K 下，稀疏细化分支的峰值已分配显存随活跃点比例的变化。</p>

![相同活跃点比例下 4K 的稀疏分支前向延迟高于 1080p，两条曲线均随活跃点增加而上升](/snapmat/fig-d2.png)

<p class="note-caption">图 D2 · 1080p 和 4K 下稀疏细化分支的延迟。每个点为相应活跃比例下 15 次前向的平均值，位置随机抽取。</p>

这两图在 4090 上独立测稀疏分支和残差头的开销，省略 SAM2 和视频记忆。活跃比例从 10% 到 100% 时，1080p 显存从 0.337 到 2.516 GB，4K 从 1.228 到 9.892 GB（十进制 GB）。两种分辨率的延迟分别从 3.01 到 32.23 ms、从 10.75 到 150.57 ms。随机点用于控制活跃比例，真实门控的分布和邻域结构会影响实际开销。[附录 D.3][p19]

<p class="note-caption">表 D3 · SnapMat 各模块的诊断计时（ms／帧）。计时间隔互有重叠。完整细化包含 DICE 和 SHARP，SHARP 包含残差头。</p>

![CUDA 事件分别测量 1080p、1440p、4K 的主干子模块和细化耗时，4K 图像编码为 29.68 毫秒](/snapmat/tab-d3.png)

4090 上用 CUDA 事件分模块测量稳态帧。DICE 三档为 12.82、12.13、12.47 ms，参考网格有上限，耗时接近。4K 最大单项是图像编码器的 29.68 ms，完整细化为 24.11 ms，其中 SHARP（含头）为 5.97 ms。对照图 D2 在满活跃率下单测得到的 150.57 ms，两者的活跃点分布和负载不同。表中模块区间重叠，不直接求和。含插桩的整帧区间为 77.64 ms，约 12.88 FPS，未插桩单视频为 16.57 FPS。[附录 D.4][p19]

</details>

## §4 消融实验

### DICE 与 SHARP 各带来什么

<p class="note-caption">表 3 · HHM2K 原始分辨率下的模块消融。各指标最优值以粗体显示。</p>

![只用主干、只加入 DICE、只加入 SHARP、两个模块全开四种配置的 MAD、MSE、Grad 和 Conn](/snapmat/tab3.png)

表 3 的四组在 HHM2K 原始分辨率下对比，初始化和更新步数匹配。仅 DICE 版用逐点映射替代 SHARP 特征块，保留共用的 $3\times3$ 稀疏残差头。仅 SHARP 版把 DICE 换成特征拼接和 $1\times1$ 卷积。两个单模块变体都保留相同的区域选择、残差合成和监督。纯主干行没有细化分支。[原文 §5.4][p8]

纯主干的 MAD、MSE、Grad、Conn 为 3.42、0.88、29.35、42.08。仅 DICE 为 3.35、0.85、28.50、40.46，仅 SHARP 为 2.95、0.74、17.96、33.56。最大的单模块收益来自 SHARP，尤其是 Grad。从 SHARP 版再加上 DICE 后，四项变为 2.89、0.71、17.41、32.64，说明更丰富的上下文能在稀疏局部修正之上再减少误差。作者报告完整模型相对纯主干，MAD 和 Grad 分别下降 15.57% 和 40.70%。[表 3][p8]

### 同一模型的输入分辨率与门控收益

<p class="note-caption">表 4 · HHM2K 和 VM240K 上的粗输出与细化输出。</p>

![同一最终检查点下，HHM2K 的粗输出、长边 1920 细化与原分辨率细化，以及 VM240K 上粗输出与细化对照](/snapmat/tab4.png)

表 4 固定完整 SnapMat 的同一个检查点，只改变关闭细化、细化输入限制为长边 1920、使用原始分辨率三个条件，所有预测回到标注尺寸评分。这里 HHM2K 的粗输出（MAD 3.47）来自完成联合训练的主干，表 3 的纯主干（MAD 3.42）来自单独训练的对照。HHM2K 上，三组 MAD、MSE、Grad、Conn 依次为 **3.47／0.88／28.15／42.09**、**3.19／0.79／22.44／39.25**、**2.89／0.71／17.41／32.64**。作者报告原分辨率相对长边 1920 的 MAD 和 Grad 分别再降低 9.32% 和 22.41%。主对比仍使用长边统一限制。VM240K 上细化使 MAD 从 4.18 到 4.08、Grad 从 3.07 到 2.88、Conn 从 1.63 到 1.52，MSE 和 dtSSD 在表中精度下持平（0.21、1.11）。[原文 §5.4][p8]

附录 B.1 用一个无编号公式检查**粗预测的错误集中在哪里**。先将同一前向得到的输出和门控去填充、对齐到标注网格，再逐图计算。

$$
C_i=\frac{\sum_{p\in G_i} e_{i,p}}{\sum_p e_{i,p}},
\qquad e_{i,p}=\lvert\alpha^c_{i,p}-\alpha^*_{i,p}\rvert.
$$

$i$ 是图像索引，$p$ 是像素索引，$e_{i,p}$ 是粗预测和真值的绝对偏差。$G_i$ 是该图对齐后的门控。分子把门控内的误差相加，分母是全图误差总量，$C_i$ 表示门控捕获的误差份额。只对分母非零的图像平均该份额。[附录 B.1][p10]

<details>
<summary>图 B1、B2、B4 · 门控统计、改动位置与五档细节对照</summary>

![统计 HHM2K 门控占全图百分之五、覆盖绝大多数粗 L1 误差，以及同一输出细化前后的全图 MAD](/snapmat/fig-b1.png)

<p class="note-caption">图 B1 · HHM2K 原始分辨率下的门控统计。（a）门控平均覆盖每张图 5.00% 的像素，包含 91.26% 的粗 L1 误差。只有门控像素可以改变，SHARP 同时使用这些像素的邻域。（b）细化前后的全图 MAD，降幅使用未四舍五入的数值计算。</p>

5.00% 是 $G$ 的像素占比，SHARP 在向外扩展后的 $\Omega$ 上计算。91.26% 来自上式的误差分布统计。另看图 B1(b)，全图 MAD 由 3.47 到 2.89，实际降低 16.81%。[原文图 B1][p10]

![从输入和粗 alpha 到门控、红蓝修正量、细化 alpha 的五列对照，下排放大同一束头发](/snapmat/fig-b2.jpg)

<span class="note-caption">图 B2 · 从粗预测到稀疏细化。从左到右为输入 RGB、粗 alpha、门控叠加图、带符号的输出修正量及细化 alpha。黄色标出门控，红色和蓝色分别表示 alpha 增大和减小。下排在五列中都将同一紫框区域放大 $3.2\times$。带符号的修正量 $\Delta\alpha=\alpha_{\mathrm{refined}}-\alpha_{\mathrm{coarse}}$ 是细化后输出 alpha 的变化量。</span>

图 B2 用同一束头发的区域检查哪里实际改了值。图注无编号式中的 $\alpha_{\mathrm{refined}}$、$\alpha_{\mathrm{coarse}}$ 分别是细化后和细化前的 alpha。两者相减等于应用门控、裁剪后的实际输出改变量，与式（4）中裁剪前的预测残差共用 $\Delta\alpha$ 这个记号。图例两端分别为 $\leq-0.25$、$\geq+0.25$，中点为未改变（0）。细发所在边沿在局部出现增减两种修正。[原文图 B2][p11]

![睫毛、发尾、散飞发丝和球拍线的五档分辨率裁剪，每档上下对照粗 alpha 和细化 alpha](/snapmat/fig-b4.jpg)

<span class="note-caption">图 B4 · 不同输入分辨率下的粗输出与细化细节。自上而下为睫毛、发尾、散飞发丝和球拍线。各示例左侧的 RGB 定位图用红框标出区域。右侧五列按输入尺度递增排列，用实际像素宽度 $\times$ 高度标注。上下两行分别为粗 alpha 和 SnapMat 细化后的 alpha。所示区域、展示尺寸与灰度范围一致。</span>

每列都映射到同一原图裁剪。对照球拍一组，先横着看提高输入分辨率带来的原图信息，再在同一列里看稀疏分支恢复了哪些网线、是否保留网孔。发丝和睫毛的裁剪用相同方式比较，与表 4 的分辨率趋势对应。[附录 B.4、图 B4][p13]

</details>

### 图像与四帧视频数据的作用

<p class="note-caption">表 5 · 固定更新预算的 SnapMat 数据组成消融。I 和 V 分别表示 REALM-Image10K 和 REALM-Video1K。</p>

![完整 SnapMat 在仅既有训练集、加入 REALM 图像、再加入 REALM 四帧视频三个设置下的误差](/snapmat/tab5.png)

完整模型架构和训练更新数固定，训练数据组成及采样比例一起变动。YouTubeMatte 1080p 上，只加 REALM 图像时，MAD、MSE、Conn 从 1.47、0.47、2.64 到 1.39、0.39、2.49。Grad 和 dtSSD 从 3.76、1.23 小幅升到 3.80、1.24。再加四帧视频后，五项最低（MAD 1.27、MSE 0.28、Grad 3.58、Conn 2.22、dtSSD 1.22）。相对只用既有数据，原文报告 MAD、MSE、dtSSD 分别下降 13.50%、39.55%、1.24%。这些百分比与直接用表中已四舍五入的数值计算略有出入。[原文 §5.5、表 5][p8]

原分辨率 HHM2K 上，既有数据的 MAD、MSE、Grad、Conn 为 3.08、0.79、19.33、35.35。加入图像后为 2.90、0.72、17.74、32.72，进一步加入视频后为 2.89、0.71、17.41、32.64。静态图像基准的大部分收益已在加入图像时出现，四帧监督对 YouTubeMatte 的细节和时间指标带来了进一步收益。[表 5][p8]

<p class="note-caption">表 6 · 使用 SAM2 主干在 YouTubeMatte 上比较视频数据，每组有 4,000 个源帧。</p>

![以相同 4000 个源帧训练主干后，REALM-Video1K 与 VM240K 在两个 YouTubeMatte 分辨率下的得分](/snapmat/tab6.png)

这一组只训练主干，从同一 SAM2.1 Hiera-L 权重开始，各训练 18,000 步。VM240K 取 40 段、每段 100 帧，分成不重叠的四帧片段。REALM 取 1,000 个四帧短片。两组均有 4,000 个源帧，训练都从片段取两帧并仅在第一采样帧给掩码。$512\times288$ 下，VM240K 对照的五项误差为 5.41、0.61、0.57、0.34、1.25，REALM 为 2.39、0.41、0.39、0.26、1.19。1080p 下，VM240K 为 4.82、0.51、5.85、3.77、1.41，REALM 为 1.70、0.32、4.44、2.79、1.33。作者报告 dtSSD 分别下降 4.77% 和 5.75%。这个对照固定帧数、训练预算和取帧协议，同时保留了两种数据在场景来源和内容多样性上的差异。[原文 §5.5、表 6][p8]

## §5 局限性

- **细化受粗预测范围约束。** 门控外的漏抠或误抠在细化网格上仍沿用粗预测。图 B1 显示 HHM2K 上大部分粗预测误差落在门控内，具体表现仍取决于粗主干能否找到目标和过渡区域。[式（2）–（4）][p4] · [图 B1][p10]
- **吞吐随活跃区域和计时口径变化。** 21.76 FPS 来自 RTX 5090 单视频稳态测量。RTX 4090 的多视频峰值分配显存高于单视频，受控的活跃点实验显示，活跃点增多时，细化分支的显存占用和延时都上升。[表 2][p7] · [附录 D][p19]
- **四帧监督给出短时间范围内的证据。** REALM 的图层由各帧独立生成，复核以四帧为单位。等帧数实验还伴随两个来源的内容差异。图 B6 提供两段 100 帧生成视频的推理示例，视频量化结论应以表 1、5、6 对应的协议为准。[原文 §4][p5] · [表 5、6][p8] · [图 B6][p15]

[abs]: https://arxiv.org/abs/2611.37667v1
[paper]: https://arxiv.org/pdf/2611.37667v1
[project]: https://snapmat.github.io/
[realm]: https://huggingface.co/datasets/wuweizhe256/REALM
[p2]: https://arxiv.org/pdf/2611.37667v1#page=2
[p3]: https://arxiv.org/pdf/2611.37667v1#page=3
[p4]: https://arxiv.org/pdf/2611.37667v1#page=4
[p5]: https://arxiv.org/pdf/2611.37667v1#page=5
[p6]: https://arxiv.org/pdf/2611.37667v1#page=6
[p7]: https://arxiv.org/pdf/2611.37667v1#page=7
[p8]: https://arxiv.org/pdf/2611.37667v1#page=8
[p9]: https://arxiv.org/pdf/2611.37667v1#page=9
[p10]: https://arxiv.org/pdf/2611.37667v1#page=10
[p11]: https://arxiv.org/pdf/2611.37667v1#page=11
[p12]: https://arxiv.org/pdf/2611.37667v1#page=12
[p13]: https://arxiv.org/pdf/2611.37667v1#page=13
[p14]: https://arxiv.org/pdf/2611.37667v1#page=14
[p15]: https://arxiv.org/pdf/2611.37667v1#page=15
[p16]: https://arxiv.org/pdf/2611.37667v1#page=16
[p17]: https://arxiv.org/pdf/2611.37667v1#page=17
[p18]: https://arxiv.org/pdf/2611.37667v1#page=18
[p19]: https://arxiv.org/pdf/2611.37667v1#page=19
[site-html]: https://github.com/karsaaaakkk/snapmat-site/blob/31aa81e23781262cab3288f8d78b27b97ca99940/index.html#L15-L27
[site-content]: https://github.com/karsaaaakkk/snapmat-site/blob/31aa81e23781262cab3288f8d78b27b97ca99940/content.js#L1
[site-app]: https://github.com/karsaaaakkk/snapmat-site/blob/31aa81e23781262cab3288f8d78b27b97ca99940/app.js#L56-L67
[site-gate]: https://github.com/karsaaaakkk/snapmat-site/blob/31aa81e23781262cab3288f8d78b27b97ca99940/gate-inspector.js#L15-L76
[site-tile]: https://github.com/karsaaaakkk/snapmat-site/blob/31aa81e23781262cab3288f8d78b27b97ca99940/gate-inspector.js#L41-L50
