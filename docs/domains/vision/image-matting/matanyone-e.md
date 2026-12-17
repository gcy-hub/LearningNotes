---
type: paper
tags: ['Efficiency', 'Distillation']
status: reading
summary: 'We present MatAnyone-E, an efficient extension of MatAnyone 2 that focuses computation where it is most needed.'
models: ['MatAnyone-E', 'MatAnyone 2']
---

# MatAnyone-E（用稀疏记忆传播加速高分辨率视频抠图）

> [arXiv v1 全文及附录][paper] · [项目页与视频][project] · [官方代码][repo] · [评测说明][eval]
>
> **精读进度**
>
> - 🔄 §1 引言
> - 🔄 §2 方法
> - 🔄 §3 对比实验
> - 🔄 §4 消融实验
> - 🔄 §5 局限性

::: tip 发表信息
- **预印本首发**　2026 年 10 月 26 日 16:43:41 UTC。[arXiv v1][abs]
- **投稿状态**　OpenReview 公开记录显示为 ICLR 2027 Conference Submission，编号 4202。暂未查到录用或正式发表记录。引用采用署名的 arXiv v1。[OpenReview][openreview]

```bibtex
@misc{wang2026matanyonee,
    author        = {Wang, Shuyun and Zhou, Shangchen and Yang, Peiqing and Dai, Yuekun and Yu, Xin and Loy, Chen Change},
    title         = {{MatAnyone-E}: Sparse Memory Propagation for Efficient High-Resolution Video Matting},
    year          = {2026},
    eprint        = {2610.35724v1},
    archivePrefix = {arXiv},
    primaryClass  = {cs.CV},
    url           = {https://arxiv.org/abs/2610.35724v1}
}
```
:::

## §1 引言

给模型一段视频，在第一帧圈出想抠的人或物，模型要为每一帧输出一张 alpha matte。每个像素的 alpha 表示有多不透明，取值从 0 到 1。头发和运动模糊会留下介于两者之间的过渡。视频抠图还得跟住同一个目标，避免轮廓和细节随帧跳动。[原文 §1–2](https://arxiv.org/pdf/2610.35724v1#page=2)

MatAnyone 2 通过质量评估器 MQE、真实视频数据 VMReal 和参考帧训练改善抠图质量。MatAnyone-E 沿用它的记忆式框架，把问题转到高分辨率推理上。当前帧的每个查询都要在历史帧里找对应位置。输入变大时，查询和每张历史特征图都会变大，即使记忆帧数不变，匹配成本也会快速上升。解码器把特征逐级放大到原图尺寸，也有一笔开销。SparseMat 一类方法已经会选择性细化 matte，MatAnyone-E 则从更早的时序记忆匹配入手。[MatAnyone 2 精读](./matanyone2) · [原文 §1–2](https://arxiv.org/pdf/2610.35724v1#page=2)

![图 1 左侧对照 4K 延迟和峰值显存，右侧对照眼镜边框与发丝的 alpha 局部](/matanyone-e/fig1.png)

<span class="note-caption">图 1 · 在 NVIDIA A800-SXM4-80GB 上对真实场景进行 4K 推理。MatAnyone-E（本文方法）相较于显存不足的 MatAnyone 2，估计实现 $7.4\times$ 的加速，峰值 GPU 显存占用降至约 $1/13.1$。通过直接处理原生 4K 输入，本文方法比 VideoMaMa 和 SAM2Matting 保留了更精细的细节和边界。</span>

图 1 左侧的 MatAnyone 2 柱来自短记忆测量后的外推，右侧展示眼镜和头发附近的真实画面。表 2 中，MatAnyone-E 在同一张 A800 上以原生 4K 运行，测得 **8.1 FPS、6.08 GB**。三个 1080p 基准上，它与 MatAnyone 2 的 MAD 差距均不超过 0.04，MSE 均下降，边界梯度误差则随数据集而变。[原文图 1](https://arxiv.org/pdf/2610.35724v1#page=1) · [表 1–2](https://arxiv.org/pdf/2610.35724v1#page=6)

- **稀疏记忆传播（SMP）。** 先做一遍便宜的低分辨率匹配，用读出的特征判断哪里需要细查，同时复用匹配权重选择值得搜索的历史位置。在原生特征尺度只匹配这两组位置，其余地方沿用粗结果。[原文 §3.2](https://arxiv.org/pdf/2610.35724v1#page=5)
- **轻量解码器（LD）。** 按各级运行开销选择卷积和通道宽度，用 MatAnyone 2 解码器的中间特征指导训练。剪枝节省的是历史检索，轻量解码仍能减少整幅图的重建成本。[原文 §3.3](https://arxiv.org/pdf/2610.35724v1#page=6)

## §2 方法

### Pipeline 总览

![图 2 当前帧经编码后进入稀疏记忆传播与对象 Transformer，轻量解码器输出 alpha 并回写记忆，下方展开查询剪枝、记忆剪枝和四级蒸馏](/matanyone-e/fig2.png)

<p class="note-caption">图 2 · MatAnyone-E 总览。（a）MatAnyone-E 保留 MatAnyone 2 的主架构，以稀疏记忆传播和轻量解码器替换其记忆传播和解码器。（b）低分辨率（LR）传播估计不确定性和查询与记忆的亲和度，为高分辨率（HR）匹配选择查询位置和相关记忆。HR 传播只匹配所选的查询与记忆，其他位置复用上采样后的 LR 读出。（c）轻量解码器在低分辨率阶段采用深度可分离卷积块，在后续阶段采用更窄的密集卷积。设计由逐级延迟测量指导，并通过 MatAnyone 2 解码器进行特征蒸馏训练。</p>

1. 首帧前景掩码指定目标。编码器将当前 RGB 帧 $I_t$ 变成图像特征 $F_t$，匹配分支由当前特征产生查询，并从历史 alpha 记忆中读出与目标相关的特征。[原文图 2(a)](https://arxiv.org/pdf/2610.35724v1#page=4)
2. 图 2(b) 中，LR 匹配同时产生粗读出和亲和度矩阵。粗读出帮助选出需要细查的位置，亲和度帮助缩小历史搜索范围。精细读出写回这些位置后，得到覆盖整张网格的记忆读出，再与上一帧传来的特征融合成 $P_t$。[原文 §3.1–3.2](https://arxiv.org/pdf/2610.35724v1#page=4)
3. 对象 Transformer 进一步结合对象级记忆，形成解码器输入 $O_t$。轻量解码器逐级放大特征，输出当前帧 $M_t$。值编码器用预测 alpha 生成值特征 $V_t$，供下一帧传播，并按配置写入历史记忆。[原文图 2(a)](https://arxiv.org/pdf/2610.35724v1#page=4) · [官方推理循环与写入](https://github.com/Shuyun-Wang/MatAnyone-E/blob/6580e23b4bd8271c05212d914138b0d885201deb/matanyone_e/inference/inference_core.py#L364-L392)
4. 图 2(c) 的冻结教师只在训练阶段提供中间特征。学生接收相同上游表示，优化四级特征蒸馏和抠图目标。推理时只运行学生并移除训练用通道适配器。[原文 §3.3–4](https://arxiv.org/pdf/2610.35724v1#page=6)

### 从 MatAnyone 2 的密集读记忆出发

本节的 HR 是编码器记忆特征的原生网格。解码从输入的 $1/16$ 尺度开始。LR 再对这张网格做 $s$ 倍空间下采样。省略 batch、对象两个维度后，当前帧查询为 $Q_t\in\mathbb R^{N_q\times C_k}$，历史键为 $K_m\in\mathbb R^{N_m\times C_k}$，历史值为 $V_m\in\mathbb R^{N_m\times C_v}$。$N_q$ 是当前帧位置数，$N_m$ 是跨记忆帧的位置数，$C_k$ 和 $C_v$ 分别是键与值的通道数。键用于找位置，值是实际带回来的抠图特征。[原文 §3.1](https://arxiv.org/pdf/2610.35724v1#page=4)

$$
A_t=\operatorname{Norm}_{m}\!\left(\operatorname{Sim}(Q_t,K_m)\right),
\qquad V_t^m=A_tV_m.
\tag{1}
$$

$\operatorname{Sim}$ 用基线的距离相似度为每个查询与每个历史键打分，$\operatorname{Norm}_m$ 对每个查询保留最高的 $k$ 个分数，再沿历史位置做 softmax。亲和度矩阵 $A_t\in\mathbb R^{N_q\times N_m}$ 的每一行用来加权历史值，得到该查询位置的读出 $V_t^m$。top-$k$ 限制的是最终参与加权的历史位置。找这 $k$ 个位置时仍要算过全部 $N_qN_m$ 对。[原文式（1）](https://arxiv.org/pdf/2610.35724v1#page=4)

$$
P_{t,i}=U_{t,i}V_{t,i}^{m}+(1-U_{t,i})V_{t-1,i}.
\tag{2}
$$

$i$ 是当前网格位置，$P_{t,i}$ 是送给下游的融合特征，$V_{t,i}^m$ 是这次检索到的特征，$V_{t-1,i}$ 是上一帧传来的特征。预测器从检索结果等输入估计 $U_{t,i}\in[0,1]$。它衡量此处有多依赖新读出的记忆，与时序 alpha 变化有关。值小就更多沿用上一帧，值大就更多采用这次的读出。<mark class="hl-key">「不确定性」在式（2）中表示时间融合权重。</mark>[原文式（2）](https://arxiv.org/pdf/2610.35724v1#page=4)

### 稀疏记忆传播（SMP）

如果要用 $U_t$ 决定哪里值得精细匹配，就得先拿到一个读出才能预测它。SMP 在粗网格上先得到这份读出，同一次匹配还留下可用于筛选历史位置的亲和度。[原文 §3.2](https://arxiv.org/pdf/2610.35724v1#page=5)

**LR 传播。** 把当前查询和每一帧的记忆键、值都沿空间下采样 $s$ 倍，保留记忆的时间维度，再在两张粗网格间做密集匹配。

$$
A_t^{\downarrow s}=\operatorname{Norm}_{m}\!\left(
\operatorname{Sim}(Q_t^{\downarrow s},K_m^{\downarrow s})\right),
\qquad V_t^{m\downarrow s}=A_t^{\downarrow s}V_m^{\downarrow s}.
\tag{3}
$$

上标 $\downarrow s$ 表示 $s$ 倍空间下采样，两侧的位置数各约为原来的 $1/s^2$，需要打分的位置对约为原来的 $1/s^4$。$A_t^{\downarrow s}$ 保留查询与历史位置之间的关系，供记忆剪枝使用。$V_t^{m\downarrow s}$ 已经把历史值汇总为当前网格，供不确定性预测和读出重建使用。这里沿用正文的归一化符号，公开代码的最粗层归一化见本节末。[原文式（3）](https://arxiv.org/pdf/2610.35724v1#page=5)

**查询剪枝（QP）。** 正文把当前与上一帧的粗尺度特征记为 $K_t^{\downarrow s}$、$K_{t-1}^{\downarrow s}$，与 LR 读出一起用于估计 $U_t^{\downarrow s}$。用阈值 $\tau$ 选出需要更精细读出的位置。

$$
\mathrm{idx}_{Q_t}^{\downarrow s}=\bigl\{i\;\big|\;U_{t,i}^{\downarrow s}>\tau\bigr\}.
\tag{4}
$$

$\mathrm{idx}_{Q_t}^{\downarrow s}$ 是选中的 LR 位置集合。每个位置对应 HR 网格中一块 $s\times s$ 的区域，这些区域内的 $n_q$ 个查询组成 $Q_t^p\in\mathbb R^{n_q\times C_k}$。$p$ 表示经过选择的子集。阈值控制的是权重大小，因此每帧被选中的查询数可以不同。图 4 展示轮廓之外的细结构也会被选中。[原文式（4）](https://arxiv.org/pdf/2610.35724v1#page=5)

**记忆剪枝（MP）。** 用选中的查询给粗尺度历史位置排优先级，减少每个精细查询要查的范围。

$$
w_j=\max_{i\in\mathrm{idx}_{Q_t}^{\downarrow s}}\bigl(A_t^{\downarrow s}\bigr)_{i,j}.
\tag{5}
$$

$j$ 遍历粗尺度记忆的位置，包含各历史帧。$w_j$ 取该位置对所有入选查询中的最大亲和度。只要对其中一个查询很有用，就有机会保留。取排名最高的 $\rho$ 比例，将对应的 HR 键和值收集为 $K_m^p$、$V_m^p$。<mark class="hl-trick">记忆剪枝只影响当前读操作</mark>，持久记忆库仍按原来的方式写入和维护。[原文式（5）](https://arxiv.org/pdf/2610.35724v1#page=5)

**HR 传播与读出重建。** 对选出的精细查询和历史位置重新算相似度和加权读出。

$$
A_t^p=\operatorname{Norm}_{m}\!\left(\operatorname{Sim}(Q_t^p,K_m^p)\right),
\qquad V_t^p=A_t^pV_m^p.
\tag{6}
$$

$A_t^p$ 的行对应入选的 $n_q$ 个查询，列对应入选的 $n_m$ 个精细记忆位置。$V_t^p$ 使用这一轮算出的精细权重汇总 $V_m^p$，所以可以恢复同一粗格内不同位置的差别。接着把它写到当前帧的对应位置。

$$
V_{t,i}^{m}=\begin{cases}
V_{t,i}^{p}, & i\text{ is selected},\\[2pt]
[\operatorname{Up}_s(V_t^{m\downarrow s})]_i,&\text{otherwise}.
\end{cases}
\tag{7}
$$

$\operatorname{Up}_s$ 将粗读出沿空间放大 $s$ 倍，覆盖整张网格。被选中的 $i$ 用新的精细值覆盖，其余 $i$ 保留放大后的粗值。此时再在 HR 网格重估不确定性，用式（2）融合上一帧值。这次融合面对的是重建后完整的读出。正文把匹配量从密集的 $N_qN_m$ 对拆为粗匹配的约 $N_qN_m/s^4$ 对和精细匹配的 $n_qn_m$ 对，总计约 $N_qN_m/s^4+n_qn_m$ 对。候选筛选、重建、解码和访存的成本还需看实际计时。[原文式（6）–（7）](https://arxiv.org/pdf/2610.35724v1#page=5)

### 多级稀疏传播

<span class="note-caption">算法 1 · 多级稀疏记忆传播。$X^{\downarrow s}$ 表示 $s$ 倍空间下采样（$X^{\downarrow 1}=X$）。$\operatorname{Up}_r$ 表示 $r$ 倍空间上采样。$\operatorname{Unc}$ 为沿用的不确定性预测器。$c(i)$ 为包含 $i$ 的 $s_0$ 网格位置。$X[\mathcal I]$ 表示 $X$ 中落在 $\mathcal I$ 所覆盖区域内的条目。只有一级时（$L=1$，$s_0=s$），退化为正文形式。</span>

![算法 1 原文步骤，从特征网格预算决定尺度，到各尺度计算不确定性、筛选查询与记忆、匹配并覆盖读出](/matanyone-e/alg1.png)

- **第 1–8 行，确定尺度。** 原生查询网格为 $H\times W$，$M$ 是最粗查询网格允许的空间位置数。从 $s\gets2$ 起，只要 $\lceil H/s\rceil\lceil W/s\rceil>M$，就令 $s\gets2s$。返回 $(s,s/2,\ldots,2,1)$ 作为 $(s_0,\ldots,s_L)$。$s_L=1$ 表示回到原生网格。正文 4K 实验使用 $M=4096$，顺序为 $4\rightarrow2\rightarrow1$。[附录 A，第 12–13 页](https://arxiv.org/pdf/2610.35724v1#page=12)
- **第 9–12 行，得到粗读出与当级门控。** 在 $s_0$ 级套用式（3），保存 $A_t^{\downarrow s_0}$ 与 $V_t^{m\downarrow s_0}$。对第 $\ell$ 次细化，用上一尺度读出 $V_t^{m\downarrow s_{\ell-1}}$ 经 $\operatorname{Unc}$ 得到 $U_t^{\downarrow s_{\ell-1}}$。算法把预测器的其他输入省写在调用里。[附录 A，算法 1](https://arxiv.org/pdf/2610.35724v1#page=12)
- **第 13–17 行，筛选两侧位置。** 阈值得到 $\mathcal I=\{i\mid U_{t,i}^{\downarrow s_{\ell-1}}>\tau\}$，在细一级的特征中取 $Q_t^p\gets Q_t^{\downarrow s_\ell}[\mathcal I]$。为了复用最粗层的亲和度，先将 $i$ 映回 $c(i)$，再以 $w_j\gets\max_{i\in\mathcal I}(A_t^{\downarrow s_0})_{c(i),j}$ 给最粗记忆打分。$\mathcal J$ 是按 $w_j$ 排名前 $\rho$ 比例的集合。将它覆盖到 $s_\ell$ 级取 $K_m^p\gets K_m^{\downarrow s_\ell}[\mathcal J]$、$V_m^p\gets V_m^{\downarrow s_\ell}[\mathcal J]$。[附录 A，算法 1](https://arxiv.org/pdf/2610.35724v1#page=12)
- **第 18–23 行，算精细值并写回。** 对当前的子集执行式（6）。用 $\operatorname{Up}_{s_{\ell-1}/s_\ell}$ 放大上一尺度读出作为底图，然后在 $V_t^{m\downarrow s_\ell}[\mathcal I]$ 写入 $V_t^p$。$s_{\ell-1}/s_\ell$ 是这一跳的放大倍数。循环结束返回 $V_t^m=V_t^{m\downarrow s_L}$，再做 HR 时间融合。[附录 A，算法 1](https://arxiv.org/pdf/2610.35724v1#page=12)

### 轻量解码器

两种解码器都执行 $1/16\rightarrow1/8\rightarrow1/4\rightarrow1/2\rightarrow1$，最终预测输入分辨率的 alpha。首两级使用 depthwise $3\times3$ 加 pointwise $1\times1$，先逐通道处理邻域，再混合通道。后两级保留密集卷积并缩窄通道。轻量解码主路径宽度从输入到输出前依次为 $[256,128,64,32,16]$。更大的特征图会带来更多读写，减少算术操作的卷积也可能因为算术强度下降而收不到同等延迟收益。[原文 §3.3–4](https://arxiv.org/pdf/2610.35724v1#page=6)

<p class="note-caption">表 8 · MatAnyone 2 解码器的逐级性能分析。AI 表示算术强度，“Regime”表示每个块受计算还是内存限制。</p>

![表 8 四个上采样块和最终 alpha 预测头的参数量、精度、硬件转折点、算术强度与瓶颈分类](/matanyone-e/table8.png)

算术强度（AI）衡量每搬运一单位数据能完成多少运算。表 8 把该数和对应精度的硬件转折点相比。FP16 Tensor Core 下，`up_16_8`、`up_8_4`、`up_4_2` 的 AI 为 530、461、265，都高于 153，基线三层归为计算受限。`up_2_1` 降到 71，`pred_mat` 在 FP32/TF32 下的 4.2 也远低于 76.5，两者为访存受限。设计只替换前两级，第三阶段的基线测量仍属计算受限。表 8 提供的是原解码器的瓶颈分类，未逐级列出替换后各种卷积的实测延迟。[附录 D，第 15–16 页](https://arxiv.org/pdf/2610.35724v1#page=15)

### 四级特征蒸馏与训练设置

冻结 MatAnyone 2 的原解码器，让它和轻量学生读取相同的上游特征。$F_l^T$ 和 $F_l^S$ 分别是教师、学生在第 $l$ 级的输出。通道不同才训练一个 $1\times1$ 适配器，把学生特征投影到教师通道数。$\widetilde F_l^S$ 表示对齐后的学生特征，通道一致时直接使用 $F_l^S$。图 2(c) 的 MSE 连线对应这四级中间表示的对齐。[原文 §3.3](https://arxiv.org/pdf/2610.35724v1#page=6)

$$
\mathcal L_{\mathrm{distill}}=\sum_{l=1}^{4}\left\|\widetilde F_l^S-F_l^T\right\|_2^2.
\tag{8}
$$

式（8）逐级累计学生和教师特征的平方偏差。它给缩窄后的解码器提供中间层监督，教师保持冻结。论文的总目标为下式，$\mathcal L_{\mathrm{mat}}$ 是沿用的 MatAnyone 2 抠图目标，$\lambda_{\mathrm{distill}}$ 控制中间监督的权重，设为 0.001。v1 未展开 $\mathcal L_{\mathrm{mat}}$ 的子项权重或各级偏差的具体归约方式。[原文式（8）与 §4](https://arxiv.org/pdf/2610.35724v1#page=6)

$$
\mathcal L=\mathcal L_{\mathrm{mat}}+\lambda_{\mathrm{distill}}\mathcal L_{\mathrm{distill}}.
$$

训练从预训练 MatAnyone 2 初始化，使用 **8 张 NVIDIA A800-80GB、总 batch size 16**。每个样本是连续 8 帧，随机裁成 $480\times480$。数据由既有视频抠图数据和 VMReal 训练集组成。v1 未枚举这里的既有训练集及混合比例，也未给出优化器、学习率、训练步数、主干冻结范围和训练期间的 SMP 调度。公布的 SMP 设置为 $s=2$、$\tau=0.15$、$\rho=0.15$，4K 使用附录 A 的多级设置。[原文 §4](https://arxiv.org/pdf/2610.35724v1#page=7) · [附录 A](https://arxiv.org/pdf/2610.35724v1#page=12)

### 官方代码的推理调用路径

代码链接固定在 `6580e23b4bd8271c05212d914138b0d885201deb`。仓库公开模型推理、评测脚本和权重入口。训练入口、四级蒸馏的损失实现和数据混合配置未见于该提交，训练部分以 v1 为准。[仓库快照][repo] · [README 发布说明](https://github.com/Shuyun-Wang/MatAnyone-E/blob/6580e23b4bd8271c05212d914138b0d885201deb/README.md#L43-L52)

**从视频到记忆。** `inference_matanyone_e.py` 构造 `InferenceCore`，首次 `step` 用给定掩码写入当前目标，`first_frame_pred=True` 调用首帧专用读出，将首帧提示细化为预测 alpha。随后用 `step(image)` 按帧处理。`step` 把输入补齐到 16 的倍数，取当前多尺度图像特征及 key、shrinkage、selection，进入 `_segment`。除初始化外，`_segment` 调 `MemoryManager.read`，然后用 `network.segment` 解码。首帧是永久记忆，配置总量为 5 帧，`mem_every: 5` 控制工作记忆更新间隔。不写历史库的帧仍会编码 `last_msk_value`，供下一帧时间融合。返回前去掉 padding。[入口第 132–159 行](https://github.com/Shuyun-Wang/MatAnyone-E/blob/6580e23b4bd8271c05212d914138b0d885201deb/inference_matanyone_e.py#L132-L159) · [`step` 第 280–313 行](https://github.com/Shuyun-Wang/MatAnyone-E/blob/6580e23b4bd8271c05212d914138b0d885201deb/matanyone_e/inference/inference_core.py#L280-L313) · [`_segment` 第 181–195 行](https://github.com/Shuyun-Wang/MatAnyone-E/blob/6580e23b4bd8271c05212d914138b0d885201deb/matanyone_e/inference/inference_core.py#L181-L195) · [记忆配置与首帧计数](https://github.com/Shuyun-Wang/MatAnyone-E/blob/6580e23b4bd8271c05212d914138b0d885201deb/matanyone_e/inference/memory_manager.py#L40-L52) · [配置文件](https://github.com/Shuyun-Wang/MatAnyone-E/blob/6580e23b4bd8271c05212d914138b0d885201deb/matanyone_e/config/eval_matanyone_config.yaml#L24-L55)

**从最粗匹配到精细替换。** `smp_levels` 实现算法 1 的空间预算。`_down_memory` 只对每帧空间做平均池化，边缘格子向上取整，`_up` 复制空间单元并裁到目标大小。官方最粗层走 `get_affinity`，内部调用 `do_softmax(similarity)`，对全部粗记忆位置归一化。正文式（3）沿用式（1）的 top-$k$ 定义。精细匹配才显式传 `top_k=self.top_k`，默认 30。代码里的相似度用通道选择权重和按键的 shrinkage 缩放距离分数，亲和度张量的排列是记忆位置在前、查询在后，所以读出使用值右乘亲和度。[尺度选择](https://github.com/Shuyun-Wang/MatAnyone-E/blob/6580e23b4bd8271c05212d914138b0d885201deb/matanyone_e/inference/memory_manager.py#L14-L20) · [池化与索引展开](https://github.com/Shuyun-Wang/MatAnyone-E/blob/6580e23b4bd8271c05212d914138b0d885201deb/matanyone_e/inference/memory_manager.py#L91-L130) · [相似度及归一化](https://github.com/Shuyun-Wang/MatAnyone-E/blob/6580e23b4bd8271c05212d914138b0d885201deb/matanyone_e/model/utils/memory_utils.py#L38-L95)

```python
selected = self._up(uncert[0, 0] > self.smp_tau, r, hs, ws)
readout = self._up(readout, r, hs, ws).contiguous()            # dense base: upsampled readout
```

这两行先展开查询选择，再构建当级粗底图。没有位置越过阈值就跳过该级精匹配。记忆剪枝将选区映回最粗网格，按最大亲和度保留候选。库里只有一帧时保留该帧的全部位置。公开推理按 batch 1 运行 SMP，特征网格短边折算到图像不足 720 px 或所在桶已接入长时记忆时走密集分支。720 px 由补齐后的特征网格乘 16 来判断。[SMP 原文片段与读出替换](https://github.com/Shuyun-Wang/MatAnyone-E/blob/6580e23b4bd8271c05212d914138b0d885201deb/matanyone_e/inference/memory_manager.py#L132-L170) · [分支判断](https://github.com/Shuyun-Wang/MatAnyone-E/blob/6580e23b4bd8271c05212d914138b0d885201deb/matanyone_e/inference/memory_manager.py#L269-L312)

**从门控到 alpha。** 公开版的 `UncertPred` 拼接上一帧与当前帧的像素特征、对齐到当级尺度的上一帧掩码，以及当前记忆读出减上一帧值特征的差。卷积结果经 sigmoid 变成 `prob`。在细化前，`prob` 与阈值比较。重建后，代码用原生网格再跑一次预测器，取连续 `prob` 按式（2）融合。融合结果与像素特征、sensory state 及上一帧掩码进入 `pixel_fusion`，再由 `readout_query` 结合对象记忆。`MaskDecoder` 使用四级跳连，前两级的 `out_conv` 和 `sensory_update.transform` 用 `DWConv`。alpha 头用 `pred_mat`，`segment` 将输出裁到 0–1。[不确定性预测器](https://github.com/Shuyun-Wang/MatAnyone-E/blob/6580e23b4bd8271c05212d914138b0d885201deb/matanyone_e/model/big_modules.py#L22-L42) · [最终融合与对象读出](https://github.com/Shuyun-Wang/MatAnyone-E/blob/6580e23b4bd8271c05212d914138b0d885201deb/matanyone_e/inference/memory_manager.py#L320-L342) · [解码器](https://github.com/Shuyun-Wang/MatAnyone-E/blob/6580e23b4bd8271c05212d914138b0d885201deb/matanyone_e/model/big_modules.py#L274-L375) · [输出裁剪](https://github.com/Shuyun-Wang/MatAnyone-E/blob/6580e23b4bd8271c05212d914138b0d885201deb/matanyone_e/model/matanyone_e.py#L259-L281)

## §3 对比实验

### 三个 1080p 质量基准

VideoMatte HR 和 YouTubeMatte HR 是合成基准的高分辨率子集，CRGNN 是真实视频基准。论文在 $1920\times1080$ 报告质量。CRGNN 跑完整视频，只在有 alpha 标注的帧评分。v1 未列出各子集的视频数，也未逐一披露表 1 各基线的掩码或 trimap 构造与推理参数。质量是对照 alpha 真值评分，未使用 MatAnyone 2 的 MQE 充当指标。[原文 §4](https://arxiv.org/pdf/2610.35724v1#page=7) · [官方评测说明][eval]

- **MAD、MSE 都越低越好。** MAD 衡量逐像素绝对误差的均值，MSE 用平方误差，对大偏差更敏感。官方脚本将两者乘以 $10^3$ 报告。[指标实现](https://github.com/Shuyun-Wang/MatAnyone-E/blob/6580e23b4bd8271c05212d914138b0d885201deb/evaluation/eval_hr.py#L150-L157)
- **Grad 越低越好。** 以高斯导数计算 alpha 的梯度幅度，对预测与真值做平方偏差求和再除以 1000。它关注边界和过渡的空间变化。默认高斯尺度为 1.4。[指标实现](https://github.com/Shuyun-Wang/MatAnyone-E/blob/6580e23b4bd8271c05212d914138b0d885201deb/evaluation/eval_hr.py#L160-L174)
- **dtSSD 越低越好。** 比较两次评测时刻之间预测和真值的 alpha 变化。脚本对变化差求均方根，再乘以 $10^2$。CRGNN 每隔 10 帧配对标注，dtSSD 的时间间隔随标注采样，不能直接和稠密标注视频的单帧间隔等同。[HR 指标实现](https://github.com/Shuyun-Wang/MatAnyone-E/blob/6580e23b4bd8271c05212d914138b0d885201deb/evaluation/eval_hr.py#L204-L209) · [CRGNN 取帧与评分](https://github.com/Shuyun-Wang/MatAnyone-E/blob/6580e23b4bd8271c05212d914138b0d885201deb/evaluation/eval_crgnn.py#L110-L173)

<span class="note-caption">表 1 · $1920\times1080$ 下的抠图质量比较。最好和次好的结果分别以带下划线的红色及橙色标出。括号内为相对 MatAnyone 2 的差值。</span>

![表 1 比较三个 1080p 基准上八种基线与 MatAnyone-E 的 MAD、MSE、Grad 和 dtSSD](/matanyone-e/table1.png)

读表时，MatAnyone 是首代记忆式模型，MatAnyone 2 是 MatAnyone-E 的直接基线。其他比较对象覆盖不同的时序与提示设计。RVM 用循环特征聚合，FTP-VM 联合传播 trimap 与抠图，MaGGIe 用注意力和稀疏卷积做掩码引导的实例抠图，GVM 用视频扩散先验，VideoMaMa 用生成先验将分割掩码转换为 matte，SAM2Matting 将视频跟踪接入抠图头。[原文 §2 与表 1](https://arxiv.org/pdf/2610.35724v1#page=3)

- **VideoMatte HR。** E 的 MAD/MSE/Grad/dtSSD 为 **4.14/0.25/3.22/1.17**。MatAnyone 2 的四项是 4.10/0.28/3.45/1.15，E 在 MSE 和 Grad 更低，MAD 和时间误差略高。首代 MatAnyone 的 4.24/0.33/4.00/1.19 最接近 E，MaGGIe 的 4.42/0.40/4.03/1.31 接近首代。RVM、FTP-VM、GVM、VideoMaMa、SAM2Matting 的 MAD 依次为 6.57、8.00、6.33、6.83、4.74，且三项其余指标也高于 E。[表 1](https://arxiv.org/pdf/2610.35724v1#page=6)
- **YouTubeMatte HR。** E 为 **1.62/0.45/6.13/1.48**，MatAnyone 2 为 1.61/0.50/7.14/1.53，两者领跑 MAD 和 MSE。VideoMaMa 的 MAD/MSE 为 2.46/1.28，其 Grad **4.68** 和 dtSSD **1.35** 是表中最优。首代 MatAnyone 为 1.99/0.71/8.91/1.65。MaGGIe 和 GVM 的 MAD/MSE 分别为 2.37/0.98 和 2.68/1.34。RVM、FTP-VM、SAM2Matting 的 MAD 分别为 4.37、6.49、3.16，MSE 分别为 2.25、4.58、1.50。[表 1](https://arxiv.org/pdf/2610.35724v1#page=6)
- **CRGNN。** E 为 **4.28/1.85/12.87/4.61**，MatAnyone 2 为 4.24/2.00/11.74/4.54。E 的 MSE 最低，基线更接近真值的梯度和时间变化。VideoMaMa 的 MSE/dtSSD 为 2.13/4.82，GVM 为 2.15/4.86。RVM 的 Grad 13.68 在除 MatAnyone 2 外的七个基线里最低，也低于 VideoMaMa 的 13.78。首代 MatAnyone 的 MAD/MSE 为 5.76/3.04，SAM2Matting 为 5.80/2.66，FTP-VM 为 6.64/3.54，MaGGIe 为 9.50/6.11。E 的 MAD、Grad 和 dtSSD 均仅次于直接基线。[表 1](https://arxiv.org/pdf/2610.35724v1#page=6)

**公开评测入口。** 两个合成基准的批量脚本处理 `motion` 和 `static` 子目录，读取对应 RGB 帧目录和首帧 PNG 掩码，走 `evaluation/inference_matanyone_eval.py` 后由 `eval_hr.py` 对照 alpha。CRGNN 的批量脚本用 `image_allframe` 与首帧 mask，调用主推理脚本保存每帧，再由 `eval_crgnn.py` 从排序后的预测帧中每十帧取一张。三者将首帧预热设为 10，关闭编译。合成基准的掩码腐蚀与膨胀参数均为 15，CRGNN 均为 10。主推理脚本默认启用编译，可用 `--no_compile` 切到 eager 路径。[VideoMatte 批量脚本](https://github.com/Shuyun-Wang/MatAnyone-E/blob/6580e23b4bd8271c05212d914138b0d885201deb/evaluation/infer_batch_hr_vm.sh#L8-L33) · [YouTubeMatte 批量脚本](https://github.com/Shuyun-Wang/MatAnyone-E/blob/6580e23b4bd8271c05212d914138b0d885201deb/evaluation/infer_batch_hr_yt.sh#L8-L33) · [CRGNN 批量脚本](https://github.com/Shuyun-Wang/MatAnyone-E/blob/6580e23b4bd8271c05212d914138b0d885201deb/evaluation/infer_batch_crgnn.sh#L3-L28) · [编译开关](https://github.com/Shuyun-Wang/MatAnyone-E/blob/6580e23b4bd8271c05212d914138b0d885201deb/inference_matanyone_e.py#L177-L201)

### 跨分辨率速度与显存

<span class="note-caption">表 2 · 不同输入分辨率下的推理效率。测量使用 NVIDIA A800-SXM4-80GB。FLOPs 以每帧 TFLOPs 计，显存为峰值已分配 GPU 显存（GB）。“Ours”列括号内为相对 MatAnyone 2 的加速或缩减倍数，“(C.)”表示启用编译的推理。灰色结果来自固定处理分辨率而非原生输入分辨率，不能直接比较。星号表示基于较短记忆测量外推的 MatAnyone 2 4K 结果，因为满记忆库推理超出可用显存。“-”表示显存不足。</span>

![表 2 在 A800 上比较四种输入分辨率下的参数量、每秒帧数、每帧 FLOPs 和峰值显存，并标记固定分辨率与外推结果](/matanyone-e/table2.png)

FPS 越高越好，FLOPs 和峰值已分配显存越低越好。默认关闭编译，E 的运行时间取记忆库达到设定容量后的稳态。对于 $1024\times1024$、1080p、1440p 和 4K，E 分别为 **41.3、26.6、16.5、8.1 FPS**，峰值显存 **0.92、1.66、3.04、6.08 GB**。MatAnyone 2 前三档为 29.5、13.6、5.6 FPS，显存 1.60、5.47、16.20 GB。4K 比较使用 MatAnyone 2 的外推值 1.1 FPS、7.76 TFLOPs/帧、79.69 GB。E 实测 2.72 TFLOPs/帧，按表中口径约为估计基线的 7.36 倍吞吐、7.6% 显存。[原文表 2，第 7 页](https://arxiv.org/pdf/2610.35724v1#page=7)

MaGGIe、VideoMaMa、SAM2Matting 在 $1024\times1024$ 分别为 22.8、2.4、14.1 FPS。更高三档用灰色标出，4K 输入时记录的 19.3、2.4、13.3 FPS 都来自固定处理尺寸。GVM 按原生分辨率比较，在方形、1080p、1440p 三档从 1.8 降至 0.84 和 0.43 FPS，4K 显存不足。E 为 31.32M 参数，规模接近 MaGGIe 的 30.91M，低于 MatAnyone 2 的 35.25M、SAM2Matting 的 478.53M、GVM 的 1621.02M 和 VideoMaMa 的 2335.29M。编译后 E 在 A800 四档分别达到 47.3、37.6、25.1、13.6 FPS。官方脚本同时调整矩阵乘法精度、启用 cuDNN benchmark，将整倍数 area 插值交给平均池化，并对选定子模块执行 `torch.compile(..., dynamic=False)`。脚本报告的模型时间围绕 `processor.step` 计时。[原文表 2](https://arxiv.org/pdf/2610.35724v1#page=7) · [优化入口](https://github.com/Shuyun-Wang/MatAnyone-E/blob/6580e23b4bd8271c05212d914138b0d885201deb/inference_matanyone_e.py#L23-L55) · [计时循环](https://github.com/Shuyun-Wang/MatAnyone-E/blob/6580e23b4bd8271c05212d914138b0d885201deb/inference_matanyone_e.py#L129-L171)

<p class="note-caption">表 5 · MatAnyone 2 在不同分辨率与记忆库大小下的逐模块运行时间。单位为毫秒/帧。4K、五个记忆帧的完整配置超出显存容量，该结果为估计值。</p>

![表 5 基线在 1080p、1440p 与 4K 下的编码、记忆传播、对象 Transformer、解码和值编码耗时](/matanyone-e/table5.png)

表 5 给出外推的测量背景。五帧记忆时，传播开销在 1080p 为 34.35/73.88 ms，在 1440p 为 115.94/178.83 ms，分别约占 46% 和 65%。4K 实测从两帧记忆增到三帧，传播耗时由 314.58 增至 469.65 ms，总延迟由 445.10 增至 600.30 ms。五帧记忆外推为传播 779.80 ms、总计约 911 ms。其余模块随记忆帧数变化很小，解码约为 67.2 ms。表 2 的 1.1 FPS 与这个量级一致。附录未给显存和 FLOPs 的单独外推式，也未报告完整五帧 4K 基线的实测均值。[附录 B.1，第 13 页](https://arxiv.org/pdf/2610.35724v1#page=13)

<p class="note-caption">表 9 · MatAnyone-E 在不同 GPU 架构上的推理效率。每种 GPU 均报告 FPS 和峰值显存（GB）。“w/o”与“w/”分别指未启用和启用编译的推理。</p>

![表 9 比较 RTX 3090、RTX 5090、RTX A6000、A800 与 H200 NVL 上四种分辨率的编译前后速度和显存](/matanyone-e/table9.png)

附录 E 的五张卡在四种分辨率上都表现为编译后吞吐提高、显存下降。4K 编译前后，3090 为 5.69→9.00 FPS，5090 为 10.54→19.10，A6000 为 5.51→9.40，A800 为 8.14→13.63，H200 NVL 为 14.38→28.62。H200 NVL 编译后在 1080p 为 **73.07 FPS、1.05 GB**，4K 为 **28.62 FPS、3.18 GB**。这些是对应 GPU 与编译配置下的模型吞吐。[附录 E，第 16 页](https://arxiv.org/pdf/2610.35724v1#page=16)

### 高分辨率定性对照

![图 3 三行样例分别放大蓬松头发、手与透明物体附近、4K 毛发边界，对照首代 MatAnyone、VideoMaMa、SAM2Matting 与 MatAnyone-E](/matanyone-e/fig3.jpg)

<p class="note-caption">图 3 · 定性比较。示例展示了细节保留、困难前景区域的语义正确性和高分辨率细节恢复。MatAnyone-E 更好地保留纤细发丝和局部边界，在 4K 示例中尤其明显。</p>

图 3 第一行用逆光卷发检查稀细边缘，第二行用手与物体检查前景归属，第三行展示 4K 下的头发局部。与 VideoMaMa 和 SAM2Matting 一起看，纤细轮廓和画面里原有的细过渡更容易在 E 的原生 4K 结果中看清。[原文图 3，第 8 页](https://arxiv.org/pdf/2610.35724v1#page=8)

![图 5 两组 1920×1080 样例与一组 3840×2160 样例，对照人像头发、帽缘和肩部轮廓](/matanyone-e/fig5.jpg)

<p class="note-caption">图 5 · 2K 和 4K 分辨率下的额外定性比较。我们展示更多实例，将 MatAnyone-E 与 MatAnyone、VideoMaMa 和 SAM2Matting 进行比较。</p>

图 5 延续图 3 的对照方式，用不同光照和背景下的人物轮廓补充示例。上两行是原文标为 2K 的 1920×1080，分别放大头发和帽缘附近的区域。底行看 4K 中靠近背景的长发边界。[附录 F，第 16 页](https://arxiv.org/pdf/2610.35724v1#page=16)

![图 6 左侧在相同 2K 输入上与 MatAnyone 2 对照，右侧两组为 MatAnyone 2 处理 2K 后放大与 MatAnyone-E 原生 4K 的对照](/matanyone-e/fig6.jpg)

<p class="note-caption">图 6 · 高分辨率下与 MatAnyone 2 的比较。MA2 表示 MatAnyone 2。（a）在 2K 输入分辨率下比较，MatAnyone-E 达到与 MA2 相当的细节精度。（b）在 4K 输入分辨率下比较，MA2* 因完整的 4K 配置超出可用 GPU 显存，实际在 2K 评估。MatAnyone-E 直接处理原生 4K 输入。因此，MA2* 经过直接上采样后细节模糊，有时还会在区分前景和背景时出现语义错误。</p>

左侧比较原生 2K 上的头发细节。右侧的长发与手部场景体现的是可运行配置的差别。MA2* 降到 2K 后放大，E 直接读原生 4K，两边实际可用的输入信息不同。[附录 F，第 17 页](https://arxiv.org/pdf/2610.35724v1#page=17)

![图 7 真实 4K 卷发人物的第 72 与 142 帧，各列展示输入、连续 alpha 与绿幕合成](/matanyone-e/fig7.jpg)

<p class="note-caption">图 7 · 一段困难真实视频的额外 4K 抠图结果。每个示例展示输入帧、预测 alpha matte 以及合成到绿色背景上的前景。MatAnyone-E 跨帧保留细致复杂的头发结构，包括纤细发丝及卷发周围高度不规则的边界。</p>

两帧里人物的手、脸和卷发相对位置发生变化。用中列检查 alpha 边缘，再用绿幕合成看真实背景被移除后，发梢是否还能保持不规则形状。[附录 F，第 18 页](https://arxiv.org/pdf/2610.35724v1#page=18)

![图 8 多人步行 4K 视频的两帧，按行展示 RGB、群体前景 alpha 和绿幕合成](/matanyone-e/fig8.jpg)

<span class="note-caption">图 8 · 多人序列（$3840\times2160$）的 4K 抠图结果。展示两帧，上排为输入图像，中排为预测 alpha matte，下排为合成到绿色背景上的前景。</span>

图 8 展示多人步行时双腿、手臂和人物之间的空隙。中排可看群体轮廓是否粘连，底排可看去掉真实背景后人群覆盖到哪些位置。[附录 F，第 19 页](https://arxiv.org/pdf/2610.35724v1#page=19)

![图 9 AI 生成的高分辨率人物序列，两个时刻分别对照原图、头发附近的 alpha 和绿幕结果](/matanyone-e/fig9.jpg)

<span class="note-caption">图 9 · 一段 AI 生成序列（$1440\times2144$）的高分辨率抠图结果。展示两帧，左列为输入图像，中列为预测 alpha matte，右列为合成到绿色背景上的前景。</span>

图 9 中风吹起头发后，伸出人物主轮廓的发束在 matte 和绿幕结果里仍能看到。这组与图 7、图 8 都是输出展示，提供了不同内容上的可视例子，图中未附真值或逐帧误差。[附录 F，第 20 页](https://arxiv.org/pdf/2610.35724v1#page=20)

## §4 消融实验

### 分开替换记忆传播与解码器

<span class="note-caption">表 3 · CRGNN 上 $1920\times1080$ 的组件消融。SMP 表示稀疏记忆传播，LD 表示轻量解码器。基线是原始 MatAnyone 2，SMP 与 LD 结合得到完整 MatAnyone-E。显存为峰值已分配 GPU 显存（GB）。</span>

![表 3 对照 MatAnyone 2、仅换 SMP、仅换轻量解码器和完整 E 的质量、延迟、吞吐和显存](/matanyone-e/table3.png)

- **只加 SMP。** 73.53→44.18 ms，5.47→2.78 GB，13.6→22.6 FPS。MSE 从 2.00 降至 1.94，Grad 从 11.74 升至 13.00，dtSSD 从 4.54 升至 4.69。省下的延迟主要来自不再对全图、全库做精细匹配。[表 3](https://arxiv.org/pdf/2610.35724v1#page=9)
- **只加 LD。** 延迟为 66.61 ms，显存 4.35 GB，15.0 FPS。MSE 降至该表最低的 1.84，Grad 和 dtSSD 分别为 12.83、4.59。[表 3](https://arxiv.org/pdf/2610.35724v1#page=9)
- **两者合用。** 得到 37.59 ms、1.66 GB、26.6 FPS。MAD 从 4.24 到 4.28，MSE 降至 1.85，Grad 为 12.87，dtSSD 为 4.61。这张表将蒸馏和轻量解码设计作为一个组件评估，没有单独开关蒸馏或逐级消融卷积选择。[表 3](https://arxiv.org/pdf/2610.35724v1#page=9)

### 查询预算相近时，应该细化哪里

![图 4 CRGNN 两个例子的输入、密集不确定性、低分辨率不确定性及青色标出的高分辨率查询位置](/matanyone-e/fig4.png)

<p class="note-caption">图 4 · CRGNN 上的查询选择。低分辨率不确定性遵循密集不确定性的主要空间分布，在物体边界、细结构和其他不确定区域周围选择查询，进行高分辨率匹配。请放大查看细节。</p>

图 4 中间两列展示密集门控与低分辨率门控。卷发外圈和人物手部附近的亮区在粗结果中仍可定位。右列用颜色标出超过阈值后展开的精细查询，能看出低分辨率选择保留了大体位置，同时选区会以块为单位展开。[原文图 4，第 8 页](https://arxiv.org/pdf/2610.35724v1#page=8)

<span class="note-caption">表 4 · CRGNN 上 $1920\times1080$ 的 HR 查询选择策略比较。所有选择性策略使用近似相同的 HR 查询预算。基线是使用密集 HR 匹配的 MatAnyone 2。“LR only”只使用 LR 读出，不做后续 HR 匹配。所有质量指标和延迟均越低越好。</span>

![表 4 使用同一 MatAnyone 2 检查点比较全量、仅 LR、均匀采样、alpha 边界选择和不确定性引导选择](/matanyone-e/table4.png)

密集基线用 100% 查询、73.53 ms。只用 LR 时没有精细查询，延迟降至 41.85 ms，MAD/Grad/dtSSD 从 4.24/11.74/4.54 变为 4.35/13.23/4.80。三种选择法都只细化约 7%。均匀采样花 43.82 ms，四项质量均略差于只用 LR。按 alpha 边界选花 43.46 ms，四项为 4.34/2.00/13.20/4.79。不确定性引导用 **6.99%** 查询花 42.92 ms，四项为 **4.26/1.94/13.02/4.70**，在三种选择法中均最低，Grad 与 dtSSD 仍高于全量匹配。这个实验固定 MatAnyone 2 检查点，考查查询选址，同表 3 的完整 SMP 配置分别报告。[原文表 4，第 9 页](https://arxiv.org/pdf/2610.35724v1#page=9)

### 记忆剪枝保住了哪些候选

<p class="note-caption">表 7 · 不同记忆剪枝比例下对密集记忆匹配结果的召回。</p>

![表 7 比较六种名义保留比例下的实际 KV 留存比例、候选数量召回、权重召回与首选命中率](/matanyone-e/table7.png)

数量召回统计密集匹配选出的候选还剩多少，权重召回统计这些候选原本占据的亲和度权重保留了多少，Top-1 命中率统计首选历史位置仍被保留的查询比例。它们以密集检索结果作参照。名义保留 5% 时，实际保留 4.94%，数量/权重召回为 0.8318/0.8333，Top-1 命中为 0.9363。10% 时实际存留 9.84%，召回约 95%，Top-1 为 0.9879。默认 15% 时实际存留 14.76%，两类召回为 0.9805/0.9807，Top-1 为 0.9962。继续增至 20%、30%、50%，数量召回分别为 0.9908、0.9977、0.9999，增加的候选带来的召回提升逐渐缩小。表中没有逐档给出最终 alpha 质量。[附录 C，第 15 页](https://arxiv.org/pdf/2610.35724v1#page=15)

### 逐项增加优化的速度与显存变化

<p class="note-caption">表 6 · 不同分辨率下 MatAnyone-E 各组件的推理效率。QP 和 MP 分别表示查询剪枝与记忆剪枝，LD 表示轻量解码器。每一行在上一行的配置上累加所标组件。延迟以毫秒计，峰值显存以 GB 计，计算量以每帧 TFLOPs 计。加速倍数相对于同分辨率的 MatAnyone 2。</p>

![表 6 在 1080p、1440p、4K 与 8K 逐步加入查询剪枝、记忆剪枝、轻量解码和编译，对照各步运行成本](/matanyone-e/table6.png)

- **1080p。** 加 QP 后由 73.53 降到 42.90 ms。叠加 MP 后 FLOPs 从 0.97 降到 0.96 TFLOPs，延迟和显存却从 42.90 ms/2.69 GB 升到 44.18 ms/2.78 GB。再换轻量解码到 37.59 ms/1.66 GB，编译后到 26.60 ms/1.07 GB。[附录 B.2，表 6](https://arxiv.org/pdf/2610.35724v1#page=14)
- **1440p。** 基线、QP、叠加 MP 依次为 178.57、71.81、69.70 ms。MP 同时让显存从 4.60 增到 4.84 GB。加 LD 到 60.61 ms/3.04 GB，编译后到 39.84 ms/2.02 GB。[附录 B.2，表 6](https://arxiv.org/pdf/2610.35724v1#page=14)
- **4K。** 以 909.09 ms 的外推基线计，QP 到 157.67 ms。MP 到 143.55 ms，峰值显存略升 0.08 GB。加 LD 后到 123.46 ms/6.08 GB，FLOPs 从 3.77 降至 2.72 TFLOPs。编译后 73.53 ms/3.89 GB，表中 FLOPs 和参数规模保持不变。[附录 B.2，表 6](https://arxiv.org/pdf/2610.35724v1#page=14)
- **8K。** 基线超出 80 GB。仅 QP 为 1174.04 ms/45.79 GB，加入 MP 降至 578.00 ms/39.87 GB。换 LD 后 488.37 ms/23.79 GB，编译后 300.74 ms/14.87 GB，3.3 FPS。8K 行只给运行效率。[附录 B.2，表 6](https://arxiv.org/pdf/2610.35724v1#page=14)

QP 在表内各分辨率都省去一大块密集查询，MP 的附加收益主要体现在更大的记忆网格。1080p 和 1440p 的结果也显示，减少匹配对数与降低端到端延迟是两件需要分别测量的事。附录 B.3 还指出，较小输入下的粗网格可能不足以稳定定位不确定区域或区分历史候选。[附录 B.3，第 14–15 页](https://arxiv.org/pdf/2610.35724v1#page=14)

## §5 局限性

- **质量定量到 1080p。** 表 1 支持三个 1080p 基准上与 MatAnyone 2 接近的整体质量，CRGNN 的 Grad 和 dtSSD 仍分别高 1.13 和 0.07。4K 的质量结论主要来自图 1、3、5–8 的视觉比较。图 6 的 MA2* 使用 2K 推理后上采样，体现的是显存约束下的可运行配置。表 6 的 8K 结果提供延迟和显存数据。[表 1](https://arxiv.org/pdf/2610.35724v1#page=6) · [附录 F](https://arxiv.org/pdf/2610.35724v1#page=16)
- **速度倍率依赖测量口径。** A800 上的原生 4K 耗时和显存由 E 实测，MatAnyone 2 的五帧 4K 基线来自较短记忆外推。表 5 分模块计时合计约 911 ms，表 6 的同档外推基线列 909.09 ms。H200 的 28.62 FPS 对应编译配置，不能直接套用到其他 GPU 或包含视频编解码与写盘的整条流程。[表 2](https://arxiv.org/pdf/2610.35724v1#page=7) · [附录 B](https://arxiv.org/pdf/2610.35724v1#page=13) · [附录 E](https://arxiv.org/pdf/2610.35724v1#page=16)
- **复现范围。** 论文给出了初始化、输入裁剪、训练 batch 和蒸馏设置。仓库可读到推理、评测和权重入口，训练循环与蒸馏实现未公开。最粗层归一化也需按复现对象选择，正文式（3）沿用 top-$k$ 定义，固定提交的最粗层用全量 softmax。[原文 §3–4](https://arxiv.org/pdf/2610.35724v1#page=5) · [代码][repo]

[abs]: https://arxiv.org/abs/2610.35724v1
[paper]: https://arxiv.org/pdf/2610.35724v1
[project]: https://shuyun-wang.github.io/projects/MatAnyone-E/
[openreview]: https://openreview.net/forum?id=gLSB9XDZGd
[repo]: https://github.com/Shuyun-Wang/MatAnyone-E/tree/6580e23b4bd8271c05212d914138b0d885201deb
[eval]: https://github.com/Shuyun-Wang/MatAnyone-E/blob/6580e23b4bd8271c05212d914138b0d885201deb/docs/EVAL.md
