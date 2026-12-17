---
type: paper
tags: ['Efficiency', 'Benchmark']
status: reading
summary: 'To address this, we introduce PatchRefiner V2 (PRV2), which replaces heavy refiner models with lightweight encoders.'
models: ['PatchRefiner V2', 'ZoeDepth', 'Depth Anything V2']
---

# PatchRefiner V2（高效的高分辨率单目度量深度估计）

> [arXiv v1 全文及附录（12 页）][paper] · [ICLR 2026 论文集][openreview] · [项目页][project] · [官方代码][repo]
>
> **精读进度**
>
> - 🔄 §1 引言
> - 🔄 §2 方法
> - 🔄 §3 对比实验
> - 🔄 §4 消融实验
> - 🔄 §5 局限性

::: tip 发表信息
- **预印本首发**　2025 年 1 月 2 日（[arXiv v1][arxiv]）。图表、公式与实验数据沿用该版。
- **正式发表**　ICLR 2026 Poster，第十四届国际学习表征会议，2026 年 4 月 23–27 日。OpenReview 条目为第 4490 号，公开日期为 2026 年 1 月 26 日，条目更新日期为 2026 年 4 月 11 日。会议版摘要明确将 SSIGM 应用在局部窗口内。[会议官网][conference] · [官方海报页][poster] · [OpenReview 论文与 BibTeX][openreview] · [会议版 PDF][confpdf]

```bibtex
@inproceedings{
li2026patchrefiner,
title={PatchRefiner V2: Fast and Lightweight Real-Domain High-Resolution Metric Depth Estimation},
author={Zhenyu Li and Wenqing Cui and Shariq Farooq Bhat and Peter Wonka},
booktitle={The Fourteenth International Conference on Learning Representations},
year={2026},
url={https://openreview.net/forum?id=AAqeYdGdn2}
}
```
:::

## §1 引言

**任务是高分辨率单目度量深度估计。** 给模型一张 RGB 照片，它要输出一张与原图像素对齐的深度图，回答每个位置离相机有多远。距离要落在实际量纲上。树枝和远处墙面挨得很近时，深度图还要在细细的树枝轮廓处准确地从近处跳到远处。立体图像和激光扫描可以提供训练标签，推理输入只需一张 RGB 图。[原文 §1、§4.1](https://arxiv.org/pdf/2501.01121v1#page=1)

整张 4K 图直接交给大型深度模型，训练和推理都很吃显存。第一代 PatchRefiner（PR）先缩小全图估计深度，再用原图切块恢复局部细节。一张图默认要跑一次全图和至少十六次局部块，而两条分支沿用同一种大型深度模型。重复计算集中在局部细化端，显存开销也迫使第一代分阶段训练。[原文 §1、§3.1](https://arxiv.org/pdf/2501.01121v1#page=3)

V2 把反复运行的局部模型换成轻量编码器。分类预训练可以帮助编码器识别图像内容，但它产生的特征未必沿着真实深度边界组织。作者让全图分支在多尺度上先引导局部分支筛出有用细节，再用筛过的局部信息修正全图深度。正式联合训练前，局部细化器还会在随机粗特征下学习从 RGB 恢复深度。迁移到真实域时，教师伪标签主要提供深度跳变的位置，真实深度继续锚定实际尺度。[原文 §3](https://arxiv.org/pdf/2501.01121v1#page=3)

![图 1 以细化分支时延为横轴、RMSE 为纵轴，圆的大小对应新增参数量，图中附各模型数据](/patchrefiner-v2/fig1.png)

<span class="note-caption">图 1 · UnrealStereo4K 结果。PatchRefiner V2（PRV2）显著优于此前的高分辨率框架。其中，PRV2$_C$ 的 RMSE 达到新的最优水平，速度是 PR 的 2.3 倍。PF 的参数规模是 PRV2$_M$ 的 9.2 倍，而 PRV2$_M$ 的速度是 PF 的 10.7 倍。PF 和 PR 分别是 PatchFusion [34] 和 PatchRefiner [36] 的缩写。图 2 给出了 PR 与 PRV2 的对比。</span>

图 1 的左下角表示更快且误差更低。MobileNet 版本 PRV2$_M$ 的细化时延最低（**0.32 s**），ConvNeXt 版本 PRV2$_C$ 在这组 ZoeDepth 实验中 RMSE 最低（**0.884**）。圆的大小反映为高分辨率细化新增的参数量，时间也只统计细化分支。Cityscapes 的对应收益集中在边界，PRV2$_E$ 改用 SSIGM 后，边界 F1 从 SSI 的 **29.22 提到 35.32**，RMSE 由 8.533 变为 8.534。[原文图 1](https://arxiv.org/pdf/2501.01121v1#page=1) · [表 1](https://arxiv.org/pdf/2501.01121v1#page=6) · [表 3](https://arxiv.org/pdf/2501.01121v1#page=7)

- **轻量局部分支与双向融合。** C2F 用粗深度特征给轻量编码器的局部特征加门控，F2C 再用筛过的细节生成残差。图 3、表 4 检验特征变化和门控收益。[原文 §3.2](https://arxiv.org/pdf/2501.01121v1#page=4)
- **噪声预训练（NP）。** 用随机特征占住粗分支接口，让局部编码器、C2F 和 F2C 一起预先学习深度。表 4 对照了载入整个细化分支和只载入编码器的结果。[原文 §3.2.3](https://arxiv.org/pdf/2501.01121v1#page=5)
- **尺度与平移不变的梯度匹配（SSIGM）。** 对齐学生输出和教师伪标签之后，比对局部深度变化。表 3、表 5 对照了原有伪标签损失和不同的计算顺序。[原文 §3.3](https://arxiv.org/pdf/2501.01121v1#page=6)

## §2 方法

### Pipeline 总览

![图 2 上方是 V1 中分阶段训练的同构粗细分支，下方是 V2 中轻量编码器、C2F 与 F2C 的双向融合，均将局部残差加回粗深度](/patchrefiner-v2/fig2.png)

<p class="note-caption">图 2 ·（a）PatchRefiner 与（b）本文提出的 PatchRefiner V2 的比较。我们在细化分支使用轻量编码器，以缓解推理速度瓶颈、减少高分辨率估计所需的参数，并支持端到端训练。本文提出新的粗到细（C2F）模块，对轻量模型的特征去噪，进一步改善性能。</p>

1. **整图给基准。** 从一张高分辨率 RGB 图生成低分辨率整图输入。粗深度网络 $\mathcal N_c$ 运行一次，得到全图度量深度 $\mathbf D_c$ 和一组多尺度特征。细枝末节可能在缩图后消失，整体场景结构和远近关系仍由这一路提供。V1 训练完 $\mathcal N_c$ 就固定它，V2 的联合训练阶段可以更新它。
2. **切块带来空间细节。** 从原始 RGB 图裁出局部图块 $I$。V1 的细化网络 $\mathcal N_r$ 用与 $\mathcal N_c$ 同架构的基模型 $\mathcal N_d$ 提取图块特征。V2 改用轻量编码器，并把粗分支同一位置的特征送到 C2F。C2F 从低空间分辨率走到高分辨率，用粗分支的信息筛选局部信息。
3. **预测每块深度的修正量。** F2C 接收粗特征与筛过的局部特征，预测应当加到粗深度上的逐像素残差。训练时对裁块输出计算深度损失，联合阶段让梯度沿两条分支回传。噪声预训练以随机特征取代真正的粗特征，真实域微调再增加来自教师的边界监督。
4. **推理时重建全图。** 缓存同一次整图前向的结果供全部图块共享，计算各块残差并还原到原图坐标。论文沿用 PatchFusion 的一致性感知推理（CAI）。基本网格覆盖整图，重叠模式还可以用平移网格和随机块缓解接缝。实验的 16 块口径见表 1。[原文 §3.1–3.2](https://arxiv.org/pdf/2501.01121v1#page=3) · [§4.2](https://arxiv.org/pdf/2501.01121v1#page=7)

原文回顾 V1 时把局部网络的特征写成 $\mathcal F_d=\{f_d^i\}_{i=1}^{L}$，与该图块对应的粗特征写成 $\widetilde{\mathcal F}_c=\{\widetilde f_c^i\}_{i=1}^{L}$。$i$ 遍历 $L$ 个尺度。整图第 $i$ 层的特征 $f_c^i$ 要先取出图块覆盖的空间范围，再与 $f_d^i$ 配对。

$$
\widetilde f_c^i=\texttt{roi}(f_c^i)
$$

这里的 `roi` 按同一个图块的坐标对齐特征。F2C 用拼接和卷积聚合两组特征，输出与块内输入分辨率对应的深度残差 $\mathbf D_r$。同一 ROI 操作也用来从 $\mathbf D_c$ 取出基准深度。两者相加得到当前块的深度图 $\mathbf D$，保留粗分支提供的基准值，并允许细化器在边缘等位置做局部修正。V2 沿用这条残差路径。[原文 §3.1](https://arxiv.org/pdf/2501.01121v1#page=3)

$$
\mathbf D=\texttt{roi}(\mathbf D_c)+\mathbf D_r
$$

### C2F 与引导去噪单元（GDU）

![图 3 从左至右是输入与有无 C2F 的预测、粗特征、无 C2F 的局部特征和有 C2F 的局部特征，各特征列展示前 16 个通道](/patchrefiner-v2/fig3.png)

<p class="note-caption">图 3 · F2C 输入特征图的可视化。图中展示 F2C 输入特征的前 16 个通道。（c）缺少 C2F 模块时（表 4 的设置③），细化特征有噪声，难以解读。（d）C2F 模块帮助去除细化特征中的噪声，使边界更清楚，得到更好的结果。</p>

图 3(a) 下面两张深度图来自同一个场景。(b) 的粗特征已有较连贯的结构，(c) 的许多通道在物体内部也有零碎响应。这里的「噪声」描述的是局部特征与深度结构缺少清晰对应。(d) 中若干通道的区域和轮廓更连贯，表 4 再用同一编码器的 RMSE 对照检验收益。[原文图 3](https://arxiv.org/pdf/2501.01121v1#page=3)

![图 4 左侧是逐级 C2F，中间是残差卷积和上下层特征聚合，右侧是把粗特征与局部捷径特征拼接并生成乘法门控的 GDU](/patchrefiner-v2/fig4.png)

<span class="note-caption">图 4 · <i>左图</i>展示粗到细（C2F）模块的整体结构。它使用 $N$ 个连续的 C2F 层，自底向上处理细化特征。每层由对应分辨率的粗特征引导，输出去噪特征给细到粗（F2C）模块。<i>中图</i>的 C2F 层用残差卷积单元 [37, 54] 结合多层特征，并用引导去噪单元（GDU）对特征去噪。<i>右图</i>通过拼接和随后的卷积块引入粗分支的引导信息，再用 sigmoid 算子将其转为取值范围在 0 到 1 之间的权重图。随后逐元素相乘，对捷径特征去噪。</span>

沿图 4 中间的计算流看，低分辨率路径先带着较大范围的局部信息向上走。到下一层后，它和这一层的细节通过残差卷积、门控与逐元素加法合起来，再调整空间尺寸和通道供上一级使用。每到一个尺度，都用图块 ROI 对应的粗特征引导筛选。图 4 的 $N$ 是这一串 C2F 层的数量。

**式（1）先生成保留权重。** $f_c$ 是当前尺度从全图粗分支取出的引导特征，$f_s$ 是要筛选的局部捷径特征。$\texttt{Cat}$ 在通道维拼接它们，卷积块 $\texttt{CB}$ 根据位置和通道计算权重的未归一化值。$\sigma$ 是 sigmoid，将每个值压到 0 与 1 之间，得到 $M_w$。

$$
M_w=\sigma(\texttt{CB}(\texttt{Cat}(f_c,f_s))).
\tag{1}
$$

**式（2）用权重筛局部特征。** $\otimes$ 表示逐元素乘法。权重接近 1 时保留 $f_s$ 在该位置和通道的响应，接近 0 时压低该响应。$f_d$ 是去噪后的特征，此处下标 $d$ 表示 denoised。粗特征通过权重决定保留多少局部响应。不同尺度的去噪结果随后送往 F2C，与粗特征再融合，得到改写粗深度所需的残差。[原文 §3.2.2](https://arxiv.org/pdf/2501.01121v1#page=4)

$$
f_d=M_w\otimes f_s.
\tag{2}
$$

### 噪声预训练与训练日程

V1 的细化分支有 369.0M 参数，其中从头训练的 F2C 占 24.0M，约 94% 的分支参数已有深度预训练。换成 MobileNet 后，编码器只占 47.0M 新增参数中的 1.3M。即使拿到 ImageNet 初始化，绝大部分新增参数仍需要学习怎样提取、筛选和融合深度线索。[原文 §3.2.3](https://arxiv.org/pdf/2501.01121v1#page=5)

NP 把送入 C2F 和 F2C 的粗特征替换成从 $N(0,1)$ 采样的张量。这里 $N(0,1)$ 是均值为 0、方差为 1 的标准正态分布，与图 4 表示层数的 $N$ 无关。随机张量保留了各尺度的输入位置和张量接口，但不携带可预测的整图深度结构。局部编码器、C2F 和 F2C 都从深度监督中更新。进入最终的高分辨率训练后，再接入真实的粗深度与粗特征。这个预训练阶段沿用已有深度训练数据。[原文 §1、§3.2.3](https://arxiv.org/pdf/2501.01121v1#page=5)

| 阶段 | 数据与输入 | 训练对象和监督 | 论文日程 |
| --- | --- | --- | --- |
| 局部分支 NP | UnrealStereo4K 图像和深度，粗特征位置用标准正态噪声 | 轻量编码器、C2F、F2C，使用深度真值的尺度不变对数损失（SiLog，$\mathcal L_{silog}$） | 96 epochs |
| 粗网络独立训练 | 由 NYU-v2 权重初始化粗网络，在合成训练集上学习全局深度 | 粗网络 $\mathcal N_c$，使用深度真值 | 24 epochs |
| 高分辨率联合训练 | 同源全图、局部 RGB 块、对应裁块深度 | 加入真实粗特征，粗分支与细化分支联合微调 | 48 epochs |
| 真实域训练与迁移 | 先用目标域 RGB 和真实深度，再给目标域 RGB 附上合成域教师的预测 | 先用相同设置训练整个框架，再用 DSD 共同监督度量尺度和边界细节 | DSD 微调 2 epochs |

论文使用 MobileNet-Small、EfficientNet-B5 和 ConvNeXt-Large 分别构成 PRV2$_M$、PRV2$_E$、PRV2$_C$。SiLog 在对数深度里度量误差，关注相对比例。v1 未展开其公式，也未给出优化器、学习率、训练 batch size、逐阶段迭代步数或 $\lambda$ 的实验取值。源码的默认值和发布的评测配置见下文。[原文 §4.2](https://arxiv.org/pdf/2501.01121v1#page=7)

### 尺度与平移不变的梯度匹配（SSIGM）

真实深度可以校准距离，但稀疏激光或有瑕疵的立体深度可能给不全物体边缘。用合成数据训练的 PatchRefiner 在同一张真实 RGB 图上常能画出较完整的边缘，却可能估错绝对距离。细节与尺度解耦（DSD，$\mathcal L_{DSD}$）让学生同时读两种标签。真实深度提供尺度监督，教师伪标签提供细节监督，权重 $\lambda$ 控制后者的强度。为了复用第一代的教师口径，ZoeDepth+PR 教 ZoeDepth+PRV2，Depth Anything V2+PR 教 Depth Anything V2+PRV2。在线在训练步骤里运行教师，离线则提前保存教师输出。[原文 §3.3](https://arxiv.org/pdf/2501.01121v1#page=6) · [§4.2–4.3](https://arxiv.org/pdf/2501.01121v1#page=8)

**式（3）先把两张深度图放到同一套数值范围里。** $d_i$ 是学生在第 $i$ 个像素的预测，$\hat d_i$ 是教师在同一像素的伪标签，$M$ 是参与计算的像素数。最小二乘估计（LSE）求一组共享的尺度因子 $s$ 和平移量 $t$，使缩放加平移后的学生预测与伪标签之间的平方误差和最小。原文引述了闭式解的来源。

$$
(s,t)=\operatorname{argmin}_{s,t}\sum_{i=1}^{M}(sd_i+t-\hat d_i)^2,
\tag{3}
$$

**式（4）落实对齐。** $d$ 和 $\hat d$ 表示整张学生预测图和教师伪标签图。学生侧以 $s$ 和 $t$ 得到 $d^*$，教师侧 $\hat d^*$ 沿用原伪标签。这一步只为计算伪标签损失服务，度量预测的监督仍来自真实深度。

$$
d^*=sd+t,\qquad \hat d^*=\hat d.
\tag{4}
$$

**式（5）是 V1 的 SSI。** $d_i^*$、$\hat d_i^*$ 是对齐后对应像素的值，$\rho$ 在这里给每个像素计算绝对误差，由外层求和再除以 $M$ 得到平均绝对误差。哪怕边缘位置已经对齐，一个区域内剩余的深度数值偏差也会被惩罚。

$$
\mathcal L_{ssi}=\frac{1}{M}\sum_{i=1}^{M}\rho(d_i^*-\hat d_i^*).
\tag{5}
$$

**式（6）改为比较深度变化。** $R_i$ 是残差图在像素 $i$ 的值，$\nabla_x$、$\nabla_y$ 分别取它在水平方向和竖直方向的梯度。对两个方向取绝对值，再对像素取平均。对齐后的学生图与伪标签如果在相同位置有接近的深度跳变，残差图在对应位置就会更平坦。这个目标给深度不连续处提供了直接的梯度监督。[原文 §3.3](https://arxiv.org/pdf/2501.01121v1#page=6)

$$
\mathcal L_{ssigm}=\frac{1}{M}\sum_{i=1}^{M}\bigl(|\nabla_x R_i|+|\nabla_y R_i|\bigr).
\tag{6}
$$

::: warning v1 的残差记号
v1 在式（6）后写的是 $R_i=\hat d_i-\hat d_i^*$。按式（4），两项都是同一个教师伪标签，所以照字面取梯度会恒为零。公开代码实际减的是对齐后的学生预测与教师伪标签，并在局部窗口内优化梯度差。ICLR 2026 版摘要也明确补充了局部窗口。[v1 第 6 页](https://arxiv.org/pdf/2501.01121v1#page=6) · [会议版摘要][openreview] · [实现][code-ssigm]
:::

### 公开实现

下面的行链接固定到官方仓库提交 `7f6341c58c12d98743edb8769d0471fbf9f17e62`。README 提供 UnrealStereo4K、Cityscapes 的评测配置和检查点入口，以及自定义图像的用法。仓库可读到粗分支、NP、联合训练、教师伪标签和学生损失的模型路径。发布的启动脚本面向推理与评测，未附这几阶段的训练启动脚本和完整原始配置。[代码快照][snapshot] · [README][code-readme]

**从评测入口到模型。** `tools/dist_test.sh` 用分布式 launcher 调起 `tools/test.py`。后者从配置实例化模型，加载 `model_state_dict`，设置 `eval()`，再由 `Tester.run` 传入 `mode='infer'`、分块模式和图像信息。U4K 配置选择 `PatchRefinerPlus`、ZoeDepth、`mobilenetv4_conv_small.e2400_r224_in1k` 和 `BiDirectionalFusion`。Cityscapes 配置选择 `PatchRefinerSemi`，学生换为 EfficientNet-B5，教师为第一代 `PatchRefiner`，实际评测只调用学生。构造器另有 `DA2` 类型用于接入 Depth Anything V2，发布的两个评测配置均以 ZoeDepth 为基底。[入口][code-entry] · [Tester][code-tester] · [U4K 配置][code-u4k] · [Cityscapes 配置][code-city-model] · [基模型构造][code-base] · [学生推理][code-student]

**从整图到 ROI 和局部编码器。** `coarse_forward` 从整图取六级 `temp_features` 和 `metric_depth`。训练和测试后处理使用 `torch_roi_align(..., aligned=True)`，按框对齐粗特征和粗深度。两个发布配置的 `coarse_condition: true` 还把对齐后的粗深度作为 RGB 外的第四个输入通道。首层沿用 RGB 卷积核，新增深度通道权重从零开始。`with_decoder: false` 时编码器直接输出多尺度特征，C2F 随后生成辅助深度供 F2C 使用。[粗预测与 ROI][code-roi] · [四通道首层][code-stem] · [细化编码器][code-encoder]

**从 GDU 到残差。** 发布配置选 `coarse2fine_type: coarse-gated`，`C2FModule` 按层用粗特征引导局部路径。`GatedConvUnit` 先做卷积和残差相加，再沿通道拼接 `out` 和 `c_feat`。门控卷积由 $3\times3$ 卷积、LayerNorm、激活和 $1\times1$ 卷积组成。实现中的最后两行对应式（1）和（2）。[C2F 多尺度路径][code-c2f] · [GDU 实现][code-gdu]

```python
gate_att = F.sigmoid(fused_feat)
out = self.skip_add.mul(out, gate_att)
```

`BiDirectionalFusion.forward` 空间对齐后先执行 C2F。F2C 逐尺度拼接粗特征和去噪特征，再加入缩放后的粗深度与 C2F 辅助深度，通过逐级上采样解码成单通道残差。`offset_coarse` 令 `update_base` 取粗深度 ROI，残差加回后裁到非负。[融合和残差头][code-fusion] · [裁块训练与残差基准选择][code-train]

**从模型前向到训练损失。** NP 路径设 `pretrain_stage`，不构造粗分支，在 `mean_0_std_1` 分支按尺度用 `torch.normal(0, 1, size=(bs, c, h, w))` 生成粗特征，粗深度输入置零。没有残差基准相加，输出取 ReLU 后算 SiLog。联合训练路径改用真正的粗分支，非端到端配置会冻结其参数。公开评测配置的 `pretrain_stage: false` 对应最终模型。照原样切换为 NP 仍需补齐阶段配置，包括 `hack_strategy`，并关闭细编码器的 `coarse_condition`，因为该阶段只传图像。联合训练代码计算 SiLog 和梯度匹配两项，发布配置 `sigweight: 1` 只给前者权重。公开的 `SILogLoss` 默认 $\beta=0.15$，在深度范围内的真值像素上综合对数残差的方差和加权的均值平方。评测范围在 U4K 为 0.001–80，在 Cityscapes 为 0.001–250。[模型构造][code-base] · [NP 前向][code-np] · [训练前向][code-train] · [SiLog 实现][code-silog] · [U4K 配置][code-u4k] · [Cityscapes 配置][code-city-model]

**伪标签沿哪条路进 SSIGM。** `PatchRefinerSemi` 有配置的教师时读取教师的 `depth_pred`，无教师时直接消费批数据的 `pseudo_label`。教师参数冻结，学生同时计算真实深度的主损失与伪标签的边缘损失。公开 Cityscapes 配置 `mix_loss: false`、`edge_loss_weight: 0.5`，选 `SSIGMProposalLoss`。损失默认在 $384\times512$ 的处理坐标内抽 100 个 $23\times23$ 窗口，对每个窗口做一次最小二乘对齐，再对 `d_diff = scaled_prediction - pseudo_label_sample` 在两个方向做间隔两像素的有限差分。计算保留掩码有效的端点对，按参与计算的像素数归一化。本文的 v1 只给出一般形式，这些具体取值来自公开实现。公开代码另含 `Tester.generate_pl` 生成离线标签的接口，发布的 `test.py` 走 `Tester.run`。[教师冻结][code-teacher] · [训练包装器][code-semi] · [配置权重][code-city-loss] · [对齐求解][code-lse] · [SSIGM 实现][code-ssigm] · [伪标签导出][code-pl]

**切块批处理与拼接。** 推理将单张图的块按 `process_num` 分批，默认每批 4 块。`m1` 用一组无重叠网格，`m2` 再分别沿水平、竖直和两轴平移半个块，`rN` 在平移网格之后叠加随机块，按批计数。重叠区域用模糊后的中心权重累计平均。实现中规则网格先在处理尺寸对应的拼接画布上合并预测。随机模式会先把画布调整到指定的原图分辨率，评测函数则会将输出与真值分辨率对齐。理解论文的 4K 指标时，要区分原图裁块尺寸、模型内部处理尺寸和指标计算尺寸。[命令行默认值][code-cli] · [规则切块][code-tile] · [拼接与新增网格][code-cai] · [重叠加权][code-blend] · [评测对齐][code-metric]

## §3 对比实验

### 数据与评测口径

原文按既有 PatchFusion、PatchRefiner 的协议划分 UnrealStereo4K，附录补充了四套数据的来源和剪裁方式。除 KITTI 之外，v1 未列出各基准具体的训练和测试张数。[原文 §4.1](https://arxiv.org/pdf/2501.01121v1#page=6) · [附录 A](https://arxiv.org/pdf/2501.01121v1#page=9)

| 数据集 | 图像与标签 | 训练或评测尺寸 | 本文证据 |
| --- | --- | --- | --- |
| UnrealStereo4K | 合成双目图像为 $2160\times3840$。依据相机参数把视差换成逐像素深度，用 SSIM 筛除标注不准的图像 | 默认块 $540\times960$。高分辨率框架用 $P=16$，即 $4\times4$ 的网格 | 表 1、2 的精度和效率，图 5 的裁块和误差图 |
| Cityscapes | $1024\times2048$ 的城市街景，配分割图与立体视差 | 默认块 $256\times512$。发布评测配置使用分割图并采用 `m1` | 表 3 的尺度和边界，表 5 的损失消融 |
| ScanNet++ | $1440\times1920$ 室内 RGB，同分辨率的激光重建深度，以及 $192\times256$ 的 iPhone LiDAR 深度 | 训练用低分辨率 LiDAR，图块 $720\times960$ | 图 6 的定性对照 |
| KITTI | $376\times1241$ 的车载 RGB 与稀疏 LiDAR 深度 | Eigen split 左相机训练约 26,000 张，测试 697 帧。评测按 Garg 等人的方式裁到 $352\times1216$，图块 $176\times304$ | 图 6 的定性对照 |

**尺度指标。** $\delta_1$ 看预测与真值之间的较大比值是否小于 1.25，报满足条件的像素比例，越高越好。REL 是每个像素绝对误差除以真值深度后的平均，RMS 或 RMSE 是均方根误差，SiLog 衡量去掉全局偏差后的对数深度误差，三者越低越好。Soft Edge Error（SEE）在真值边缘区域衡量深度误差，允许在小邻域里匹配最近的深度值以容忍轻微位置偏差，实现中的默认搜索半径为一个像素，越低越好。表 1 的 `#param` 与 `T` 分别统计为高分辨率估计新增的参数量与局部分支每张图的时间。[度量实现][code-metric] · [SEE 评测掩码][code-see] · [原文表 1](https://arxiv.org/pdf/2501.01121v1#page=6)

**边界指标。** EdgeAcc 看预测边缘到真值边缘的距离，EdgeComp 看反方向，数值越低分别代表边缘位置越准和真边缘越少漏掉。F1 综合边缘的查准与查全，越高越好。Cityscapes 公开评测使用分割边界和预测深度边缘，F1 在轻度扩张的两张边缘图和有效区域上计算。高 F1 可以和较差的尺度同时出现，读表 3 时要和 RMSE 一起看。[Cityscapes 评测调用][code-city-metric] · [边界实现][code-boundary]

### UnrealStereo4K 上的 ZoeDepth 基模型

<span class="note-caption">表 1 · UnrealStereo4K 的定量比较。最优结果以粗体标出。PF、PR 和 PRV2 分别指 PatchFusion [34]、PatchRefiner [36] 和 PatchRefiner V2。对这些高分辨率深度估计框架，报告 $P=16$ 模式 [34]。灰色行是原论文使用原始预训练设置的结果。$^\dagger$ 表示对齐预训练的版本，为与 PRV2 公平比较，移除了 PR 与 PF 的细分支或细化分支所用的<strong>非公开</strong> MiDaS 预训练阶段 [54]，粗分支<strong>未改动</strong>。#param. 和 T 分别表示高分辨率估计所用的新增参数量，以及单张输入图在细分支或细化分支的推理时间。最优结果用粗体标出。</span>

![表 1 比较 UnrealStereo4K 上十二组结果的五项深度指标、细化参数量和时间，灰色行为原论文口径](/patchrefiner-v2/table1.png)

- **直接估计与其他高分辨率方法。** iDisc 的 RMS/SEE 为 1.404/1.070，SMD-Net 为 1.282/0.883，Graph-GDSR 为 1.264/0.872，BoostingDepth 为 1.123/0.939。只用 ZoeDepth 的粗基线为 1.289/0.914，$\delta_1$ 为 97.717%。这些方法的新增参数和同口径时间未在表中给出。
- **两代分块基线。** PatchFusion 原始与预训练对齐版的 RMS 分别为 1.088、1.064，SEE 为 0.838、0.855。PatchRefiner 的两组 RMS 为 0.892、0.941，SEE 为 0.750、0.771。预训练对齐改变的是细化分支。图 1 的比较用 $^\dagger$ 口径，表 1 也保留原始口径供对照。
- **PRV2 的三种取舍。** MobileNet 版达到 1.003 RMS、0.832 SEE，相比粗基线 RMSE 下降 22.2%，以 47.0M 和 0.32 s 超过 PF 两行的 RMS。EfficientNet 版 0.948 RMS 接近 PR$^\dagger$ 的 0.941，新增参数为 72.1M 对 369.0M，细化时间为 0.57 s 对 1.45 s。ConvNeXt 版在 $\delta_1$、REL、RMS、SiLog 上得到 98.863%、0.032、0.884、5.281，细化耗时 0.62 s。它的 SEE 为 0.787，PR 的原始与对齐版均更低。新增 245.8M 参数也高于另外两种 PRV2。[原文表 1](https://arxiv.org/pdf/2501.01121v1#page=6)

![图 5 两组 UnrealStereo4K 局部图块的预测与误差图，左至右为 ZoeDepth、PatchRefiner、PRV2 C 和真值深度及输入 RGB](/patchrefiner-v2/fig5.jpg)

<span class="note-caption">图 5 · UnrealStereo4K 定性比较。图中分别展示深度预测及对应的误差图。这些定性结果表明，PRV2$_C$ 比对照方法 [4, 36] 的边缘更锐利，边界附近误差更低，同时推理更快。所有图像均展示单个图块，以突出深度边界附近的细节。</span>

图 5 上半例的植物细枝在 ZoeDepth 中粘成大片，PatchRefiner 与 PRV2$_C$ 都能分开枝叶，后者在示例中的边缘误差更少。下半例的灌木和密集枝叶也呈现同样的模式。每组分别给出预测深度和误差，最右列提供对照所需的真值深度与 RGB。这些局部示例可与表 1 的全测试集 SEE 一起读，表中的 SEE 最低值属于原版 PR。[原文图 5](https://arxiv.org/pdf/2501.01121v1#page=5)

### UnrealStereo4K 上的 Depth Anything V2 基模型

<p class="note-caption">表 2 · 以 Depth Anything V2 为基模型时，框架在 UnrealStereo4K 上的表现。本文框架能够持续改善先进深度估计器在高分辨率度量深度估计任务上的表现。</p>

![表 2 比较 Depth Anything V2 及其搭配三种 PRV2 细化分支后的 delta1、RMS 和 SEE](/patchrefiner-v2/table2.png)

DAV2 原始基线的 $\delta_1$、RMS、SEE 分别是 98.072%、1.144、0.908。粗基模型保持 DAV2 时，接 PRV2$_M$ 得到 98.771%、0.919、0.813，接 PRV2$_E$ 得到 98.874%、0.869、0.784，接 PRV2$_C$ 得到 98.929%、0.859、0.779。三个变体相对粗基线都改善了三项指标，使用 ConvNeXt 时这一组的 RMSE 最低。表 2 未单列 DAV2 配置下的参数或时间。[原文表 2](https://arxiv.org/pdf/2501.01121v1#page=6)

### Cityscapes 的尺度、边界与伪标签对照

<p class="note-caption">表 3 · Cityscapes 定量比较。FT 是微调的缩写。我们主要将提出的 SSIGM 与 PatchRefiner [36] 使用的排序损失 [69] 和尺度与平移损失 [54, 71] 比较。报告结果来自官方实现。各框架内最佳边界结果以粗体标出，第二佳以下划线标出。</p>

![表 3 比较 Cityscapes 上 ZoeDepth、零样本 PR、真实域 PR 与 PRV2 E 及不同伪标签损失的尺度和边界指标](/patchrefiner-v2/table3.png)

表头的 $\mathcal S$ 与 $\mathcal R$ 分别指使用合成域、真实域数据，`pl gen` 表示生成伪标签的方式。比较损失时，在同一框架并使用在线标签的行之间读数。比较标签生成方式时，则在同一框架的两条 SSIGM 行之间读数。表注指向 PatchRefiner 的官方训练实现。[原文表 3](https://arxiv.org/pdf/2501.01121v1#page=7) · [表注所引官方实现][v1-training]

- **无伪标签的对照。** ZoeDepth 的 RMS/F1 为 9.097/19.15，ZoeDepth+FT 为 9.092/20.02。合成域 PR 直接零样本推理时为 24.506/31.10，EdgeComp 为全表最低的 9.16，但 $\delta_1$ 仅 3.630%。只用真实域训练的 PR 为 8.324/26.99，PRV2$_E$ 为 8.513/27.98。零样本和真实域对照说明了尺度与细节出现分离的原因。
- **PR 的同框架比较。** Ranking 和 SSI 的 RMS 均为 8.313，F1 分别为 29.53 和 30.02。SSIGM 在线为 8.315/35.19，相对 SSI 的 F1 提升约 17.2%。离线为 8.297/34.89，EdgeComp 从在线的 15.47 降到 14.70，EdgeAcc 从 3.00 变为 3.03。
- **PRV2$_E$ 的同框架比较。** Ranking 和 SSI 的 RMS 都是 8.533，F1 分别为 28.27 和 29.22。SSIGM 在线为 8.534/35.32，相对 SSI 的 F1 提升约 20.9%。离线为 8.530/34.85，EdgeComp 从在线的 17.78 降到 16.97，EdgeAcc 从 3.04 变为 3.10。两组离线结果都省去训练时的教师前向，F1 略低、EdgeComp 更好。跨架构读表时，PR 的尺度 RMS 在这些真实域行中整体更低。[原文 §4.3](https://arxiv.org/pdf/2501.01121v1#page=8)

### KITTI 与 ScanNet++ 的局部轮廓对照

![图 6 街景、植被和室内物体的五组结果，逐列给出 RGB、两种基模型以及各自接入 PRV2 E 后的深度](/patchrefiner-v2/fig6.jpg)

<p class="note-caption">图 6 · KITTI 和 ScanNet++ 上的定性比较。PRV2 能在不同的真实域数据集上，持续改善多种基模型（ZoeDepth、DAV2）的高分辨率深度估计。请放大查看边界附近的细节。</p>

按成对列阅读图 6，第二、三列固定 ZoeDepth，第四、五列固定 DAV2。加上 PRV2$_E$ 后，室外例子中远近交界处更分明，室内例子的盆栽叶片和前景物体轮廓保留得更完整。两套真实数据都只展示定性结果，无法从图例读出测试集平均误差或平均边界收益。[原文图 6](https://arxiv.org/pdf/2501.01121v1#page=7) · [附录 A](https://arxiv.org/pdf/2501.01121v1#page=9)

## §4 消融实验

### MobileNet 的轻量化、端到端训练、门控与预训练

<p class="note-caption">表 4 · UnrealStereo4K 上的框架消融。F2C 和 C2F 分别指双向融合模块中的细到粗和粗到细模块。E2E 和 NP 分别是端到端训练和噪声预训练的缩写。时间为细化分支处理一张图的平均推理时长。</p>

![表 4 MobileNet 框架消融列出各行启用的 F2C、E2E、C2F、NP 以及 RMSE、参数量和时延，另对照 GDU 和预训练范围](/patchrefiner-v2/table4.png)

表 4 固定 MobileNet、$P=16$，时延用单张 NVIDIA A100 测试。粗基线 RMSE 为 1.289。以只换轻量编码器的①为起点，表中逐项分离出训练方式、门控和预训练的贡献。[原文 §4.4 与表 4](https://arxiv.org/pdf/2501.01121v1#page=8)

- **①、②、③ 控制 F2C 和训练方式。** ①直接把重的局部模型换掉，F2C 仍在，RMSE 为 1.201，27.5M，0.08 s。②把 F2C 扩到 70.2M、0.38 s，RMSE 变为 1.214。③沿用①的规模与时延并改为端到端训练，降到 1.184。直接扩容在该设置下没有恢复精度。
- **③、④、⑥、⑦ 检查 C2F 和 GDU。** ④加入完整 C2F 后，RMSE 从 1.184 降至 1.041，约降 12%，代价是增至 47.0M 和 0.32 s。⑥用无 GDU 的多尺度聚合，得到 1.137、34.5M、0.19 s。⑦用 PR 的融合取代 GDU，保持 47.0M、0.32 s，RMSE 回到 1.202。作者将后者归因于直接融合时粗特征占主导，原文用性能变化与图 3 的通道响应支持这一解释。
- **④、★、⑧、⑨ 比较预训练范围。** 完整 NP（★）将 1.041 再降到 1.003，无额外推理开销。⑧表中标作 `AP, only load encoder`，正文说明只载入 NP 后的编码器，RMSE 是 1.029。⑨去掉 ImageNet 初始化，从头训练细化分支得到 1.059，④使用 ImageNet 初始化取得 1.041。三行的参数与推理时间相同。NP 的最大收益来自同时初始化编码器和两种融合模块。[原文表 4](https://arxiv.org/pdf/2501.01121v1#page=8)

### EfficientNet 与 ConvNeXt 的架构消融

<p class="note-caption">表 6 · UnrealStereo4K 上 PRV2<sub>E</sub> 的消融。F2C 和 C2F 分别指双向融合模块中的细到粗和粗到细模块。E2E 和 NP 分别是端到端训练和噪声预训练的缩写。时间为细化分支处理一张图的平均推理时长。</p>

![表 6 EfficientNet 版本对照替换局部模型、扩大 F2C、端到端、加入 C2F 与完整预训练](/patchrefiner-v2/table6.png)

原文附录 B 用相同的阶段性设置重复表 4 的主要架构对照。EfficientNet 版仅换编码器的 ① 为 1.118、51.7M、0.29 s。②扩大 F2C 后为 1.185、95.6M、0.47 s。③启用端到端训练后为 1.100，沿用①的参数与时间。④加 C2F 得到 0.985、72.1M、0.57 s。★加 NP 后达到 0.947，参数和细化时间不变。[附录 B、表 6](https://arxiv.org/pdf/2501.01121v1#page=9)

<p class="note-caption">表 7 · UnrealStereo4K 上 PRV2<sub>C</sub> 的消融。</p>

![表 7 ConvNeXt 版本对照仅换编码器、F2C 扩容、端到端、C2F 以及 NP 五种设置](/patchrefiner-v2/table7.png)

ConvNeXt 版仅换编码器的 ① 是 1.095、226.9M、0.38 s，②扩 F2C 成了 1.151、270.9M、0.61 s。③加入端到端训练达到 1.089。④加 C2F 后降为 0.946，细化分支 245.8M、0.62 s。★再加 NP 后是 0.883，推理规格不变。表 6、7 的完整模型 RMSE 为 0.947 和 0.883，表 1 对应行分别是 0.948 和 0.884。原文未交代这两个 0.001 差值的来源，读数各沿用所在表。[附录 B、表 7](https://arxiv.org/pdf/2501.01121v1#page=9) · [表 1](https://arxiv.org/pdf/2501.01121v1#page=6)

### Cityscapes 上的深度对齐与梯度计算顺序

<p class="note-caption">表 5 · Cityscapes 上的损失设计消融。GMSSI 表示先计算预测和伪标签的梯度图，再用 LSE 对齐，最后计算尺度与平移不变损失。</p>

![表 5 在第一代 PR 上对照 SSI、GM、GMSSI、SSIGM 的 EdgeAcc 与 EdgeComp](/patchrefiner-v2/table5.png)

附录在原版 PR 上比较损失，固定为离线伪标签，避免框架升级和教师生成方式同时变化。SSI 直接比较对齐后的深度数值，EdgeAcc/EdgeComp 为 3.28/17.04。单独做梯度匹配 GM 得到 3.00/15.48。先求梯度再对齐的 GMSSI 得到 3.25/14.89。先对齐深度再比梯度的 SSIGM 得到 3.03/14.70。GM 的边缘定位距离最低，SSIGM 的完整度距离最低，且两项在本表中都优于 GMSSI。表 5 未报告各行的尺度 RMSE，表 3 则给出了 SSIGM 的尺度和边界联合比较。[附录 B、表 5](https://arxiv.org/pdf/2501.01121v1#page=9)

## §5 局限性

- **速度倍率只覆盖细化端。** 图 1 和表 1 的新增参数量、单图时间均按细化分支统计，整图粗网络仍需要一次前向。切块越多，推理还要承担更多局部计算和拼接。表 4 的单卡数据无法给出其他设备、分辨率或重叠模式的整图吞吐。[原文表 1](https://arxiv.org/pdf/2501.01121v1#page=6) · [§4.4](https://arxiv.org/pdf/2501.01121v1#page=8)
- **误差、边界与模型预算各有口径。** U4K 中最快的变体并非误差最低的变体，ZoeDepth+PRV2$_C$ 的最低 RMS 也伴随高于 PR 的 SEE。真实域里 Cityscapes 的尺度多半接近同架构的 SSI 基线，主要改善集中在边界。KITTI 和 ScanNet++ 在 v1 只提供图示。[原文表 1](https://arxiv.org/pdf/2501.01121v1#page=6) · [表 3、图 6](https://arxiv.org/pdf/2501.01121v1#page=7)
- **公开快照可解释关键计算，训练复现仍缺日程细节。** 两份发布配置面向评测，无法由此确定各训练阶段原始的优化器、步数和损失权重。v1 未给出局部窗口的设置，源码默认值和会议版摘要提供了额外线索。核对式（6）应同时看 v1 的符号定义和代码的实际残差。[原文 §3.3–§4.2](https://arxiv.org/pdf/2501.01121v1#page=6) · [会议版摘要][openreview] · [SSIGM 实现][code-ssigm]

[arxiv]: https://arxiv.org/abs/2501.01121v1
[paper]: https://arxiv.org/pdf/2501.01121v1
[openreview]: https://openreview.net/forum?id=AAqeYdGdn2
[confpdf]: https://openreview.net/pdf?id=AAqeYdGdn2
[conference]: https://iclr.cc/Conferences/2026
[poster]: https://iclr.cc/virtual/2026/poster/10011064
[project]: https://zhyever.github.io/PatchRefinerV2/
[repo]: https://github.com/zhyever/PatchRefinerV2
[snapshot]: https://github.com/zhyever/PatchRefinerV2/tree/7f6341c58c12d98743edb8769d0471fbf9f17e62
[v1-training]: https://github.com/zhyever/PatchRefiner/blob/main/docs/user_training.md
[code-readme]: https://github.com/zhyever/PatchRefinerV2/blob/7f6341c58c12d98743edb8769d0471fbf9f17e62/README.md#L54-L95
[code-entry]: https://github.com/zhyever/PatchRefinerV2/blob/7f6341c58c12d98743edb8769d0471fbf9f17e62/tools/test.py#L197-L247
[code-cli]: https://github.com/zhyever/PatchRefinerV2/blob/7f6341c58c12d98743edb8769d0471fbf9f17e62/tools/test.py#L47-L73
[code-tester]: https://github.com/zhyever/PatchRefinerV2/blob/7f6341c58c12d98743edb8769d0471fbf9f17e62/estimator/tester/tester.py#L102-L126
[code-pl]: https://github.com/zhyever/PatchRefinerV2/blob/7f6341c58c12d98743edb8769d0471fbf9f17e62/estimator/tester/tester.py#L214-L244
[code-u4k]: https://github.com/zhyever/PatchRefinerV2/blob/7f6341c58c12d98743edb8769d0471fbf9f17e62/configs/patchrefinerv2_u4k.yaml#L4-L100
[code-city-model]: https://github.com/zhyever/PatchRefinerV2/blob/7f6341c58c12d98743edb8769d0471fbf9f17e62/configs/patchrefinerv2_cityscapes.yaml#L57-L112
[code-city-loss]: https://github.com/zhyever/PatchRefinerV2/blob/7f6341c58c12d98743edb8769d0471fbf9f17e62/configs/patchrefinerv2_cityscapes.yaml#L138-L156
[code-student]: https://github.com/zhyever/PatchRefinerV2/blob/7f6341c58c12d98743edb8769d0471fbf9f17e62/estimator/models/patchrefiner_semi.py#L194-L196
[code-teacher]: https://github.com/zhyever/PatchRefinerV2/blob/7f6341c58c12d98743edb8769d0471fbf9f17e62/estimator/models/patchrefiner_semi.py#L61-L74
[code-semi]: https://github.com/zhyever/PatchRefinerV2/blob/7f6341c58c12d98743edb8769d0471fbf9f17e62/estimator/models/patchrefiner_semi.py#L121-L183
[code-base]: https://github.com/zhyever/PatchRefinerV2/blob/7f6341c58c12d98743edb8769d0471fbf9f17e62/estimator/models/patchrefinerplus.py#L50-L103
[code-roi]: https://github.com/zhyever/PatchRefinerV2/blob/7f6341c58c12d98743edb8769d0471fbf9f17e62/estimator/models/patchrefinerplus.py#L193-L257
[code-stem]: https://github.com/zhyever/PatchRefinerV2/blob/7f6341c58c12d98743edb8769d0471fbf9f17e62/estimator/models/patchrefinerplus.py#L119-L132
[code-encoder]: https://github.com/zhyever/PatchRefinerV2/blob/7f6341c58c12d98743edb8769d0471fbf9f17e62/estimator/models/blocks/lightweight_refiner.py#L299-L336
[code-c2f]: https://github.com/zhyever/PatchRefinerV2/blob/7f6341c58c12d98743edb8769d0471fbf9f17e62/estimator/models/blocks/bi_directional_fusion_model.py#L183-L207
[code-gdu]: https://github.com/zhyever/PatchRefinerV2/blob/7f6341c58c12d98743edb8769d0471fbf9f17e62/estimator/models/blocks/bi_directional_fusion_model.py#L39-L81
[code-fusion]: https://github.com/zhyever/PatchRefinerV2/blob/7f6341c58c12d98743edb8769d0471fbf9f17e62/estimator/models/blocks/bi_directional_fusion_model.py#L379-L446
[code-train]: https://github.com/zhyever/PatchRefinerV2/blob/7f6341c58c12d98743edb8769d0471fbf9f17e62/estimator/models/patchrefinerplus.py#L444-L485
[code-np]: https://github.com/zhyever/PatchRefinerV2/blob/7f6341c58c12d98743edb8769d0471fbf9f17e62/estimator/models/patchrefinerplus.py#L400-L440
[code-silog]: https://github.com/zhyever/PatchRefinerV2/blob/7f6341c58c12d98743edb8769d0471fbf9f17e62/estimator/models/losses.py#L24-L57
[code-lse]: https://github.com/zhyever/PatchRefinerV2/blob/7f6341c58c12d98743edb8769d0471fbf9f17e62/estimator/models/losses.py#L338-L358
[code-ssigm]: https://github.com/zhyever/PatchRefinerV2/blob/7f6341c58c12d98743edb8769d0471fbf9f17e62/estimator/models/losses.py#L946-L1053
[code-tile]: https://github.com/zhyever/PatchRefinerV2/blob/7f6341c58c12d98743edb8769d0471fbf9f17e62/estimator/models/baseline_pretrain.py#L222-L368
[code-cai]: https://github.com/zhyever/PatchRefinerV2/blob/7f6341c58c12d98743edb8769d0471fbf9f17e62/estimator/models/patchrefinerplus.py#L488-L548
[code-blend]: https://github.com/zhyever/PatchRefinerV2/blob/7f6341c58c12d98743edb8769d0471fbf9f17e62/estimator/models/utils.py#L23-L60
[code-metric]: https://github.com/zhyever/PatchRefinerV2/blob/7f6341c58c12d98743edb8769d0471fbf9f17e62/estimator/utils/metric.py#L11-L94
[code-see]: https://github.com/zhyever/PatchRefinerV2/blob/7f6341c58c12d98743edb8769d0471fbf9f17e62/estimator/utils/metric.py#L127-L147
[code-boundary]: https://github.com/zhyever/PatchRefinerV2/blob/7f6341c58c12d98743edb8769d0471fbf9f17e62/estimator/utils/metric.py#L210-L269
[code-city-metric]: https://github.com/zhyever/PatchRefinerV2/blob/7f6341c58c12d98743edb8769d0471fbf9f17e62/estimator/datasets/cityscapes_dataset.py#L368-L417
