---
type: paper
tags: ['Data-centric', 'Benchmark']
status: reading
summary: 'To this end, we introduce a learned Matting Quality Evaluator (MQE) that assesses semantic and boundary quality of alpha mattes without ground truth.'
models: ['MatAnyone 2', 'MQE', 'VMReal']
---

# MatAnyone 2（用像素级质量评估扩展视频抠图训练）

> [CVPR 2026 论文集][cvpr] · [arXiv v2 全文及附录][paper] · [项目页与视频](https://pq-yang.github.io/projects/MatAnyone2/) · [官方代码][repo] · [评测说明][eval]
>
> **精读进度**
>
> - 🔄 §1 引言
> - 🔄 §2 方法
> - 🔄 §3 对比实验
> - 🔄 §4 消融实验
> - 🔄 §5 局限性

::: tip 发表信息
- **预印本首发**　2025 年 12 月 12 日（[arXiv v1](https://arxiv.org/abs/2512.11782v1)）。本笔记采用 2026 年 3 月 16 日提交的 [v2](https://arxiv.org/abs/2512.11782v2)，图表和公式均沿用该版编号。
- **正式发表**　[CVPR 2026][cvpr]，2026 年 6 月，第 37476–37485 页。[会议版 PDF](https://openaccess.thecvf.com/content/CVPR2026/papers/Yang_MatAnyone_2_Scaling_Video_Matting_via_a_Learned_Quality_Evaluator_CVPR_2026_paper.pdf) · [补充材料](https://openaccess.thecvf.com/content/CVPR2026/supplemental/Yang_MatAnyone_2_Scaling_CVPR_2026_supplemental.pdf)

```bibtex
@InProceedings{Yang_2026_CVPR,
    author    = {Yang, Peiqing and Zhou, Shangchen and Hao, Kai and Tao, Qingyi},
    title     = {MatAnyone 2: Scaling Video Matting via a Learned Quality Evaluator},
    booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
    month     = {June},
    year      = {2026},
    pages     = {37476-37485}
}
```
:::

## §1 引言

**任务是首帧掩码引导的人像视频抠图。** 给定一段 RGB 视频和首帧中目标人物的分割掩码，模型要为后续每一帧预测逐像素的不透明度 $\alpha$。人物内部通常接近 1，背景接近 0，发丝间透出的背景和运动模糊会产生介于两者之间的过渡。视频还多了一项要求。人物转身、抬手或被遮挡后重新出现时，模型仍要跟对目标，让这些细节随动作自然变化。

![图 1 对照原视频、MatAnyone、GVM 与 MatAnyone 2 在发丝、逆光轮廓和运动人物上的抠图结果](/matanyone2/fig1.jpg)

<p class="note-caption">图 1 ·（a）在保留精细细节、避免分割式边界方面，MatAnyone 2 显著优于 MatAnyone，在逆光等困难光照下也更加稳健。（b）作为基于扩散的视频抠图方法，GVM 经常生成模糊的 alpha matte，在发丝等物体边界处出现不自然的过渡。相比之下，MatAnyone 2 能生成清晰、高质量且边界细节自然的 alpha matte。（建议放大查看）</p>

为什么模型能跟住整个人，头发却像剪成了一整块？作者把原因追溯到训练数据。此前规模最大的抠图前景集 VM800 只有 **826 段**，约为 SAM 2 使用的视频目标分割数据规模的六十分之一。把前景贴到随机背景能增加组合数量，但光照不匹配和合成边界会拉开训练画面与实拍视频的差距。真实视频中的发丝还会逐帧变形，逐像素人工标注的代价很高。[原文 §1–2](https://arxiv.org/pdf/2512.11782v2#page=2)

大量视频分割数据能教会模型辨认目标。先做分割预训练、再用少量抠图数据微调，已学到的分割能力可能退化。第一代 MatAnyone 把分割和抠图放在一起训练，人物与背景内部有明确的二值监督，发丝附近却只能依靠较弱的无监督约束。图 1(a) 里，轮廓大致正确，发丝之间原本能透出背景的部分却被填实了。

MatAnyone 2 将这个问题拆成两步。先用有人工 alpha 标注的静态图像，训练一个能判断「这张候选 matte 哪些位置可信」的质量评估器。再让它到没有人工 alpha 的真实视频上工作，既负责筛选训练标签，也负责评价抠图模型刚生成的结果。视频主干沿用 MatAnyone。真实视频基准 CRGNN 上，梯度误差 Grad 从第一代的 **15.55 降至 11.74**，时间变化误差 dtSSD 从 **5.44 降至 4.54**。[表 2](https://arxiv.org/pdf/2512.11782v2#page=7)

论文的三项贡献分别对应监督信号、训练数据和时间跨度。

- **抠图质量评估器（MQE）。** 同时判断主体内部的前景、背景错分和边缘细节缺失。训练视频模型时提供在线反馈，制作数据时逐像素选择候选标签。图 4 展示两类错误，图 10 检验预测与真实偏差的关系。
- **真实视频数据集 VMReal。** 以时间稳定的视频预测为基础，选择性补入高质量边界，保留约 2.8 万段实拍视频、240 万帧及配套的可靠性图。表 6 还验证了这批数据对 RVM 的作用。
- **长视频参考帧策略。** 保持局部训练片段长度，从窗口外引入参考帧，并随机遮掉部分参考内容。表 3、图 7 和图 12 检验模型能否找回早期画面中没出现过的身体部位和手持物体。

## §2 方法

### Pipeline 总览

![图 2 左侧为第一代的合成抠图与分割联合训练，右侧为 VMReal 可靠像素监督、在线 MQE 反馈与窗口外参考帧](/matanyone2/fig2.png)

<span class="note-caption">图 2 · MatAnyone 与 MatAnyone 2 的比较。（a）MatAnyone 借助分割监督弥补视频抠图数据不足。核心区域的指导（$\mathcal L_{cert.}$）可靠，边界监督（$\mathcal L_{uncert.}$）较弱，因而产生类似分割掩码的 matte。它的记忆局限于局部训练窗口，限制了对外观大幅变化的建模能力。（b）MatAnyone 2 使用真实视频数据集 VMReal 训练，每份 alpha 标签都配有一张二值评价图。这样就能在可靠像素上计算带掩码的抠图损失 $\mathcal L_{mat}^M$，同时由学得的 MQE 提供 $\mathcal L_{eval}$，监督核心与边界区域。为应对大幅变化，参考帧策略引入长程时间线索，在不增加额外记忆开销的情况下提高对外观大幅变化的鲁棒性。</span>

读图 2(b) 时，先分清右上角的两张图。`Alpha Label` 表示某个像素应该有多不透明，`Eval. Map` 表示这份标签在该像素上有多可信。两图里同一个白色像素的含义不同。前者表示不透明，后者表示允许用该位置监督模型。**一个完全透明的背景像素也可以有可靠的标签。** [原文图 2](https://arxiv.org/pdf/2512.11782v2#page=3)

沿着一帧真实视频在训练中的去向，可以把图 2、3、5 连起来读。

1. **先训练评估器。** 图 3 中，MQE 读取 RGB、候选 alpha 和目标分割掩码。作者用有人工真值的 P3M-10k 图像教它辨认哪些位置有误。
2. **离线准备标签。** 图 5 中，MQE 分别检查视频分支和图像分支的预测，决定哪里沿用视频结果、哪里引入图像细节。最终保存 RGB、融合 alpha 和可靠性图。
3. **在线训练主干。** 图 2(b) 右上用预先保存的可靠性图选择监督像素，右下用 MQE 重新检查主干此刻的预测。前者决定哪里可以相信标签，后者随主干每次预测而改变。
4. **让记忆覆盖更远的时刻。** 图 2(b) 下方蓝色帧来自局部窗口之外。训练时让模型接触与当前外观差异更大的历史线索，推理时由首帧掩码指定目标，再逐帧读写记忆并输出 alpha。

### MQE 如何判断一张 matte 的质量

![图 3 将 RGB、候选 alpha 和目标分割掩码送入 DINOv3 与 DPT，输出逐像素可靠性图](/matanyone2/fig3.png)

<span class="note-caption">图 3 · 给定由视频帧 $I_{rgb}$、预测 alpha $\hat\alpha$ 和分割掩码 $M^{seg}$ 组成的输入三元组，MQE 输出逐像素的二值评价图 $M^{eval}$（1 表示可靠，0 表示错误）。</span>

对输入 $I_{in}^{eval}:=\langle I_{rgb},\hat\alpha,M^{seg}\rangle$，RGB 提供细节依据，候选 $\hat\alpha$ 是待检查的结果，分割掩码 $M^{seg}$ 指明应该检查哪个目标。预训练 DINOv3 编码器提取特征，DPT 解码器把特征还原成空间评价。最终的 $M^{eval}\in\{0,1\}^{H\times W}$ 与图像逐像素对应。[原文 §3.1](https://arxiv.org/pdf/2512.11782v2#page=4)

![图 4 上排对照发丝被抹成硬边的区域，下排对照行人附近错误包含的前景，最右列黑色区域为 MQE 判错的位置](/matanyone2/fig4.jpg)

<p class="note-caption">图 4 · 学得的抠图质量评估器（MQE）无需真值 matte，就能逐像素准确识别（a）边界处质量较低的抠图细节，以及（b）核心区域中存在语义错误的位置。</p>

图 4 的两行说明了分割掩码能帮到哪里。下排人物旁边多抠出一块区域，分割掩码已经足以提示语义错位。上排的发丝则需要回到 RGB 检查，掩码只给出大致轮廓，目标是判断候选 alpha 是否保留了真实的细细过渡。最右列黑色表示判错，白色表示可靠。

### MQE 的监督标签和训练目标

**质量标签从哪里来？** P3M-10k 提供真实图像和人工标注的 $\alpha_{gt}$。要训练 MQE，还需把某个候选预测 $\hat\alpha$ 与真值对照，构造「这份预测哪里可靠」的监督图。附录 A.1 将一张图划成 **$7\times7$ 个互不重叠的网格块**，在各块内计算偏差。[附录 A.1](https://arxiv.org/pdf/2512.11782v2#page=12)

$$
\mathcal D(\cdot)=0.9\cdot MAD+0.1\cdot Grad.
\tag{3}
$$

MAD 衡量 alpha 数值的平均绝对偏差，Grad 衡量梯度结构的偏差。前者能抓住人物或背景大面积错分，后者对头发等边界的过渡敏感。作者把各块的偏差做 min–max 归一化，映射到 $[0,1]$ 后再用式（4）分类。

$$
M^{eval}_{gt}=\mathbb I\!\left(\mathcal D(\alpha_{gt},\hat\alpha)<\delta\right).
\tag{4}
$$

$\mathbb I$ 是指示函数，阈值 $\delta=0.2$。偏差低于阈值的区域为可靠类 1，其余为错误类 0。这个阈值用于制作 MQE 的训练标签。原文说明了块级偏差和逐像素输出，未细述候选预测的生成方式、归一化的统计范围，以及块标签如何映射到像素。

**怎样处理错误区域只占少数的情况？** 大多数像素属于容易判断的前景或背景，真正出错的位置常挤在轮廓附近。作者用 focal loss 降低容易样本的贡献。

$$
\begin{aligned}
\mathcal L_{\mathrm{focal}}={}&-\alpha(1-p)^\gamma y\log(p)\\
&-(1-\alpha)p^\gamma(1-y)\log(1-p).
\end{aligned}
\tag{5}
$$

$p$ 是 MQE 给可靠类 1 的概率，$y$ 是式（4）的二值标签。真实可靠时第一项起作用，真实错误时第二项起作用。若一处错误被模型高置信地判为可靠，较大的 $p$ 会让第二项保留较强惩罚。这里 $\gamma=2$，$\alpha=0.25$ 是类别权重，和图像不透明度使用了同一个字母。

$$
\mathcal L_{MQE}=\mathcal L_{\mathrm{focal}}+\mathcal L_{\mathrm{dice}}.
\tag{6}
$$

式（6）再加入 Dice 损失，约束预测区域与监督区域的重合程度。到这里训练出来的是一个质量评估器。它学会判断一份已有预测的可靠性，接下来便能在缺少人工 alpha 的视频上工作。

### 在线质量指导

把视频抠图网络当前输出的 $\hat\alpha$ 连同 RGB 与分割掩码送给 MQE。图 3 展示的是二值评价结果，训练需要的是每个位置属于**错误类 0 的概率** $P^{(0)}_{eval}$。正文式（1）直接用这张概率图构造惩罚。

$$
\mathcal L_{eval}=\left\|P^{(0)}_{eval}\right\|_1.
\tag{1}
$$

$\ell_1$ 范数把各像素的错误概率汇总起来。某处发丝被抹平时，即使没有这帧的人工 alpha，MQE 仍可以对当前结果给出较高的错误概率。抠图网络优化这项损失时，目标是让预测中被判为错误的程度下降。模型更新后再次评价，就能得到新的反馈。[原文 §3.2](https://arxiv.org/pdf/2512.11782v2#page=4)

::: info 三张图各自回答什么问题
$M^{seg}$ 标出目标人物，$M^{eval}$ 决定哪些离线标签可以参与监督，$P^{(0)}_{eval}$ 则评价当前输出的错误程度。前两张掩码都用 0 和 1，却分别表示前景归属和标签可靠性。在线损失使用第三张图的连续概率。
:::

### VMReal 的离线标注流程

![图 5 视频抠图和图像抠图各生成一份 alpha，MQE 分别检查，用通过评价的图像细节修补视频结果并更新可靠性图](/matanyone2/fig5.png)

<span class="note-caption">图 5 · 自动化双分支标注流程。该流程支持大规模构建真实视频抠图数据集，由此得到 VMReal。两个标注分支互为补充。时间上稳定的 $B_V$ 分支提供基础标注，保留细节的 $B_I$ 分支提供精细边界。选择性地融入 $B_V$ 失败而 $B_I$ 成功的像素，生成融合后的 alpha 及其评价图。右侧示例表明，融合标注兼顾稳定的语义和丰富的边界细节，适合训练视频抠图模型。</span>

**视频与目标掩码。** 高质量子集来自视频素材网站和 YouTube，约 4,500 条 1080p 视频，能看到丰富的发丝细节。其余视频来自 SA-V 中以人为主体的子集，多为 720p，提供更多场景、运动和光照变化。SA-V 的单个掩码有时只标出了头部或上半身，还需要把同一个人的多个片段合并起来。[附录 B.2](https://arxiv.org/pdf/2512.11782v2#page=13)

作者先合并人工标注和自动标注的掩码，迭代去除冗余对象。附录给出下列无编号判据。

$$
IoU(M_i,M_j)=\frac{|M_i\cap M_j|}{|M_i|}>0.9.
$$

原文把这个量写作 $IoU$，分母取的是 **$M_i$ 自身的面积**。如果 $M_i$ 的面积有超过 90% 被 $M_j$ 覆盖，就把 $M_i$ 视为冗余掩码。交换两个掩码的位置可能改变判定。接下来用 OWL-SAM 和提示词 `person` 定位人物，将余下掩码按所属人物分组、合并，去掉不能分配给人物的对象以及仍然破碎或不完整的掩码。

**两条标注路径。** 图 5 左侧从视频和 SAM 2 逐帧掩码出发。两条路径使用掩码的方式不同。

| 分支 | 接收的目标信息 | 生成的标签 | 主要风险 |
|---|---|---|---|
| 视频分支 $B_V$，MatAnyone | 首帧掩码确定人物，后续靠视频记忆传播 | 连续、整体稳定的 $\alpha_V$ | 发丝等薄结构可能被并成硬边 |
| 图像分支 $B_I$，MattePro | 把每帧 SAM 2 掩码转成框和点提示，逐帧定位 | 单帧细节丰富的 $\alpha_I$ | 人物和手持物体的归属可能帧间跳变 |

<mark class="hl-key">SA-V 部分有单独的处理规则。</mark> 附录 B.2 说明，这部分视频的可用边界细节有限，作者用 SA-V 已有的视频分割标注与视频抠图结果作为两路候选。图 5 的 MatAnyone 与 MattePro 组合适用于有丰富细节的素材。[原文 §3.3](https://arxiv.org/pdf/2512.11782v2#page=5) · [附录 B.2](https://arxiv.org/pdf/2512.11782v2#page=15)

**逐像素选择。** MQE 用同一帧 RGB 和分割掩码分别检查两份候选，产生 $M_V^{eval}$ 和 $M_I^{eval}$。原文把需要改用图像分支的位置写成 $M^{fuse}=M_I^{eval}\odot(1-M_V^{eval})$，其中 $\odot$ 表示逐元素相乘。下表按这一规则整理高斯平滑前的选择。

| 视频结果 | 图像结果 | 该像素选哪一份 | 是否参与带掩码的抠图损失 |
|---|---|---|---|
| 可靠 | 可靠 | 视频结果 | 是 |
| 可靠 | 错误 | 视频结果 | 是 |
| 错误 | 可靠 | 图像结果 | 是 |
| 错误 | 错误 | 保留视频底图 | 否 |

若在两支交界处直接硬切换，边界可能出现接缝。作者先用 $9\times9$、$\sigma=5.0$ 的高斯核平滑融合掩码，再按式（2）混合两份 alpha。

$$
\alpha=\alpha_V\odot(1-M^{fuse})+\alpha_I\odot M^{fuse}.
\tag{2}
$$

附录把同一张融合掩码记成 $M^F=M_I^{eval}\odot(1-M_V^{eval})$，平滑后用式（13）重述同一次融合。

$$
\alpha=\alpha_V\odot(1-M^F)+\alpha_I\odot M^F.
\tag{13}
$$

平滑后的权重控制两支在边缘怎样过渡，最终监督的有效范围另由 $M^{eval}=M_V^{eval}\cup M_I^{eval}$ 决定。只要有一个分支可靠，就保留该位置。两支都不可靠时，融合图仍有像素值，训练时却不会用这个值强制监督网络。

![图 9 连续五帧中视频分支在发丝处易错，图像分支会丢失人物手中杆件，底部为融合结果和评价图](/matanyone2/fig9.jpg)

<span class="note-caption">图 9 · 在一个视频序列上展示双分支标注流程。视频分支 $B_V$ 的大部分错误集中于细发丝区域，那里容易产生类似分割掩码的 matte，整体语义结构则保持稳定。图像分支 $B_I$ 的语义在帧间很不稳定，例如双手握住的两根杆。虽然它经常恢复锐利的细节，即使人物几乎不动，这些细节也可能明显波动，例如第二帧的头发细节退化。基于这些互补表现，作者以 $B_V$ 稳定且时间一致的预测为基础，在 MQE 引导下选择性融入 $B_I$ 的高质量边界细节。最终 matte 更好地兼顾语义和精细细节，对应评价图中错误像素显著减少，说明最终 matte 的质量较好。（建议放大查看）</span>

读图 9 时先横向看同一分支的五帧，跟踪发丝和杆件。再纵向看同一帧，两份候选下面的黑色区域分别表示各自的错误。底部的融合结果保留了较稳定的物体结构，也给那些只有一个分支能做好的像素留下了监督信号。

### VMReal 的规模与样本格式

<p class="note-caption">表 4 · 数据集比较。按视频片段数、总帧数和输入帧来自合成（前景与背景合成）还是真实视频，对已有的视频抠图训练集进行比较。VM108、VideoMatte240K、VM800 和 SynHairMan 等已有数据集规模相对较小，均为前景与背景的合成数据。VMReal 包含 2.8 万段真实视频，共 240 万帧。</p>

![表 4 以片段数、帧数和真实来源比较五个视频抠图数据集，VM800 为 826 段，VMReal 约 28000 段](/matanyone2/table4.png)

论文所说约 35 倍的规模指**片段数**，参照是 VM800 的 826 段。若按帧数看，VM800 为 32 万帧，VMReal 为 240 万帧。这里的「真实」说的是拍摄来源，alpha 标签由上述流程自动生成。[附录 B.1](https://arxiv.org/pdf/2512.11782v2#page=13)

![图 8 四个实拍场景逐列展示 RGB、融合 alpha 与可靠性图，包括发丝特写、大动作和低照度](/matanyone2/fig8.jpg)

<p class="note-caption">图 8 · VMReal 数据集示例。VMReal 包含多样且富有挑战的真实视频抠图案例，包括人像特写、大幅运动的头发和低照度环境。每段视频均提供高质量 alpha matte 及相应的评价图，支持在复杂真实条件下进行可靠的监督与评估。</p>

图 8 每一列都对应一份训练样本 $\langle I_{rgb},\alpha,M^{eval}\rangle$。第一行是真实视频帧，第二行给目标不透明度，第三行标出哪些位置可以信任。统一成这三项以后，视频网络就能使用同一套带掩码的抠图损失，无需为不同数据来源维护各自的训练网络和损失。

### 可靠像素上的视频抠图损失

对第 $t$ 帧，$\hat\alpha_t$ 为主干当前预测，$\alpha_t$ 为离线标签。可靠性掩码写作 $R_t=\mathbb I(M^{eval}_t=1)$。带掩码的损失分别关心不透明度、空间细节和跨帧变化。[附录 A.2](https://arxiv.org/pdf/2512.11782v2#page=12)

**不透明度。** 式（7）只累加可靠位置上的绝对误差。分母用可靠像素数归一化，$\epsilon$ 避免分母为零。这样，一帧中能采用的标签较少时，损失大小不会只因有效面积变小而等比例缩小。

$$
\mathcal L_{l1}^{M}=\frac{\big\|R_t\odot(\hat\alpha_t-\alpha_t)\big\|_1}{\|R_t\|_1+\epsilon}.
\tag{7}
$$

**边界和纹理。** 单个像素的数值接近，轮廓仍可能过于平滑。式（8）把预测和标签都分解到拉普拉斯金字塔，比较不同尺度的局部变化。$L_{pyr}^{s}$ 表示第 $s$ 层金字塔响应，五层分别计算带掩码的绝对差，按 $2^{s-1}/5$ 加权求和。

$$
\mathcal L_{lap}^{M}=\sum_{s=1}^{5}\frac{2^{s-1}}{5}\,
\frac{\big\|R_t\odot\big(L_{pyr}^{s}(\hat\alpha_t)-L_{pyr}^{s}(\alpha_t)\big)\big\|_1}
{\|R_t\|_1+\epsilon}.
\tag{8}
$$

**时间一致性。** 如果上一帧的标签已经错了，直接用两帧之差会把标签错误带进时序监督。因此只在两帧都可靠的位置计算，取 $R_t^{tc}=R_t\odot R_{t-1}$。预测的帧间变化为 $\Delta\hat\alpha_t=\hat\alpha_t-\hat\alpha_{t-1}$，标签的帧间变化为 $\Delta\alpha_t=\alpha_t-\alpha_{t-1}$。

$$
\mathcal L_{tc}^{M}=\frac{\big\|R_t^{tc}\odot(\Delta\hat\alpha_t-\Delta\alpha_t)\big\|_2^2}
{\|R_t^{tc}\|_1+\epsilon}.
\tag{9}
$$

式（9）比较两次变化之间的平方误差。人物移动时，相同图像坐标的 alpha 本来就会变，模型需要跟上标签的变化。静止区域里多出来的抖动也会受罚。

**合并离线监督与在线反馈。** 式（10）将三个带掩码的损失相加，组成主损失。

$$
\mathcal L_{mat}^{M}=\mathcal L_{l1}^{M}+\mathcal L_{lap}^{M}+\mathcal L_{tc}^{M}.
\tag{10}
$$

附录式（11）沿用正文式（1），对当前预测的错误概率求 $\ell_1$ 范数。它是同一项在线损失，在总目标中只计算一次。

$$
\mathcal L_{eval}=\left\|P^{(0)}_{eval}\right\|_1.
\tag{11}
$$

$$
\mathcal L_{mat}^{total}=\mathcal L_{mat}^{M}+0.1\,\mathcal L_{eval}.
\tag{12}
$$

式（12）的系数 0.1 由作者按经验设置，使在线项与主损失的量级接近。<mark class="hl-key">离线评价图限制标签监督的范围，在线评价器还能检查当前预测的核心区与边界。</mark> 按式（11）和（12），在线项没有再乘一次离线可靠性掩码。[附录 A.2，式（9）–（12）](https://arxiv.org/pdf/2512.11782v2#page=13)

### 长视频参考帧训练

回看图 2 下半部分。第一代在很短的局部窗口内训练，记忆里多是外观相近的连续帧。到了长视频，早期只看到上半身，后面伸出的手臂或出现的衣物就可能被当成背景。把训练窗口从 8 帧直接加长到 40 帧会显著增加显存需求。

MatAnyone 2 保持局部训练片段长度，从窗口之外抽取距离更远的参考帧放进记忆库。图中蓝色的 $t_{r1}$ 和 $t_{r2}$ 位于窗口前后，展示了训练时可以怎样扩大时间跨度。实际推理仍可逐帧推进。[原文 §3.4](https://arxiv.org/pdf/2512.11782v2#page=6)

远帧也可能和当前帧很像。为模拟「记忆里缺少现在需要的信息」，作者又在参考帧边界随机抽 **0–3 个 patch**，在非边界处抽 **0–1 个 patch**，每块尺寸随机取自 $[50,100]$。<mark class="hl-trick">对参考帧的 RGB 和 alpha 在相同位置同时置零。</mark> 模型必须结合当前画面识别参考帧没有提供的部分。论文没有把图中示意的参考帧数量规定为固定采样数。[附录 A.2](https://arxiv.org/pdf/2512.11782v2#page=12)

### 训练配置

下表汇总[正文 §4](https://arxiv.org/pdf/2512.11782v2#page=6)与[附录 A](https://arxiv.org/pdf/2512.11782v2#page=12)。论文对两个网络分别报告了硬件与批大小。

| 配置 | MQE 质量评估器 | MatAnyone 2 视频抠图主干 |
|---|---|---|
| 训练数据 | P3M-10k 的人工 alpha 与候选预测构成评价标签 | VMReal 真实视频、融合 alpha 与可靠性图 |
| 网络 | 预训练 DINOv3 编码器、DPT 解码器 | 沿用 MatAnyone 抠图主干 |
| 训练输入 | RGB、候选 alpha、分割掩码 | 每个局部片段 8 帧，裁到 $480\times480$，引入窗口外参考帧 |
| 硬件与 batch size | 8 张 A800-80G，batch size 16 | 8 张 A800-80G，batch size 16 |
| 优化步数 | **80,000 次迭代** | 原文未给出 |
| 学习率 | 编码器 $3\times10^{-6}$，解码器为编码器的 10 倍 | 原文未给出 |
| 训练目标 | 式（6） | 式（12），在线评价权重为 0.1 |

80K 对应评估器的训练预算。原文没有明确说明 batch size 16 的单卡或全局口径，也没有逐项给出视频主干的优化器、各项消融的训练步数与采样日程。

### 官方实现里的推理路径

[官方仓库，提交 0079197][repo] 已发布抠图推理、评测代码和模型权重。[发布清单](https://github.com/pq-yang/MatAnyone2/blob/0079197acd6d16a741f71558809c06c586c579e0/README.md#L58-L63)仍将视频模型训练代码、MQE 权重及训练代码、VMReal 数据集列为待发布。因此，式（1）至（13）对应的训练过程以论文为准。下面跟踪公开评测程序怎样从首帧掩码得到连续 alpha。

**第一帧。** [评测入口](https://github.com/pq-yang/MatAnyone2/blob/0079197acd6d16a741f71558809c06c586c579e0/evaluation/inference_matanyone_eval.py#L39-L43)在原序列前重复首帧用于预热。首帧掩码可先膨胀、再腐蚀。第一次调用将目标掩码编码进记忆，紧接着对同一张图重新预测 alpha。下面摘自[首帧与后续帧的分支](https://github.com/pq-yang/MatAnyone2/blob/0079197acd6d16a741f71558809c06c586c579e0/evaluation/inference_matanyone_eval.py#L86-L110)。

```python
if ti == 0:
    output_prob = processor.step(image, mask, objects=objects)      # encode given mask
    output_prob = processor.step(image, first_frame_pred=True)      # first frame for prediction
else:
    if ti <= n_warmup:
        output_prob = processor.step(image, first_frame_pred=True)  # reinit as the first frame for prediction
    else:
        output_prob = processor.step(image)
```

预热副本不写入结果。进入后续真实帧时，`processor.step(image)` 只接收当前图像，目标信息来自已有记忆。公开评测脚本没有要求用户逐帧运行 SAM 2、MattePro 或 MQE。图 5 中的大规模双分支工作发生在制备训练标签时。

**读取并更新记忆。** [`InferenceCore._segment`](https://github.com/pq-yang/MatAnyone2/blob/0079197acd6d16a741f71558809c06c586c579e0/matanyone2/inference/inference_core.py#L151-L205) 区分首帧读出和后续帧读出。首帧走 `read_first_frame`，后续帧使用当前帧的查询键和历史记忆做匹配。默认[评测配置](https://github.com/pq-yang/MatAnyone2/blob/0079197acd6d16a741f71558809c06c586c579e0/matanyone2/config/eval_matanyone_config.yaml#L23-L44)中，`top_k` 为 30，`mem_every` 为 5，`max_mem_frames` 为 5，`use_long_term` 关闭。普通帧按间隔写入工作记忆，带输入掩码和首帧预测有单独的写入条件。[写入判定](https://github.com/pq-yang/MatAnyone2/blob/0079197acd6d16a741f71558809c06c586c579e0/matanyone2/inference/inference_core.py#L287-L305) · [更新记忆](https://github.com/pq-yang/MatAnyone2/blob/0079197acd6d16a741f71558809c06c586c579e0/matanyone2/inference/inference_core.py#L364-L393)

[记忆管理器](https://github.com/pq-yang/MatAnyone2/blob/0079197acd6d16a741f71558809c06c586c579e0/matanyone2/inference/memory_manager.py#L220-L260)里还有一处容易与 MQE 混淆的操作。它使用当前和上一帧的特征、上一帧的掩码及记忆值差异来预测不确定性，然后混合新读出的特征与上一帧的特征。

```python
uncert_prob = uncert_output["prob"].unsqueeze(1) # b n 1 h w
visual_readout = visual_readout*uncert_prob + last_msk_value*(1-uncert_prob)
```

这里的 `uncert_prob` 控制推理过程中对记忆特征的取舍。[`pred_uncertainty`](https://github.com/pq-yang/MatAnyone2/blob/0079197acd6d16a741f71558809c06c586c579e0/matanyone2/model/matanyone2.py#L73-L86) 与图 3 的 MQE 输入和用途均不同。图 2 的长程参考帧是训练采样策略，配置中的 `use_long_term` 控制推理记忆库，二者也应分开理解。

**输出 alpha。** [解码器调用](https://github.com/pq-yang/MatAnyone2/blob/0079197acd6d16a741f71558809c06c586c579e0/matanyone2/model/matanyone2.py#L233-L281)融合多尺度图像特征、记忆读出和状态。抠图路径把预测限制在 $[0,1]$，再拼上背景通道。最后 [`output_prob_to_mask`](https://github.com/pq-yang/MatAnyone2/blob/0079197acd6d16a741f71558809c06c586c579e0/matanyone2/inference/inference_core.py#L414-L427) 取出前景通道，保留发丝处的连续值。

```python
if matting:
    new_mask = output_prob[1:].squeeze(0)
```

## §3 对比实验

### 基准、输入和指标

主实验有三种监督条件。VideoMatte 和 YouTubeMatte 的合成视频有完整 alpha 真值，可以逐帧比较。CRGNN 的真实视频有稀疏人工标注，只能在标注帧对齐评测。表 7 的实拍视频缺少人工 alpha，核心区靠分割伪真值，边界靠评估器给出的代理指标。[原文 §4.1](https://arxiv.org/pdf/2512.11782v2#page=6) · [官方评测文档][eval]

| 指标 | 比较什么 | 官方评测脚本中的读数 |
|---|---|---|
| MAD ↓ | 预测 alpha 与真值的平均绝对偏差 | 均值乘 1,000 |
| MSE ↓ | alpha 的均方误差，较大的偏差受罚更重 | 均值乘 1,000 |
| Grad ↓ | 高斯导数得到的梯度幅度差异，反映边缘形状和过渡 | 梯度差的平方和除以 1,000 |
| dtSSD ↓ | 预测与真值在两个评测时刻之间的 alpha 变化是否相符 | 时间差误差的均方根乘 100 |
| Conn ↓ | 按一系列阈值检查前景连通结构的差异 | 连通性误差求和后除以 1,000，仅低分辨率表列出 |

[低分辨率评测](https://github.com/pq-yang/MatAnyone2/blob/0079197acd6d16a741f71558809c06c586c579e0/evaluation/eval_lr.py#L146-L247)在计算 Grad 前分别对预测和真值做 min–max 归一化，[高分辨率评测](https://github.com/pq-yang/MatAnyone2/blob/0079197acd6d16a741f71558809c06c586c579e0/evaluation/eval_hr.py#L150-L209)直接对读入的 alpha 求梯度。Grad 还会随纳入求和的像素数变化，因此要在同一数据集、同一分辨率内比较各方法。

从官方批量推理脚本可以核对首帧处理。下表按数据集整理命令行传入的 `warmup`、`erode_kernel` 和 `dilate_kernel`，预热次数只控制首帧重复输入。

| 评测配置 | 预热次数 | 腐蚀核参数 | 膨胀核参数 |
|---|---:|---:|---:|
| [VideoMatte](https://github.com/pq-yang/MatAnyone2/blob/0079197acd6d16a741f71558809c06c586c579e0/evaluation/infer_batch_lr_vm.sh#L24-L32) 和 [YouTubeMatte](https://github.com/pq-yang/MatAnyone2/blob/0079197acd6d16a741f71558809c06c586c579e0/evaluation/infer_batch_lr_yt.sh#L24-L32)，512 × 288 | 1 | 4 | 4 |
| [VideoMatte](https://github.com/pq-yang/MatAnyone2/blob/0079197acd6d16a741f71558809c06c586c579e0/evaluation/infer_batch_hr_vm.sh#L24-L32) 和 [YouTubeMatte](https://github.com/pq-yang/MatAnyone2/blob/0079197acd6d16a741f71558809c06c586c579e0/evaluation/infer_batch_hr_yt.sh#L24-L32)，1920 × 1080 | 10 | 15 | 15 |
| [CRGNN](https://github.com/pq-yang/MatAnyone2/blob/0079197acd6d16a741f71558809c06c586c579e0/evaluation/infer_batch_crgnn.sh#L19-L27) | 10 | 10 | 10 |

### VideoMatte 与 YouTubeMatte

表 1 分两组基线。**无额外引导**的方法包括 MODNet、RVM、RVM-Large 和基于视频扩散的 GVM。**掩码引导**的方法包括 AdaM、FTP-VM、MaGGIe 和 MatAnyone。MaGGIe 使用逐帧实例掩码，MatAnyone 2 只接收首帧目标掩码。AdaM 在 YouTubeMatte 两档分辨率下均未列数值。

<span class="note-caption">表 1 · 在不同来源的视频抠图基准上的定量比较。最优和次优结果分别以红色下划线和橙色标出。$*$ 表示 GVM 是基于扩散的视频抠图方法，利用了丰富的 Stable Video Diffusion 先验，本文方法则完全基于 CNN。$\dagger$ 表示 MaGGIe 需要每帧的实例掩码作为引导，本文方法只在第一帧需要。</span>

![表 1 比较九种方法在 VideoMatte 与 YouTubeMatte 两档分辨率上的 MAD、MSE、Grad、dtSSD 和低分辨率 Conn](/matanyone2/table1.png)

下表只摘出第一代与第二代，按原表中的顺序读作 MatAnyone → MatAnyone 2。四组设置下，MatAnyone 2 在原表列出的每项误差上都取得最低值。[原文表 1](https://arxiv.org/pdf/2512.11782v2#page=6)

| 数据集与分辨率 | MAD ↓ | MSE ↓ | Grad ↓ | dtSSD ↓ | Conn ↓ |
|---|---:|---:|---:|---:|---:|
| VideoMatte 512 × 288 | 5.15 → 4.73 | 0.93 → 0.55 | 0.67 → 0.51 | 1.18 → 1.12 | 0.26 → 0.20 |
| VideoMatte 1920 × 1080 | 4.24 → 4.10 | 0.33 → 0.28 | 4.00 → 3.45 | 1.19 → 1.15 | — |
| YouTubeMatte 512 × 288 | 2.72 → 2.30 | 1.01 → 0.78 | 0.97 → 0.78 | 1.60 → 1.45 | 0.39 → 0.32 |
| YouTubeMatte 1920 × 1080 | 1.99 → 1.61 | 0.71 → 0.50 | 8.91 → 7.14 | 1.65 → 1.53 | — |

**VideoMatte。** 低分辨率下，MaGGIe 的 MSE 和 Grad 分别为 0.60 和 0.57。MatAnyone 2 用首帧引导取得 0.55 和 0.51。高分辨率下，最接近的旧模型是 MatAnyone，第二代的 Grad 从 4.00 降至 3.45，同时 dtSSD 略降，说明边界改善时没有付出更大帧间变化误差的代价。

**YouTubeMatte。** 低分辨率下，GVM 的 Grad 为 0.79，与 MatAnyone 2 的 0.78 接近，二者的 MAD 则为 3.30 和 2.30。高分辨率下，MaGGIe 的 Grad 为 7.69，低于 MatAnyone 的 8.91。MatAnyone 2 将其进一步降到 7.14。比较第一、二代能看到训练方案的整体收益，比较各列次优值则能看出与最强外部基线的差距。

::: warning 表 1 的汇总口径
正文 §4.1.1 报告相对 MatAnyone，Grad 和 Conn 分别降低 27.1% 和 22.4%。原文没有列出这组百分比如何跨数据集与分辨率汇总。上表保留各设置的原始读数。表注中「完全基于 CNN」是作者与扩散路线对照时的说法，[公开模型定义](https://github.com/pq-yang/MatAnyone2/blob/0079197acd6d16a741f71558809c06c586c579e0/matanyone2/model/matanyone2.py#L47-L55)还包含 `QueryTransformer` 和 `ObjectSummarizer`。
:::

### CRGNN 真实视频

<p class="note-caption">表 2 · 在 CRGNN 真实视频数据集上的定量比较。该数据集包含 19 段视频，每 10 帧人工标注一帧 alpha 真值。最优和次优结果分别以红色下划线和橙色标出。</p>

![表 2 在 CRGNN 的稀疏人工标注上比较 RVM、RVM-Large、GVM、FTP-VM、MaGGIe 和两代 MatAnyone](/matanyone2/table2.png)

这一组对照回答合成视频上的收益能否迁移到实拍画面。无引导组为 RVM、RVM-Large、GVM，掩码引导组为 FTP-VM、MaGGIe 和两代 MatAnyone。按 MAD、MSE、Grad、dtSSD 的顺序，第一代为 **5.76、3.04、15.55、5.44**，第二代为 **4.24、2.00、11.74、4.54**。GVM 在 MAD、MSE、dtSSD 上排第二，分别为 5.03、2.15、4.86。Grad 次优的是 RVM-Large，分数为 13.26。[原文表 2](https://arxiv.org/pdf/2512.11782v2#page=7)

[CRGNN 评测脚本](https://github.com/pq-yang/MatAnyone2/blob/0079197acd6d16a741f71558809c06c586c579e0/evaluation/eval_crgnn.py#L132-L174)用 `pred_idx = true_idx * 10` 把标注序号映射回原视频位置。dtSSD 使用当前和上一个标注时刻，因此对应原视频中相隔 10 帧的变化。逐帧闪烁还需结合连续视频观察。

### 真实场景的定性比较

![图 6 从左至右对照视频帧、RVM、GVM、MatAnyone 和 MatAnyone 2，重点为风吹动的头发、暗处身体轮廓和复杂光照下的细节](/matanyone2/fig6.jpg)

<p class="note-caption">图 6 · 真实视频上的定性比较。在风吹头发（第一行）和复杂光照场景（最后两行）等困难条件下，MatAnyone 2 在细节提取和语义准确性方面均显著优于领先的无辅助输入方法 RVM、扩散方法 GVM 和掩码引导方法 MatAnyone。</p>

图 6 的第一行可以同时看绿幕合成结果和下方灰度 alpha。GVM 在头发边缘有较宽的模糊过渡，第一代 MatAnyone 容易把相邻发丝连成硬边。再看下面两行，暗处的人体轮廓能检查主体是否完整，亮背景下的发丝能检查细结构有没有丢失。

![图 11 真实视频中逆光发丝、卷发与抬手动作的局部放大，对比 RVM、GVM、MaGGIe 和两代 MatAnyone](/matanyone2/fig11.jpg)

<p class="note-caption">图 11 · 更多真实视频上的定性比较。MatAnyone 2 在细节提取和语义准确性方面均显著优于领先的无辅助输入方法 RVM、扩散方法 GVM 和掩码引导方法 MaGGIe、MatAnyone，尤其是在具有挑战性的真实环境中。（建议放大查看）</p>

图 11 加入逐帧实例掩码引导的 MaGGIe。按黄色框定位原画面，再逐列比较发丝与背景之间有没有自然的灰度过渡。帧间是否闪烁可在[项目页的连续视频](https://pq-yang.github.io/projects/MatAnyone2/)中观察。

### 没有人工 alpha 的实拍视频

表 7 沿用第一代 MatAnyone 的无真值视频基准。左侧以 SAM 2 分割结果作为伪真值，在可以确定前景或背景的核心区域计算 MAD、MSE、dtSSD。右侧用 MQE 预测错误像素，分三个范围统计比例。**ERR** 看整帧，**MER** 只看前景，**BER** 只看形态学膨胀、腐蚀得到的边界带。三项都以百分比报告，越低越好。[附录 C.3](https://arxiv.org/pdf/2512.11782v2#page=17)

<p class="note-caption">表 7 · 在没有真实 alpha 标注的实拍视频基准上进行定量比较。ERR 反映整帧中不可靠像素的总比例，MER 评估前景区域内的不可靠比例，BER 关注通过形态学膨胀和腐蚀得到的边界带。这些基于评估器的质量指标补充了正文表 2，在那里基于参考的指标只能在核心区域计算。最优和次优结果分别用红色下划线和橙色标出。所有基于评估器的指标均以百分比报告。</p>

![表 7 左侧对比核心区语义和时间误差，右侧对比整帧、前景与边界带内的 MQE 判错比例](/matanyone2/table7.png)

对照组包括 MODNet、RVM、RVM-Large、GVM、FTP-VM、MaGGIe 和 MatAnyone。两代 MatAnyone 在核心区的 MAD 都为 **0.19**，MSE 都为 **0.13**，dtSSD 从 1.08 降至 0.99。MQE 判错的整帧比例从 0.62% 降至 0.46%，前景比例从 1.69% 降至 1.13%，边界带比例从 **20.23% 降至 15.19%**。仅看核心区的平均误差，容易漏掉边界的差异。

::: warning 两个真实视频实验的参考信号
表 7 原注提到了正文表 2。按正文 §4.1.1、附录 C.3 与评测代码，表 2 的 CRGNN 使用间隔标注的人工 alpha，表 7 的核心区才使用 SAM 2 伪真值。表 7 右侧的判错比例来自参与训练指导的同类 MQE，适合定位问题，不能直接当作人工测得的错误率。
:::

## §4 消融实验

### 在线指导、VMReal 和参考帧各带来什么

表 3 将评测固定在 **YouTubeMatte 1920 × 1080**，从第一代 MatAnyone 开始逐项增加设计。每一行都保留上一行已经启用的组件。[原文 §4.2](https://arxiv.org/pdf/2512.11782v2#page=8)

<span class="note-caption">表 3 · 在 YouTubeMatte（$1920\times1080$）上对在线指导 $\mathcal L_{eval}$、VMReal 数据集和参考帧策略进行消融。以 MatAnyone 作为基线，即实验（a）。</span>

![表 3 逐步加入在线指导、VMReal 和参考帧训练，MAD 从 1.99 经 1.90、1.76 降至 1.61](/matanyone2/table3.png)

**（a）→（b），只加在线指导。** 沿用 MatAnyone 的训练日程，仍对抠图和分割数据分别使用原有损失，额外加入式（1）。MAD 从 1.99 降到 1.90，MSE 从 0.71 降到 0.62，Grad 从 **8.91 降到 8.20**，dtSSD 从 1.65 降到 1.63。在尚未引入 VMReal 时，在线评价已经能改善边界和像素误差，时间指标的变化较小。

**（b）→（c），再用 VMReal。** 保留在线指导，改用真实视频、融合 alpha 和可靠性图进行训练。MAD 从 1.90 降至 1.76，MSE 从 0.62 降至 0.61，Grad 从 8.20 降至 7.65，dtSSD 从 **1.63 降至 1.54**。这是三次改动中 dtSSD 下降最多的一次。这个增益包含数据规模、真实场景、自动标注和可靠像素监督的共同影响。表 3 没有分别固定这些因素做独立对照。

**（c）→（d），加入窗口外参考帧和随机遮挡。** 训练序列长度不变。MAD 从 **1.76 降到 1.61**，MSE 从 **0.61 降到 0.50**，Grad 从 7.65 降到 7.13，dtSSD 从 1.54 降到 1.53。最后一步的主要变化在目标区域是否被找全。表中远帧采样与随机遮挡同时启用，不能拆出两者各自的提升。

![图 7 展示人物改变姿态后盔甲和手臂进入画面，黄色框标出第一代遗漏的新区域](/matanyone2/fig7.jpg)

<p class="note-caption">图 7 · 参考帧策略的有效性。MatAnyone 难以处理长视频中新出现的主体区域，而采用参考帧策略训练的 MatAnyone 2 能稳健地识别它们。</p>

![图 12 上半部人物抬起手臂，下半部杯子进入画面，逐帧对照两代模型保留的新区域](/matanyone2/fig12.jpg)

<p class="note-caption">图 12 · 长视频序列上的鲁棒性。图中展示了长视频里先前未见的身体部位（例如手臂）或手持物体（例如马克杯）出现时，本文方法的稳健表现。MatAnyone 未能识别这些新出现的区域，本文方法则恢复了完整结构，语义更准确，边界细节也更精细。（建议放大查看）</p>

图 7、12 直接比较第一代与完整第二代，展示新出现的手臂、衣物和杯子如何被漏掉或找回。要单独判断参考帧训练带来多少收益，应读表 3 的（c）与（d），这两行都已使用在线指导和 VMReal。

### 为什么用视频分支打底

图 9 里图像分支的发丝有时更清楚。如果直接采用全部逐帧图像预测，视频级结果会怎样？表 5 在同一 VideoMatte 基准上比较两种候选来源。

<span class="note-caption">表 5 · 图像抠图分支 $B_I$（由 SAM 2 逐帧分割掩码引导的图像抠图模型 MattePro）和视频抠图分支 $B_V$（MatAnyone）的定量比较。在低、高两种分辨率下，$B_I$ 的表现均明显逊于 $B_V$，反映出 $B_I$ 容易受到帧间波动和语义不一致的影响。</span>

![表 5 比较两种标注分支，低分辨率下图像分支和视频分支的 dtSSD 分别为 2.36 和 1.18](/matanyone2/table5.png)

低分辨率下，图像分支与视频分支的 MAD 为 8.96 和 5.15，Grad 为 2.02 和 0.67，dtSSD 为 **2.36 和 1.18**。高分辨率下，二者的 Grad 为 5.97 和 4.00，dtSSD 为 **2.24 和 1.19**。局部更锐利的结果可能同时漏掉目标或在帧间跳变。作者因此只在 MQE 判断视频分支出错、图像分支可靠的位置引入图像细节。表 5 比较的是两份候选本身，未给出融合后在同一基准的第三行结果。[附录 C.1](https://arxiv.org/pdf/2512.11782v2#page=16)

### VMReal 能否改善另一个抠图模型

<p class="note-caption">表 6 · 使用 VMReal 数据集训练 RVM 模型的定量比较。对照清楚地表明，使用 VMReal 训练后，两种分辨率下的所有指标均得到一致改善。</p>

![表 6 比较 RVM 使用 VMReal 前后的九个指标，并列出 MatAnyone 2 作为参照](/matanyone2/table6.png)

比较表 6 的前两行，可以把模型固定为 RVM。YouTubeMatte 低分辨率下，MAD 从 4.08 降至 3.32，MSE 从 1.97 降至 1.34，Grad 从 1.34 降至 1.20，dtSSD 从 1.81 降至 1.79，Conn 从 0.60 降至 0.49。高分辨率下，MAD 从 4.27 降到 3.37，MSE 从 2.25 降到 1.51，Grad 从 15.10 降到 14.40，dtSSD 从 2.28 降到 2.22。**两档共九个读数均改善**，其中时间指标的变化比像素误差小。最后一行换了模型，只作性能参照。[附录 C.2](https://arxiv.org/pdf/2512.11782v2#page=16)

两处跨表读数应按各自的比较保留。YouTubeMatte 1080p 上，MatAnyone 2 的 Grad 在表 1 为 **7.14**，表 3、6 为 **7.13**。RVM 的 MAD 在表 1 为 **4.37**，表 6 未使用 VMReal 的对照为 **4.27**。因此判断 VMReal 对 RVM 的作用时，直接比较表 6 内部的两行。

### MQE 给出的错误概率是否可信

作者取 **1,736,504 个 patch**，每个 patch 用式（3）计算有真值时的偏差，再把其中所有像素的错误类概率取平均。沿真值偏差轴划分 30 个等宽区间，统计每个区间的预测均值、标准差和样本量。[附录 C.3](https://arxiv.org/pdf/2512.11782v2#page=16)

![图 10 真值偏差越大，MQE 预测错误概率整体越高，高偏差端趋于饱和，低偏差区域的气泡更大](/matanyone2/fig10.png)

<span class="note-caption">图 10 · MQE 真值与预测的相关性。图中展示 30 个真值偏差区间内的 MQE 平均预测，气泡大小表示各区间的 patch 数，误差棒表示标准差。MQE 预测随真值偏差单调增加，在高度不可靠的区域趋于饱和（Pearson $r=0.87$）。出现饱和是因为评估器在遇到高度不可靠的 patch 时更加保守，将更多像素推向「错误」类，以免漏掉真实错误。由于错误像素只占数据的一小部分，这种行为在保留大部分有效监督的同时，也能持续把高偏差区域标为不可靠。</span>

图 10 横轴 $x$ 是块级真值偏差，纵轴 $y$ 是平均错误概率，图例给出的线性拟合为 $y=1.2686x+0.0042$。偏差低于 0.5 时，响应大致线性增长。偏差较大时，曲线逐渐靠近 1，高误差区之间的区分度减小。图中最右端的个别分箱还有小幅回落。整体正相关说明 MQE 能反映局部误差程度，误差棒则显示同一偏差区间内仍有预测差异。这里的 $r=0.87$ 是相关系数，不能按逐像素分类准确率解读。

## §5 局限性

VMReal 的标注质量受到两条候选分支的限制。如果同一处细节在两份预测里都丢失，MQE 可以把它排除在可靠标签监督之外，却无法凭选择与融合找回缺少的正确细节。作者在附录 D 提出，让改进后的抠图模型重新生成标注，再用更新后的数据训练模型。这种迭代需要额外工程和计算资源，论文报告的实验采用当前的标注流程。[原文附录 D](https://arxiv.org/pdf/2512.11782v2#page=17)

[cvpr]: https://openaccess.thecvf.com/content/CVPR2026/html/Yang_MatAnyone_2_Scaling_Video_Matting_via_a_Learned_Quality_Evaluator_CVPR_2026_paper.html
[paper]: https://arxiv.org/pdf/2512.11782v2
[repo]: https://github.com/pq-yang/MatAnyone2/tree/0079197acd6d16a741f71558809c06c586c579e0
[eval]: https://github.com/pq-yang/MatAnyone2/blob/0079197acd6d16a741f71558809c06c586c579e0/docs/EVAL.md
