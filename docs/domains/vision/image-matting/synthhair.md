---
type: paper
tags: ['Data-centric', 'Benchmark']
status: reading
summary: 'We create this dataset using MetaHuman Creator and Unreal Engine to obtain highly detailed and realistic renders of human faces with complex hair structures.'
models: ['SynthHair', 'H2M2', 'H2M2-Matte', 'H2M2-Attributes']
---

# SynthHair（用 MetaHuman 渲染 4K 发丝抠图真值）

> [arXiv v1 全文及附录][paper] · [OpenReview][openreview] · [NeurIPS 海报][poster] · [项目页][project] · [官方代码][repo] · [数据集记录][data]
>
> **精读进度**
>
> - 🔄 §1 引言
> - 🔄 §2 方法
> - 🔄 §3 对比实验
> - 🔄 §4 消融实验
> - 🔄 §5 局限性

::: tip 发表信息

- **预印本首发**　2026 年 11 月 25 日，[arXiv:2611.35303v1][arxiv]。图表和公式沿用这版 32 页 PDF 的编号。
- **会议录用**　[NeurIPS 2026 Evaluations and Datasets Track][openreview]，Poster。会议官网列出 2026 年 12 月 10 日的海报场次。暂未查到正式论文集条目或页码。[NeurIPS 海报记录][poster]

```bibtex
@inproceedings{karmann2026synthhair,
  title={SynthHair: Leveraging MetaHumans for a High-Quality 4K Hair Matting Dataset},
  author={Markus Karmann and Shile Li and Qi Zhang and Peng-Tao Jiang and Bo Li and Puneet K. Dokania and Philip Torr and Onay Urfalioglu},
  booktitle={The Fortieth Annual Conference on Neural Information Processing Systems Evaluations and Datasets Track},
  year={2026},
  url={https://openreview.net/forum?id=2xR9SbLJIE}
}
```
:::

## §1 引言

给一张人像，**头发抠图**要输出一张与原图对齐的灰度图，告诉我们每个像素有多少被毛发覆盖。头发密集的地方接近 1，皮肤和背景接近 0，像素里只穿过一根细发丝时可以取中间值。这里将头发、眉毛、睫毛、上唇须和胡须都纳入任务。即使人在画面里很清楚，也可能只有一小部分像素真的被发丝占满。

![图 1 合成人像及毛发属性，逐级放大后能看清胡须细丝和对应的灰度 matte](/synthhair/fig1.jpg)

<p class="note-caption">图 1 · 新提出的 SynthHair 数据集提供 1.6 万张 RGBA 图像，以及毛发抠图、类别、生长方向和深度标签。局部放大图展示了图像和标注的高细节水平。</p>

难点在于拿到真值。人的头部大约有十万根头发，很多在超高分辨率下仍细于一个像素。绿幕可以放在人身后，却无法放到胡须和皮肤之间。人工描轮廓、用颜色选区或 Photoshop 滤镜辅助时，灰发、杂乱背景、阴影与稀疏短须都会让边缘位置和覆盖率难以判断。图 1 的逐级放大把这个问题落到了具体像素上。看起来连成一片的胡须，放大后包含大量交错的细线和空隙。[原文 §1–2](https://arxiv.org/pdf/2611.35303v1#page=2)

SynthHair 从逐根建模的 MetaHuman 毛发出发，对同一虚拟人像反复渲染彩色图和标注。16,000 张图均为 $4096\times4096$，另按身份划分训练集和测试集。作者用同一个 H2M2 架构分别训练已有实拍数据和 SynthHair。SynthHair 训练的版本在真实 Figaro-1k 上得到 **90.4% mIoU**，在高分辨率实拍人像的偏好测试里相对三个实拍训练基线得到 **98%、87%、85%** 的胜率。[原文表 4](https://arxiv.org/pdf/2611.35303v1#page=7) · [图 6](https://arxiv.org/pdf/2611.35303v1#page=8)

- **可逐像素对齐的 4K 毛发真值。** 逐根渲染毛发，同时提供全毛发 alpha、五类毛发、三维生长方向和全身深度。相机、材质、表情和打光的变化由生成流程控制。[原文 §3](https://arxiv.org/pdf/2611.35303v1#page=3) · [附录 A.1](https://arxiv.org/pdf/2611.35303v1#page=14)
- **统一比较二值掩码和软 matte 的复杂度。** SIPQ 用像素梯度和软面积衡量结构量，SynthHair 从 512 到 4K 的均值由 22.47 增至 734.75。[原文 §4–5](https://arxiv.org/pdf/2611.35303v1#page=4)
- **用统一基线检验数据价值。** H2M2 保留原尺寸图像分支，对照不同数据源和训练分辨率，再用实拍分割标注与用户偏好分别检验跨域能力与高分辨率观感。[原文 §6](https://arxiv.org/pdf/2611.35303v1#page=7)

## §2 方法

### Pipeline 总览

![图 8 左上制作角色与表情资产，中间创建 50 帧场景序列并重复渲染，右下后处理汇总得到 RGB 与对齐真值](/synthhair/fig8.png)

<p class="note-caption">图 8 · 数据生成流程总览。此图展示数据生成流程。自动化步骤标有 Python 图标，涉及 Unreal Engine 和 MetaHuman Creator 的步骤标有 Unreal Engine 图标。MetaHuman 模型和面部动画序列只在初始化时创建一次。「单批次生成流程」反复运行，直到得到数据集所需的样本数。</p>

沿图 8 的箭头，一张样本先由两套资产决定内容。MetaHuman 提供角色、皮肤和逐根毛发几何，AffectNet 表情经拟合后提供动画。每批把角色、场景和相机设置写成 50 帧序列，再用这条序列重复渲染。同一帧保留相机、表情和毛发位置，只切换光照或材质的读取方式。图右侧的彩色图、类别通道、方向和深度是各通道的原始输出，底部后处理后才得到随样本发布的图和标签。图 8 画出两个类别 pass，附录另描述全毛发 matte 的黑白材质 pass，并将整批统计为 **连续启动 7 次 Unreal Engine**。[附录 A.1，第 14–16 页](https://arxiv.org/pdf/2611.35303v1#page=14)

这些输出进入训练时，先用整个人物的 RGBA 与背景素材合成 RGB。同帧的全毛发 alpha 监督 H2M2-Matte，类别、方向和深度监督单独训练的 H2M2-Attributes。推理时输入一张 RGB，无需 trimap 或引擎数据。Matte 生成全毛发覆盖率。要单独取头发等某一类，用 Attributes 的类别预测筛选对应 matte 像素。两个模型的输出也能组合显示毛发方向和相对深度。[原文 §6](https://arxiv.org/pdf/2611.35303v1#page=7) · [附录 A.2](https://arxiv.org/pdf/2611.35303v1#page=15)

### 角色、表达与渲染序列

**角色和 groom 资产。** 作者使用 MetaHuman Creator 1.1.0 和 Unreal Engine 5.6。该版 Creator 已集成至引擎，创建角色仍不能走引擎 Python API。团队手工准备 **43 个角色身份**，其中 29 个从预设获得，另做 14 个补齐 groom 组合。绑面部骨架和贴图约需每个角色 20 分钟。各角色有独特的 groom 组合，资产库覆盖 38 种发型、18 种眉毛、6 种睫毛、16 种上唇须、16 种胡须。图 10 把所有可用资产排在一起，说明种类来自逐根毛发资产库，也界定了造型的变化来源。[附录 A.1，第 14、17 页](https://arxiv.org/pdf/2611.35303v1#page=14)

![图 10 分组列出头发、眉毛、睫毛、上唇须和胡须的全部 groom 资产](/synthhair/fig10.jpg)

<p class="note-caption">图 10 · Groom 资产。按类别展示全部 groom 资产。</p>

**把采集来的表情变成可复用轨道。** 从 AffectNet 随机取 1,000 张图，用它们拟合 MetaHuman 的面部动画控制架，再在表情间插值，得到 10,000 帧的 `Animation Sequence`。每批只取一个随机片段，让所有渲染 pass 共用相同表情。AffectNet 提供表情参考，发布的人像来自引擎渲染。相机围头随机取位并始终把头放在画面中心，另改变距离、光圈和焦距。场景主要使用一个方向光，每帧随机改其方向。作者遇到环境贴图在延迟渲染下产生毛发伪影，改用这套灯光设置。头发与皮肤材质也会变化。毛发材质按批次换用其他资产的材质或随机设置颜色、粗糙度。[原文 §3](https://arxiv.org/pdf/2611.35303v1#page=3) · [附录 A.1，第 15 页](https://arxiv.org/pdf/2611.35303v1#page=15)

![图 9 Unreal Sequencer 展开一批 50 帧的镜头画面与多条并列动画轨道](/synthhair/fig9.png)

<p class="note-caption">图 9 · Sequencer 轨道。Unreal Engine Sequencer 的截图展示了生成数据集使用的全部动画轨道。这些轨道均通过 Unreal Engine Python API 自动生成。</p>

**重复播放同一批帧。** Python 先把随机设置保存进场景 `level` 和 `sequence` 资产，再用 Sequencer 与 Render Queue 运行各 pass。图 9 的轨道让每次重开引擎后都能定位回同一帧。每种输出结束后关闭引擎，且不保存该次材质改动，避免标签之间串用设置。毛发物理模拟会随步数累积非确定性误差，使 RGBA 和 matte 对不齐。重开工程又会生成与已有缓存断开的 Niagara 实例，因此实际生成时关闭毛发模拟，每帧把发丝重置到初态。[附录 A.1，第 14、16 页](https://arxiv.org/pdf/2611.35303v1#page=14)

### 同一帧的 RGBA、毛发真值与属性

![图 2 从上到下为合成人像、全毛发 alpha、五类毛发软标签、三维发丝切线方向和全身深度](/synthhair/fig2.jpg)

<p class="note-caption">图 2 · SynthHair 标注。每张图像提供多种标签。（a）MetaHuman 的渲染 RGBA 图像。（b）面部及头部毛发的 alpha matte。（c）五种毛发类别的软分割标签。红色为头发，黄色为眉毛，粉色为睫毛，绿色为上唇须，蓝色为胡须。（d）三维毛发生长方向。红色轴指向屏幕，绿色轴朝右，蓝色轴朝上。（e）全身深度图。</p>

| 图 2 | 渲染时怎样取得 | 样本里表示什么 |
| --- | --- | --- |
| (a) RGBA | 常规延迟渲染，背景透明 | 保留人物外观和**整个人像的 alpha**，后续用于与背景合成 |
| (b) Hair Matte | 改用不受灯光影响的 Unlit 延迟渲染，毛发全黑，其他材质与背景全白。皮肤的微细绒毛（fuzz）排除 | 后处理为单通道连续毛发 alpha，细丝经过像素时可得到部分覆盖 |
| (c) Hair Categories | 其余材质与背景全黑，用 BaseColor 的不同 RGB 通道存头发、睫毛和眉毛，第二遍再渲染上唇须和胡须 | 五类各自的软标签。图中伪彩只用于展示，发布文件按类别分开 |
| (d) Hair Growth Direction | 自定义毛发材质将切线写入 BaseColor，Unlit 延迟渲染再经一个后处理材质导出该缓冲区 | 相机坐标系的逐像素归一化三维方向。图注的红、绿、蓝对应轴向，公开解码取后两个颜色通道作为像平面分量 |
| (e) Depth | Unlit 延迟渲染以自定义后处理材质裁掉过大的深度。Linux 上浮点渲染输出受到引擎后处理影响，因此先编码为 24-bit RGB | 发布绝对全身深度，以 1 cm 为单位。图 8 的原始 RGB 编码颜色和图 2 的深度显示承担不同用途 |

**采样由标签含义决定。** RGBA 和 alpha 用每像素 64 次空间抗锯齿采样，保留极细边缘的部分覆盖。深度和生长方向用 1 次空间采样，避免把很远的透明背景深度或背景值混入发丝属性。渲染把每张 4K 图拆为 $4\times4$ 个 $1024\times1024$ 图块，延迟渲染也比光线追踪占用更少时间和内存。关闭运动模糊、景深、时间抗锯齿有助于保持清晰度，帧间相机与光方向差异也使时间滤波不适合这里。部分输出还需 gamma 校正，附录估计小 alpha 值可能有约 **2%** 的误差。[附录 A.1，第 14–15 页](https://arxiv.org/pdf/2611.35303v1#page=14)

**保留未见身份。** 16,000 张中有 **14,500 张训练图（39 个身份）和 1,500 张测试图（4 个身份）**。测试身份及其头发 groom 资产未出现在训练集中。原文报告单张样本约 50 秒，单台 RTX 4090 工作站共跑约 10 天。仓库按 `samples.csv` 的 `split` 列选择行，样本包含 `image`、`hair_matte`、五个类别 matte、`hair_growing_direction` 和 `depth` 文件路径。4K 发布至 Harvard Dataverse，512、1024、2048 版本发布至 Hugging Face。仓库声明数据和训练头等遵循 CC BY-NC 4.0，原样分发的 DINOv2 backbone 仍遵循 Apache 2.0。[附录 A.1](https://arxiv.org/pdf/2611.35303v1#page=14) · [数据读取][loader] · [代码仓库说明][repodoc] · [许可说明][license] · [数据集记录][data]

### SIPQ 如何量化标注里的细节

两张 matte 都可以标出相同大小的一团头发。一张把边界涂成光滑轮廓，另一张保留散开的发丝，同样多的前景像素就会对应更多轮廓和内部变化。论文先用 DIS5K 的等周不等式商（IPQ）度量二值掩码的周长相对面积有多大。[原文 §2、§4，第 3–5 页](https://arxiv.org/pdf/2611.35303v1#page=3)

$$
IPQ=\frac{L^2}{4\pi A}
\tag{1}
$$

$L$ 是分割目标的周长，$A$ 是面积。周长平方除以面积消除两者的几何量纲。原式取值为 $[1,\infty)$，圆的值为 1。同样面积下，边界越迂回或越零散，$L$ 越长。二值轮廓容易显式抽取，软 matte 中从 0 平滑过渡到 1 的区域没有唯一的轮廓线。软等周商（SIPQ）直接用灰度变化代替轮廓长度。

$$
SIPQ(I)=\frac{\left(\sum_{x,y}\lVert\nabla I(x,y)\rVert\right)^2}{4\pi\sum_{x,y}\lVert I(x,y)\rVert}
\tag{2}
$$

$I$ 是软分割图，$x,y$ 遍历像素位置。$\lVert\nabla I(x,y)\rVert$ 是像素的梯度幅值，合计后平方。$\sum_{x,y}\lVert I(x,y)\rVert$ 是软面积，一根只覆盖部分像素的细丝按其 alpha 计入。式（2）与论文引用的形状感知紧致性损失同形，这里用来**给现有标签的结构复杂度打分**。均匀图梯度为零，$SIPQ(I)=0$。全零图还会让分母为零，论文也直接指定分数为 0。

给定二值掩码 $S$，背景值是 0，前景值是 1，软面积即前景像素数。此时作者用式（3）把周长与梯度和联系起来。

$$
L(S)\approx\sum_{x,y}\lVert\nabla S(x,y)\rVert
\tag{3}
$$

$L(S)$ 仍指二值轮廓周长。$\nabla S(x,y)$ 在二值值域的跳变处才有贡献，所以式（2）用在 $S$ 上时，$SIPQ(S)$ 近似 $IPQ(S)$。附录用同一批 DIS5K 二值标签直接比较这两种估计。[原文 §4](https://arxiv.org/pdf/2611.35303v1#page=4) · [附录图 14](https://arxiv.org/pdf/2611.35303v1#page=21)

![图 3 不同数据集的掩码按 SIPQ 排列，右端可见稀疏细发丝与高密度结构](/synthhair/fig3.jpg)

<p class="note-caption">图 3 · 按 SIPQ 排序的标注。图中展示从毛发分割和抠图数据集中随机抽取的少量标签，并按估算的 SIPQ 排序。左侧低分标签由简单形状组成，右侧高 SIPQ 标签呈现密集的精细细节。图中还展示 DIS5K 的样本，因为它的标注含有丰富的精细细节。</p>

![图 14 DIS5K 二值掩码的 IPQ 与 SIPQ 对数密度几乎重合](/synthhair/fig14.png)

<p class="note-caption">图 14 · IPQ 与 SIPQ。比较二值分割数据集 DIS5K 上的 SIPQ 和 IPQ 估计分布。图中表明广义 SIPQ 的数值与原版 IPQ 相符。</p>

图 3 中，高分端既有真实的细复杂轮廓，也可能有噪声带来的破碎边缘。图 14 的横轴是两指标的以 2 为底的对数，纵轴是密度。两条曲线高度重合，支持二值标签上**分布层面**的一致性。

::: warning 几何缩放与 alpha 强度的区别

论文列出反射、平移、强度缩放不变性，并称连续形式对旋转和等比例空间缩放不变。按式（2），整体乘正强度系数时，梯度和受一次缩放，平方后分子受两次缩放，分母只受一次缩放，因此强度缩放不变的说法与公式及公开实现不一致。官方文件夹入口总是先把 8-bit 灰度值除以 255，固定 alpha 值域。等比例空间缩放的连续性质也不保证离散重采样后分数保持，细丝被下采样抹掉后会直接改变梯度结构。[原文 §4](https://arxiv.org/pdf/2611.35303v1#page=5) · [SIPQ 实现][sipq] · [文件夹入口][sipqcli]
:::

### H2M2 在原尺寸上预测什么

![图 11 H2M2-Matte 的分块 DINOv2 和 H2M2-Attributes 的中间层 DINOv2，均通过高分辨率编码器和融合块输出逐像素预测](/synthhair/fig11.png)

<p class="note-caption">图 11 · 模型架构总览。（a）预测 alpha matte 的 H2M2-Matte 架构。（b）用于预测毛发类别、取向及深度的 H2M2-Attributes。（c）单个 Encoder 和单个 Fusion block 的结构。雪花标记训练中冻结的部分，火焰标记训练中更新的部分。</p>

**图 11(a) 的 Matte 分支。** 冻结预训练 DINOv2 ViT-S/14，让 Transformer 提供头部与毛发区域的全局线索。为使特征更密，先按 $1\times1$、$2\times2$、$4\times4$ 分三层切成不重叠块，各块缩放到 $518\times518$，提取最终通用 patch 特征，再按空间位置拼回。每层统一到 $148\times148$，三层叠在一起为 $3\times C\times148\times148$，在层维逐通道求均值，输出 $C\times148\times148$ 的全图特征，$C$ 表示特征通道数。另一条高分辨率卷积路径保留原图对应的局部信息，ResNet 基础宽度与深度均为 8，最终输出 1 个 alpha 通道。[附录 A.2，第 15、18 页](https://arxiv.org/pdf/2611.35303v1#page=18) · [分块与重组代码][patches]

**图 11(b) 的 Attributes 分支。** 冻结的 DINOv2 在固定的 $518\times518$ 整图上提取中间层特征，公开代码对 ViT-S/14 取索引 `2, 5, 8, 11`。使用基础宽度 12、深度 4 的卷积头，输出五个类别通道、两个二维取向通道、一个视差通道，共 8 个。训练时非毛发区域的属性未定义，推理时用 Matte 输出遮去这些位置。[附录 A.2](https://arxiv.org/pdf/2611.35303v1#page=15) · [中间层代码][intermediate] · [模型分支选择][modelselect]

**图 11(c) 的高分辨率头。** 图像 Encoder 用卷积与残差块形成多级局部特征，并用平均池化进入下一层。粗到细的 Fusion 把上一层结果和投影过的 Transformer 特征插值到当前图像特征尺寸，相加后再用残差块与投影处理。最终卷积回到原图分辨率，避免先把原图压小再把结果放大所造成的发丝信息损失。两个训练头的可训练部分均无 LayerNorm 或 BatchNorm。论文要求原图空间尺寸可被 8 整除，公开实现以 `SquarePadToFactor` 预先补齐，过模型后裁掉 padding。[附录 A.2](https://arxiv.org/pdf/2611.35303v1#page=18) · [特征融合][fusion] · [padding 与 forward][forward]

### 从三维标签得到二维监督

三维毛发根尖方向从单张照片里容易出现歧义。论文先做二维无向取向估计。设 $\mathbf v=(v_x,v_y,v_z)^\top$ 为相机系三维切线，$v_x,v_y$ 是像平面两轴上的分量，$v_z$ 是沿视线的分量。将方向投到像平面后，用 $\theta=\operatorname{atan2}(v_y,v_x)$ 取有向角，再用倍角将方向编码为 $\mathbf v'\in\mathbb R^2$。[附录 A.3，第 18 页](https://arxiv.org/pdf/2611.35303v1#page=18)

$$
\mathbf v'=\lVert\mathbf v\rVert_2
\begin{pmatrix}\cos(2\theta)\\\sin(2\theta)\end{pmatrix}
\tag{4}
$$

$\lVert\mathbf v\rVert_2$ 保留原三维向量的长度。角 $\theta$ 和反向的 $\theta+\pi$ 加倍后相差整整一圈，编码成同一对余弦和正弦。网络可回归这两个连续通道，避免直接用角度回归时跨越角度分界线而产生的跳变。公开代码把方向图 RGB 从 8-bit 解码到 $[-1,1]$，用方向图 alpha 标出毛发，根据后两通道求角。投影长度大于 0.01 且有毛发 alpha 时才替换为倍角值，再将两通道写回 8-bit。训练时取向损失的掩码来自保留下来的 alpha，有 alpha 但投影长度太小的像素仍保留在掩码内。[二维监督转换][ori] · [损失实现][lossattrs]

### H2M2 的训练目标

附录将损失拆成三种操作。预测和真值分别写作 $\hat y,y\in\mathbb R^{C\times H\times W}$，$C$ 是通道数，$H,W$ 是图像高宽，$h,w$ 是位置，$M$ 是允许计入损失的像素集合，$|M|$ 是其大小。`[:, h, w]` 表示取一个位置的全部通道。[附录 A.3，第 18–19 页](https://arxiv.org/pdf/2611.35303v1#page=19)

**比较像素值。** 尺度和平移不变均方误差（SSIMSE）先用标量 $s,t$ 缩放、平移预测，然后对有效位置与所有通道平均平方残差。$s,t$ 可按任务指定或拟合。这里的 SSIMSE 指尺度和平移对齐后的 MSE。

$$
\mathcal L_{\mathrm{ssimse}}(\hat y,y,M,s,t)=
\frac{1}{C\cdot|M|}\sum_{h,w\in M}
\lVert s\hat y[:,h,w]+t-y[:,h,w]\rVert_2^2
\tag{5}
$$

**比较边缘如何变化。** 归一化多尺度梯度匹配（NMG）在多个尺度上比较预测与真值沿横、纵两个方向的梯度。$k$ 是尺度编号，$\hat y^{(k)},y^{(k)},M^{(k)}$ 分别是该尺度的预测、真值和有效像素，$K=4$，各级空间尺寸依次减半。$s$ 也作用在预测梯度上，常数平移 $t$ 在求梯度后消失。每尺度先按通道与有效像素归一化，再加总，既能约束发丝等细边，也能约束较粗的区域过渡。公开实现用平均池化逐级缩小特征，有限差分要求两个端点都有效，横、纵方向分别按有效差分数归一化。[多尺度梯度实现][nmg]

$$
\begin{aligned}
\mathcal L_{\mathrm{nmg}}(\hat y,y,M,s,t)
&=\sum_{k=1}^{K}\frac{1}{C\cdot|M^{(k)}|}\sum_{h,w\in M^{(k)}}\Bigl(
\lVert s\nabla_x\hat y^{(k)}[:,h,w]-\nabla_x y^{(k)}[:,h,w]\rVert_2^2\\
&\qquad+\lVert s\nabla_y\hat y^{(k)}[:,h,w]-\nabla_y y^{(k)}[:,h,w]\rVert_2^2\Bigr)
\end{aligned}
\tag{6}
$$

**判断毛发类别。** 掩码交叉熵只在有效毛发像素上求均值。$c$ 为类别索引，$y[c,h,w]$ 是真值在该类的权重，$\hat y[c,h,w]$ 在式（7）中是预测类别概率。真值权重大的类别若预测概率小，负对数项的代价就大。

$$
\mathcal L_{\mathrm{ce}}(\hat y,y,M)=-\frac{1}{|M|}
\sum_{h,w\in M}\sum_{c=1}^{C} y[c,h,w]\log\hat y[c,h,w]
\tag{7}
$$

各任务用这三个组件拼成自己的监督。下标 $\mathrm{matte},\mathrm{cat},\mathrm{ori},\mathrm{d}$ 分别指毛发覆盖率、类别、二维取向、逆深度。$M_{\mathrm{all}}$ 包含全图，$M_{\mathrm{hair}}$ 只含毛发上的有效像素。

$$
\begin{aligned}
\mathcal L_{\mathrm{matte}}&=\frac12\mathcal L_{\mathrm{ssimse}}(\hat y_{\mathrm{matte}},y_{\mathrm{matte}},M_{\mathrm{all}},1,0)\\
&\quad+\frac12\mathcal L_{\mathrm{nmg}}(\hat y_{\mathrm{matte}},y_{\mathrm{matte}},M_{\mathrm{all}},1,0)
\end{aligned}
\tag{8}
$$

式（8）同时约束绝对 alpha 和边缘变化，两项等权。$s=1,t=0$ 固定数值标尺，皮肤和背景也接受零 alpha 监督。

$$
\mathcal L_{\mathrm{cat}}=\mathcal L_{\mathrm{ce}}(\hat y_{\mathrm{cat}},y_{\mathrm{cat}},M_{\mathrm{hair}})
\tag{9}
$$

式（9）在毛发像素上做五选一。发布的类别是五张软 matte，公开训练包装器以 `argmax` 取最强类别为硬目标，以最大值大于零确定类别监督范围。

$$
\begin{aligned}
\mathcal L_{\mathrm{ori}}&=\frac12\mathcal L_{\mathrm{ssimse}}(\hat y_{\mathrm{ori}},y_{\mathrm{ori}},M_{\mathrm{hair}},1,0)\\
&\quad+\frac12\mathcal L_{\mathrm{nmg}}(\hat y_{\mathrm{ori}},y_{\mathrm{ori}},M_{\mathrm{hair}},1,0)
\end{aligned}
\tag{10}
$$

式（10）直接回归倍角向量，固定 $s=1,t=0$，并约束邻近毛发取向如何改变。$y_{\mathrm{ori}}$ 由式（4）从三维标签得到。

$$
\begin{aligned}
\mathcal L_{\mathrm d}&=\frac12\mathcal L_{\mathrm{ssimse}}(\hat y_{\mathrm d},y_{\mathrm d},M_{\mathrm{hair}},s_{\mathrm d},t_{\mathrm d})\\
&\quad+\frac12\mathcal L_{\mathrm{nmg}}(\hat y_{\mathrm d},y_{\mathrm d},M_{\mathrm{hair}},s_{\mathrm d},t_{\mathrm d})
\end{aligned}
\tag{11}
$$

式（11）先用 MiDaS 式的最小二乘准则拟合逆深度的尺度 $s_{\mathrm d}$ 和偏移 $t_{\mathrm d}$，再惩罚对齐后的数值与梯度差。模型由此学习毛发之间的相对深浅。数据中的绝对全身深度图仍可用于其他任务。公开训练在 `target != 0` 且 `matte > 0` 的交集上取深度倒数，将有效视差做 min–max 归一化，再拟合尺度和平移。[类别目标][categories] · [各任务损失][lossattrs]

原文第 19 页的编号（12）对应空白行。LaTeX 源码在式（11）末尾的 `align` 中另起了一行，后面直接到 Attributes 的加权目标。[原文第 19 页](https://arxiv.org/pdf/2611.35303v1#page=19)

$$
\mathcal L_{\mathrm{Attr}}=\frac13\bigl(\lambda_{\mathrm{cat}}\mathcal L_{\mathrm{cat}}
+\lambda_{\mathrm{ori}}\mathcal L_{\mathrm{ori}}+\lambda_{\mathrm d}\mathcal L_{\mathrm d}\bigr)
\tag{13}
$$

式（13）的 $\lambda_{\mathrm{cat}},\lambda_{\mathrm{ori}},\lambda_{\mathrm d}$ 是三个属性任务的权重。论文将三者均设为 0.1，使损失量级接近 Matte 的训练目标。固定快照的类别和取向同为 0.1，深度两项先各乘 0.5 再相加，深度任务外层系数为 **1**，最后除以有效任务数。这个差别改变了属性间的相对权重。[附录 A.3](https://arxiv.org/pdf/2611.35303v1#page=19) · [公开训练损失][lossattrs]

### 合成背景、增强与训练日程

从 BGMv2 背景和 Clothing 数据集等概率选择一个来源，再随机取背景。对人物前景做通道直方图匹配，让光色接近背景，然后按**整个人像的 alpha** 合成训练 RGB。左右翻转、灰度转换、高斯噪声、失焦、运动模糊、JPEG 压缩和亮度、对比度、饱和度、色相、gamma 抖动进一步增加变化。图 12 中的色调、阴影、模糊和背景差异来自灯光和这条增强链路，渲染场景本身只放一个方向光。[附录 A.4，第 19–20 页](https://arxiv.org/pdf/2611.35303v1#page=19)

![图 12 一百个增强后的合成人像缩略图，包含不同视角、背景、色调和模糊程度](/synthhair/fig12.jpg)

<span class="note-caption">图 12 · 带增强的训练图像。图中展示从 SynthHair 训练集随机抽取并增强的 100 个样本。尽管仅使用一个方向光，图像仍有丰富的照明和阴影变化。为让模糊、噪声等依赖分辨率的效果更明显，这里在执行增强前将图像缩放到 $512\times512$。</span>

公开读取器训练时仅对 `alpha > 0` 的人物 RGB 做直方图匹配，按 0.20–0.35 的随机比例混回原前景，再把背景等比放大到能覆盖人物图，中心裁剪并合成。测试停用训练增强，以样本索引循环取 BGMv2 背景，匹配混合比例固定为 0.30。训练模糊同步作用到 RGB 和 matte，颜色、噪声和压缩只改 RGB。翻转同时修正毛发方向图的横向分量，代码另有随机边带清零。[合成与匹配][blend] · [增强参数][aug] · [训练和测试的背景选择][compose]

两套模型用单张 RTX 4090 训练，Adam、batch size 1，冻结 ViT，只更新密集预测头。512、1024 和 2048 训练的前 10 个 epoch 使用 $10^{-4}$，后 5 个使用 $10^{-5}$。4K 从 2048 模型出发，以 $10^{-5}$ 再跑 3 个 epoch。论文以 epoch 报告，没有单列 optimizer 步数。按公开代码每个 batch 更新一次、每 epoch 遍历 14,500 张训练图，15 个 epoch 对应 217,500 次更新，4K 阶段再更新 43,500 次。论文报告训练全套 4K 标签约需 4–5 天。实拍对照对 Figaro-1k、HiSa 用预定义切分，CelebAMask-HQ 随机留 10,000 张测试，按三个测试集 mIoU 选训练 epoch，原文分别报告 20、20、7 个 epoch。[附录 A.5，第 20–21 页](https://arxiv.org/pdf/2611.35303v1#page=20) · [训练循环][trainloop]

### 公开代码调用路径

作者仓库的固定快照 `dd4fd0a6fc62d236d276352d68151a5b9432269e` 提供数据读取、训练、推理、评测和 SIPQ 工具。Unreal 工程、groom 生成与多 pass 渲染脚本未在这个快照中公开。渲染路径以附录 A.1 为准。[代码树][snap] · [论文发布清单，第 28 页](https://arxiv.org/pdf/2611.35303v1#page=28)

1. `train.py` 应用 `configs/paths.yaml`，读取训练 preset 后调用 `run_train(config)`。SynthHair 按 preset 分辨率选数据根目录，只训练 Matte 时跳过属性读取。Attributes 还应用类别及倍角取向转换。`head_optimizer.step()` 每个 batch 执行，`StepLR` 每个 epoch 执行。4K preset 的 `continue_from_ckpt` 默认为 `null`，需要指向对应 2048 权重才能按论文执行微调。该快照的实拍 presets 设置为 Figaro-1k **255**、HiSa **210**、CelebAMask-HQ **10** 个 epoch，后者在第 7 个 epoch 后降学习率。这些 preset 值与论文报告的选定 epoch 不同。[训练入口][train] · [数据分支][traindata] · [加载初始权重][resume] · [4K Matte][matte4k] · [4K Attributes][attr4k] · [Figaro-1k][cfgfig] · [HiSa][cfghisa] · [CelebAMask-HQ][cfgceleb]
2. `inference_folder.py` 从 `hf:matte`、`hf:attributes` 或本地 `.pth` 分别装载模型。使用 `torch.bfloat16` 和 `eval()`，对每张 RGB 调用 `prediction = model(im_tensor[None])`。模型用 sigmoid 将 matte 和二维取向限制在 $[0,1]$。写盘时，Matte 存 PNG，类别 logits 做 softmax 后存 `.npy`，二维取向存 PNG，视差做逐图 min–max 后存 TIFF。脚本单次运行只处理所选模型，两分支输出的按类别融合由论文描述，脚本本身分别保存输出。[推理入口][infer] · [Matte 输出][matteout] · [属性输出][attrout] · [写盘格式][savepred]
3. `prepare_evaluation_set.py` 用 `split="test", use_train_augmentation=False` 构造 SynthHair 的四个尺寸，导出 `images/` 和 `labels/`，再由文件夹推理脚本生成预测。`evaluate_matte.py` 对同名预测和真值逐图算 MAD、MSE、GRAD 再平均。`evaluate_segmentation.py` 先把 alpha 按阈值转成二值再算 ACC、mIoU、F1。两者在预测与标签尺寸不同时都用 `INTER_AREA` 对齐尺寸。[导出入口][prepare] · [matte 评测][evalmatte] · [分割评测][evalseg]
4. `estimate_sipq_folder.py` 将图转灰度、除以 255，交给 `soft_IPQ` 逐张计分。后者用 `gy, gx = np.gradient(alpha, axis=(0, 1))` 求两个轴的离散梯度，再累积梯度范数与 alpha 范数。全零输入走 `return 0.0`。[SIPQ 入口][sipqcli] · [SIPQ 算子][sipq]

## §3 对比实验

### 标注复杂度与类别覆盖

![图 4 比较六个数据集的输入、原真值和 SynthHair 训练模型的预测，包含头发及胡须细节放大框](/synthhair/fig4.jpg)

<p class="note-caption">图 4 · 数据集标注的定性比较。图中将本数据集的毛发抠图标签与已有数据集比较。末行显示在 SynthHair 数据集上训练的抠图模型的预测。</p>

按列看图 4。SynthHair 的真值保留了刘海和侧面头发的独立细线。Face Synthetics 的二值胡须标签里有散点碎边。CelebAMask-HQ、K-Hairstyle、Figaro-1k、HiSa 的原标签中也可看到轮廓简化或细丝缺失。末行是 H2M2 的预测，外观细节比中间行的已有标签丰富，但缺少独立的高分辨率真值来核实末行每根发丝。[原文 §5，第 5–6 页](https://arxiv.org/pdf/2611.35303v1#page=5)

<span class="note-caption">表 1 · 数据集定量比较。比较 SynthHair 与已有毛发分割和毛发抠图数据集。此外列出高细节二元图像分割（DIS）数据集和密切相关的人像抠图任务的数据集统计。K-Hairstyle 的估计在验证集约 $50{,}000$ 个样本的子集上计算。合成数据集用 $\star$ 标出。</span>

![表 1 各数据集任务、图像量、标注宽高及标准差与 SIPQ 均值](/synthhair/table1.png)

$W\pm\sigma_W$ 和 $H\pm\sigma_H$ 分别是标注宽、高的均值和标准差，图像分辨率与标注分辨率可能不同。SIPQ 越大，标签的结构变化相对其面积越多。表 1 的 DIS 两个参照 ThinObject-5K、DIS5K 分别为 **32.77、130.68**。人像抠图 P3M-10k、HHM2K、PPM-100 分别是 **2.38、7.18、9.73**。HHM2K 的标签已接近 4K，PPM-100 约 $3000\times3000$，但它们的目标是整个人像，主体的大面积实心区域也计入分母，因此适合观察任务结构的差异。毛发分割 K-Hairstyle、Figaro-1k、CelebAMask-HQ、Face Synthetics 分别为 **3.26、5.33、5.79、20.75**。HiSa 是主要实拍毛发 matte 数据集，1,250 张、$512\times512$，得分 **7.08**。SynthHair 与 Face Synthetics 在 512 时得分接近（22.47 对 20.75），其 4K 结果见 §4 的分辨率对照。[原文表 1，第 6 页](https://arxiv.org/pdf/2611.35303v1#page=6)

<p class="note-caption">表 2 · 各数据集支持的毛发类别。按类别比较可获得的毛发标注。在所比较的数据集中，只有本数据集为五种面部及头部毛发均提供标签。</p>

![表 2 比较六个数据集对头发、眉毛、睫毛、上唇须和胡须的标注覆盖](/synthhair/table2.png)

K-Hairstyle、Figaro-1k、HiSa 只提供头发。CelebAMask-HQ 同时有眉毛，Face Synthetics 再覆盖上唇须与胡须，实验使用的 Face Synthetics 标签将这两者合在同一类。SynthHair 还有单独的睫毛标签，体现高分辨率下可见结构的优势。因此图 5 和用户研究统一比较四个训练源共同覆盖的头发类。[原文表 2，第 6 页](https://arxiv.org/pdf/2611.35303v1#page=6) · [附录 A.7](https://arxiv.org/pdf/2611.35303v1#page=22)

![图 15 各数据集的 log₂ SIPQ 密度，SynthHair 在高分区间分布更广](/synthhair/fig15.png)

<p class="note-caption">图 15 · 数据集的 SIPQ 分布。SynthHair 产生的样本 SIPQ 明显更高。横轴绘制 SIPQ 的对数值。</p>

图 15 画的是 $\log_2(\mathrm{SIPQ})$ 的密度。几种真实毛发数据的分布集中在左侧，DIS5K 延伸至较高分区间，SynthHair 整体更向右且更宽。表 1 的均值还可以用这一分布图对照，较高的均值对应较大范围的高分样本。[附录图 15，第 22 页](https://arxiv.org/pdf/2611.35303v1#page=22)

### 同一架构换训练集，在真实分割基准上测试

论文用同一 H2M2-Matte 架构分别训练 Figaro-1k、HiSa、CelebAMask-HQ 和 SynthHair。HiSa、SynthHair 提供软 matte，Figaro-1k、CelebAMask-HQ 使用分割标注训练。统一架构和可在原尺寸输出的预测头控制了模型设计，数据源、训练分辨率、标注形式和各训练集选定的 epoch 仍有差别。评测用 Figaro-1k、K-Hairstyle 和 CelebAMask-HQ 的较低分辨率二值标注。表中没有 HiSa 测试列，也没有 K-Hairstyle 训练的 H2M2 行。ACC 衡量全图正确像素比例，mIoU 衡量预测毛发与真值的交并比例，F1 汇总毛发识别的精确率和召回率，三者都越高越好。公开脚本先算各图的前景 IoU，再做均值，和下面按部位的汇总协议不同。[原文 §6，第 7 页](https://arxiv.org/pdf/2611.35303v1#page=7) · [分割指标][segmetrics] · [分割评测][evalseg]

<span class="note-caption">表 4 · 域泛化。将预测 matte 与真实数据标注比较。对用抠图标签训练的 H2M2，前景阈值设为 SynthHair $0.4$、HiSa $0.6$。</span>

![表 4 三个真实分割基准上的 ACC、mIoU 和 F1，含八行训练来源及外部基线](/synthhair/table4.png)

表 4 还列了三种外部模型的原报告结果，分别是带深度形状先验的两阶段毛发分割 [37]、借助文生图扩散的细粒度毛发分割 [38] 和 Pyramid Attention Network（PAN，[39]）。这些行可作同测试集参考，不受上面的 H2M2 统一训练约束。按测试集逐列比较，数据均按 **ACC / mIoU / F1** 读取。[表 4，第 7 页](https://arxiv.org/pdf/2611.35303v1#page=7) · [参考文献，第 12 页](https://arxiv.org/pdf/2611.35303v1#page=12)

- **Figaro-1k。** SynthHair 训练为 **96.8 / 90.4 / 94.5**，超过跨数据训练的 HiSa（95.7 / 87.9 / 92.4）和 CelebAMask-HQ（95.8 / 88.2 / 92.7）。同域 Figaro-1k 训练的 H2M2 为 **98.2 / 94.9 / 97.3**。外部方法 [37] 为 97.2 / 91.3 / 95.2，[38] 为 98.0 / 95.4 / 98.3。H2M2 同域行 ACC 略高，[38] 的重叠与 F1 领先。
- **K-Hairstyle。** SynthHair 为 **98.2 / 91.1 / 94.8**。其他 H2M2 分别为 Figaro-1k 98.3 / 91.4 / 95.0、HiSa 98.4 / 91.9 / 95.3、CelebAMask-HQ 98.3 / 91.6 / 95.1。K-Hairstyle 训练的 PAN 报告 98.6 / 91.9 / 95.7。四个 H2M2 版本很接近，HiSa 的 mIoU 和 PAN 持平。
- **CelebAMask-HQ。** SynthHair 为 **95.8 / 83.3 / 89.4**，低于 Figaro-1k 训练的 96.5 / 86.4 / 91.3 和 HiSa 训练的 96.5 / 86.3 / 91.2。同域 H2M2 为 97.6 / 90.7 / 93.2，外部 [38] 为 95.3 / 92.6 / 97.8，后者在 mIoU 和 F1 更高。这里是 SynthHair 跨域表现最弱的一列。

测试真值只要求二值前景，能检验模型换域后是否找对头发，对像素的部分覆盖率没有直接监督。公开 `prepare_evaluation_set.py` 的实拍入口包括 Figaro-1k、HiSa 和两个 CelebAMask-HQ 版本，K-Hairstyle 未作为该脚本的命名选项。默认 `--threshold 0.4` 对应 SynthHair，要按表 4 评 HiSa 需显式设为 0.6。[评测导出选项][prepare] · [分割阈值][evalseg]

### 按毛发部位检查迁移能力

<p class="note-caption">表 5 · 按区域评测的泛化。评估在 SynthHair 上训练的 H2M2 在不同毛发类别上的域泛化。由于 FaceSynthetics 只为上唇须和胡须提供一个共同标签，这里合并两者的掩码。</p>

![表 5 CelebAMask-HQ 与 Face Synthetics 的头发、眉毛和合并胡须区域 mIoU 与 F1](/synthhair/table5.png)

附录 A.7 在随机选出的 300 张图上合计全局 TP、FP、FN，即真实正检出、误检、漏检，再由全局计数算分，以处理图中没有某类毛发的情况。CelebAMask-HQ 是真实域，头发 **89.36 / 94.38**、眉毛 **66.20 / 79.66**。Face Synthetics 是另一合成域，对应 **88.47 / 93.88**、**46.35 / 63.34**，合并须类 **62.42 / 76.86**（mIoU / F1）。两域眉毛明显弱于头发，作者指出细眉与短须的真值也更容易有噪声。未报告睫毛结果。公开导出器能按部位导出 Face Synthetics 的 300 张子集，通用 `evaluate_segmentation.py` 逐图平均，与此处全局计数不同。[附录 A.7，表 5，第 21–22 页](https://arxiv.org/pdf/2611.35303v1#page=21) · [区域导出][prepare] · [通用评测][evalseg]

### 高分辨率观感与真实图像 A/B 协议

![图 5 同一组 Diffusion-4K 人像上，四个不同数据源训练的 H2M2 头发抠图预测及放大框](/synthhair/fig5.jpg)

<p class="note-caption">图 5 · 高分辨率结果。比较 H2M2 用不同数据集训练后的头发预测。在本文数据集上训练的模型明显更善于将精细毛发与背景分开。图像由 Diffusion-4K 合成生成。</p>

图 5 的原图为 Diffusion-4K 合成人像。比较只用头发这一共同类别。CelebAMask-HQ 训练的结果经常连成实块，Figaro-1k 和 HiSa 也有细线丢失，SynthHair 最右列更清楚地分出飞发之间的空隙。最后一行的侧背面中，CelebAMask-HQ 和 HiSa 还将部分胡须误归为头发，作者把这与训练集中正脸居多联系起来。预测旁的 SIPQ 随细节增多而上升，数值仍只描述结构量。图 13 将同类高分辨率输入扩展到属性任务，通过同一张图的类别、取向与相对深度展示可读细节。[原文 §6，图 5，第 8 页](https://arxiv.org/pdf/2611.35303v1#page=8) · [附录 A.6，第 21 页](https://arxiv.org/pdf/2611.35303v1#page=21)

![图 13 六张 Diffusion-4K 人像及其带类别着色的毛发 matte、二维取向和相对深度](/synthhair/fig13.jpg)

<p class="note-caption">图 13 · 高分辨率模型预测。展示 H2M2-Matte 和 H2M2-Attributes 在 Diffusion-4K 生成图像上的额外预测。（a）输入图像。（b）预测的毛发 matte，按预测毛发类别着色。（c）二维毛发取向。（d）估计的相对深度。</p>

图 13 中，类别图把少量眉毛或须类与头发分开，取向图沿发流连续变化，相对深度图随头部结构与毛发层次变化。属性以图示呈现，论文未报告这些任务在超高分辨率实拍图上的量化误差。[附录 A.6，第 21 页](https://arxiv.org/pdf/2611.35303v1#page=21)

**如何选图并收集偏好。** 作者从真实超高分辨率人像集 HHM2K 先随机抽 90 张，计算平均头发 alpha 密度，再取密度最高的 30 张。每张用四种数据源训练的模型各预测一次，SynthHair 与三种基线分别成对，共 90 个 A/B 题。将这 90 题随机分三组，每组由 5 位参与者评判，每人约 10 分钟。参与者看到原图与两种结果，回答哪种更好地检出头发。图 16 的并排和叠加视图都能缩放、平移，每题随机交换左右。[附录 A.10，第 23–24 页](https://arxiv.org/pdf/2611.35303v1#page=23)

![图 16 人类偏好实验界面，分别展示并排查看和叠加滑块查看](/synthhair/fig16.jpg)

<p class="note-caption">图 16 · A/B 工具。用户研究所用界面的两张放大截图。左侧 matte 来自用 SynthHair 训练的 H2M2，右侧来自用 CelebAMask-HQ 训练的 H2M2。用户可选择（a）并排视图或（b）叠加视图。两种视图都可缩放、平移以查看 matte 细节。每次比较都随机交换左右位置，防止位置偏差。</p>

![图 6 三组 A/B 中 SynthHair 对 CelebAMask-HQ、HiSa、Figaro-1k 的头发 matte 偏好胜率分别为 98%、87%、85%](/synthhair/fig6.png)

<p class="note-caption">图 6 · A/B 测试结果。比较用 SynthHair 训练的 H2M2-Matte 与用其他数据集训练的模型。为了公平比较，所有模型仅预测头发 matte。</p>

图 6 中 SynthHair 对 CelebAMask-HQ、HiSa、Figaro-1k 的胜率分别为 **98%、87%、85%**。附录对汇总选择做精确二项检验，三组分别为 $p=7.88\times10^{-40}$、$9.06\times10^{-22}$、$2.22\times10^{-19}$。这里 $p$ 衡量在二项零假设下观察到同等或更极端胜率的概率。附录也按参与者的平均胜率做二项检验，15 人在各组均更倾向 SynthHair，每组 $p=6.10\times10^{-5}$。同人多题、同图重复，汇总检验与按人检验的统计单位不同。结论对应于经过头发密度筛选的照片及偏好问题，4K 实拍连续真值误差仍无量化对照。[原文图 6，第 8 页](https://arxiv.org/pdf/2611.35303v1#page=8) · [附录 A.10，第 23 页](https://arxiv.org/pdf/2611.35303v1#page=23)

### 用图像特征估计合成与实拍的域差距

<p class="note-caption">表 7 · 真实感与域差距。用 FID 和 KID 两项分数比较 SynthHair 数据集与真实人像照片。</p>

![表 7 SynthHair、Figaro-1k、CelebAMask-HQ、HiSa、Face Synthetics 两两图像特征的 FID 与 KID](/synthhair/table7.png)

每个数据集取 1,000 张，都缩到 $512\times512$，用 SAM 隔离人物，再取 Inception-v3 特征。SynthHair 先与随机背景合成但关闭随机增强，然后走相同的人物提取流程，背景不会主导要比的特征。FID 衡量特征分布的 Fréchet 距离，KID 衡量核空间中的分布差距，两者越低越接近。按 SynthHair 行读，Figaro-1k（**112.1 / 80.8**）和 Face Synthetics（**114.7 / 85.0**）较近，HiSa（169.4 / 163.5）与 CelebAMask-HQ（192.9 / 195.3）较远。CelebAMask-HQ 对 Figaro-1k 为 119.6 / 87.5，可作为实拍数据源之间的参照。表的反向位置有些 KID 值略有不同，这里统一引用对应行。人像特征的相似程度与发丝真值准确度使用不同证据。[附录 A.9，表 7，第 22–23 页](https://arxiv.org/pdf/2611.35303v1#page=22)

### 4K 推理与数据生成成本

<p class="note-caption">表 8 · 性能与显存用量。比较总参数量，以及不同图像分辨率下每张图像的毫秒延迟和显存峰值（GiB）。</p>

![表 8 H2M2-Matte、H2M2-Attributes、PAN 在 512 至 4096 的参数量、延迟和显存对照](/synthhair/table8.png)

用官方 PAN 实现在一张 RTX 4090 上测量，输入随机张量，batch size 1、bfloat16。表 8 的参数量为 Matte **22.94M**、Attributes **23.13M**、PAN **168.96M**。512 时 PAN 为 **6.9 ms / 0.44 GiB**，比多块 DINOv2 的 Matte（24.4 ms / 0.32 GiB）更快，Attributes 为 5.1 ms / 0.11 GiB。1024 时 Matte、Attributes、PAN 分别为 27.5、8.7、21.0 ms。2048 时为 48.8、30.5、82.0 ms。4K 下 Matte **147.1 ms / 1.79 GiB**、Attributes **131.6 ms / 2.54 GiB**，PAN **333.3 ms / 4.04 GiB**。两套 H2M2 数据来自各自单独运行。作者指出 [37] 无公开实现，原报告为 GTX 1080 Ti 上约 512 尺寸每张 15 ms，[38] 未给效率，因此两者未进入同硬件对照。[附录 A.11，表 8，第 23–24 页](https://arxiv.org/pdf/2611.35303v1#page=23)

<p class="note-caption">表 9 · 生成数据集的成本估计。尽管 M60 GPU 已较老，仍观察到每小时 1 美元的价格。由于缺少 SynHairMan 数据规模的详细信息，无法给出其总成本估计。</p>

![表 9 Face Synthetics、SynthHuman、SynHairMan、SynthHair 的渲染分辨率、GPU、时租、单图时间和成本估计](/synthhair/table9.png)

按表 9，Face Synthetics（$512\times512$）和 SynthHuman（$512\times384$）用 M60，均约 260 秒/样本、每小时 1 美元，总价分别估为 7,000 和 20,000 美元。SynHairMan 与 SynthHair 同用 RTX 4090，每小时按 0.5 美元，前者约 60 秒/样本，后者约 50 秒/样本且总价估为 100 美元。SynHairMan 用 Blender Cycles 光追产生 RGBA，把人物 alpha 作人像真值。其原数据混有 $3840\times3840$、$3840\times2160$、$2160\times3840$，表中标的是第一种，按更大方形画面统一渲染的时间可能更长。SynthHair 另制多种毛发标签，使用延迟渲染和多遍重放。附录估算时假定计算成本随渲染像素数线性增长，表中各数据集的 GPU、场景、渲染器与每个样本所含标签均有差别。[附录 A.12，表 9，第 23、25 页](https://arxiv.org/pdf/2611.35303v1#page=25)

## §4 消融实验

### 分辨率影响标签细节，也影响模型学到的尺度

作者先分别对同一批 4K 标签做面积插值下采样。面积插值用于避免混叠与新增高频噪声，保持图像与身份集合一致。按表 1，从 512、1024、2048 到原生 4096，平均 SIPQ 分别为 **22.47、88.48、325.41、734.75**。这个变化表明重采样会抹掉细结构。2K 仍保有相比其他数据较复杂的标签，支持 4K 高分来自丰富结构的解释，仍不能凭 SIPQ 将结构和噪声逐像素分开。[原文 §5、§7，第 6、9 页](https://arxiv.org/pdf/2611.35303v1#page=6)

<p class="note-caption">表 3 · 训练分辨率的影响。展示在不同 SynthHair 图像分辨率上训练对 H2M2 的影响。</p>

![表 3 四种 SynthHair 训练分辨率与四种测试分辨率交叉对比，各格含 GRAD 和 MSE](/synthhair/table3.png)

接着固定 SynthHair 数据源和 H2M2 架构，分别训练 512、1024、2048、4096 版本，并在四种分辨率的 SynthHair 测试集上交叉测量。MSE 衡量 alpha 数值的均方误差，GRAD 衡量边缘梯度误差，均越低越好。公开 GRAD 实现是在归一化 alpha 上计算两个轴的 Sobel 差并平方，按面积归一化，和训练时的 NMG 分开计算。[原文 §6，表 3，第 7 页](https://arxiv.org/pdf/2611.35303v1#page=7) · [评测指标实现][matmetrics]

按测试列比较，**每个测试尺寸上，匹配训练尺寸的 MSE 和 GRAD 均最低**。其中 4K 测试在训练尺寸依次增大时，GRAD 从 **0.0190 → 0.0157 → 0.0130 → 0.0106**，MSE 从 **0.0029 → 0.0021 → 0.0016 → 0.0013**。在 512 测试上，512 训练为 **0.0260 / 0.0017**，4K 训练为 **0.0398 / 0.0028**（GRAD / MSE），更高的训练尺寸对低分辨率测试反而不利。1024 和 2048 测试最优分别为 **0.0213 / 0.0015** 与 **0.0175 / 0.0014**。这个对照针对合成域，且 4K 行用了额外的 2K 初始化后微调，训练日程和尺寸一道发生变化。[原文表 3，第 7 页](https://arxiv.org/pdf/2611.35303v1#page=7) · [附录 A.5，第 20 页](https://arxiv.org/pdf/2611.35303v1#page=20)

### 增加 MetaHuman 身份数量

<p class="note-caption">表 6 · MetaHuman 身份数量。随着训练集里不同 MetaHuman 模型增多，在 Figaro1k 上评估头发抠图性能。MetaHuman 数量从 20 增至 39 时提升较小，表明模型表现基本饱和。</p>

![表 6 在 5、10、20、39 个生成身份上训练后，Figaro-1k 头发的 mIoU、ACC、F1](/synthhair/table6.png)

作者用 $512\times512$ 的 H2M2 变体训练，只对比使用 5、10、20 或完整 39 个训练身份，在真实 Figaro-1k 上测头发。mIoU **83.07 → 81.40 → 89.99 → 91.25**，ACC **94.07 → 93.41 → 96.69 → 97.08**，F1 **89.34 → 87.06 → 94.29 → 95.26**。5 到 10 个反而下降，10 到 20 提升明显，20 到 39 的 mIoU 仅再增 1.26 个百分点。附录未给每组总渲染张数、身份子集的选择规则或重复实验方差，趋于饱和的判断限于这套 512 训练和 Figaro-1k 测试对照。[附录 A.8，表 6，第 22 页](https://arxiv.org/pdf/2611.35303v1#page=22)

## §5 局限性

![图 7 三种合成图像的毛发预测失败，分别突出领口、头部配饰和辫子附近的错误区域](/synthhair/fig7.jpg)

<p class="note-caption">图 7 · 失败案例。展示在 SynthHair 上训练的 H2M2 在由 Diffusion-4K 生成的合成图像上的失败样例。</p>

从图 7 左到右，毛绒领口被抠进头发，头巾或配饰上出现误检，辫子附近则有漏检。生成器没有随机化服装和配饰，只在训练时用 Clothing 背景素材补充外观变化。作者也指出编辫子一类发型可能代表不足。随机皮肤和毛发材质可增加多样性，但论文没有按人群特征报告分组误差，附录提示部分人群的表示仍可能不足。[原文 §7，图 7，第 9 页](https://arxiv.org/pdf/2611.35303v1#page=9) · [附录 A.13，第 25 页](https://arxiv.org/pdf/2611.35303v1#page=25)

SIPQ 会对高频噪声和细发丝一并响应，不能替代与真值的逐像素比较。SynthHair 的逐根渲染、抗锯齿和深度单点采样，分别服务于边界覆盖与属性对齐。关闭毛发模拟的选择限制了动态毛发的覆盖，训练也只用单张图像。论文对实拍数据给出的主要证据是低分辨率分割指标与 HHM2K 偏好试验。4K 连续 matte 的量化结果来自 SynthHair 自身的未见身份测试集。[原文 §6–7，第 7–9 页](https://arxiv.org/pdf/2611.35303v1#page=7) · [附录 A.1，第 14–15 页](https://arxiv.org/pdf/2611.35303v1#page=14)

[arxiv]: https://arxiv.org/abs/2611.35303v1
[paper]: https://arxiv.org/pdf/2611.35303v1
[openreview]: https://openreview.net/forum?id=2xR9SbLJIE
[poster]: https://neurips.cc/virtual/2026/poster/139817
[project]: https://mkarmann.github.io/synth-hair-project-page/index.html
[repo]: https://github.com/mkarmann/synth-hair
[data]: https://doi.org/10.7910/DVN/KTSTEW
[snap]: https://github.com/mkarmann/synth-hair/tree/dd4fd0a6fc62d236d276352d68151a5b9432269e
[repodoc]: https://github.com/mkarmann/synth-hair/blob/dd4fd0a6fc62d236d276352d68151a5b9432269e/README.md#L17-L75
[loader]: https://github.com/mkarmann/synth-hair/blob/dd4fd0a6fc62d236d276352d68151a5b9432269e/src/datasets.py#L501-L565
[compose]: https://github.com/mkarmann/synth-hair/blob/dd4fd0a6fc62d236d276352d68151a5b9432269e/src/datasets.py#L567-L580
[blend]: https://github.com/mkarmann/synth-hair/blob/dd4fd0a6fc62d236d276352d68151a5b9432269e/src/datasets.py#L25-L84
[aug]: https://github.com/mkarmann/synth-hair/blob/dd4fd0a6fc62d236d276352d68151a5b9432269e/src/datasets.py#L409-L498
[ori]: https://github.com/mkarmann/synth-hair/blob/dd4fd0a6fc62d236d276352d68151a5b9432269e/src/utils.py#L710-L742
[categories]: https://github.com/mkarmann/synth-hair/blob/dd4fd0a6fc62d236d276352d68151a5b9432269e/src/utils.py#L682-L705
[sipq]: https://github.com/mkarmann/synth-hair/blob/dd4fd0a6fc62d236d276352d68151a5b9432269e/src/soft_ipq.py#L13-L29
[sipqcli]: https://github.com/mkarmann/synth-hair/blob/dd4fd0a6fc62d236d276352d68151a5b9432269e/estimate_sipq_folder.py#L18-L37
[patches]: https://github.com/mkarmann/synth-hair/blob/dd4fd0a6fc62d236d276352d68151a5b9432269e/src/backbones.py#L21-L87
[intermediate]: https://github.com/mkarmann/synth-hair/blob/dd4fd0a6fc62d236d276352d68151a5b9432269e/src/backbones.py#L90-L126
[fusion]: https://github.com/mkarmann/synth-hair/blob/dd4fd0a6fc62d236d276352d68151a5b9432269e/src/backbones.py#L129-L241
[modelselect]: https://github.com/mkarmann/synth-hair/blob/dd4fd0a6fc62d236d276352d68151a5b9432269e/src/model.py#L14-L41
[forward]: https://github.com/mkarmann/synth-hair/blob/dd4fd0a6fc62d236d276352d68151a5b9432269e/src/model.py#L58-L68
[lossattrs]: https://github.com/mkarmann/synth-hair/blob/dd4fd0a6fc62d236d276352d68151a5b9432269e/src/trainer.py#L146-L242
[train]: https://github.com/mkarmann/synth-hair/blob/dd4fd0a6fc62d236d276352d68151a5b9432269e/train.py#L17-L50
[traindata]: https://github.com/mkarmann/synth-hair/blob/dd4fd0a6fc62d236d276352d68151a5b9432269e/src/trainer.py#L317-L362
[trainloop]: https://github.com/mkarmann/synth-hair/blob/dd4fd0a6fc62d236d276352d68151a5b9432269e/src/trainer.py#L373-L425
[resume]: https://github.com/mkarmann/synth-hair/blob/dd4fd0a6fc62d236d276352d68151a5b9432269e/src/trainer.py#L309-L312
[matte4k]: https://github.com/mkarmann/synth-hair/blob/dd4fd0a6fc62d236d276352d68151a5b9432269e/configs/train/Matte4096.yaml#L5-L22
[attr4k]: https://github.com/mkarmann/synth-hair/blob/dd4fd0a6fc62d236d276352d68151a5b9432269e/configs/train/Attributes4096.yaml#L5-L22
[cfgfig]: https://github.com/mkarmann/synth-hair/blob/dd4fd0a6fc62d236d276352d68151a5b9432269e/configs/train/MatteFigaro1k.yaml#L5-L12
[cfghisa]: https://github.com/mkarmann/synth-hair/blob/dd4fd0a6fc62d236d276352d68151a5b9432269e/configs/train/MatteHiSa.yaml#L5-L12
[cfgceleb]: https://github.com/mkarmann/synth-hair/blob/dd4fd0a6fc62d236d276352d68151a5b9432269e/configs/train/MatteCelebAMaskHQScalpHair.yaml#L5-L12
[infer]: https://github.com/mkarmann/synth-hair/blob/dd4fd0a6fc62d236d276352d68151a5b9432269e/inference_folder.py#L54-L82
[savepred]: https://github.com/mkarmann/synth-hair/blob/dd4fd0a6fc62d236d276352d68151a5b9432269e/inference_folder.py#L23-L48
[prepare]: https://github.com/mkarmann/synth-hair/blob/dd4fd0a6fc62d236d276352d68151a5b9432269e/prepare_evaluation_set.py#L101-L154
[evalmatte]: https://github.com/mkarmann/synth-hair/blob/dd4fd0a6fc62d236d276352d68151a5b9432269e/evaluate_matte.py#L17-L38
[evalseg]: https://github.com/mkarmann/synth-hair/blob/dd4fd0a6fc62d236d276352d68151a5b9432269e/evaluate_segmentation.py#L17-L41
[matmetrics]: https://github.com/mkarmann/synth-hair/blob/dd4fd0a6fc62d236d276352d68151a5b9432269e/src/utils.py#L56-L87
[segmetrics]: https://github.com/mkarmann/synth-hair/blob/dd4fd0a6fc62d236d276352d68151a5b9432269e/src/utils.py#L90-L142
[license]: https://github.com/mkarmann/synth-hair/blob/dd4fd0a6fc62d236d276352d68151a5b9432269e/README.md#L195-L199
[nmg]: https://github.com/mkarmann/synth-hair/blob/dd4fd0a6fc62d236d276352d68151a5b9432269e/src/utils.py#L177-L257
[matteout]: https://github.com/mkarmann/synth-hair/blob/dd4fd0a6fc62d236d276352d68151a5b9432269e/src/model.py#L129-L137
[attrout]: https://github.com/mkarmann/synth-hair/blob/dd4fd0a6fc62d236d276352d68151a5b9432269e/src/model.py#L186-L196
