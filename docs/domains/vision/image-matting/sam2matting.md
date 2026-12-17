---
type: paper
tags: ['Unified Model', 'Controllability', 'Benchmark']
status: reading
summary: 'We rethink the paradigm with SAM2Matting, a tracker-to-matting framework that advances VOS trackers to high-fidelity video matting.'
models: ['SAM2Matting', 'SAM2.1-Tiny', 'SAM2.1-Base+', 'SAM3']
---

# SAM2Matting（用冻结的跟踪器做图像与视频通用抠图）

> [ECCV 2026 论文集][proceedings] · [会议海报页][poster] · [arXiv v1 全文][paper] · [项目页与视频][project] · [官方代码][repo]
>
> **精读进度**
>
> - 🔄 §1 引言
> - 🔄 §2 方法
> - 🔄 §3 对比实验
> - 🔄 §4 消融实验
> - 🔄 §5 局限性

::: tip 发表信息
- **预印本首发**　2026 年 6 月 25 日（[arXiv:2606.27339v1][abs]）。本笔记采用这份 14 页扩展版，沿用该版图表和公式编号。
- **正式发表**　[Computer Vision – ECCV 2026][proceedings]，Lecture Notes in Computer Science（LNCS）第 17036 卷，第 295–313 页。Springer 首次上线日期为 2026 年 9 月 10 日，DOI 为 `10.1007/978-3-032-37132-4_17`。[会议海报页][poster] · [Springer BibTeX][bib]

```bibtex
@InProceedings{10.1007/978-3-032-37132-4_17,
  author    = {Shen, Ruiqi and Jie, Guangquan and Liu, Chang and Ding, Henghui},
  editor    = {Favaro, Paolo and Kukelova, Zuzana and Maki, Atsuto and Rohrbach, Anna and Schindler, Konrad and Tombari, Federico},
  title     = {{SAM2Matting}: Generalized Image and Video Matting},
  booktitle = {Computer Vision -- ECCV 2026},
  year      = {2026},
  publisher = {Springer Nature Switzerland},
  address   = {Cham},
  pages     = {295--313},
  isbn      = {978-3-032-37132-4},
  doi       = {10.1007/978-3-032-37132-4_17}
}
```
:::

## §1 引言

给一张照片或一段视频，再指明想抠出的目标，模型要给每个像素估计一个不透明度。衣服内部可以接近 1，背景接近 0，发丝间漏出的背景或透明杯中的水则需要中间值。视频里通常只在首帧给提示，模型还得在运动、遮挡和重现时认出同一个目标。

![图 1 展示人物、动物与透明物体的图像抠图，并比较自行车和飞溅液体的视频抠图](/sam2matting/fig1.jpg)

<p class="note-caption">图 1 · SAM2Matting 能在以人为主体和自然场景中进行精细的图像和视频抠图。</p>

图 1 右上角用首帧提示选中骑车者及自行车。后续帧要保持车轮内部的空隙，下排则要跟住飞溅的液体和杯子的细结构。逐帧画出完整的 alpha 很昂贵，公开视频抠图训练集也多以人为主体。只靠这类数据从头学跟踪，模型接触的运动和对象有限，用这类数据微调强跟踪器也可能削弱它原有的跟踪能力。与此同时，静态抠图数据早已包含发丝、孔洞和半透明物体等细节。[原文 §1，第 1–2 页](https://arxiv.org/pdf/2606.27339v1#page=1)

作者让冻结的视频目标分割（VOS）跟踪器持续判断目标是谁，再让抠图头依据当前帧的像素和特征判断边界、细结构及透明度。抠图头全部用静态图像训练。以 SAM3 为跟踪器的版本在 V-HIM60-Hard 上得到 **14.37 MAD、4.37 dtSSD**，同表 MatAnyone 2 为 **45.75、6.16**。换成 SAM2.1-Tiny，1080p 测速为 **40.31 FPS、3.61 GB**。这两个数字组对应不同版本。[表 2，第 7 页](https://arxiv.org/pdf/2606.27339v1#page=7) · [表 7，第 11 页](https://arxiv.org/pdf/2606.27339v1#page=11)

- **用 ROI 检测连接跟踪与抠图。** 同时读取粗分割掩码、RGB 和多尺度特征，找出需要重新估计 alpha 的像素，再构造伪三分图。表 4 比较形态学、直接用掩码和学习式 ROI。
- **用多尺度级联和逐级监督学习细节。** 粗 alpha 传给下一尺度，结合更细的特征恢复结构。图 8 展示中间输出，表 5 对照级联、掩码一致性和 ROI 平滑监督。
- **保留跟踪器的时序和提示能力。** 三个版本共用解耦思路，图 13 展示掩码、点、框与 SAM3 的文本提示。表 2 检验静态抠图训练后直接用于视频的效果，表 6 则检验额外视频微调的代价。

## §2 方法

### Pipeline 总览

![图 2 从提示和视频帧进入冻结的 VOS，ROI 检测器和粗到细的 alpha 预测器逐帧细化输出](/sam2matting/fig2.png)

<p class="note-caption">图 2 · SAM2Matting 总览。SAM2Matting 采用解耦设计，用 VOS 跟踪器做高层跟踪，用专门的组件做低层抠图。感兴趣区域（ROI）检测器融合图像级与掩码级先验，识别抠图关键区域。渐进式 Alpha 预测器通过级联细化，在各尺度生成并细化 alpha matte。</p>

图 2 从左往右读。把提示交给 VOS，目标一经指定，跟踪器逐帧提供粗掩码 $M_t$ 和当前图像的多尺度特征 $F_{t,i}$（图中写作 $F_{i,t}$）。ROI 检测器把这些信息和当前帧 $I_t$ 放在一起，标出需要细抠的像素。将这些位置标为「未知」，其余位置沿用掩码的前景、背景标记，得到伪三分图。Alpha 预测器根据伪三分图先出一张粗 matte，再一级一级细化，最后恢复到原图大小。[原文图 2，第 4 页](https://arxiv.org/pdf/2606.27339v1#page=4)

训练时，每张有真值 alpha 的图像提供两种监督。真值 alpha 经过阈值与形态学处理，生成 ROI 的分类标签。它也缩放到每个尺度，监督各级 alpha。跟踪器保持冻结，抠图头逐图学习。推理时没有真值标签，ROI 和 alpha 都由当前图像及跟踪先验预测。视频的跨帧传播发生在跟踪器里，alpha 级联处理的是同一帧内的几个空间尺度。单张图用一份目标提示进入同样的抠图步骤。[原文 §3，第 3–6 页](https://arxiv.org/pdf/2606.27339v1#page=3)

原文 §2.1 用经典合成式定义 alpha 的含义。[原文第 3 页](https://arxiv.org/pdf/2606.27339v1#page=3)

$$
I = \alpha F + (1-\alpha)B.
$$

$I$ 是观察到的图像，$F$ 和 $B$ 是同一位置的前景与背景颜色，$\alpha$ 是前景在合成时的逐像素权重，$1-\alpha$ 是背景权重。本文输出 $\alpha$。这里的前景颜色 $F$ 与后面记作 $F_{t,i}$ 的网络特征含义不同。

### ROI Detector

![图 3 对照飘动的头发和半透明水杯，形态学得到的边带覆盖不了真值三分图的细结构](/sam2matting/fig3.jpg)

<p class="note-caption">图 3 · 对前景掩码做简单的形态学操作（膨胀与腐蚀），会得到粗糙、均匀的边界（“Morphological”），无法覆盖真值三分图（“Trimap”）中的复杂区域，例如飘动头发中的精细结构（左）和半透明的水杯（右）。</p>

均匀的边带只知道掩码边界在哪。图 3 左侧的长发有沿着发丝延伸的不确定区，右侧杯身内部也有透光区域。作者将 ROI 检测改成逐像素二分类，正类表示这个像素需要再估计 alpha。每个尺度独立结合目标位置、颜色和纹理及语义特征，随后汇集各尺度结果。[原文 §3.2，第 3–4 页](https://arxiv.org/pdf/2606.27339v1#page=4)

$$
L_{t,i} = f_{\mathrm{R},i}(F_{t,i},M_{t,i},I_{t,i}).
\tag{1}
$$

$t$ 是帧索引，$i\in\{1,\ldots,n\}$ 是尺度索引，$n$ 为尺度数。第 $i$ 级特征 $F_{t,i}\in\mathbb R^{C_i\times H_i\times W_i}$ 有 $C_i$ 个通道，高宽为 $H_i,W_i$。缩放后的 RGB 为 $I_{t,i}\in\mathbb R^{3\times H_i\times W_i}$，论文将对应掩码写作 $M_{t,i}\in\{0,1\}^{H_i\times W_i}$。尺度专用的卷积头 $f_{\mathrm R,i}$ 输出 $L_{t,i}\in\mathbb R^{H_i\times W_i}$，每个值是该位置属于 ROI 的未归一化分类分数。

$$
L_t=f_{\varphi}\left([U(L_{t,1}),U(L_{t,2}),\ldots,U(L_{t,n})]\right).
\tag{2}
$$

$U$ 将各尺度的图上采样到共同网格，$[\cdot]$ 表示沿通道拼接。层级卷积网络 $f_{\varphi}$ 再融合粗尺度的整体信息和细尺度的结构，论文记最终 logit 为 $L_t\in\mathbb R^{H\times W}$。$H,W$ 对应帧的高和宽。

$$
\mathcal R_t=\mathbf{1}\left[\sigma(L_t)\ge\theta\right].
\tag{3}
$$

$\sigma$ 是 sigmoid，$\theta$ 是 ROI 分类阈值，默认 **0.65**。指示函数 $\mathbf{1}$ 逐像素产生二值图 $\mathcal R_t\in\{0,1\}^{H\times W}$。超过或等于该阈值的像素进入未知区。训练阶段式（8）直接监督阈值化前的 $L_t$。

### Pseudo-Trimap Generation

ROI 只告诉网络哪些像素需要细看。把它和粗掩码组合后，网络还知道其余位置属于哪一类。[原文 §3.3，第 4 页](https://arxiv.org/pdf/2606.27339v1#page=4)

$$
\mathcal T_{t,(h,w)}=
\begin{cases}
M_{t,(h,w)}, & \text{if } \mathcal R_{t,(h,w)}=0,\\
0.5, & \text{if } \mathcal R_{t,(h,w)}=1.
\end{cases}
\tag{4}
$$

$(h,w)$ 是像素位置。$M_t\in\{0,1\}^{H\times W}$ 是粗掩码。对 ROI 外的像素保留原来的 1（确定前景）或 0（确定背景），对 ROI 内的像素统一给 0.5（未知）。$\mathcal T_t\in\{0,0.5,1\}^{H\times W}$ 是送入预测器的三类空间提示。这里的 0.5 表示需要估计，具体不透明度由预测器决定。

### Progressive Alpha Predictor

ROI 的各尺度分支并行。Alpha 分支按从粗到细的顺序跑，后一级会看到前一级已经划出的轮廓。[原文 §3.4，第 5 页](https://arxiv.org/pdf/2606.27339v1#page=5)

$$
X_{t,i}=
\begin{cases}
[F_{t,1},\mathcal T_{t,1},I_{t,1}], & i=1,\\
[F_{t,i},\mathcal T_{t,i},I_{t,i},U(\mathcal A_{t,i-1})], & i=2,\ldots,n.
\end{cases}
\tag{5}
$$

$X_{t,i}$ 是当前尺度沿通道拼接后的输入，$\mathcal T_{t,i}$ 和 $I_{t,i}$ 是缩放到当前尺度的伪三分图与 RGB。最粗尺度 $i=1$ 只读当前帧先验。之后每一级还读前一级的 alpha $\mathcal A_{t,i-1}$，用 $U$ 对齐尺寸，再结合本级特征细化。

$$
\mathcal A_{t,i}=\sigma\left(f_{\mathcal A,i}\left(g_{\mathcal A,i}(X_{t,i})\right)\right),
\qquad \mathcal A_{t,i}\in(0,1)^{H_i\times W_i}.
\tag{6}
$$

$g_{\mathcal A,i}$ 是该级投影层，将拼接输入映射成固定维度的特征，$f_{\mathcal A,i}$ 是抠图头，sigmoid $\sigma$ 把其输出压到连续的透明度区间。最细尺度 $i=n$ 的 $\mathcal A_{t,n}$ 上采样回原尺寸，得到 $\mathcal A_t\in(0,1)^{H\times W}$。伪三分图随 RGB 和特征一起进入预测网络，公式没有将其确定区硬写回最终 alpha。

### Optimization Strategies

**ROI 标签与损失。** 图 3 的形态学对照处理的是粗掩码。训练标签则从真值 alpha 中先找出指定的不透明度区间，再在这些位置周围构造监督。两者使用的输入不同。[原文 §3.5，第 5 页](https://arxiv.org/pdf/2606.27339v1#page=5)

$$
\delta_t=\mathbf{1}\{\alpha\le\mathcal A_t^{\mathrm{GT}}\le\beta\},\qquad
\mathcal R_t^{\mathrm{GT}}=\mathrm{Dilate}(\delta_t)-\mathrm{Erode}(\delta_t).
\tag{7}
$$

$\mathcal A_t^{\mathrm{GT}}$ 是训练图像的真值 alpha。$\alpha=0.15$ 与 $\beta=0.5$ 在此是两个固定阈值，指示函数将区间内的像素记成 1，得到二值图 $\delta_t$。`Dilate` 向外扩张这片区域，`Erode` 向内缩小它，二者相减生成真值 ROI $\mathcal R_t^{\mathrm{GT}}$。形态学核的尺寸和形状在 v1 中未给出。

$$
\mathcal L_{\mathcal R}=\mathcal L_{\mathrm{focal}}(L_t,\mathcal R_t^{\mathrm{GT}})
+\mathcal L_{\mathrm{sm}}(L_t,\mathcal R_t^{\mathrm{GT}}).
\tag{8}
$$

两项以聚合 logit $L_t$ 和式（7）的标签为输入。$\mathcal L_{\mathrm{focal}}$ 做逐像素二分类，降低易分类像素的贡献。$\mathcal L_{\mathrm{sm}}$ 是 smooth-$L_1$ 项，作者用它减少锯齿。v1 未展开各损失的内部参数，也未另外定义邻接像素间的平滑公式。

**各尺度 alpha 的监督。** 粗尺度也要直接接近下采样后的真值。这样前一级传出的 matte 已有明确目标，后一级可把容量用在补回更细的结构上。

$$
\mathcal L_{\mathrm{alpha}}=
\sum_{i=1}^{n}\lambda_i\left(
\mathcal L_{L_1}(\mathcal A_{t,i},\mathcal A_{t,i}^{\mathrm{GT}})
+\mathcal L_{\mathrm{lap}}(\mathcal A_{t,i},\mathcal A_{t,i}^{\mathrm{GT}})
\right).
\tag{9}
$$

$\mathcal A_{t,i}^{\mathrm{GT}}$ 是缩放到第 $i$ 级的真值，$\mathcal A_{t,i}$ 是式（6）的本级预测。$\mathcal L_{L_1}$ 惩罚像素透明度的绝对偏差，$\mathcal L_{\mathrm{lap}}$ 约束拉普拉斯细节，使边缘结构接近真值。$\lambda_i$ 是该尺度两项之和的权重，默认三尺度从粗到细分别是 $\lambda_1=0.3$、$\lambda_2=0.6$、$\lambda_3=1.2$。最细一级权重最大，v1 未详述拉普拉斯算子的实现参数。

**最终 alpha 与掩码的一致性。** 如果输出在本应完整的位置凭空开洞，逐尺度重建之外还有来自目标掩码的约束。[原文第 5–6 页](https://arxiv.org/pdf/2606.27339v1#page=5)

$$
\mathcal L_{\mathrm{con}}=\mathcal L_{\mathrm{seg}}(\mathcal A_t,M_t).
\tag{10}
$$

$\mathcal A_t$ 是最终 alpha，$M_t$ 是跟踪掩码。$\mathcal L_{\mathrm{seg}}$ 由 focal 与 Dice 两项组成，分别从分类和区域重合角度约束输出。它提供训练时的软约束，图 11 仍能看到最终 alpha 修正粗掩码的漏抠和多抠。

$$
\mathcal L_{\mathcal A}=\mathcal L_{\mathrm{alpha}}+\mathcal L_{\mathrm{con}}.
\tag{11}
$$

$\mathcal L_{\mathcal A}$ 汇总 alpha 预测器的监督。式（9）在所有尺度对真值 alpha，式（10）在最终尺度对 VOS 掩码，补充目标区域完整性的约束。

$$
\mathcal L=\mathcal L_{\mathcal R}+\mathcal L_{\mathcal A}.
\tag{12}
$$

最终目标同时训练 ROI 检测与 alpha 预测。式（8）作用在 ROI logit，式（11）作用在 matte。论文用阈值化后的 ROI 构造伪三分图，公开推理头也采用硬阈值，代码注释将其设计动机写为分开两种监督。跟踪器权重保持冻结。[原文第 6 页](https://arxiv.org/pdf/2606.27339v1#page=6) · [阈值代码][alpha2]

### 训练配置

| 项目 | arXiv v1 §4.1 |
| --- | --- |
| 图像数据 | I-HIM50K、P3M-10k、CelebAHairMask-HQ、AIM-500、Distinctions-646、AM-2K、UHRIM、RefMatte |
| 训练参数 | 冻结 SAM2.1-Tiny、SAM2.1-Base+ 或 SAM3 跟踪器，只优化 ROI 和 alpha 组件 |
| 优化设置 | AdamW，4 张 NVIDIA A6000，batch size 32，各版本训练 5 个 epoch |
| 网格搜索选定的阈值 | ROI 分类用 $\theta=0.65$，生成 ROI 标签用 $\alpha=0.15,\ \beta=0.5$ |
| Alpha 级联 | 默认 3 个尺度，损失权重依次为 0.3、0.6、1.2 |

作者报告不同版本使用不同学习率。v1 给出 epoch 数，未列逐版本的学习率、全局或单卡 batch 口径、总更新步数、混合采样比例、提示构造流程或数据增强细节。AM-2K 在训练列表和测试表都出现，测试列标为 `AM-2K test`。v1 未列出各图像集实际纳入的训练文件与采样数。[原文 §4.1–4.2，第 6 页](https://arxiv.org/pdf/2606.27339v1#page=6)

### 官方实现里的推理路径

官方仓库在提交 `73dd721d77b56749248aefe5e8824d7f61b9d13c` 提供三种权重、图像与视频推理脚本和交互 demo。SAM2Matting 训练代码仍列为待发布，式（7）至（12）及训练数据流程以论文为准。[仓库快照][repo] · [发布清单][release] · [推理入口表][scripts]

**图像。** SAM2 入口接受图像和已有掩码，编码图像后，将掩码编码成前景 `+10`、背景 `-10`，缩放到 `256 × 256`，再交给 `predict`。预测器按大于零二值化，调用 `_forward_alpha_heads`，双线性上采样回原尺寸。SAM3 图像入口也接受已有掩码，预测器对应的掩码尺寸是 `288 × 288`，从图像编码缓存取出特征给 alpha 头。[SAM2 图像入口][img2script] · [SAM2 图像预测器][img2] · [SAM3 图像预测器][img3]

**视频。** SAM2 入口用 `init_state` 创建视频状态，用 `add_new_mask` 登记提示帧和对象，再用 `propagate_in_video` 逐帧取结果。`_run_single_frame_inference` 先获取当前帧特征，再调用 `track_step`。抠图头依据跟踪输出的掩码、多尺度特征和当前 RGB 生成 alpha，双线性插值到原视频分辨率。代码从跟踪输出保存 `maskmem_features`、`maskmem_pos_enc` 和 `obj_ptr` 等状态，alpha 单独作为输出字段存储。[SAM2 视频入口][vid2script] · [跟踪与抠图调用][vid2] · [传播与输出][prop2]

```python
mask_inputs = (pred_masks_gpu > 0).to(dtype=torch.float16)
img = inference_state["images"][frame_idx].unsqueeze(0)

alpha, alpha_upscaled, unknown_region = self._forward_alpha_heads(
    mask_inputs=mask_inputs,
    high_res_features=hight_features,
    image=img,
)
```

两个首帧掩码视频脚本默认写出灰度 alpha 和绿幕预览。在这个提交里，两脚本把 `--save_mp4` 定义为 `store_false`，传入该选项会关闭写出，与 README 对该选项的说明相反。[SAM2 命令行定义][export2] · [SAM3 命令行定义][export3] · [README 示例][export-doc]

**ROI 与 alpha 头。** SAM2 的三条 ROI 分支各输出一张 64 通道特征图，在最细 ROI 特征的网格用双线性插值对齐，拼接后再融合成单通道 logit。式（1）把各路中间输出写成单通道 logit，式（2）将聚合结果写在帧网格上。公开实现还对分支内的掩码做双线性缩放，边缘可以带中间值。下面的两行对应式（3）和（4）。代码在 **严格大于** 0.65 时标为未知，论文写的是大于或等于。[ROI 分支定义][roi2layers] · [ROI 对齐与融合][roi2] · [伪三分图与 alpha 级联][alpha2]

```python
ste_mask=(unknown_region_inputs.sigmoid() > 0.65).float()
ste_mask = ste_mask*0.5+(1-ste_mask)*mask_inputs
```

SAM2 级联各级的输入侧是 `64 / 128 / 256` 三档。每档以 stride 2 的转置卷积开头，再用卷积和 sigmoid 得到本级预测，所以前一级输出已与下一档特征对齐，可以直接拼接。式（5）把这个尺度对齐写成上一张 matte 的上采样。公开头返回 `alpha3, None, None`，常规接口只给最终 alpha。[级联层定义][alphalayers] · [拼接与返回值][alpha2]

**SAM3 的视频与文本提示。** 掩码视频入口同样登记首帧提示，再传播 SAM3 tracker 的分割结果。逐帧掩码缩放到 `288 × 288` 后二值化，与当前帧特征一起进入 alpha 头。SAM3 头保留三路 ROI 融合、0.65 阈值和 alpha 级联。点和框的交互入口调用 `add_new_points_or_box`。文本 demo 通过独立的 SAM3 视频会话将 `text_str` 传给 `add_prompt`，逐帧从传播结果取出掩码，再由 `compute_alpha` 执行细化。[SAM3 视频入口][vid3script] · [SAM3 掩码传播][vid3track] · [SAM3 alpha 调用][vid3] · [SAM3 抠图头][alpha3] · [SAM2 点和框][click2] · [SAM3 点和框][click3] · [SAM3 文本会话][text3]

## §3 对比实验

### 基准、输入和指标

图像测试包含 P3M-500-NP 人像、AM-2K test 动物和 PPM-100 人像。视频测试包含分难度的 V-HIM60-Medium、V-HIM60-Hard，以及 `VideoMatte-SD`。论文的零样本口径指抠图组件只在图像上训练，VOS 跟踪器沿用其预训练权重。视频以首帧目标掩码作为典型任务输入，点、框和文本另外用定性例子展示。主表未逐行给出基线的提示来源、预处理或重新训练细节。相同数据、相同跟踪器的控制实验分别见表 3。[原文 §4.1–4.3，第 6–7 页](https://arxiv.org/pdf/2606.27339v1#page=6)

| 指标 | 衡量的误差 | 方向 |
| --- | --- | --- |
| MAD | 像素 alpha 的平均绝对偏差 | ↓ |
| MSE | 像素 alpha 的平均平方偏差，对大误差更敏感 | ↓ |
| Grad | Alpha 梯度差异，反映边缘与细结构 | ↓ |
| Conn | Alpha 的连通性差异，反映轮廓断裂或区域错误 | ↓ |
| SAD | 像素 alpha 的绝对偏差之和，列于图像主表 | ↓ |
| dtSSD | 预测与真值 alpha 帧间变化的偏差，列于视频主表 | ↓ |

### 图像抠图

<p class="note-caption">表 1 · 图像抠图基准上的定量结果。“–”表示未报告结果。最优、第二优、第三优的结果分别用红色、橙色、黄色标记。</p>

![表 1 比较七个图像基线与三个 SAM2Matting 版本在 P3M-500-NP、AM-2K test 和 PPM-100 上的五项指标](/sam2matting/table1.png)

**P3M-500-NP。** P3M、MODNet、E2E-HIM 和 MAM 的 MAD 分别为 6.50、13.77、5.40 和 15.40，SAM2Matting 三个版本都低于 4，B+ 的 3.81 最低。其余基线未报 MAD。GFM 的 MSE/Grad 为 5.60/14.80，Matte Anything 为 2.80/17.30，Lightweight 的 Grad/Conn 为 10.78/9.77，分别高于 SAM3 的 0.97/8.48 和 8.48/5.84。B+ 也拿到最低 SAD 6.58。Tiny 与 B+ 的排序随指标变化，Tiny 的 Grad 8.66 低于 B+ 的 8.78。[表 1，第 6 页](https://arxiv.org/pdf/2606.27339v1#page=6)

**AM-2K test。** GFM 是表中 MAD 最低的外部基线，5.90，另外三条有 MAD 的基线 P3M、MODNet、MAM 分别为 13.51、36.28、10.10。Matte Anything 的 MSE/Grad 为 3.30/11.70，E2E-HIM 与 Lightweight 没有该组结果。SAM3 的 MAD/MSE/Grad/Conn/SAD 为 4.32/1.19/6.75/6.61/7.43，各项最低。Tiny 的 MAD 4.57、Grad 7.02 均比 B+ 的 4.90、7.23 低，更大的跟踪器在这组也没有带来单调提升。[表 1，第 6 页](https://arxiv.org/pdf/2606.27339v1#page=6)

**PPM-100。** P3M、MODNet、E2E-HIM、MAM 的 MAD 分别是 9.60、8.60、7.20、9.90。Lightweight 未报 MAD，Grad 50.69 是最接近本文的外部结果，P3M、E2E-HIM 也未报 Grad，GFM 和 Matte Anything 没有这一组结果。SAM3 的 MAD 为 4.23，Grad 为 47.55，Conn 36.27、SAD 39.45 也比可比基线低。Tiny 的 Grad 49.26 距 Lightweight 约 1.4，而 Conn 39.56 与 Lightweight 的 84.09 相差更大。两列分别对应局部边缘与区域连通性。[表 1，第 6 页](https://arxiv.org/pdf/2606.27339v1#page=6)

### 零样本视频抠图

<p class="note-caption">表 2 · 视频抠图基准上的定量结果。SAM2Matting 采用零样本评测。</p>

![表 2 比较八个视频基线与三个 SAM2Matting 版本，SAM3 在 V-HIM60 两档和 VideoMatte-SD 的已报告指标上均最优](/sam2matting/table2.png)

**V-HIM60-Medium。** InstMatt、FTP-VM、SparseMat、MaGGIe、MatAnyone、MatAnyone 2 的 MAD 依次为 19.34、26.86、18.20、13.85、29.95、15.12。SAM2.1-T/B+ 分别为 13.76/13.71，SAM3 为 11.77。RVM、AdaM 没有该组结果。SAM3 的 Grad 5.92 和 dtSSD 3.81 最低，但两款 SAM2.1 的 Grad 7.78/7.28 均高于 MaGGIe 的 6.31 和 MatAnyone 2 的 6.36。MSE 在前四个有 MAD 的外部基线中缺报，SAM3 的 3.64 可与 MatAnyone 的 19.72、MatAnyone 2 的 5.86 对照。[表 2，第 7 页](https://arxiv.org/pdf/2606.27339v1#page=7)

**V-HIM60-Hard。** 同六个基线的 MAD 依次为 27.24、48.11、24.83、21.23、30.09、45.75，RVM 与 AdaM 仍缺报。三个 SAM2Matting 版本的 MAD 为 18.58、18.20、14.37，dtSSD 为 5.37、5.10、4.37，低于最接近的外部 dtSSD 6.16（MatAnyone 2）。Grad 上，MaGGIe 的 7.08 仍优于 Tiny 的 8.03 和 B+ 的 7.39，SAM3 以 5.85 居首。MatAnyone 2 从 Medium 到 Hard 的 MAD 变化 15.12 → 45.75，明显大于 SAM3 的 11.77 → 14.37。[表 2，第 7 页](https://arxiv.org/pdf/2606.27339v1#page=7)

**VideoMatte-SD。** RVM、FTP-VM、AdaM、MaGGIe、MatAnyone、MatAnyone 2 的 MAD 依次为 6.08、6.13、5.30、5.49、5.15、4.73，InstMatt、SparseMat 没有该组结果。SAM3 的五项结果为 **4.44/0.27/0.23/0.16/1.11**，这里 Grad 相比 MatAnyone 2 的 0.51 更低，dtSSD 只比 1.12 低 0.01。Tiny/B+ 的 MAD 为 4.85/4.83，dtSSD 为 1.22/1.15，这两列均高于 MatAnyone 2。故「三个基准的五项指标最低」在表 2 中对应 SAM3 版。[表 2，第 7 页](https://arxiv.org/pdf/2606.27339v1#page=7)

### 人像、非人目标与附属物

![图 4 对照 SAM2Matting、RVM 和 MatAnyone 的发丝、透光边缘和遮挡抠图](/sam2matting/fig4.jpg)

<p class="note-caption">图 4 · 与 MatAnyone 和 RVM 在人像抠图上的定性比较。SAM2Matting 在解析发丝和半透明区域的精细细节方面表现更好。（建议放大查看）</p>

图 4 的局部框将粗轮廓与发丝结构放在一起。第一排可看头发边缘是否被抹成整块，右下角可看人物前方的绿色栏杆是否被误归到前景。SAM2Matting 在保留发丝的同时压掉了更多栏杆区域。[原文 §4.4，第 7 页](https://arxiv.org/pdf/2606.27339v1#page=7)

![图 5 逐段对比三种方法对根须、蝴蝶、液滴等快速变化目标的 alpha](/sam2matting/fig5.jpg)

<p class="note-caption">图 5 · 在自然场景序列上与 MatAnyone 2 和 MaGGIe 的定性比较。基线难以处理非人目标和快速运动，SAM2Matting 能保持稳定跟踪并恢复精细细节。（建议放大查看）</p>

图 5 每组从 RGB 往下读三种方法的 matte。植物根须随时间展开，蝴蝶翅膀的透明部分随姿态变化，滴水场景里目标面积又很小。对照行可见基线有时将透明部分填实，或在后续帧漏掉目标，而 SAM2Matting 的输出保留更多细结构。证据来自定性样例。[原文图 5，第 8 页](https://arxiv.org/pdf/2606.27339v1#page=8)

![图 6 从首帧到后续帧比较车轮、滑雪杖和人物旁桌子的保留与移除](/sam2matting/fig6.jpg)

<p class="note-caption">图 6 · SAM2Matting 稳健地保留随目标一起移动的物体（例如自行车和滑雪杖），同时抑制紧贴目标的背景干扰。（建议放大查看）</p>

图 6 前两组希望保留自行车和滑雪杖。可以对照轮辐之间是否透出背景、细长的杖是否还连着。右组人物旁的桌子应去掉，图中两种方法保留下来的背景不同。图 11 进一步展示其中的掩码、ROI 与 matte。[原文图 6，第 9 页](https://arxiv.org/pdf/2606.27339v1#page=9)

### 提示、闪烁和长序列

![图 13 同一自拍视频分别展示首帧掩码、前景与背景点、目标框及 SAM3 文本提示](/sam2matting/fig13.jpg)

<p class="note-caption">图 13 · 使用不同提示类型的灵活交互。（建议放大查看）</p>

图 13 左侧是掩码、点、框与文字 `the man`，右侧对照输入帧与抠图合成。提示类型由跟踪器决定，三种版本支持掩码、点和框，文本属于 SAM3 版。图中是同一自拍序列的定性展示，未报告按提示类型拆分的误差。[原文 §4.8，第 10–11 页](https://arxiv.org/pdf/2606.27339v1#page=11)

![图 12 比较 MaGGIe、MatAnyone 2 与 SAM2Matting 在快速运动片段中前景部位与附属物的帧间波动](/sam2matting/fig12.jpg)

<p class="note-caption">图 12 · 闪烁现象的定性比较。（建议放大查看）</p>

图 12 横向读同一序列的几个时刻。跟踪失败会表现为某一帧突然多出背景或缺掉肢体、椅腿等部位。红框指出前两行的变化，SAM2Matting 的合成在所示帧间更稳定。观测整段视频的量化补充是表 2 的 dtSSD。[原文 §5，第 10–11 页](https://arxiv.org/pdf/2606.27339v1#page=11)

![图 14 在 500 帧视频中展示人物多次离开或被遮挡后重新出现的八个时刻](/sam2matting/fig14.jpg)

<p class="note-caption">图 14 · 在目标频繁被遮挡和重新出现的长视频上保持稳定抠图。（建议放大查看）</p>

图 14 从 500 帧视频中取第 0、50、125、180、270、390、455、490 帧。第 50、270、390 帧标为目标消失，下排接近纯绿。目标回来时，输出重新保留所选人物。这组图检验单段长序列的消失和重现，多数公开基准的片段更短。[原文 §5，第 11 页](https://arxiv.org/pdf/2606.27339v1#page=11)

### 分辨率、帧率和显存

<p class="note-caption">表 7 · 在 VideoMatte 基准上比较 FPS 和显存效率，使用单张 NVIDIA A6000 GPU 测量。“oom”表示显存不足。</p>

![表 7 比较 720p 到 2160p 下 MatAnyone、MatAnyone 2 与三个 SAM2Matting 版本的帧率和显存](/sam2matting/table7.png)

| 版本 | 720p FPS / GB | 1080p FPS / GB | 1440p FPS / GB | 2160p FPS / GB |
| --- | --- | --- | --- | --- |
| MatAnyone | 25.96 / 3.63 | 11.29 / 14.16 | 2.92 / 41.31 | oom |
| MatAnyone 2 | 21.94 / 3.10 | 9.93 / 13.67 | 2.82 / 41.28 | oom |
| SAM2.1-T | 40.46 / 3.08 | 40.31 / 3.61 | 40.21 / 4.71 | 40.04 / 6.25 |
| SAM2.1-B+ | 30.40 / 3.42 | 30.36 / 3.82 | 30.28 / 4.88 | 30.23 / 6.45 |
| SAM3 | 9.09 / 4.80 | 9.07 / 4.91 | 9.02 / 5.44 | 8.99 / 6.88 |

上表转录原表 7 的两项读数。FPS 越高越好，GB 越低越好。两款 SAM2.1 版四档均超过 30 FPS，SAM3 版约 9 FPS，在 720p 和 1080p 下慢于两个基线。到 2160p，两基线都报显存不足，三版仍能运行。原文引言的 40 FPS 是 200 帧 1080p 视频上的 Tiny 版。表 7 给出端到端方法间比较，未单列裸跟踪器、编译开关或 I/O 是否计时，所以可直接读不同方法的报告结果，无法从表内拆出抠图头的增量耗时。[原文 §1，第 2 页](https://arxiv.org/pdf/2606.27339v1#page=2) · [原文 §4.7 与表 7，第 10–11 页](https://arxiv.org/pdf/2606.27339v1#page=11)

## §4 消融实验

论文默认用 SAM2.1-B+ 版做消融。表 3 比较训练数据或跟踪骨干，表 4、5 检验 ROI、级联和监督，表 6 比较图像训练与额外的视频微调。[原文 §4.5，第 7–9 页](https://arxiv.org/pdf/2606.27339v1#page=9)

### 对齐训练数据或跟踪器

<p class="note-caption">表 3 · 与基线方法的受控比较。左侧为对齐训练数据，右侧为对齐跟踪器骨干。</p>

![表 3 左侧分别使用 MAM 与 Matte Anything 的数据，右侧三个方法共用 SAM2.1-B+ 骨干](/sam2matting/table3.png)

**左侧对齐数据。** 星号对应 MAM 的训练数据。在 P3M-500-NP 上，MAD/MSE/Grad 从 MAM 的 15.40/9.20/14.22 降到本文的 4.05/1.14/9.58，在 AM-2K test 上从 10.10/3.50/10.65 降到 5.38/1.91/7.81。剑号对应 Matte Anything 的数据口径，P3M-500-NP 的 MSE/Grad 从 2.80/17.30 降到 1.11/8.85，AM-2K test 从 3.30/11.70 降到 2.48/8.25。Matte Anything 的原始 MAD 缺报。B+ 全数据版在 AM-2K test 的 MAD 为 4.90，比两种数据对齐结果进一步降低。

**右侧对齐跟踪器。** 三方都用 SAM2.1-B+。P3M-500-NP 的 MAD 分别为 MAM 12.92、Matte Anything 6.00、SAM2Matting 3.81，Grad 为 11.64、13.20、8.78。AM-2K test 的 MAD 分别为 8.64、6.21、4.90，MSE 为 2.34、1.67、1.59。两侧各固定一个因素，结果支持抠图设计本身有贡献。表 3 未提供同时对齐数据与骨干的一组，也未拆成只替换某个头的对照。[表 3，第 9 页](https://arxiv.org/pdf/2606.27339v1#page=9)

### ROI 策略与粗掩码纠错

<p class="note-caption">表 4 · 不同 ROI 策略的消融实验。</p>

![表 4 在 V-HIM60-Hard 上比较形态学、仅掩码和学习式 ROI，学习式方案的四项误差最低](/sam2matting/table4.png)

在 V-HIM60-Hard 上，固定 B+ 版本，分别用粗掩码的膨胀、腐蚀构造边带（Morphological），直接用 VOS 掩码（Mask-only），以及用本文检测器预测 ROI。四列按 MAD/Grad/Conn/dtSSD 排列，分别为 **29.82/11.57/10.37/7.48**、**20.07/9.11/6.68/5.50**、**18.20/7.39/6.01/5.10**。学习式 ROI 优于两种对照。直接用掩码也优于这里的形态学配置。V1 未做形态学核宽度扫描，也未分别移除 RGB、图像特征或掩码先验。[原文 §4.5，第 8–9 页](https://arxiv.org/pdf/2606.27339v1#page=9)

![图 7 在头发、树叶、肢体间隙、玻璃杯等例子中并排显示 RGB、粗掩码、ROI 与最终 matte](/sam2matting/fig7.jpg)

<p class="note-caption">图 7 · ROI 检测器识别出形态学操作或原始掩码遗漏的、随具体实例变化的抠图关键区域，例如飞扬的发丝、细叶和肢体间隙。（建议放大查看）</p>

图 7 中树的粗掩码将若干叶片连成大片区域，ROI 覆盖其中需要细分的区域，最终 matte 能分开枝叶。人物样例的手臂间隙和杯子的半透明部分也出现在这张图中。ROI 可以同时覆盖粗掩码内部和外部的一些位置，使纠错既能补回前景，也能压掉背景。[原文图 7，第 10 页](https://arxiv.org/pdf/2606.27339v1#page=10)

![图 11 逐列显示首帧提示、后续帧、粗掩码、ROI 和 matte，左侧补回滑雪杖，右侧去掉桌子](/sam2matting/fig11.jpg)

<p class="note-caption">图 11 · SAM2Matting 修正跟踪误差。左图中，ROI 恢复 VOS 掩码遗漏的滑雪杖。右图中，ROI 去掉 VOS 掩码误纳入的背景桌子。（建议放大查看）</p>

图 11 左组的 `Mask` 缺失了细杖，`ROI` 在杖的位置标出需要细化的像素，`Matte` 才恢复其结构。右列桌子原在掩码里，有关区域经 ROI 和 alpha 头重估后被压到背景。两种修正在最终输出里可见。公开视频代码的时序状态仍沿用 VOS 自己的分割记忆。[原文 §4.6，第 9 页](https://arxiv.org/pdf/2606.27339v1#page=9) · [图 11，第 11 页](https://arxiv.org/pdf/2606.27339v1#page=11) · [跟踪状态][vid2]

### 渐进尺度、一致性与平滑监督

<p class="note-caption">表 5 · 架构与监督设计的消融实验。</p>

![表 5 逐项去除渐进多尺度、掩码一致性和 ROI 平滑损失，并与完整 B+ 版比较](/sam2matting/table5.png)

以完整配置（d）的 **18.20/7.39/6.01/5.10** 为参照，四项依次为 MAD/Grad/Conn/dtSSD。

- **（a）去掉渐进多尺度。** 保留两项额外损失，四项变为 19.43/7.88/6.35/5.30。这一行对应式（5）–（6）的级联设计。表中没有分开测粗级输出的传递与式（9）的逐级深监督。
- **（b）去掉掩码一致性。** 保留级联和平滑，四项变为 18.65/7.70/6.20/5.18，对应式（10）。
- **（c）去掉 ROI 平滑。** 保留级联和一致性，四项变为 18.26/7.45/6.04/5.09。式（8）里的平滑项改善三列空间指标，dtSSD 在报告精度下反而是完整配置高 0.01。[原文 §4.5，第 8–9 页](https://arxiv.org/pdf/2606.27339v1#page=9)

![图 8 对照椅子、细长叶片和红发图像在三个渐进尺度的中间 matte](/sam2matting/fig8.jpg)

<span class="note-caption">图 8 · 中间 matte 跨尺度迭代细化并逐步改善（从 $\mathcal A_1$ 到 $\mathcal A_3$），逐步捕捉更精细的细节。（建议放大查看）</span>

图 8 中 $\mathcal A_1,\mathcal A_2,\mathcal A_3$ 是同一帧逐级输出。椅子先显出整体轮廓，再补出镂空处的细边，叶尖和发丝在细级更清楚。[原文图 8，第 10 页](https://arxiv.org/pdf/2606.27339v1#page=10)

![图 9 左中比较有无掩码一致性时前景孔洞的变化，右侧比较有无 ROI 平滑时细长斜边的锯齿](/sam2matting/fig9.jpg)

<span class="note-caption">图 9 · 左图与中图中的 matte–mask 一致性损失 $\mathcal L_{\mathrm{con}}$ 防止前景区域出现空洞，并保持 matte 的完整性。右图中的平滑损失 $\mathcal L_{\mathrm{sm}}$ 减少边缘锯齿，使 matte 更干净。（建议放大查看）</span>

图 9 的左、中样例看局部应保留的区域有没有挖空，右侧看斜向的细杆边缘。两种损失分别作用在最终 alpha 与 ROI 预测上，表 5 的（b）、（c）分别测了去掉对应监督后的影响。[原文图 9，第 10 页](https://arxiv.org/pdf/2606.27339v1#page=10)

### 额外视频微调

<p class="note-caption">表 6 · 在大规模视频抠图数据集上微调的消融实验。“Original”表示原始的解耦模型，“Video-FT”表示在 V-HIM2K5 上微调的版本。</p>

![表 6 比较 V-HIM2K5 视频微调前后，在两个视频基准与两个图像基准上的结果](/sam2matting/table6.png)

| 基准 | 指标顺序 | Original → Video-FT |
| --- | --- | --- |
| V-HIM60-Hard | MAD / Grad / dtSSD | 18.20 / 7.39 / 5.10 → 17.90 / 7.08 / 5.01 |
| VideoMatte-SD | MAD / Grad / dtSSD | 4.83 / 0.34 / 1.15 → 4.85 / 0.34 / 1.12 |
| AM-2K test | MAD / Grad / Conn | 4.90 / 7.23 / 7.75 → 5.23 / 7.40 / 7.96 |
| PPM-100 | MAD / Grad / Conn | 4.31 / 49.17 / 37.58 → 4.40 / 49.63 / 38.19 |

上表转录原表 6。用以人为主体的 V-HIM2K5 微调后，同域 V-HIM60-Hard 三项均改善。另一个视频基准 VideoMatte-SD 的变化很小，MAD 略升，dtSSD 略降。域外动物图像 AM-2K test 三项都退步，人像图像 PPM-100 也略退。原文没有给出这一组的学习率、更新步数和逐模块解冻配置。[表 6，第 9 页](https://arxiv.org/pdf/2606.27339v1#page=9)

![图 10 在车辆运动的两组画面中比较原模型与视频微调版的后续帧跟踪结果](/sam2matting/fig10.jpg)

<p class="note-caption">图 10 · 跟踪鲁棒性比较。“Original”表示原始的解耦模型，“Video-FT”表示在视频抠图数据上微调的版本。视频微调明显削弱原有的跟踪鲁棒性。（建议放大查看）</p>

图 10 从首帧指定目标，然后看后续画面的彩色覆盖区域。视频微调版在车辆接近或背景变化时更容易追错对象。图 10 比较具体例子，表 6 的域内与域外结果则显示这一 V-HIM2K5 微调设置的取舍。[原文图 10，第 10 页](https://arxiv.org/pdf/2606.27339v1#page=10)

## §5 局限性

ROI 检测器在图 11 中修正了局部粗掩码。跟踪提示和历史状态仍来自 VOS，完全丢失目标或选错实例时的纠错能力没有单独测量。原文的长序列、非人场景和多种提示主要是定性证据。量化范围由表 1–2 的基准和报告指标决定。[原文 §4.4、§4.6、§4.8 及 §5，第 7–11 页](https://arxiv.org/pdf/2606.27339v1#page=7)

三个版本的质量和速度取舍不同。SAM3 版包揽视频主表最优读数，约 9 FPS。超过 30 FPS 的两款 SAM2.1 版在 VideoMatte-SD 的 MAD、dtSSD 上仍落后于 MatAnyone 2。表 7 未分列跟踪器和抠图头的耗时。[表 2，第 7 页](https://arxiv.org/pdf/2606.27339v1#page=7) · [表 7，第 11 页](https://arxiv.org/pdf/2606.27339v1#page=11)

[abs]: https://arxiv.org/abs/2606.27339v1
[paper]: https://arxiv.org/pdf/2606.27339v1
[proceedings]: https://link.springer.com/chapter/10.1007/978-3-032-37132-4_17
[poster]: https://eccv.ecva.net/virtual/2026/poster/4966
[bib]: https://citation-needed.springer.com/v2/references/10.1007/978-3-032-37132-4_17?format=bibtex&flavour=citation
[project]: https://henghuiding.com/SAM2Matting/
[repo]: https://github.com/FudanCVL/SAM2Matting/tree/73dd721d77b56749248aefe5e8824d7f61b9d13c
[release]: https://github.com/FudanCVL/SAM2Matting/blob/73dd721d77b56749248aefe5e8824d7f61b9d13c/README.md#L49-L56
[scripts]: https://github.com/FudanCVL/SAM2Matting/blob/73dd721d77b56749248aefe5e8824d7f61b9d13c/README.md#L97-L104
[img2script]: https://github.com/FudanCVL/SAM2Matting/blob/73dd721d77b56749248aefe5e8824d7f61b9d13c/inference_image_sam2.py#L24-L49
[img2]: https://github.com/FudanCVL/SAM2Matting/blob/73dd721d77b56749248aefe5e8824d7f61b9d13c/sam2/sam2matting_image_predictor.py#L183-L212
[img3]: https://github.com/FudanCVL/SAM2Matting/blob/73dd721d77b56749248aefe5e8824d7f61b9d13c/sam3/model/sam3matting_image_predictor.py#L55-L107
[vid2script]: https://github.com/FudanCVL/SAM2Matting/blob/73dd721d77b56749248aefe5e8824d7f61b9d13c/inference_video_sam2.py#L58-L85
[vid2]: https://github.com/FudanCVL/SAM2Matting/blob/73dd721d77b56749248aefe5e8824d7f61b9d13c/sam2/sam2matting_video_predictor.py#L609-L685
[prop2]: https://github.com/FudanCVL/SAM2Matting/blob/73dd721d77b56749248aefe5e8824d7f61b9d13c/sam2/sam2matting_video_predictor.py#L437-L511
[roi2layers]: https://github.com/FudanCVL/SAM2Matting/blob/73dd721d77b56749248aefe5e8824d7f61b9d13c/sam2/modeling/sam2matting_base.py#L91-L126
[roi2]: https://github.com/FudanCVL/SAM2Matting/blob/73dd721d77b56749248aefe5e8824d7f61b9d13c/sam2/modeling/sam2matting_base.py#L186-L215
[alpha2]: https://github.com/FudanCVL/SAM2Matting/blob/73dd721d77b56749248aefe5e8824d7f61b9d13c/sam2/modeling/sam2matting_base.py#L232-L264
[alphalayers]: https://github.com/FudanCVL/SAM2Matting/blob/73dd721d77b56749248aefe5e8824d7f61b9d13c/sam2/modeling/sam2matting_base.py#L130-L184
[vid3script]: https://github.com/FudanCVL/SAM2Matting/blob/73dd721d77b56749248aefe5e8824d7f61b9d13c/inference_video_sam3.py#L68-L91
[vid3track]: https://github.com/FudanCVL/SAM2Matting/blob/73dd721d77b56749248aefe5e8824d7f61b9d13c/sam3/model/sam3matting_video_predictor.py#L84-L123
[vid3]: https://github.com/FudanCVL/SAM2Matting/blob/73dd721d77b56749248aefe5e8824d7f61b9d13c/sam3/model/sam3matting_video_predictor.py#L125-L185
[alpha3]: https://github.com/FudanCVL/SAM2Matting/blob/73dd721d77b56749248aefe5e8824d7f61b9d13c/sam3/model/sam3_tracker_base.py#L1399-L1472
[click2]: https://github.com/FudanCVL/SAM2Matting/blob/73dd721d77b56749248aefe5e8824d7f61b9d13c/interactive_sam2.py#L63-L84
[click3]: https://github.com/FudanCVL/SAM2Matting/blob/73dd721d77b56749248aefe5e8824d7f61b9d13c/interactive_sam3.py#L248-L268
[text3]: https://github.com/FudanCVL/SAM2Matting/blob/73dd721d77b56749248aefe5e8824d7f61b9d13c/interactive_sam3.py#L170-L203
[export2]: https://github.com/FudanCVL/SAM2Matting/blob/73dd721d77b56749248aefe5e8824d7f61b9d13c/inference_video_sam2.py#L101-L123
[export3]: https://github.com/FudanCVL/SAM2Matting/blob/73dd721d77b56749248aefe5e8824d7f61b9d13c/inference_video_sam3.py#L111-L133
[export-doc]: https://github.com/FudanCVL/SAM2Matting/blob/73dd721d77b56749248aefe5e8824d7f61b9d13c/README.md#L106-L111
