---
type: paper
tags: ['Image Editing', 'Diffusion', 'DiT', 'Distillation', 'Agent', 'Reward Model']
status: reading
summary: 'We argue that 4K editing is a system problem rather than a single-model problem, and present BluePixel, which couples a native-4K editing model with an agent harness; the complete training recipe is disclosed in this paper.'
models: ['BluePixel', 'FLUX.2 [klein]', 'BluePixReward']
---

# BluePixel：原生 4K 指令图像编辑

> [论文 v3](https://arxiv.org/abs/2610.19882v3) · [PDF](https://arxiv.org/pdf/2610.19882v3) · [项目页](https://tech.vivo.com/BluePixel) · [官方代码](https://github.com/vivo/BluePixel/tree/83596d172476d525db5ef58e775dbd640066e0ca) · [BluePixel-Turbo 权重](https://huggingface.co/openvivo/BluePixel-Turbo)
>
> **精读进度**
>
> - 🔄 §1 引言
> - 🔄 §2 方法
> - 🔄 §3 对比实验
> - 🔄 §4 消融实验

::: tip 发表信息
预印本于 **2026 年 10 月 14 日**首次提交。[v1](https://arxiv.org/abs/2610.19882v1) · [v2，12 月 2 日](https://arxiv.org/abs/2610.19882v2) · [本笔记采用的 v3，12 月 5 日](https://arxiv.org/abs/2610.19882v3)。暂未查到正式发表记录。

```bibtex
@misc{guan2026bluepixel,
  title = {BluePixel: Toward Native 4K Agentic Image Editing},
  author = {Shanyan Guan and Shiyu Li and Xin Li and Zhizhou Chen and Yunzhe Xu and Yuehao Liu and Ruixue Shen and Shiju Zhang and Min Jin and Qiang Liu and Junbo Liu and Penggang Shi and Sheng Sun and Xiao Wang and Yong Zhang and Zhongang Qi and Wei Li and Chao Ma and Ying Tai and Yanhao Ge},
  year = {2026},
  eprint = {2610.19882},
  archivePrefix = {arXiv},
  note = {Version 3},
  url = {https://arxiv.org/abs/2610.19882v3}
}
```
:::

## §1 引言

**任务是指令驱动的图像编辑**。输入一张源图和自然语言指令，输出按要求修改的图像。论文关心原生 4K 输入与输出，以及编辑区以外的内容能否保持原样。例如改变招牌的字体时，文字内容和周围店面仍应与源图对应。图 1 中的小字、面部表情和局部纹理说明了为什么这项任务对分辨率和保真度都有要求。

![图 1 展示改字、姿态、场景与风格等编辑在 4K 下的细节](/bluepixel/fig1.jpg)
<p class="note-caption">图 1 · BluePixel 编辑示例。多样的 4K 编辑能力包括文本编辑、姿态编辑、场景重组、动漫风格表情编辑和低层图像编辑。模型忠实保留细节，即使很小的文字也保持清晰可读。</p>

先以 1K 编辑再放大，可能出现重影、纹理重复和细节失控。直接升到 4K 又会大幅增加 DiT 处理的 token 数，而高质量的 4K 编辑对难以收集。VINS-120K 已探索从 1K 编辑器后训练到 4K；BluePixel 进一步追问，怎样复用已有模型，将训练和多轮推理的开销都控制在实际可用的范围内？

另一个困难与像素数无关。精确调色需要可控的参数，换发型需要局部专长，而“让照片更专业”甚至需要先解释意图。让同一个扩散模型一次出图，会把理解指令、选择操作、执行和验收都交给一次生成。BluePixel 将通用编辑器放进能调用专业工具的 Agent，用源图和指令共同验收结果。

- **原生 4K 训练。** 从 1K 预训练的 FLUX.2 [klein] 出发，分两次提高 VAE 压缩率，使 4K 输入的 DiT token 数降至原有 1K 的水平。再用渐进式微调、持续学习和强化学习提高编辑质量。
- **少步保真。** SATP 利用源图约束未编辑区域，把 50 步教师蒸馏成 4 步学生。作者报告，单张昆仑芯 P800 XPU 完成一次 4K 编辑用时 8.7 秒。
- **可控编辑。** Agent 组合专业工具和通用模型，用 BluePixReward 给候选打分并指导重试。在 VINS-4KEval++ 的七模型共同样本上，BluePixel 的 Overall、成功率和未编辑区域一致性均排第二。[论文 §1、§5](https://arxiv.org/pdf/2610.19882v3)

## §2 方法

### Pipeline 总览

下面是依据原文 §3–4 整理的流程示意。图 2 是论文中对应训练阶段的实际输出对照。读流程时要区分两次“验收”：训练时筛的是图像对，部署时筛的是一次编辑请求产生的候选结果。

```text
训练数据：源图、编辑图、指令 → 单图质量过滤 → BluePixReward 检查编辑关系
                                           ↓
模型训练：1K 预训练编辑器 → 渐进适配 VAE → 1K/4K SFT 与数据再平衡
                                        → 持续学习 → 审美与编辑 RL
                                        → 50 步教师 → SATP → 4 步编辑器

用户请求：源图、指令、对话历史 → 解释意图、拆解操作
                             → 专业工具 / 4 步通用编辑器 → 候选图
                             → 对照源图与指令验收 → 选出结果
                                      └─ 需修正时，带反馈有限重试
```

### Phase 1：把 1K 编辑器迁移到 4K

每幅图要送入 DiT 的 token 数由式（1）决定。$H,W$ 是图像高宽，$f$ 是 VAE 空间下采样倍数，$p$ 是每个 latent patch 的边长。

$$
N_{\text{tokens}}=\frac{H}{f\cdot p}\times\frac{W}{f\cdot p}.\tag{1}
$$

FLUX.2 [klein] 原生 VAE 用 $f=8$、$p=2$，DCAE-F64 用 $f=64$、$p=1$。代入同一张 4096² 图，序列从 **65,536 个 token** 降到 **4,096 个**，恰好与旧编辑器处理 1024² 图像时相同。这里的 16 倍是 token 数的降幅。新 VAE 输出 128 通道，旧 VAE 输出 32 通道。序列长度合适之后，还要让 DiT 能读懂新表示。

作者发现一次跳到 F64 很难适配，于是沿 **F8 → F32 → F64** 分两次迁移。每次先让新旧编码器处理同一图像，再训练新输入投影去匹配旧投影送给 DiT 的表示：

$$
\mathcal L_{\mathrm{align}}=\mathbb E\!\left[\left\|g_\theta\!\left(E_{\mathrm{new}}(\mathbf x),t\right)-g_\phi\!\left(E_{\mathrm{old}}(\mathbf x),t\right)\right\|_2^2\right].\tag{2}
$$

$\mathbf x$ 是图像，$t$ 是时间步，两个 $E$ 产生各自空间的 latent。旧投影 $g_\phi$ 冻结，只更新 $g_\theta$，让同一内容在 DiT 输入端的差异变小。随后冻结 Transformer 主干，用 flow matching 只训练输入、输出投影；接口校准后，再在 1K 编辑数据上轻量微调主干。两档压缩率各执行一次这三步，下一档从前一档投影热启动。作者给出的 **约 20 万样本、32 张 P800、4 天**是整个第一阶段的预算。[原文 §3.1](https://arxiv.org/pdf/2610.19882v3#page=4)

![图 2 同一指令在第一阶段和最终模型上的编辑结果](/bluepixel/fig2.jpg)
<p class="note-caption">图 2 · 第一阶段与最终模型。第一阶段检查点能生成可用但仍有限的结果。经过第二阶段增强（渐进式 SFT、基准驱动微调、持续学习和强化学习），最终模型的编辑质量与细节保真度均大幅提高。</p>

### Phase 2：恢复编辑质量，再吸收专门技能

**渐进式 SFT。** 先在数据丰富的 1024² 分辨率继续训练，恢复更换 VAE 时损失的能力，再进入原生 4096² 微调。作者观察到，高压缩率下长期只训 1K 会遇到人脸质量瓶颈。图像按目标面积等比缩放，边长对齐 VAE 尺度。前期大致均衡地覆盖任务，临近收敛时每轮在内部基准上找失败类型，据此调整下一轮采样比例，最后合并多个 epoch 的检查点。

**ACE-LoRA 与 MOPD。** 通用编辑数据很容易淹没只有少量样本的换发型、改手势等任务。作者把细粒度模板按每组 7–9 个来学习。先在当前组拟合 LoRA，再将后续训练梯度投影到此前各组 LoRA 所张成子空间的正交补，减少新旧技能互相干扰。每组训练完成后，以该组 LoRA 为教师，通过多教师在线策略蒸馏（MOPD）将这一组能力传回基础模型，再进入下一组。这样推理时不必为每个历史模板分别挂载一个适配器。表 1 的 14 项是上层任务，附录表 9 展示其中一个任务如何继续拆成 26 个模板。

<p class="note-caption">表 1 · ACE-LoRA 适配所用的 14 项垂直编辑任务，覆盖人像美化及三类能力。牙齿修饰与去除衣物褶皱没有留出测试集。</p>

![表 1 列出每项技能的模板、数量与训练样本数](/bluepixel/table1.png)

<p class="note-caption">表 9 · 更换发型任务的全部发型子模板。</p>

![表 9 列出 26 种发型模板](/bluepixel/table9.png)

**两阶段强化学习。** 两段都采用 DiffusionNFT。先在文生图任务上用 PickScore 奖励审美，作者观察到成图更美观，但指令编辑能力退化。随后切回图像编辑，用 BluePixReward 同时约束指令达成、非编辑区保真和视觉质量。训练时过滤同组采样奖励方差很小的指令，因为这些候选难以提供区分优劣的梯度信号。图 9 给出这两次优化在垂直任务上的实际取舍。[原文 §3.1、§5.1](https://arxiv.org/pdf/2610.19882v3#page=6)

### Phase 3：SATP 四步蒸馏

50 步教师在后期还有机会修复背景漂移，4 步学生的纠错机会少。在 4K 分辨率上，未编辑区域的微小变化已足以影响奖励。作者于是把“哪些地方应该保留原图”写进蒸馏目标，而不是只匹配教师整张输出。式（3）按 latent 位置组合教师的干净图估计 $\hat{\mathbf x}_0$ 与源图 latent $\mathbf x_{\rm src}$：

$$
\mathbf x_{\mathrm{target}}=\mathbf M\odot\hat{\mathbf x}_0+(1-\mathbf M)\odot\mathbf x_{\mathrm{src}}.\tag{3}
$$

原文紧接式（3）给出两个无编号表达式。先计算每个位置的相对修改强度 $r=\lVert\hat{\mathbf x}_0-\mathbf x_{\mathrm{src}}\rVert^2/(\lVert\mathbf x_{\mathrm{src}}\rVert^2+\epsilon)$，按 latent 通道平均。分子衡量教师改了多少，分母按源信号强度归一化，$\epsilon$ 避免分母过小。再用 $\mathbf M=1-\exp(-\gamma r)$ 得到编辑权重，灵敏度 $\gamma=3$。改动接近零时，目标回到源图；改动大时，目标靠近教师。实际训练将保留权重 $\exp(-\gamma r)$ 在 0.5 处二值化，再把锚定目标的保真项与常规蒸馏损失结合。原文披露了目标构造，完整损失推导和训练细则留给配套论文。

**公开代码对应的是学生推理。** `generate` 分别编码指令和参考图，依据参考 token 网格初始化噪声，默认循环四步，每步把参考 token、文本条件与当前 latent 送入 Transformer，用调度器更新样本，最后用 VAE 解码干净估计。发布权重使用 `guidance_scale=1.0`，每步一次条件前向。式（3）是在训练学生时构造的监督目标，部署时已有学生权重，无需再运行 50 步教师生成掩码。论文报告在单张 P800、bf16 下，四步模型 4K 编辑用时 **8.7 秒**、约 **4 倍**加速。该时间对应编辑器本体。[源码 `generate`](https://github.com/vivo/BluePixel/blob/83596d172476d525db5ef58e775dbd640066e0ca/vins_infer.py#L1535-L1644)

### BluePixel Agent：理解、执行与验收

路由器读取指令、当前图像和对话上下文，判断应当编辑、追问、给出建议还是评价已有结果。可执行的请求交给意图分析器拆成操作。指令依赖角色设定、生肖等外部事实时，可先检索依据，再把所需视觉属性补入指令。图 3 给出两种需要补充背景知识的请求。

![图 3 对比角色特效和生肖玩偶编辑](/bluepixel/fig3.jpg)
<p class="note-caption">图 3 · 利用补充事实信息的 Agent 辅助编辑。上方为添加与图中角色相关的视觉特效和对白，下方为添加与指令指定年份的中国生肖相对应的毛绒玩具。各行从左到右为输入图、BluePixel Agent、GPT Image 2、Nano Banana Pro 和 Seedream 5.0 Pro。</p>

<p class="note-caption">表 2 · 基于技能的编辑能力。按功能层级列出 BluePixel Agent 的代表性编辑与辅助能力。</p>

![表 2 按主编辑、专业编辑和辅助能力列出工具与职责](/bluepixel/table2.png)

表 2 的通用编辑器负责改物体、背景和构图。专业技能可直接做 LUT 调色、光照预设、模板变换、掩码局部编辑、发型和参照物放置。辅助模块负责解释指令、改写、评价与版本追踪。图 4 的滤镜适合交给 LUT，因为风格对应一组可控的颜色变换。复合请求则可以先调用专长工具，再把未完成部分交给通用编辑器。

![图 4 对比专业滤镜任务中各方案的颜色变换](/bluepixel/fig4.jpg)
<p class="note-caption">图 4 · 滤镜风格编辑对比。BluePixel Agent 与 GPT Image 2、Nano Banana Pro、Seedream 5.0 Pro 在一项需要专业审美判断的滤镜任务上比较。三个基线给出合理但审美上不一致的结果。BluePixel Agent 将请求路由给表 2 中基于查找表（LUT）的专业调色能力，产生更准确、专业且一致的滤镜效果。</p>

执行后，BluePixReward 同时看源图、候选图和指令，给出分数与诊断。若某项操作漏做，系统可以重试技能、按诊断改写指令，或换通用工具补做。尝试次数有上限，保留中间候选并按完整请求择优。跨轮保存图像版本，用户可以从早先选中的结果继续。官方仓库提供编辑器推理入口及工作流；Agent 路由、重试逻辑与训练阶段在此按论文说明解读。[原文 §3.2](https://arxiv.org/pdf/2610.19882v3#page=8) · [官方仓库](https://github.com/vivo/BluePixel/tree/83596d172476d525db5ef58e775dbd640066e0ca)

### 训练数据与 BluePixReward

1K 数据来自 UnicEdit-10M、TextEdit、X2Edit、SpatialEdit 等公开编辑数据及内部标注。4K 样本主要从视频挖掘，把能解释为合理编辑的一对画面配上改写指令；另一部分先把 1K 源图切成 224×224 patch，用 MANIQA 聚合清晰度分数，再对足够清楚的图像做超分。两路都要通过相同的双重筛选。

![图 5 比较 1K 和 4K 训练集在八类编辑任务中的比例](/bluepixel/fig5.jpg)
<p class="note-caption">图 5 · 4K 数据集集中在三类任务上，1K 数据集的分布更均衡。图中为 1K 与 4K 训练数据在八类统一任务上的任务类型占比。</p>

第一关逐张看图。基于 Qwen3-VL-8B 的模型检查审美、清晰度、饱和度、信息密度和水印，源图或编辑图任一不合格就丢弃整对。第二关判断这对图是否正确执行了指令。BluePixReward 以 Qwen3.5-9B 为基础，通过 MOPD 汇集不同任务的专家判断，输入为“源图、结果、指令”。它给出四个分数：**IF** 看要求是否全部达成，**NC** 先定位编辑区再检查其余区域，**VQ** 看接缝、光照、材质与整图自然度，**Overall** 为单独报告的综合分。成功判定要求同时满足 $\mathrm{IF}\ge9$、$\mathrm{NC}\ge8$、$\mathrm{VQ}\ge6$。

在 150 对样本上，这四项与专家 Likert 评分的 Pearson 相关系数依次为 0.82、0.78、0.76、0.84。同一评价器用于训练数据过滤、编辑 RL、Agent 验收和扩展版基准评测。因此读排行榜时，既要看总体分，也要看是哪项能力得到这个评价器的认可。[原文 §4](https://arxiv.org/pdf/2610.19882v3#page=11)

## §3 对比实验

| 基准 | 用来回答的问题 | 对照和评分口径 |
|---|---|---|
| ImgEdit-Bench，表 6 | 通用编辑能否覆盖九类任务？ | 输出缩放到 1024²。每类 1–5 分，Overall 对九类取平均。 |
| VINS-4KEval，表 7 | 原生 4K 下指令遵循和自然度如何？ | 509 项任务，ImgEditJudge 评指令遵循与自然度。表中的 Detail 是两者的平均。 |
| VINS-4KEval++，表 4、5、8 | 保持未编辑区的同时，能否正确完成请求？ | 全集 3,305 例，七模型主排名取共有的 2,513 例。BluePixReward 评 Overall、IF、NC、VQ（0–10）与成功率。 |
| CIE-Bench，图 7、9 与表 3 | 持续学习获得了哪些垂直技能？ | 基准自带的 VLM 评指令遵循与自然度，合计 10 分。五项能力等权；阶段间比较见下一节。 |

### ImgEdit-Bench 与原始 VINS-4KEval

<span class="note-caption">表 6 · BluePixel 的 Hybrid 和 Action 排名第一、Add 并列第一，总体具有竞争力。ImgEdit-Bench 主结果中，各单元格为平均分（1–5），Overall 为九类任务的平均。对于有多个已报告分数的模型，上标标明结果来源：$^a$ FireRed-Image-Edit、$^b$ LongCat-Image、$^c$ HiDream-O1-Image、$^d$ Boogu-Image-0.1。</span>

![表 6 列出十九种方法在九类通用编辑指令上的分数](/bluepixel/table6.png)

表 6 的基线从 Instruct-Pix2Pix、MagicBrush、UltraEdit 到 FLUX.1 Kontext、FLUX.2-Dev、Qwen-Image-Edit 系列、Emu3.5，以及 GPT Image、Nano Banana 和 Seedream 系列。列是添加、调整、提取、替换、移除、背景、风格、复合和动作。BluePixel 的 Overall 为 **4.32**，GPT Image 2 为 **4.73**。BluePixel 在复合和动作编辑各得 4.59、4.93，添加任务以 4.93 并列第一；提取和风格分别为 3.45、3.85，与最强方法差距更大。

<p class="note-caption">表 7 · VINS-4KEval 上的定量对比（509 项任务，4K）。BluePixel 的自然度与 FLUX.1 Kontext [Dev] + VINS 持平，指令遵循和 Detail 更高。ImgEditJudge 对各行的指令遵循和自然度评分，Detail 为两者平均。BluePixel 为完整训练后的最终模型。每列最佳加粗、次佳加下划线。</p>

![表 7 在同一 4K 基准上比较通用和专门适配过的编辑器](/bluepixel/table7.png)

表 7 包含 Nano Banana 2.0、Seedream 4.0/5.0 Lite、FLUX.1 Kontext [Dev] 原版及其 VINS 适配版、OmniGen2、Step1X-Edit、BAGEL、ICEdit、AnyEdit。与最相关的 Kontext + VINS 相比，BluePixel 的自然度同为 **4.70**，指令遵循从 4.23 提高到 **4.52**，Detail 从 4.47 提高到 **4.61**。Nano Banana 2.0 的 Detail 为 4.74。[论文表 6、7](https://arxiv.org/pdf/2610.19882v3#page=19)

### VINS-4KEval++ 的七模型对比

<p class="note-caption">表 8 · 在 VINS-4KEval++ 上，BluePixel 排在 GPT Image 2 之后位列第二，未编辑区域一致性也为第二。BluePixReward 在所有模型共有的 2,513 例上打分。BluePixel 使用提示词改写并报告八个种子的均值（各种子见表 4），每个外部模型每例给出一次输出。分数为 0–10，越高越好；Success 是同一评价器判定成功的输出比例。</p>

![表 8 七模型的总体分、指令遵循、保真度、视觉质量和成功率](/bluepixel/table8.png)

七个模型为 BluePixel、GPT Image 2、Nano Banana Pro、Nano Banana 2.0、Wan 2.7 Pro、Seedream 5.0 Lite 和 Kling。BluePixel 的 **Overall 8.62、NC 9.06、成功率 63.2%** 均为第二；GPT Image 2 分别为 9.15、9.34、74.8%。在 IF 和 VQ 上，均有四个外部模型高于 BluePixel。它的相对长项是保住非编辑区，把七模型第二名解读为每项能力都第二会读错表 8。

<span class="note-caption">表 4 · 共有的 2,513 个 VINS-4KEval++ 样例上的逐种子结果（BluePixReward 裁判、提示词改写），按 Overall 排序。$\Delta$ 是相对 Nano Banana Pro 的 Overall 差值。</span>

![表 4 比较 BluePixel 八个随机种子的总体分与成功率](/bluepixel/table4.png)

BluePixel 的 Overall 在 8.600–8.653 之间，极差 **0.053**，八种子均值相对 Nano Banana Pro 的优势仅 **0.023**。论文将这点差距视为处于种子波动范围内。外部模型每例只生成一个结果，BluePixel 报的是使用提示词改写后八次独立运行的均值。[表 4](https://arxiv.org/pdf/2610.19882v3#page=15)

<p class="note-caption">表 5 · 在完整 VINS-4KEval++ 基准上按任务类型分解结果（八种子平均，BluePixReward 裁判）。</p>

![表 5 对完整 3305 例按九类任务分解总体分和成功率](/bluepixel/table5.png)

全量九类里，添加物体最高（Overall 9.203），改视角最低（7.549）。改变镜头视角本来就会移动大量图像内容，满足指令与保持非编辑区在这个子集上容易冲突。文字编辑的成功率为 46.1%，也说明精美的文字示例不能代替该类的总体结果。

![图 6 各模型分别修改服装与马具、面部表情和招牌文字样式](/bluepixel/fig6.jpg)
<p class="note-caption">图 6 · VINS-4KEval++ 上的主要定性结果。每个两行区块对应一条指令，分别为复合属性编辑、面部表情编辑和文字样式修改。从左到右为输入图、BluePixel、GPT Image 2、Nano Banana Pro、Nano Banana 2.0、Seedream 5.0 Lite、Wan 2.7 Pro 和 Kling。</p>

图 6 可同时读两种错误。马具例子检查指定部件是否改对、背景有没有连带变化；招牌例子检查改字体之后拼写和店面布局是否还在。图 7 则在 CIE-Bench 上与 Seedream 5.0 比较，读图重点是具体动作的后果、对焦后书脊文字，以及试穿后的构图。

![图 7 比较因果关系、重新对焦、虚拟试穿三种编辑](/bluepixel/fig7.jpg)
<p class="note-caption">图 7 · CIE-Bench 上的定性比较。左侧是 BluePixel 与 Seedream 5.0 的因果关系编辑和重新对焦，右侧是虚拟试穿。BluePixel 实现了各项请求：獾咬下的一口、重新对焦后可辨的书脊文字，以及保持原构图的服装迁移；Seedream 5.0 的结果为完整的土豆、未变化的书脊文字和全身取景。</p>

## §4 消融实验

### Agent 与单次主干编辑

作者给主干和完整 Agent 同一张图、同一条指令，对照三个样例。主干的笑容过强、招牌改字不完整、面具裂缝残留。带验收与重试的系统给出更接近“放松、平静”的表情，把招牌改成指定的红色粗体 *Decaf*，并修复裂纹。这组证据衡量整个 Agent 相对单次主干出图的效果，形式为定性对照。论文没有逐一移除路由器、改写器、评分器和重试策略来测各自的净贡献。

![图 8 三条相同指令下单独主干和完整 Agent 的输出](/bluepixel/fig8.jpg)
<p class="note-caption">图 8 · Agent 框架的作用。三个编辑请求（面部表情、文本样式修改、面具修复）分别由单独的 BluePixel 主干（中）和 BluePixel Agent（右）执行。Agent 生成指定表情，正确呈现目标词，并完整修复破裂面具；主干对这些细节修改不足或造成损坏。</p>

### 持续学习与两段 RL

<p class="note-caption">表 3 · 持续学习前后的 CIE-Bench 能力任务。使用基准自带的 VLM 裁判协议，各项分数的汇总为五项任务的等权平均。</p>

![表 3 对比 SFT 与再加入 ACE-MOPD 后的五项能力](/bluepixel/table3.png)

表 3 固定评测协议，比较 **SFT → SFT + ACE-MOPD**。对焦、光照、文字、因果和试穿五项全部提高，平均 **6.24 → 8.87**。光照和试穿增益最大，分别提高 4.69 和 4.45 分。这个增益属于分组 LoRA 学习与 MOPD 回灌的组合，作者没有给出普通 LoRA、只加正交约束、只加蒸馏三条分开的定量基线。

![图 9 显示 SFT、持续学习及两次 RL 之后的 CIE 分数轨迹](/bluepixel/fig9.jpg)
<p class="note-caption">图 9 · 训练流程各阶段的 CIE 总分（SFT、加入 ACE-MOPD、加入审美 RL、加入奖励 RL；每阶段运行一次，使用基准 VLM 裁判）。</p>

图 9 继续跟踪同一训练流程。加审美 RL 后，CIE 从 **8.87 降到 8.52**；换编辑奖励继续优化后，部分恢复至 **8.57**。最高的垂直技能得分出现在持续学习后，作者报告通用编辑在这些阶段呈相反趋势。图中每个阶段只运行一次，适合读训练方向，无法据此估计阶段差异的运行间方差。

### 哪些技能学到了，哪些设计有单独证据？

图 10–13 共展示 22 个目标结果，分别检查局部语义、全局外观和姿态几何。读每行时可对照第一列：指定属性发生改变的同时，人物身份、衣着、取景等约束是否还在。

![图 10 同一人物的六种目标发型](/bluepixel/fig10.jpg)
<p class="note-caption">图 10 · ACE-MOPD 的定性可视化：发型编辑。最左列为源图，后续为暖逆光下随风飘动的长发、随风飘动的长发、辫子、精灵短发、松散波浪和高马尾。编辑改变头发结构与外观，同时保留人物身份、服饰、姿态和场景布局。</p>

![图 11 同一源图的七种全局成像效果](/bluepixel/fig11.jpg)
<p class="note-caption">图 11 · ACE-MOPD 的定性可视化：全局图像效果渲染。最左列为源图，后续依次施加色差、定向运动模糊、径向变焦模糊、暗角、鱼眼畸变、DV 摄像效果和色噪。在这些全局外观变换下，源图语义内容和场景结构得以保留。</p>

![图 12 同一面孔的四种表情](/bluepixel/fig12.jpg)
<p class="note-caption">图 12 · ACE-MOPD 的定性可视化：面部表情编辑。最左列为源图，后续为惊讶、浅笑、眨眼和大笑。变化局限于面部，同时保留身份特征、发型、服饰、视角和背景。</p>

![图 13 同一人物的五种目标姿态](/bluepixel/fig13.jpg)
<p class="note-caption">图 13 · ACE-MOPD 的定性可视化：人物姿态编辑。最左列为源图，后续为放松站姿、脸颊比心、歪头、比和平手势和举起双臂。模型改变身体关节姿态，同时保持人物身份、服装、全身取景和室外场景。</p>

就证据强度而言，渐进式 VAE 适配有训练预算、式（1）的 token 数和图 2 的阶段对照；SATP 有式（3）、四步耗时，以及作者关于相对教师保真度的报告。v3 的九张表中没有相同四步学生在开启、关闭 SATP 时的分数，也没有固定其他条件、直接从 F8 跳到 F64 的成绩。现有数字最能回答的是整套编辑器如何表现，以及加入 ACE-MOPD 和后续 RL 后，垂直技能怎样变化。[论文 §3、§5](https://arxiv.org/pdf/2610.19882v3#page=13)
