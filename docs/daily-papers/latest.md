# 最近更新

<div class="paper-overview">
<div class="paper-overview__item"><span>更新日期</span><strong><a href="../2026-12-20/">2026-12-20</a></strong></div>
<div class="paper-overview__item"><span>论文总数</span><strong>22</strong></div>
<div class="paper-overview__item"><span>数据接口</span><strong><a href="../../api/latest.json">latest.json</a></strong></div>
</div>

## 来源概览

<div class="paper-source-grid">
<div class="paper-source-card">
<span>arXiv</span>
<strong>10 篇</strong>
<a href="../2026-12-20-arxiv/">查看来源页面</a>
</div>
<div class="paper-source-card">
<span>bioRxiv</span>
<strong>10 篇</strong>
<a href="../2026-12-20-biorxiv/">查看来源页面</a>
</div>
<div class="paper-source-card">
<span>medRxiv</span>
<strong>2 篇</strong>
<a href="../2026-12-20-medrxiv/">查看来源页面</a>
</div>
</div>

## 当期论文

<div class="paper-list">
<article class="paper-item">
<h3>AMoMo：作为世界运动模型查询的未来</h3>
<span class="paper-item__meta">arXiv / 2026-12-17 / Xiaoqian Liang</span>
<p>我们提出AMoMo，一种世界运动模型，它利用未来作为查询，从单张RGB图像和语言指令预测接触及随后的度量3D运动。在预训练视频扩散transformer的一次前向传播中，我们在图像网格上聚合从未来token到观测token的注意力，并将其与来自观测帧的指令条件特征融合，而无需生成任何未来图像。一个解码器将该读出与观测深度相结合，为每个路点预测热图和深度图，相机几何将其提升至3D。我们仅使用轨迹监督，将解码器与视频DiT中的LoRA适配器联合训练。在七个测试集上，AMoMo将平均位移误差从最强基线的24.7 cm降低至13.8 cm，且每次预测运行耗时0.35 s。代码和数据可在https://yubel426.github.io/AMoMo获取。</p>
<div class="paper-item__links"><a href="https://arxiv.org/pdf/2612.29449v1">PDF</a><a href="http://arxiv.org/abs/2612.29449v1">论文页面</a></div>
</article>
<article class="paper-item">
<h3>关于文本嵌入的事后降维</h3>
<span class="paper-item__meta">arXiv / 2026-12-17 / Konstantinos Kalyfommatos</span>
<p>文本嵌入是现代自然语言处理中的核心表示，支持检索、聚类、分类和语义搜索等任务。然而，嵌入通常具有数百或数千个维度，在大规模场景下造成显著的存储和效率挑战。在本工作中，我们对多种现代嵌入骨干模型、压缩比和下游任务上的事后降维方法进行了系统性研究。作为额外贡献，我们提出了GeoPres，一种简单而灵活的降维方法，它以线性映射的形式显式保留空间几何结构，并直接训练该映射以保持成对距离。我们的实验得出了不同事后降维方法的粗粒度和细粒度经验概况，突出了它们之间的权衡，并揭示了哪些任务总体上更有利于压缩嵌入。具体而言，我们发现我们的简单方法在平均意义上统计显著地优于其他方法，包括与成本更高、更复杂的非事后方法的比较。总体而言，我们的研究能够为在文本嵌入模型中选择高效的事后降维技术提供实用建议。</p>
<div class="paper-item__links"><a href="https://arxiv.org/pdf/2612.29450v1">PDF</a><a href="http://arxiv.org/abs/2612.29450v1">论文页面</a></div>
</article>
<article class="paper-item">
<h3>RankGPO：通过列表排序实现视频流模型的高效奖励对齐</h3>
<span class="paper-item__meta">arXiv / 2026-12-17 / Connor Dunlop</span>
<p>组相对策略优化（GRPO）推动了大语言模型对齐的显著进展，但将其扩展到视频扩散模型仍是一个严重瓶颈。最高效的视频采样器是基于确定性常微分方程（ODE）生成过程的流匹配模型，而这种确定性从根本上与 GRPO 策略梯度框架所需的随机采样相冲突。现有工作通过 ODE 到 SDE 的转换来弥合这一差距，将确定性 ODE 转换为等价的随机微分方程（SDE）以注入 GRPO 所需的噪声，但由此得到的采样器效率低下且收敛缓慢。我们提出一种组式策略优化算法，直接从同一提示所采样样本之间的相对排序中学习。直观而言，模型被训练以进行排序：受奖励模型青睐的样本应产生更低的流匹配速度预测误差，而每个组上由奖励诱导的排序分布与由模型诱导的排序分布之间的交叉熵提供了一个平滑、可微的目标来强制实现这一点。由于该方法不需要随机策略梯度采样，它在整个训练过程中保留了高效的确定性 ODE 采样器，从而带来显著更快的收敛。在视频生成基准上，该方法所需的 GPU 小时数远少于基于 SDE 的 GRPO 基线，同时在域内和域外指标上均取得更优性能。</p>
<div class="paper-item__links"><a href="https://arxiv.org/pdf/2612.29448v1">PDF</a><a href="http://arxiv.org/abs/2612.29448v1">论文页面</a></div>
</article>
<article class="paper-item">
<h3>联合嵌入预测架构中的自稀疏表示</h3>
<span class="paper-item__meta">arXiv / 2026-12-17 / Shravan Venkatraman</span>
<p>修正的LpJEPA能够直接控制联合嵌入预测架构（JEPA）中表示稀疏度，但当表示接近极端稀疏时其性能会下降。我们表明，这种下降很大程度上是优化代价而非稀疏编码的固有限制，因为激进的稀疏化会缩小梯度并限制信息性特征的早期形成。因此，我们提出S$^2$-JEPA，一种自稀疏化JEPA，它根据损失曲率调节稀疏化进程，并根据编码密度校正优化强度，在学习全程自适应调整，无需标签或参考运行。在约96%稀疏度下，无参考的S$^2$-JEPA相比固定稀疏训练将冻结编码器和稀疏投影器的准确率分别提升最多14.4和14.5个百分点，并在CIFAR-100和STL-10上超过其稠密对应版本，同时在ImageNet-100上保持其97.2%的准确率。在ImageNet-1K上，它在相同95%稀疏度下相比固定稀疏训练将编码器准确率提升10.0个百分点，且在ResNet和ViT骨干网络以及四种优化器上增益一致。在CIFAR-100上预训练后，S$^2$-JEPA相比固定稀疏训练将五个数据集的平均迁移准确率提升8.7个百分点，达到与稠密迁移准确率相当的水平，并在最近邻检索中优于稠密JEPA编码，同时存储量减少12倍。在完整的ImageNet-1K图库上，其编码在CPU上实现11.4倍更快的精确搜索，在GPU上实现3.1倍更快搜索，且索引小10倍。</p>
<div class="paper-item__links"><a href="https://arxiv.org/pdf/2612.29447v1">PDF</a><a href="http://arxiv.org/abs/2612.29447v1">论文页面</a></div>
</article>
<article class="paper-item">
<h3>通过缺陷自适应重锚定加速边缘端视频世界模型</h3>
<span class="paper-item__meta">arXiv / 2026-12-17 / Umair Nawaz</span>
<p>视频世界模型在其采样轨迹上需要大量昂贵的神经评估。缓存可以跳过其中一些评估，但每个近似输出都会改变后续轨迹，而且其误差恰恰在评估被跳过时无法观测。我们提出缺陷自适应重锚定控制器（DARC），这是一种免训练方法，它将每次新鲜评估使用两次：既作为预测完整模型输出的锚点，又作为对其所替代预测的反馈。DARC 利用潜在状态和时间步几何从近期锚点预测输出，根据调用前的预测误差校准该预测器，并在累积暴露表明进一步预测不可靠时重新锚定。它在被跳过的步骤上不增加任何神经评估，并保持原生调度和求解器不变。其路由信号比先前缓存的信号更紧密地跟踪复用误差（与各方法自身误差的 Spearman ρ=0.95，而先前方法至多为 0.50；与共同误差的相关系数为 0.61，而先前方法至多为 0.36）。在四个世界模型系列和七个基准上，DARC 在每个系列上都比先前缓存更快、更节能，在边缘级 Jetson AGX Thor 上实现 2.4-3.0 倍端到端加速且能耗降低 59-70%，在五个 GPU 平台上最高达 3.8 倍，同时保持接近参考的质量。当所有缓存都被调至相同速度时，DARC 在全部七个基准上始终最接近未加速模型。</p>
<div class="paper-item__links"><a href="https://arxiv.org/pdf/2612.29444v1">PDF</a><a href="http://arxiv.org/abs/2612.29444v1">论文页面</a></div>
</article>
<article class="paper-item">
<h3>OctoPhys：并发事件的正交解耦用于物理上合理的视频生成</h3>
<span class="paper-item__meta">arXiv / 2026-12-17 / Tahira Kazimi</span>
<p>近期的视频生成模型能够生成视觉上引人入胜的视频，但往往难以刻画物理上合理的动力学过程。当多个物理事件同时发生时，这一挑战更为突出：模型可能会混淆不同的行为，将一个事件的效果错误地赋予另一个事件所涉及的对象。例如，一个描绘“香上升起烟雾、勺中滴落蜂蜜”的场景，可能反而显示烟雾从勺子中冒出。为解决这一问题，我们提出了 OctoPhys，一种新颖的框架，通过正交性目标来解耦并发的物理事件，该目标抑制独立事件之间的相互干扰，并通过对齐目标促进每个事件呈现物理上合理的动力学。我们在 VideoPhy2、OctoPhysBench 和 Physics-IQ 上的实验涵盖了单一和多重物理事件，结果表明 OctoPhys 相比基础模型显著提升了物理合理性，并优于现有方法。我们还发布了 OctoPhysBench，这是一个用于评估描绘多个并发物理事件的生成视频之物理合理性的基准。</p>
<div class="paper-item__links"><a href="https://arxiv.org/pdf/2612.29445v1">PDF</a><a href="http://arxiv.org/abs/2612.29445v1">论文页面</a></div>
</article>
<article class="paper-item">
<h3>信什么，学什么：面向自演化大型多模态模型的接地学习课程</h3>
<span class="paper-item__meta">arXiv / 2026-12-17 / Ritesh Thawkar</span>
<p>在大规模多模态模型的自进化范式中，由共享骨干网络衍生的Proposer与Solver在闭环训练循环中协作：Proposer根据视觉输入生成问题，Solver最频繁的答案作为自定义的“黄金标签”。这避免了人工标注，但引出一个根本性问题：自进化如何被引导，其自奖励信号是否可信？我们识别出两种失效模式：Proposer偏差，即问题奖励偏向无效或无帮助的任务；以及Solver偏差，即基于一致性的监督将共享错误强化为自生成的真值。在POPE和HallusionBench的七个检查点上，一致错误占错误多数答案的14.5%至76.7%，而面向熵的问题奖励可能进一步增加无效问题。我们提出一种有据可依的学习课程，将“信任什么”与“学习什么”分离。一个冻结的检测器将候选问题锚定在视觉证据中，并构建受支持的答案集以替代Solver共识。Solver从完整的受支持集合中学习，而Proposer仅当匹配的试次更新在独立探测图像上带来更大的Solver进步时才获得奖励。不使用任务特定的QA标签、教师模型或答案评判器，在保留自进化设定的同时将其信号锚定于视觉证据。在十一个标准基准上，我们的课程将Qwen3.5-9B的平均准确率从75.58%提升至78.61%，在CV-Bench（+4.85）和MMBench（+4.80）上增益最大，并持续提升Qwen2.5-VL-7B（+2.88）和Qwen3-VL-8B（+2.60）。基于证据的目标贡献了大部分增益，比多数投票目标高出2.43分，而学习得到的Proposer相比冻结的Proposer稳定增加1.30分。</p>
<div class="paper-item__links"><a href="https://arxiv.org/pdf/2612.29446v1">PDF</a><a href="http://arxiv.org/abs/2612.29446v1">论文页面</a></div>
</article>
<article class="paper-item">
<h3>基于潜在表示的前馈新视角合成用于野外图像</h3>
<span class="paper-item__meta">arXiv / 2026-12-17 / Jameel Hassan</span>
<p>近期的前馈模型在从无约束照片集合中进行新视角合成（NVS）方面展现出潜力。然而，现有训练设置对真实世界外观变化、瞬态遮挡或多样源视角配置的覆盖有限，而评估协议的差异也使比较变得复杂。我们引入了 Wild-NVS 数据集与基准，其从互联网照片集合中整理而成，采用一种采样策略，利用双向共可见性、联合目标覆盖和视角多样性来构建源—目标视角集。该基准提供场景级划分以及跨多种源视角数量的固定评估协议。我们还提出了 Wild-NVS，一种从潜在表示合成目标视角的前馈模型。它将瓶颈式外观条件化与一个学习到的瞬态预测头相结合，该预测头在解码前引导源特征抑制。在 Wild-NVS 和 PhotoTourism 上的实验表明，对于野外 NVS，该方法相较现有确定性前馈方法取得了一致性改进，外观建模得到改善且瞬态伪影减少。我们的模型和数据集将公开。</p>
<div class="paper-item__links"><a href="https://arxiv.org/pdf/2612.29443v1">PDF</a><a href="http://arxiv.org/abs/2612.29443v1">论文页面</a></div>
</article>
<article class="paper-item">
<h3>DriveMirror：基于视频与语言的可执行驾驶场景构建基准测试</h3>
<span class="paper-item__meta">arXiv / 2026-12-17 / Xin Zhou</span>
<p>编码智能体可以通过可执行程序构建三维场景，但其从视觉和文本输入构建动态驾驶场景的能力尚未得到系统评估。与静态物体或房间不同，驾驶场景需要分离自车与参与者的运动、保持交通交互，并确保相机视野之外的运动仍然合理。因此，我们推出 DriveMirror，一个用于从复杂真实世界驾驶片段构建可执行 Blender 场景的基准。两个任务将复现与想象区分开来。视频到代码（V2C）提供前视相机视频，而图像与文本到代码（IT2C）提供首帧、详细描述以及未来自车轨迹。每个智能体从零开始构建其场景，并通过时间窗口保真度评分细则、鸟瞰图合理性评分细则，以及几何、外观和 V2C 自车轨迹的参考度量进行评分。在 15 个前沿智能体中，保真度评分细则通过率在 V2C 中最高为 59.4%，在 IT2C 中最高为 71.0%，合理性通过率分别为 40.0% 和 53.7%。度量层面的三维理解和全场景一致性成为当前基础模型的关键瓶颈。闭环策略测试和微调进一步表明，编辑后的场景可以作为驾驶策略的可控测试平台和定向训练数据。我们希望 DriveMirror 能够促进具备将物理世界重建为可执行场景能力的编码智能体的发展。</p>
<div class="paper-item__links"><a href="https://arxiv.org/pdf/2612.29442v1">PDF</a><a href="http://arxiv.org/abs/2612.29442v1">论文页面</a></div>
</article>
<article class="paper-item">
<h3>MEO-WM：面向多视图效率的世界模型，用于更好的零样本机器人规划</h3>
<span class="paper-item__meta">arXiv / 2026-12-17 / Yiwei Lyu</span>
<p>基于潜在世界模型的零样本机器人规划是一种无需任务特定训练即可实现操作的有前景的方法。现有方法通常依赖单一相机视角，限制了三维感知的精度和对遮挡的鲁棒性。将这些模型扩展到多视角可以提高规划精度，但会大幅增加计算成本，使得重复的世界模型推理变得极其昂贵。在本工作中，我们提出了多视角效率导向世界模型（MEO-WM），这是一种高效的、以动作为条件的、基于V-JEPA的世界模型，它使用计算高效的预测器架构联合预测多个相机视角的未来表示。MEO-WM的预测器FLOPs比V-JEPA-AC基线的朴素三视角扩展低约6倍，同时所需的预测器计算量比原始单视角V-JEPA-AC少2倍。在仿真和真实机器人环境中的大量实验表明，MEO-WM在保持较强规划精度和任务成功率的同时降低了推理延迟。此外，我们引入了动态视角加权（DVW），它自适应地调整各个视角对规划目标的相对贡献，从而无需显式指定中间子目标或分层规划即可实现非贪婪的U形操作轨迹。总之，我们的结果表明，MEO-WM能够同时提高零样本机器人操作的规划精度、计算效率和任务求解能力。</p>
<div class="paper-item__links"><a href="https://arxiv.org/pdf/2612.29441v1">PDF</a><a href="http://arxiv.org/abs/2612.29441v1">论文页面</a></div>
</article>
<article class="paper-item">
<h3>受调控的torsinA-CLCC1相互作用对神经元中NPC的生物发生至关重要</h3>
<span class="paper-item__meta">bioRxiv / 2026-12-20 / Cruz, V. E.</span>
<p>间期核孔复合体（NPC）的生物发生需要核膜融合，这一过程目前仍知之甚少。在人类中，torsinA-{Delta}E303杂合突变会导致DYT1肌张力障碍，而小鼠中该功能缺失等位基因的纯合则使NPC生物发生停滞，并产生特征性的核膜泡状突起。本研究利用发育中小鼠脑内的内源性torsinA邻近标记，鉴定出CLCC1为torsinA相关蛋白，证实二者直接结合，并表明体内缺失Clcc1可表型模拟torsinA缺陷所致的神经元核膜泡状突起。交联质谱、结构域定位和诱变分析界定了一个不同于已报道计算预测的torsinA-CLCC1相互作用界面。过表达CLCC1的torsinA结合结构域会破坏NPC生物发生，而损害结合的突变则消除这一效应，从而将实验界定的相互作用与NPC生物发生联系起来。TorsinA与CLCC1或torsinA辅因子LAP1/LULL1形成不同的复合物，阻断辅因子结合会破坏NPC生物发生。提高CLCC1表达可挽救torsinA缺失神经元中的NPC生物发生缺陷，表明CLCC1在功能上位于torsinA下游。综上，这些发现支持一个模型：在间期NPC生物发生过程中，torsinA-CLCC1的结合受到调控，并伴随辅因子介导的复合物重塑。</p>
<div class="paper-item__links"><a href="https://www.biorxiv.org/content/10.64898/2026.12.18.775001v1.full.pdf">PDF</a><a href="https://doi.org/10.64898/2026.12.18.775001">论文页面</a></div>
</article>
<article class="paper-item">
<h3>欧洲落叶松Larix decidua的长读长基因组组装与注释</h3>
<span class="paper-item__meta">bioRxiv / 2026-12-20 / Hinsinger, D. D.</span>
<p>欧洲落叶松（Larix decidua Mill.）是分布于中欧和东欧山区的一种广布针叶树。我们利用PacBio HiFi长读段对一个个体的基因组进行了测序（来自三个SMRT cell的314 Gb数据），并将其核基因组组装为1,044个contig，总跨度11.0 Gb，contig N50为71.7 Mb。该组装包含预期单拷贝直系同源基因的94.8%，一致性质量值为69.4。我们还组装了质体基因组（122,539 bp）以及部分线粒体基因组（5个contig共4.9 Mb）。重复序列已进行注释和屏蔽（占基因组的74.5%）。基因预测结合了来自L. decidua及相关Larix物种的RNA-seq数据与蛋白质同源性证据，共预测出41,713个蛋白编码基因（50,404条转录本），其中88%的转录本具有功能注释。读段、组装、注释及质量控制表格均可在公共数据库中获取，并可用于落叶松的群体基因组学、比较基因组学以及保护与育种研究。</p>
<div class="paper-item__links"><a href="https://www.biorxiv.org/content/10.64898/2026.12.15.770732v1.full.pdf">PDF</a><a href="https://doi.org/10.64898/2026.12.15.770732">论文页面</a></div>
</article>
<article class="paper-item">
<h3>二甲双胍介导的AMPK激活通过抑制O-GlcNAcylation改善衰竭心脏的心功能</h3>
<span class="paper-item__meta">bioRxiv / 2026-12-20 / Dontaine, J.</span>
<p>心肌肥大是心力衰竭（HF）的常见前兆。既往研究表明，向适应不良性心脏重构的进展与过度的蛋白质O-GlcNAcylation相关，这是一种驱动心脏众多病理生理过程的翻译后修饰。我们近期发现，AMP活化蛋白激酶（AMPK）通过降低蛋白质O-GlcNAcylation来阻止心脏肥大的发展。然而，AMPK激活是否也能逆转已形成的心脏肥大仍不清楚。在本研究中，我们提供证据表明，AMPK激活不仅能够预防，还能通过降低O-GlcNAcylation逆转心肌细胞肥大。更重要的是，我们证明AMPK激活剂二甲双胍在体内降低O-GlcNAcylation，并显著改善压力负荷诱导的肥大小鼠的心脏功能。最后，利用比较O-GlcNAc蛋白质组学（或O-GlcNAcylomic），我们报道了众多可能介导AMPK在心脏中有益作用的O-GlcNAc修饰蛋白质。综上所述，这些发现提示降低心脏O-GlcNAcylation可能是治疗HF的一种成功治疗策略。</p>
<div class="paper-item__links"><a href="https://www.biorxiv.org/content/10.64898/2026.12.18.775094v1.full.pdf">PDF</a><a href="https://doi.org/10.64898/2026.12.18.775094">论文页面</a></div>
</article>
<article class="paper-item">
<h3>藻红蛋白-I相关连接蛋白的进化多样化促进蓝细菌光适应</h3>
<span class="paper-item__meta">bioRxiv / 2026-12-20 / Ogawa, T.</span>
<p>聚球藻/蓝细菌谱系（称为cluster 5）的蓝细菌是多种水生环境中初级生产的重要贡献者。其全球分布被认为得益于构成藻胆体（PBS）杆状结构的光捕获藻胆蛋白组成的变异。已知藻胆蛋白，如藻蓝蛋白（PC）和藻红蛋白-I（PE-I），由各自特定的连接蛋白连接。然而，我们此前发现，编码PE-I相关连接蛋白的cpeC在PBS杆缺乏PE-I的cluster 5蓝细菌中表达，提示CpeC的作用超出了其与PE-I的传统关联。在此，我们表明，在cluster 5中，CpeC获得了连接吸收红光的PC的能力。对168株菌的比较基因组分析表明，在整个cluster 5中，cpeC被保留，而编码典型PC相关连接蛋白的基因缺失。对从Cyanobium sp. NIES-981分离的PBS的表征证明，CpeC蛋白实际上被整合到杆仅由PC组成的PBS中。连接PC的CpeC源于cluster 5特定谱系中的基因复制，该谱系已知栖息于红光占主导的沿海水域。总之，这些发现表明CpeC的功能多样化促进了cluster 5蓝细菌向红光主导水域的扩展。我们还发现证据表明，CpeC在Geminocystaceae科中独立获得了连接PC的能力。我们的发现凸显了PBS连接蛋白的功能多样化是促进蓝细菌适应多样光环境的一种机制。</p>
<div class="paper-item__links"><a href="https://www.biorxiv.org/content/10.64898/2026.12.17.775045v1.full.pdf">PDF</a><a href="https://doi.org/10.64898/2026.12.17.775045">论文页面</a></div>
</article>
<article class="paper-item">
<h3>iCow 实现了跨牛组织和细胞类型的基因组尺度代谢模型图谱。</h3>
<span class="paper-item__meta">bioRxiv / 2026-12-20 / Keshk, O.</span>
<p>提高牛的养分利用需要理解各个组织的代谢能力。在此，我们提出iCow，一个经过整理的牛（Bos taurus）代谢基因组尺度重建，它将基因组证据与哺乳动物生化知识相结合。我们对该重建进行了优化以支持必需的细胞功能，并将其与转录组数据整合，生成了包含60个组织和细胞模型的图谱。这些模型保留了其指定的功能并共享一组核心代谢基因，但在不同组织背景下保留的通路内容存在差异。总之，iCow及其图谱为研究组织相关的代谢依赖性以及提出关于养分可利用性和遗传扰动如何影响牛代谢的可检验假设提供了一个框架。</p>
<div class="paper-item__links"><a href="https://www.biorxiv.org/content/10.64898/2026.12.15.774350v1.full.pdf">PDF</a><a href="https://doi.org/10.64898/2026.12.15.774350">论文页面</a></div>
</article>
<article class="paper-item">
<h3>纸胡蜂发育转录组图谱揭示气味受体在何时、何处以及何种性别中表达</h3>
<span class="paper-item__meta">bioRxiv / 2026-12-20 / Brown, R. D.</span>
<p>纸胡蜂是社会行为、交流和认知研究的模式生物，但其基因表达的时间与空间动态在很大程度上仍未被描述。本文利用覆盖一龄幼虫至成年雌蜂和雄蜂、跨越多个身体区段的Polistes fuscatus发育转录组图谱，探索发育过程中的基因表达模式。仅注释为未表征蛋白的基因比已注释基因更具组织和阶段特异性，并在变态期上调基因中过度富集，表明该发育时期的功能注释最为不完整。作为通过自动注释发现的未表征基因的对照，我们考察了人工注释的气味受体在何时、何地以及何种性别中表达。鉴于该基因家族在介导社会性昆虫多种行为中的重要性，大量工作集中于OR的进化，而对其表达模式关注较少。幼虫表达的OR很少，提示其嗅觉能力有限。大多数OR及共受体Orco的表达在蛹蜕皮前急剧上升。OR表达主要局限于触角，但一小部分OR在多个阶段和组织中广泛表达，尽管非触角Orco表达极少。广泛表达的OR表现出比触角限制性OR更低的同义和非同义替换速率，尽管dN/dS相似，提示序列分化降低而选择压力无相应变化。与蚂蚁和社会性蜜蜂不同，纸胡蜂在OR表达上几乎没有性别偏倚，包括与表皮碳氢化合物检测相关的9外显子亚家族，这与Polistes雄蜂较长的社会性生活相一致。因此，通用型图谱能够界定感觉能力，并为非模式社会性昆虫的基因功能生成假设。</p>
<div class="paper-item__links"><a href="https://www.biorxiv.org/content/10.64898/2026.12.16.774538v1.full.pdf">PDF</a><a href="https://doi.org/10.64898/2026.12.16.774538">论文页面</a></div>
</article>
<article class="paper-item">
<h3>tidytracks：一种用于可重复动物追踪分析的表现力强且高效的语法</h3>
<span class="paper-item__meta">bioRxiv / 2026-12-20 / Pearmain, E. J.</span>
<p>1. 现代生物记录技术产生了大规模、高分辨率的动物移动数据集，但常规的预处理和探索性分析通常需要在多个具有不同数据结构的R包之间切换，这掩盖了分析决策并增加了出错的机会。2. 我们提出了tidytracks，这是一个R包，为处理、分析和可视化动物追踪数据提供了一套富有表现力、兼容tidyverse的语法。tidytracks构建于move2对象和sf空间框架之上，将时空事件与关联的轨迹级元数据一起存储，并根据操作作用于事件、轨迹还是完整追踪数据集来组织操作。3. 我们描述了该包的设计理念，并展示了其应用，包括数据清洗与预处理、汇总、绘制地图和动画化轨迹，以及估计家域。tidytracks的动词与dplyr和ggplot2自然组合，使完整的工作流程能够以可读的管道形式表达。函数针对性能进行了优化，允许快速探索大型数据集。4. 通过将稳定的数据表示与连贯的函数语法相结合，tidytracks使移动分析的结构和顺序变得明确，提高了可读性和可重复性。</p>
<div class="paper-item__links"><a href="https://www.biorxiv.org/content/10.64898/2026.12.18.774525v1.full.pdf">PDF</a><a href="https://doi.org/10.64898/2026.12.18.774525">论文页面</a></div>
</article>
<article class="paper-item">
<h3>基于全基因组标记的鹤类（鹤形目：鹤科）系统发育与多样化</h3>
<span class="paper-item__meta">bioRxiv / 2026-12-20 / Williams, P. C.</span>
<p>鹤科（Gruidae）是一个全球分布的大型鸟类科，主要与湿地和开阔生境相关。尽管已利用线粒体基因组研究了鹤科内部的亲缘关系，但鹤亚科内几个主要谱系的系统位置仍难以解析。本文利用全部15种现存鹤类及两个外类群的超保守元件（UCE）数据，估计核基因系统发育关系，推断分化时间，并重建鹤类的宏观生物地理历史。大多数分析恢复出一个获得强支持的拓扑结构，该结构与线粒体系统发育一致地恢复了“环太平洋”支系（澳洲鹤、沙丘鹤、白枕鹤和赤颈鹤），但在拟鹤属物种组（蓝鹤、蓑羽鹤和肉垂鹤）的位置上存在差异。在我们的核基因拓扑结构中，拟鹤属物种组是环太平洋支系的姐妹群，而非美洲鹤物种组的姐妹群。一致性分析表明，沿鹤亚科主干存在显著的基因树不一致，这与早期快速分化和不完全谱系分选相一致。分化时间估计表明，冠鹤亚科与鹤亚科的分化约在21 Ma，现存鹤亚科物种组的辐射发生在约6.5至9 Ma之间。祖先分布区重建支持大多数鹤亚科物种起源于亚洲，随后发生反复的洲际扩散，包括对北美和澳大利亚的定殖。基于这些结果，我们建议恢复拟鹤属（Anthropoides）和肉垂鹤属（Bugeranus）。这些结果为鹤类演化提供了核基因系统基因组学框架，并阐明了鹤类多样化的时间、地理背景和分类学意义。</p>
<div class="paper-item__links"><a href="https://www.biorxiv.org/content/10.64898/2026.12.16.773036v1.full.pdf">PDF</a><a href="https://doi.org/10.64898/2026.12.16.773036">论文页面</a></div>
</article>
<article class="paper-item">
<h3>当图表变成地图：关系推理中空间偏见的证据</h3>
<span class="paper-item__meta">bioRxiv / 2026-12-20 / Kunze, T.</span>
<p>关系记忆可能以图的形式组织，仅捕捉连接模式；也可能以地图的形式组织，将项目嵌入连续的低维欧几里得空间中。由于这些格式支持不同的推断并预测不同形式的泛化和错误，我们探究它们是否共存于人类记忆中，以及空间结构是否隐式地塑造了非空间的、基于图的推理。通过两项行为实验，我们表明，对所学图中路径长度的推理会受到学习该图时所处的二维布局空间系统性地偏倚，尽管空间是无关的，并且在约一半的试次中对任务表现有害。在第一项实验中，这种偏倚在学习试次期间图布局随机旋转的情况下仍然出现，随机旋转保留了成对空间距离但阻止了稳定参考框架的形成。在第二项实验中，即使空间布局在试次间随机变化从而阻止了任何一致的空间输入，这种偏倚依然持续存在。两项实验进一步表明，空间结构在很大程度上具有被试特异性。这些发现表明，空间表征构成了一种并行的、自发构建的关系知识组织格式，直接塑造推理。这对假设关系知识独立于几何表征的认知模型和计算模型构成了约束，并可能解释持续存在的推理错误和个体差异。</p>
<div class="paper-item__links"><a href="https://www.biorxiv.org/content/10.64898/2026.12.18.775198v1.full.pdf">PDF</a><a href="https://doi.org/10.64898/2026.12.18.775198">论文页面</a></div>
</article>
<article class="paper-item">
<h3>衰老重塑大脑变异性梯度及其在36861名成年人中的认知健康意义</h3>
<span class="paper-item__meta">bioRxiv / 2026-12-20 / Cheng, Z.</span>
<p>大脑灵活适应环境需求的能力对生存至关重要，但极易受到衰老的影响。在此，我们分析了来自英国生物银行（UK Biobank）36,861名年龄44-82岁参与者的静息态fMRI数据，采用时变功能连接分析来刻画与年龄相关的脑连接变异性变化。我们识别出两种不同的衰老相关模式：感觉运动连接波动增加（Vpos，与年龄正相关）和额顶叶灵活性降低（Vneg，与年龄负相关）。Vpos与皮层萎缩、炎症、疲劳、抑郁和躯体疾病相关。相比之下，较高的Vneg与更好的认知表现、更高的额顶叶髓鞘化以及更健康的生理状态相关，提示保留的额顶叶灵活性是成功衰老的标志。全基因组关联和血浆蛋白质组学分析表明，位于PAX8附近的2q14.1染色体基因间位点（rs62158168，P = 2.14e-11）和循环前动力蛋白1（PROK1，P = 4.35e-6）与Vpos相关。在前瞻性生存分析中（中位随访4.34年），较高的Vpos预测新发焦虑障碍（ICD-10 F41；风险比 = 1.32，P = 8e-6），而探索性生活方式中介效应在影像评估时横断面上表现明显。这些发现揭示了衰老过程中低阶和高阶网络连接变异性的不同轨迹，并提示连接变异性失衡可能是认知下降和精神健康障碍的基础。</p>
<div class="paper-item__links"><a href="https://www.biorxiv.org/content/10.64898/2026.12.18.775136v1.full.pdf">PDF</a><a href="https://doi.org/10.64898/2026.12.18.775136">论文页面</a></div>
</article>
<article class="paper-item">
<h3>哌甲酯对酒精使用与注意缺陷/多动障碍共病患者酒精渴求的影响：一项结合静息态fMRI-EEG的随机对照实验</h3>
<span class="paper-item__meta">medRxiv / 2026-12-20 / Yu, C.-C.</span>
<p>酒精使用障碍（AUD）常与注意缺陷/多动障碍（ADHD）共病。哌甲酯（MPH）是治疗ADHD的常用兴奋剂，但较少用于共病AUD的患者。鉴于MPH具有使奖赏和认知加工正常化的潜力，本研究采用静息态fMRI-EEG考察急性MPH对共病AUD/ADHD患者酒精渴求的影响及其神经机制。33名患有AUD和ADHD的年轻成人参加了一项随机、被试内、双盲、安慰剂对照实验。在两个实验室 session 中，参与者以平衡顺序在静息态fMRI-EEG扫描前约一小时口服20 mg MPH（速释）或安慰剂。在用药前后报告酒精渴求。通过双侧腹侧纹状体（VS）的全脑功能连接（FC）和EEG alpha功率考察神经变化。与安慰剂相比，MPH与渴求显著降低相关（p = 0.001），并与VS与额叶区域（包括双侧前扣带皮层和内侧额上回）以及覆盖双侧楔前叶和后扣带皮层的顶叶簇的FC降低相关。此外，额叶-纹状体和顶叶-纹状体FC均显著中介了MPH对渴求的效应。然而，MPH未影响任何区域的EEG alpha功率（ps &gt; 0.05）。这项概念验证研究表明，急性剂量MPH可降低共病AUD/ADHD年轻成人的渴求，其机制可由参与自我参照和奖赏加工的区域之间的FC解释，提示MPH相关的认知系统与奖赏系统之间相互作用的正常化可能有助于减少酒精渴求。</p>
<div class="paper-item__links"><a href="https://www.medrxiv.org/content/10.64898/2026.12.11.26370265v1.full.pdf">PDF</a><a href="https://doi.org/10.64898/2026.12.11.26370265">论文页面</a></div>
</article>
<article class="paper-item">
<h3>强烈的TP53通路选择驱动ERCC6L2疾病中从骨髓衰竭到白血病的克隆演化</h3>
<span class="paper-item__meta">medRxiv / 2026-12-20 / Douglas, S. P. M.</span>
<p>ERCC6L2疾病（ED）是一种遗传性骨髓衰竭（BMF）综合征，几乎只进展为红系、TP53突变的髓系恶性肿瘤，但患者进展背后的体细胞演化尚不清楚。我们通过对29例ED患者进行纵向采样，整合全基因组和单细胞RNA测序，刻画了其遗传图谱，并将结果与Shwachman-Diamond综合征（SDS）——另一种易发生TP53突变的疾病——进行比较，以描绘跨疾病阶段的体细胞演化。ED的特征是TP53突变克隆的早期、强烈且反复的选择：TP53突变更为频繁、更常为多重突变，且随年龄增长的扩增比SDS更陡峭；所有TP53阴性的ED患者均为儿童。多重TP53突变的负荷超过了散发性TP53突变髓系肿瘤，且在恶性转化前即已明显。错义突变在BMF阶段占主导，而非错义突变见于恶性肿瘤患者，与双等位基因第二次打击一致，标志着p53失活呈阶段依赖性转变。除TP53外，遗传图谱显著受限，PPM1D是唯一反复出现的驱动基因。值得注意的是，尽管ERCC6L2具有DNA修复功能，但未出现ED特异性的突变特征；相反，其反映的是年龄相关过程。恶性进展伴随复杂核型、在红系祖细胞中富集的复发性5、7和12p染色体缺失以及kataegis，与分支状、红系占主导的克隆演化一致。我们的发现确立了ED作为白血病前对p53通路衰减依赖的范式。由于进展主要由p53驱动，且从最早克隆起即被纵向捕获，ED提供了一个关于TP53突变白血病如何发生和演化的模型，其意义超越罕见疾病本身。</p>
<div class="paper-item__links"><a href="https://www.medrxiv.org/content/10.64898/2026.09.16.26363199v1.full.pdf">PDF</a><a href="https://doi.org/10.64898/2026.09.16.26363199">论文页面</a></div>
</article>
</div>
