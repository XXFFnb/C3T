# Native synthesis：固定可行性设计

本次只有C0处的TRAIN内机制诊断。FM/FI停止；不改FI、不改D-CGFS源码、不提供正式训练入口、不宣称创新或性能改善。助手仅阅读、编辑及人工核对，未执行程序。历史重合性审查见同目录HISTORICAL_OVERLAP_AUDIT.md；在已审查材料中未发现四项条件同时成立的可信等价实验。

## 固定对象与三组

严格使用clean StageA seed0 epoch100、7400步、完整450-tensor state，SHA及来源写入FEASIBILITY_PROTOCOL.json。使用原112×32 native表示及3584→200线性头。运行时核对历史源文件SHA，拒绝缺失/额外权重和其他checkpoint。历史F0只作为后续公平协议合同，当前不加载F0权重。

每类从原TRAIN按固定私有随机流抽4张不同物理图像，循环配对i→j；200类共800对，不根据margin、正确性或概念GT挑donor。每类另取4+4张作两个锚点面板，总1600张。源图、两个面板之间按图片内容SHA隔离。各类剩余TRAIN物理图像作为距离参考，至少2张；不满足直接停止。所有这些图像均已被StageA训练过。

固定alpha=.25、K=10、seed0；无需也不能通过命令行搜索。
- A：r为i的最强非真类；d=(W_y−W_r)·(z_j,k−z_i,k)。只取d>0的Top-min(10,正项数)，并列按概念索引。未选槽严格保留i。
- B0..B4：相同800对、相同alpha，每图随机选择与A实际相同数量的槽；从全部112槽无放回取样。五次固定随机mask，不限定正d。
- C：相同800对、alpha，完整112槽插值；标签同为真实TRAIN类别。它匹配候选数量及源图，但改变槽数和位移尺度更多，不能当作与A完全相同的特征预算。

A/C只有一组；不把它们复制五遍当成独立重复。A没有正d时原样保留，并计入未生效覆盖，不过滤掉。低置信、错分类候选也保留用于诊断，避免通过筛除坏结果改写预算。候选不接受概念GT。

实际计算：
~~~text
TRAIN image --CenterCrop299/原Normalize--> 冻结ResNet34的1000维输出
  --> 112个原context生成器 --> positive/negative contexts
  --> 原共享probability生成器+sigmoid --> native p
  --> 原compute_concept_embedding --> z[112,32]
同类i/j的z --固定mask插值--> z_syn
  --> 原predict_task_from_concept_embedding / c2y_model -->200类logits
~~~

首次真实图像批次与原_forward(train=False)比较p、z、logits及逐图argmax。分类计算不使用spatial prediction。诊断缓存只由当前C0和合法TRAIN重新提取，不读取任何旧合成/特征缓存。

## 报告中必须区分的量

候选报告同时输出：真类相对重新取max的全部非真类margin；相对固定原r的margin；全部199个其他类别的逐项margin变化；真类预测保持、纠错与新增错误；同类残余真实表示的最近距离、质心距离及真实参考分位数；200类覆盖与按TRAIN内margin三分位划分的难度覆盖。距离只是几何诊断，不能证明候选属于真实图像流形。类内真实图片标签相同也不能保证混合后的联合语义正确。

固定r的变化严格等于alpha·sum_D d，因为head线性。这是构造恒等式，不是独立的有效性证据，也不用于筛查门槛。模型仍预测真类只能说明当前分类器接受候选，不能冒充独立语义真值。

梯度目标是真实锚点m_a=logit_y−logit_r，不使用已饱和的真实TRAIN CE衡量价值。
1. **逐候选、逐来源类冲突只测head**：g_s=∇CE_s，dot=∇CE_s·∇m_a；−dot预测梯度下降的margin方向。线性头使用含bias的精确收缩：
   dot=(q_s[y_a]−1[y_s=y_a]−q_s[r_a]+1[y_s=r_a])·(z_s·z_a+1)。
   保存800×1600原始dot、梯度范数、cos(−g_s,∇m_a)、正负分布及200×200源类→锚点类矩阵。
2. **完整F0可训练范围的合并方向**：每臂800个CE等权平均，使用autograd.grad真实连接i/j的context、probability和head；只缓存冻结骨干输出。mask/r/配对固定，不对离散选择求导。计算该平均CE负梯度对1600个真实锚点logits的方向导数，分离head与上游贡献。此处不是200×200完整上游冲突矩阵；合并可能抵消个别来源类的冲突。
3. 方向导数按已核实的Linear→LeakyReLU→共享Linear→sigmoid→embedding→Linear结构逐边链式计算；每臂两个固定锚点与autograd内积核对，全部锚点的head分量与独立fp64收缩核对。还核对原logits与缓存一致。运行时核对失败即停止，不静默回退为head结果。

全部梯度分析不构造optimizer、不填充参数.grad、不做更新。末尾逐tensor核对完整模型及BN与C0一致。原始量为每单位假想SGD步长的logit变化；单位梯度结果只用于比较尺度。**这不是Adam、完整F0混合目标或真实更新后的预测，也不是准确率/百分点。**

## 固定筛查，绝不自动训练

FEASIBILITY_PROTOCOL.json在运行前固定门槛：A全部200类存在实际变化；候选真类预测保持≥95%且不低于五组B平均，每类至少3/4；实际native各参数组及单候选head梯度非微小；两个面板上完整native平均margin方向均正；A−平均B的完整native原始导数及head方向cosine的按类bootstrap95%下界均正，且平均值逐一胜过五个B。

数值可分辨规则也在运行前固定：取所有臂的autograd核对误差及head收缩核对误差的最大值，乘安全因子10，并与1e−10取较大值作为native分辨率下限。native正向均值须超过该下限；A−B均值及A−平均B区间下界须超过两倍下限。核对误差只是探针观测，不是全局误差上界。差异微小时按保守筛查停止，不能凭严格大于0启动新训练。

保护门槛分别检查每个锚点类别：完整native合并单位梯度的类均值，以及排除同源类别后、其余199个来源类的head单位梯度均值，不低于−1e−6。全部源类矩阵仍保留，不能用合并均值掩盖局部损害。这些是预注册的保守工程筛查值，不是领域公认的显著性标准。

任一失败输出NO_GO_CURRENT_FIXED_CANDIDATES，不调整alpha/K/seed或搜索。全部通过也仅为REVIEW_ONLY_NO_TRAINING_AUTHORIZED，需先独立审阅标签、全部类别、距离及冲突，不提供自动GO。按类bootstrap为共享模型和源图条件下的描述性区间，不是独立模型重复或VAL泛化。

## F0合同与边界

当前只使用F0的原模型、native参数范围、数值设置及确定性主视图提取；没有训练，因此不伪称已执行两视图F0目标。未来若另获授权，公平比较须从同一C0各自开始，原F0任务CE、合法TRAIN-L主视图无权BCE(.1)、同两视图TeacherKL(.05,T=1)、骨干/BN冻结、两组Adam LR、20轮75步/轮共1500步不变，并有同预算随机合成臂；不得继续历史F0后与未继续F0比较。本次不实现该阶段，不加载图片级GT，不更改监督定义。

程序沿用F0认证TRAIN loader：只有原始L_membership的600张类级GT被提取，其余为NaN，认证后立即丢弃全部概念target，绝不用于本次候选或分析。TRAIN pickle整文件反序列化不可避免；image_reference元数据只用于TRAIN图片SHA，不访问其中其他划分的图片或标签。VAL/TEST、原始图片级属性文件、旧五对与clean五对均不读取。原数据存在已记录的同内容TRAIN3340/VAL3310限制；本次不打开VAL，也不宣称未见泛化。

人工核对范围：imports包含csv；BCE/TeacherKL不会被本入口调用；唯一CE为只求导的合成CE；梯度依赖覆盖i和j原生模块；所有写入限制在新run目录；历史代码和实验不改。未运行语法检查、模型或自检，运行状态以用户实际回执为准。
