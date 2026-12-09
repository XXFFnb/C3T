# D-CGFS 科研根因取证：假设与真实计算链

审计日期：2026-11-04。项目根目录：`/home/ubuntu/PycharmProjects/SSCBM-D-CGFS`。本轮仅通过 PyCharm IDE 读取、检索与编写 Markdown；未执行 shell、Python、模型、实验或自动检查，未修改原代码。数值均摘自已有文本记录，未加载二进制重新计算。

**首要判断：当前实现没有建立“判别概念空间搬运 → 目标一致的 native 表示 → 全类别真实图像收益”的有效证据链。** 原始 detached 合成 CE 对空间融合不敏感，只通过带 Base 概率的混合 contexts 更新分类 head；接通在线梯度之后，历史匹配实验仍未出现稳定独立收益。【源码确认】【既有实验支持】这不等于所有候选都语义错误，也不等于所有特征合成都不可能成立。

本文中的“原始路径”专指历史主配置 `old_spatial + detached + task_concept_source=base`，不把所有后来添加的分支混为一个算法。源码当前可能含修复分支，是否使用由运行配置决定。

## 1. 论文原文能否核实

通过 IDE 读取以下文件均失败：`paper/D-CGFS_AAAI2027_中文版.docx`、`baseline/original_idea.docx` 返回“Could not get document”；DOCX 的 `!/word/document.xml` 路径也无法打开。`clean_baseline/reference/sscbm_iccv2025.pdf` 同样不能作为可读文本取得。**无法准确提取论文原文，以下不得当作论文逐字陈述。**【证据不足】

可读的二级材料是 `paper_tables/paper_draft_materials.md`；其 L1–3 自称“用于生成初稿的材料总表”，不是论文正文。六项请求的取证状态如下：

| 项目 | 论文原文 | 可核对的初稿材料代理陈述及证据 |
| --- | --- | --- |
| Problem Definition | 无法提取 | L49–73：改善半监督概念模型的弱势/困难/不均衡类；由“解释”转为“增强”。实际任务定义另见模型与数据报告。 |
| Motivation | 无法提取 | L79–107：样本或概念证据不足、相似类混淆、定位不稳；用 D 引导目标证据注入 Base。 |
| Core Assumptions | 无法提取 | 材料没有独立证明这些前提；本审计将 L70–72、L100–107 的逻辑重建为 H1–H6，明确属于审计重建。 |
| Methodology | 无法提取 | L17–30 固定 old_spatial/base-probability 配置；L126–128 用 VAL 发现弱类；Step1/2/3 源码可直接核实。 |
| Claimed Contributions | 无法提取 | L324–338 声称扩展弱类特征覆盖、区别于重采样/随机混合、更贴近 SSCBM 决策；其中最后一项与实际依赖图不一致。 |
| Claimed Improvements | 无法提取 | L447–465 及 `paper_tables/reweight_dcgfs_seed_summary.csv:L2–9`：旧五 seed CUB D=69.7894±.8501、reweight=69.5961±.5316；AwA2 D=90.4688±.2668、reweight=89.8795±.3396；PBC 基本饱和；7pt Overall 上升但 Macro/Balanced/Worst 下降。只能称历史表中所记录的结果。 |

二级材料的单次表 `paper_tables/multi_dataset_results.csv:L2–9` 还记录 CUB 57.80→65.65、7pt 61.27→66.84。它与上述五 seed 强基线表、Phase1 protocol_fixed 表、clean VAL 表均不是同一个比较。不能把任何一组当作已经核验的“论文最终主张”。【既有实验支持】【证据不足】

## 2. H1–H6：独立命题及证据强度

| 假设 | 理论与代码是否对应 | 直接支持 | 反证/限制 | 裁定 |
| --- | --- | --- | --- | --- |
| H1：Target 错误主要由判别概念不足引起 | 可能成立，但低准确率不识别错误原因；选择器并未要求错误图像在 D 上预测错误。 | RC1 固定21张旧 VAL Target：native 0%，positive-D GT oracle 66.67%，signed-D 85.71%，all-GT 95.24%；说明某些概率修正有因果敏感性。 | 使用 GT 的诊断不是可学习性证明，且这21图本就是 VAL 选弱类的图；RC21/RC3 的 TRAIN 拟合和 VAL 分离。 | **部分支持“有可干预概念瓶颈”，不足以支持“主要原因已经定位且可由当前合成修复”。**【源码确认】【既有实验支持】【证据不足】 |
| H2：所选 Base 提供可迁移的有用信息 | 代码把 Base 用作非 D 的 context/概率/空间脚手架；D contexts 实际来自 Target。不是 Base 向 Target 提供新的正判别 GT。 | 联合相似度定义了候选关系。 | Base 不按样本频数或 donor 价值选；Random-pair 没有稳定更差；clean C0 报告组 T→B=0。 | donor 的独立价值**未获支持**，不能把相似当作迁移有效。【源码确认】【既有实验支持】【证据不足】 |
| H3：正 gap Top10 就是当前错误的关键概念 | D 是类均值 GT 差，未使用真实 best rival、逐图可见性或 head 的 signed 贡献。 | Phase2 selected 概念在固定 TEST 图的 pair-margin 干预大于等数量随机；RC1 oracle 同样显示敏感性。 | 正差异遗漏 Target 缺少而 Base 拥有的负证据；Random-D 的实际训练不稳定劣于 selected；改变 p 的敏感性不能等同训练边界收益。 | **固定图像敏感性有支持；最优选择、边界修复与泛化无直接支持。**【源码确认】【既有实验支持】 |
| H4：合成表示有与 Target 标签一致的语义 | native 的非 D contexts 和全部 p 保留 Base；空间 F 合成不进入默认 CE。标签直接指定 Target，没有证明 hybrid 位于 Target 的 native 分布。 | D contexts 确实换成 Target，故不能称 native 表示完全未变。 | 默认 CE 对 F 的不变性有源码和实际 probe 支持；空间 q 的“接近原型”不检验 native z；clean 一阶分析出现 Target 正向/Base 负向。 | **“空间证据搬运足以成为 native Target 证据”的实现前提失败；hybrid 标签冲突是最有依据的机制推测，尚非逐样本语义真值判定。**【源码确认】【既有实验支持】【合理推测】 |
| H5：合成监督改善真实 native 判别且不严重损害其他类 | 原始 CE 只能更新 head；BCE/proto 没有 model 参数祖先；online 修复恢复更多梯度。 | clean 候选对同类 TRAIN margin 的局部方向全部有利。 | Phase1 对 Fine-tune 无稳定优势；Phase3A 接通仍无稳定收益；最终跨 TRAIN 面板净增益门槛、目标覆盖、非目标保护均失败。 | **当前配方的收益与保护主张未成立，应停止。**不是对所有优化器/全部合成空间的数学否定。【源码确认】【既有实验支持】 |
| H6：在半监督/类别不平衡中有独立收益 | 当前 CUB 的 task labels 完整，稀缺的是概念；原主配置不是 IR10 的类别长尾重采样。 | 支持“概念标注稀缺任务”这一实验环境。 | 无合法 clean 多 StageA seed、无已核实主实验 IR 干预、旧权限/VAL 派生问题；F0 改善不含合成。 | **原宽泛问题定义没有被当前证据覆盖。**【源码确认】【既有实验支持】【证据不足】 |

RC1 原始数值：`diagnostic_results/rc1_cub_seed0/oracle_summary.csv:L141,147,153,159`。Phase2/3、RC 与 clean 数值的逐项证据见同目录证据矩阵。

**最早缺证的是 H1 的错误归因；最早可凭依赖图否定的是 H4 中“空间融合就是 native 分类证据搬运”的实现前提。**不能把这两件事混成“已证明概念不足不是问题”。【源码确认】【证据不足】

### Target–Base/D 的九个问题逐项落地

| 问题 | 直接回答与证据 |
| --- | --- |
| Target按什么选 | `find_weak_classes.py:select_target_base_pairs:L257–260`：VAL support至少MIN_CLASS_SAMPLES后，按class_acc升序取弱类；不是按TRAIN频数选尾类。 |
| Base是头部类还是最混淆类 | 同函数L268–286：conf_score、visual cosine、concept cosine加权；没有头类条件，也不保证argmax confusion就是最终Base。 |
| 历史Base是否实际主竞争者 | seed0原CSV L2–6的score_conf依次.375/.25/.5/.4/.5，没有证明它们在每个错误图上是最强非真类；缺逐图rival一致率，不能补造。clean C0的当前报告pair甚至T→B=0，见NR metrics.csv:L2。 |
| 为什么仅正gap Top10 | `_select_discriminative_concepts:L130–142` 的明示设计是取Target更强证据并排除Base更强槽；没有从真实错误或head梯度推出该限制。 |
| 是否忽略负证据 | `np.where(concept_gap>0)` 确定排除了负gap；RC1 signed-D oracle强于positive-D表明固定旧图上负证据还有额外作用，不能等同双侧训练必然有效。 |
| 每图所选概念是否可见 | Step1 `process_images:L330–345` 只用预测heatmap定位，没有逐图visibility GT筛选；类级GT和热图响应都不是可见性证明。 |
| 同一D能否代表全部目标图 | 同pair的所有图使用同一类级D，源码未按当前错误/rival调整；代表性未被直接验证。 |
| clean仍用旧pairs会怎样 | 不同checkpoint的错误结构可变化，直接搬旧pair/D会机制错位；但最终clean分析没有这样做，`synthesis_gradient_final/protocol.json:L13–24` 重新限定TRAIN-only pairs与L-only D。不能把一种风险写成该轮已发生的混用。 |
| 哪些VAL信息进入训练 | `collect_baseline_statistics:L207–234` 的y/correctness/confusion、visual features、GT概念均值，经pair/D/proto进入Step1/2/3。TRAIN源图只约束图片来源，不消除派生语义来源。 |

补充：这五对保存的D大小为10/3/1/3/8（原CSV L2–6），对应正gap均为1；不能把“Top10”写成每pair都有10个概念，也不能把相同二值gap的排序解释成错误重要性的精细排序。【源码确认】【既有实验支持】

VAL用于开发选择本身不自动等于所有场景下都禁止；问题是这些记录不能再宣称严格TRAIN-only机制或独立VAL确认。即使类级GT原型可能与TRAIN-L数值一致，本轮也没有重算这种等价性来替它改变来源权限。【源码确认】【证据不足】

## 3. 图 A：真实图像到 native task logits

术语区别：SSCBM预训练/clean StageA是参数学习；D-CGFS的`step1_generate_mapping.py`是随后生成源图与mask映射，Step2离线合成，Step3混合微调。不能因为都被称作“Stage1”而把映射阶段误写成再次训练backbone。

CUB 实际尺寸：200类、112概念、embedding32；backbone 为 ResNet34，其完整 ImageNet fc 输出1000维，而不是把“ResNet50 KNN 编码器”当成分类 backbone。依据 `dataset_specs.py:build_sscbm:L124–134`、`concept_consistent_reweight/native.py:restore_clean:L24–37`。

```mermaid
flowchart TD
    X["真实 x [B,3,299,299]"] --> R["共享 ResNet34 完整网络 -> h [B,1000]"]
    R --> E["112个 context Linear1000→64 + LeakyReLU"]
    E --> EP["e+、e- 各 [B,112,32]"]
    E --> P["共享 Linear64→1 + sigmoid -> native p [B,112]"]
    P --> PI["训练期可选GT干预 p*；普通推理 p*=p"]
    EP --> Z["z_k = p*_k e+_k + (1-p*_k)e-_k"]
    PI --> Z
    Z --> V["flatten z [B,3584]"]
    V --> Y["原 c2y Linear3584→200 -> native logits"]
    X --> RS["同一 ResNet34 conv/layer1–4 -> [B,512,H,W]"]
    RS --> FC["空间 fc Linear512→32 -> F [B,H,W,32]"]
    FC --> Q["q = sigmoid(AvgPool(F · z^T)) [B,112]"]
    Z --> Q
    Y --> CE["task CE，全TRAIN类别标签"]
    P --> BL["native BCE，仅合法L"]
    Q --> BU["空间 BCE-U，合法L邻居pseudo"]
```

| 节点 | 输入、监督来源 | 梯度/更新 | 测试 native 推理作用 | 源码证据 |
| --- | --- | --- | --- | --- |
| h | 当前真实图像；无 GT 概念 | StageA 全可训练；Stage3 backbone 参数冻结 | 是 | `models/sscbm.py:SSCBM._forward:L253–269` |
| e+/e− | h；每个概念独立64维 context，再各取32维 | StageA/真实 Stage3 CE/F0 均可达 context 参数 | 是，不能仅看 p | `SSCBM.__init__:L75–115` |
| p | context；共享概率生成器 | native BCE 和 task CE 可更新 p/context；F0 保留 | 是 | `SSCBM._forward:L259–268` |
| p* | 训练概念干预；legacy 对 U 无权限掩码；clean 仅 L | 干预槽的 task 概率梯度被替换，但 context 仍可达 | 普通推理不输入概念GT | `SSCBM._after_interventions:L166–182`；`clean_baseline/sscbm.py:CleanSSCBM._forward:L59–77` |
| z、flatten、head | p*、同一图像的 e+/e− | head/context/prob；backbone 按阶段冻结 | 最终决策的直接祖先 | `SSCBM.compute_concept_embedding:L201–204`；`predict_task_from_concept_embedding:L213–214` |
| F | 共享卷积与额外空间 fc | StageA U loss 可更新共享 backbone、空间 fc | F 不在 native logits 依赖链；代码仍可额外计算 | `SSCBM.unlabeled_image_encoder:L141–154` |
| q | F 与 z 点积，再平均池化、sigmoid；不是 native p | U BCE 可通过 F、z 更新共享与 native 参数 | 不进入普通 native head | `SSCBM.predict_concepts_from_feature_embedding:L227–235`；`_forward:L307–315` |

**空间支路不是彻底与主模型断开。** StageA 的 q-loss 经 z 进入 contexts/p，经 F 进入共享卷积；但这是一条辅助监督连接，不能推出“任意改变 F 都会在一次前向中改变 y”。【源码确认】

关键原代码：

```python
# models/sscbm.py, SSCBM.compute_concept_embedding, L201–204
pos_embeddings * concept_probs.unsqueeze(-1) + neg_embeddings * (1-concept_probs.unsqueeze(-1))
# SSCBM.predict_task_from_concept_embedding, L213–214
c_pred = c_embedding.view((-1, self.emb_size * self.n_concepts))
return c_pred, self.c2y_model(c_pred)
# SSCBM._forward, L307,312–315
c_pred, y = self.predict_task_from_concept_embedding(c_embedding)
image_feature = self.unlabeled_image_encoder(x)
c_pred_unlabeled = self.predict_concepts_from_feature_embedding(image_feature, c_embedding)
```

## 4. 图 B：原始 Target/Base 合成与 Stage3 更新

```mermaid
flowchart TD
    SEL["旧VAL选 Target/Base、GT概念原型与正差异D"] --> M["Step1: TRAIN源图heatmap -> D masks"]
    XT["Target x_t"] --> T["冻结Stage1模型 -> F_t, e_t+, e_t-, p_t"]
    XB["Base x_b"] --> B["同一模型 -> F_b, e_b+, e_b-, p_b"]
    M --> FS["空间局部融合 F_s"]
    T --> FS
    B --> FS
    T --> EM["e_s± = D e_t± + (1-D)e_b±"]
    B --> EM
    EM --> ZS["z_s = p_b e_s+ + (1-p_b)e_s-"]
    B --> ZS
    ZS --> QS["q_s = sigmoid AvgPool(F_s z_s^T)"]
    FS --> QS
    QS --> FILTER["旧quality/prototype过滤；标量分数"]
    ZS --> HY["c2y(flatten z_s)"]
    FILTER --> CACHE["无梯度离线cache；特征/contexts/p_b/原型保存CPU"]
    EM --> CACHE
    FS --> CACHE
    B --> CACHE
    CACHE --> CZ["Stage3 重建常量 z_s"]
    CZ --> HEAD["当前可训练 c2y head"]
    HEAD --> CES["合成 CE，标签直接指定 Target"]
    CES --> UP["只更新 head weight/bias"]
    CACHE --> CQ["常量 F_s,z_s -> 常量 q_s"]
    CQ --> BCE["masked BCE / prototype MSE：有数值，无模型参数梯度"]
    XR["真实 TRAIN x"] --> REAL["当前 native 路径 -> real CE + Teacher/Base KL"]
    REAL --> CTX["真实分支可更新 contexts、prob、head；BN缓冲亦可能更新"]
```

| 节点 | 实际张量/来源 | GT概念权限 | autograd 与参数更新 | 最终测试作用 |
| --- | --- | --- | --- | --- |
| Pair/D/proto | 旧 VAL 类别准确率、混淆、视觉均值、GT概念均值 | 旧机制使用 VAL GT，不是合法 TRAIN-L-only | numpy/CSV 常量，不回传 | 不作为 native 输入，但影响训练机制 |
| mask | 每张源图的 D heatmap，经阈值化 | 通过 D/proto 间接继承 VAL 信息；无逐图可见性GT校验 | `process_images` no_grad | 不用于 native 推理 |
| F_t/F_b | 两张真实源图的空间 projection 特征 | 模型预测，不是GT属性 | `run_synthesis` no_grad | 作为辅助合成，不直接进入默认 task head |
| e_s± | [B,112,32]，D 从 Target，其余 Base | D 来自选择器 | 离线保存后常量；不是当前 context 网络输出 | 改变了 head 输入的 D 槽，但不证明语义一致 |
| p_b | [B,112]，所有槽都来自 Base 概率 | 模型预测 | 离线常量 | 与 e_s± 组合为真正合成 head 输入 |
| F_s | [B,H,W,32]，masked spatial fusion | gate/prototype 引导 | 离线常量；locator/fuser 无可学习参数 | 默认 CE 对其不敏感；会影响 q 与过滤 |
| q_s | [B,112]，空间与 mixed z 的池化响应 | BCE target / prototype 来自类别先验 | 输入都是常量，池化/sigmoid 本身不提供参数祖先 | 不直接用于 base-source 的 task logits |
| synthetic CE | [B,200] logits 与 Target class id | Target 类别标签取自合成规则 | 仅当前 head 两个 tensor 收到梯度 | head 的变化影响所有真实类别 |
| real Stage3 | 当前真实 x→native logits | task labels 全可用；此路径 `model(imgs_o)` 没有概念GT干预 | context/prob/head；不是整个 Stage3 只有 head 更新 | 是 |
| Teacher/Base KL | 真实原图冻结 Teacher vs student | 无新增GT概念 | student native 参数 | 保护约束不保证其他类不受损 |

源码定位与关键片段：

- `find_weak_classes.py:collect_baseline_statistics:L203–228`：`concept_labels = data_tuple[2]`，`concept_sum[label] += concept_labels[i]...`；`select_target_base_pairs:L257–281` 按 VAL acc 排序及联合分数。
- `step1_generate_mapping.py:process_images:L284–345`：`@torch.no_grad()`；`heatmaps_np[discriminative_concepts]` 后生成 mask。
- `step2_synthesize_data.py:run_synthesis:L955–956,L1171–1184`：no_grad；`mix_discriminative_embeddings(b_pos_emb,t_pos_emb,concept_mask)`，negative 同样替换。
- `models/dcgfs_modules.py:mix_discriminative_embeddings:L118–121`：`base_embeddings*(1-mask)+target_embeddings*mask`。D 的 contexts 搬运确实发生；不能说 native z 完全没变。
- `step2_synthesize_data.py:run_synthesis.evaluate_fused_features:L1192–1234`：q_s 用 F_s；task source 另行选择；q/proto 的 cosine quality 与 native z 不是同一空间。
- `step2_synthesize_data.py:save_synthetic_sample:L656,L693–703`：`feature/pos_embedding/neg_embedding/concept_probs_base/label/target_concept_proto` 均保存为 CPU payload。变量名 b_pos_emb 不能单独证明其仍是原 Base；调用前已经构造 mixed embeddings。
- `step3_balance_training.py:predict_synthetic_with_task_concepts:L683–724`：base 分支直接 `task_concept_probs=concept_probs_base_s`；`synthetic_embedding=...(...task_concept_probs)` 后调用 native head。
- `models/sscbm.py:predict_from_features:L472–486`：q 使用 image_feature；`task_concept_probs is None` 则 task_embedding=c_embedding；默认 y 没有 F_s 祖先。
- `step3_balance_training.py:hybrid_balance_train:L728,L802–807,L853,L923,L957–983,L1094–1107`：backbone requires_grad=False；Adam 只收未冻结参数；随后 model.train；真实 CE/KL 与 synthetic CE/BCE/MSE。
- 原始路径实际 autograd：`diagnostic_results/phase2_cub/gradient_path_audit_seed0.csv:L3–5`，synthetic CE 只有 head，concept/proto requires_grad=False；五 seed 汇总在 reference/PHASE2_MECHANISM_DIAGNOSTICS.md:L18–28。诊断把真实分支 backbone 暂时设可导得到的 norm，不能误写成 Stage3 实际未冻结 backbone。
- clean 实际 probe：`synthesis_gradient_final/runs/seed0_cuda_init_repair/analysis/gradient_scope.csv:L2–6`，每对230个 eligible tensor，connected=2、upstream=0、spatial_CE_invariance=True。

## 5. 语义与分类机制在哪里错位

**概念概率不是分类的全部特征。** 对线性 head，真实类别 y 与竞争类 r 的 margin 可以从现有结构写成：

`m_y,r = Σ_k (W_y,k-W_r,k)·[e-_k + p_k(e+_k-e-_k)] + b_y-b_r`。

因此 `∂m/∂p_k = (W_y,k-W_r,k)·(e+_k-e-_k)`，它依赖当前图像的 contexts 和竞争类别。类级 GT 的 `prototype_target-prototype_base > 0` 并不能保证当前 margin 对该槽的导数为正，更不能保证重组 contexts 后仍成立。此为源码结构的代数推论，不是新实验结果。【源码确认】

**为何使用 p_b + mixed contexts？** 初稿 L70–72、L113–120 和 Step2 L1181–1184 表达的是保留 Base 非判别结构、移入 Target 的 D 证据。代码可以确认该设计，但没有记录证明“保留全部 p_b 是足够的语义保护条件”。若某 D 槽 p_b 很小，混入的是以 Target negative context 为主的向量，而不是自动注入 Target positive activation。是否在每个候选上发生以及发生比例，尚无证据。【源码确认】【合理推测】【证据不足】

**空间 gate 不是适应错误的学习器。** `ConceptGatedFuser.forward:L95–113` 用平均正 GT gap→sigmoid→[.5,.95] gate，并对局部通道向量 L2 normalize。CUB 已保存的正 gap 多为1，故 gate 可高度一致；即使热图和空间范数发生变化，也不意味着 head 收到对应的目标概率改变。空间尺度/位置问题有源码依据；它单独解释最终失败的份额未被隔离。【源码确认】【合理推测】

**D热图还不等于positive概念的部位图。** `models/sscbm.py:SSCBM.plot_heatmap:L515–527` 用的是 `compute_concept_embedding(e+,e-,p)` 后的混合z，与空间F点积；不是单独的positive context热图。若Base在某D槽的p很低，对应热图主要受negative context影响。Step1仍把该槽热图当作Base上的替换区域，因此“Target概念部位与Base同名热图区域可互换”缺少保证。混合热图定义是源码事实；实际哪些图出现这种语义错位、定位误差多大，尚无逐图可见性或部位GT证据。【源码确认】【合理推测】【证据不足】

**Target 有利而 Base 受损的方向为什么合理？** 在线性 head 下，对 Target 标签 t 的合成输入 z_s，CE 梯度为 `g_Wk=(q_k-1[k=t])z_s`。若某真实 Base 的竞争者恰为 t，其 b-vs-t margin 在单步 SGD 下局部变化为 `-η(q_b+1-q_t)(z_s·z_b+1)`。内积为正时，会压低该 Base margin。这个条件性代数解释与 clean 两面板中五个 Base 的负向预测一致；**没有现成证据证明每个 Base anchor 的最强竞争者都等于该 Target，或全部 z 内积都为正，不能升级成逐样本已证实因果链。**【源码确认】【既有实验支持】【合理推测】

## 6. Phase3A 修复了什么，又没有证明什么

`cleanup/20261104/retired_code_and_attempts.zip!/phase3a_synthesis_gradient_repair.py:L48–51` 固定四格：V0 old_spatial/detached，V1 aligned_pool/detached，V2 old_spatial/on_the_fly，V3 aligned_pool/on_the_fly。

`models/dcgfs_modules.py:differentiable_synthetic_forward:L150–202` 从当前 student 两张源图重新取 F、contexts、p；使用 q_s 作为 task_concept_probs，让 CE 真正经融合/空间 projection/context/prob 反传。额外源图 forward 暂时把冻结 backbone 置 eval 并恢复状态；这不自动修复主真实分支 model.train 的 BN 行为。

实际 V3 seed0 initial pair0：synthetic CE 的空间fc/context/prob/head L2 norm 分别129.238/57.522/6.595/52.049；BCE 和 proto 也达 fc/context/prob，head 不属于它们的祖先。来源 `diagnostic_results/phase3a_cub/gradient_path_audit_v3_seed0.csv:L3–5`。所以“BCE/proto 永远不能有梯度”只适用于旧 detached 路径。

五 seed V3−V0 Overall 均值 +.0138 pp、Target −.7094 pp，区间跨0；`go_no_go_paired_effects.csv:L2–8`。Phase3A.1 selected epoch20 分解：context +.905401、预测概率路由 +22.052742、fusion-only −.422138、总 +22.536006（logit margin，**不是准确率pp**），`seed_equal_mechanism_summary.csv:L18`。大幅合成 margin 移动主要来自概率路由；这没有变成稳健真实分类收益。

**已解决的争议**：路径原来确有问题，在线路径确实接通；接通不是成功的充分条件。【源码确认】【既有实验支持】

## 7. 对历史结论的独立纠正

| 历史说法 | 本次核对后的准确范围 |
| --- | --- |
| “空间特征变了，说明分类证据被搬运” | 默认 native logits 无空间输入祖先；不成立。D contexts 另有改变，应分别说。 |
| “梯度断开导致全部失败” | 旧 detached BCE/proto 成立，整个训练仅 head 不成立；Phase3A 也已排除“只需接通即可收益”的说法。 |
| “合成 before/after margin=0，说明 mixed contexts 没作用” | Phase2 `synthetic_feature_geometry:L232–249` 的 before 已使用同一 payload mixed pos/neg 和 p_b；它只比较是否通过 F 计算，零差是该调用结构的结果，不是原 Base native z→mixed z 的反事实。 |
| “selected 比 random 更敏感，所以 D 选择训练有效” | 固定图像 GT 干预、学到新的边界、未见图泛化是三个不同结论；只有第一层有直接支持。 |
| “最终 clean 梯度与随机完全一样” | 两方向确有小幅相对随机排序信号；但幅度、类别覆盖、跨类保护失败。应报告小信号与 NO-GO 同时成立。 |
| “TRAIN准确率99.60就证明所有分支都过拟合” | NR-DCS 的 TRAIN native CE 很小有实际记录；StageA 报告的99.6071%是600-L的**概念**准确率，task99.6667%亦只在600-L。全TRAIN99.60的任务分母不能由该表冒认。 |
| “69→74是新算法提升” | 历史 Step4 使用 TEST，而 C0/F0 使用 VAL；还叠加checkpoint、权限、训练协议和额外20轮差异，不能相减归因。 |

Phase2 geometry 源码已由 IDE 直接读取归档成员：
`cleanup/20261104/retired_code_and_attempts.zip!/phase2_mechanism_diagnostics.py:synthetic_feature_geometry:L224–259`。
最终精确数值、版本与争议处理详见其余三份文件。

## 8. 当前可以与不能归因的边界

- **直接证据最强**：native/空间合成路径不匹配；旧 cached BCE/proto 无有效参数梯度；真实 Stage3 与合成的可更新范围不同；Stage3 参数冻结不等于 BN 冻结；online 修复后的匹配效果仍无稳定独立增益。【源码确认】【既有实验支持】
- **机制推测最有依据**：Base scaffold/概率保留、非 D 语义以及 Target 标签的组合会把优化推向局部类间再分配；clean 结果与之相符，但没有逐候选语义真值、离开模型流形的量化或因果贡献百分比。【合理推测】
- **有支持但不能推广**：GT 概念干预能救部分固定旧错误；F0 能改善一个 clean StageA seed 的开发 VAL；均未证明当前合成可学到相同修复。【既有实验支持】
- **尚无证据**：换普通 CNN/另一 backbone 必定改善；所有数据集均不适合；所有超参数下不可能成功；H1 从理论上为假；F0 已构成独立论文创新。当前停止判断不需要虚构这些结论。【证据不足】

本轮未新增训练方法或待执行实验。当前路线的停止依据是实现因果链与已有匹配证据共同不足，而不是仅以最终准确率不高作理论判决。
