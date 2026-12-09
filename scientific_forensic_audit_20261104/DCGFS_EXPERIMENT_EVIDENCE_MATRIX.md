# D-CGFS 历史实验与公平性证据矩阵

2026-11-04。只读源码、配置、既有JSON/CSV/日志；没有模型加载、运算重分析、实验或自动检查。以下数值保留已有记录的单位：分类指标用%，差用pp；margin和一阶预测用logit，不互相换算。历史汇总未在本轮重新计算。所有路径相对项目根目录。

## 1. 按证据强弱的总览

| 证据层 | 原本想证明 | 实际控制/观察 | 能得到什么 | 不能得到什么 |
| --- | --- | --- | --- | --- |
| 源码依赖链+既有autograd | 合成改变native表示且概念loss可训练 | cached contexts/p/F都是常量；CE仅head；BCE/proto无model祖先 | 旧机制的真实优化范围；空间融合不直接改默认native CE。【源码确认】【既有实验支持】 | 原理上任何CBM合成都失败。 |
| Phase1匹配训练 | D-CGFS优于继续训练/重加权 | 额外预算一致后D对FT没有稳定独立收益 | 不能将旧baseline→微调的全部增益归给D机制。【既有实验支持】 | 某一合成子模块必然是唯一原因。 |
| Phase2/3A/3A.1匹配消融 | D选择、pair、定位、修复有独立价值 | Random-D/pair相近；空间/梯度修复不稳定；概率route解释合成margin的大部分变化 | 当前特殊选择与空间机制没有稳健独立优势。【既有实验支持】 | selected概念完全没有固定图像因果敏感性。 |
| RC1/RC22反事实 | 概念错误与分类错误之间的机制 | GT oracle能救固定图；p/context/head变化可互相抵消；pair margin不是true-best margin | “概念完全无关”不成立；“改概念就泛化”也未成立。【既有实验支持】 | 把混合反事实truth-match当真实模型精度。 |
| clean C0/F0/NR/NACR/CW | 权限合法条件下的独立收益 | F0改善，后续附加机制没有清晰超越匹配控制 | 应保留F0训练基线，拒绝替新机制记功。【既有实验支持】 | 一seed开发VAL等于独立多seed、独立TEST。 |
| 最终clean梯度 | 原合成CE方向能否帮助真实判别 | 同类正向、Base损害、跨面板净收益及覆盖不足 | 当前原合成梯度路线NO-GO。【既有实验支持】 | 真实更新一定损害、VAL泛化一定失败、完整旧quality池结果相同。 |

## 2. 版本对照：这些实验不能跨表直接相减

| 版本 | checkpoint / 初始化证据 | 数据、预处理、预算 | 更新/冻结、loss、BN | 选择依据、指标与可比性 |
| --- | --- | --- | --- | --- |
| legacy SSCBM单次主表 | 历史 `checkpoints/CUB-200-2011_22-56/SemiSupervisedConceptEmbeddingModel.pt`；`paper_draft_materials.md:L383–390`，实际epoch/完整clean权限认证尚无证据 | 原class_attr_data_10；旧合成可用legacy预处理；Stage1 YAML max_epochs100是配置，不证明此权重实际终止epoch | 原模型训练有U概念GT干预、KNN local/global错误及额外/K；未认证clean | VAL派生pairs；旧Step4 TEST。57.80→65.65只属于该历史单次表，不能对比clean VAL。 |
| Phase1 protocol_fixed SSCBM / FT | seed0 parent `checkpoints/CUB-200-2011_seed0/SemiSupervisedConceptEmbeddingModel.pt`；历史SHA `0519b80f38c32aa013475a49c6606cebc62cd3244b4fca5a0397337c827744dd`，见evaluation_metadata:L9–10；不是clean C0 | TRAIN源图、CenterCrop299/Normalize(.5,2)合成；真实TRAIN原增强；FT/D均20轮×74步 | 冻结backbone参数；真实CE更新native后层；BN仍train。D另有Teacher/Base KL、合成CE及名义概念loss | 修正源split/预算/度量不等于修复Stage1权重的权限。pairs仍VAL派生；Step4 TEST。仅旧协议内匹配比较。 |
| clean StageA C0 | `clean_baseline/runs/stagea_seed0_numeric_repair/clean_sscbm_seed0_final_epoch100.pt`；epoch100/7400；SHA `84241643d9765c529fff2eacbc64fa124aedb2211db6015f06fb9dedc5398b8c` | 新合法ImageNet初始化；TRAIN4796/VAL1198；原ColorJitter+RandomResizedCrop299+flip；100轮/473600曝光 | 全网络SGD .01/.9/5e-6；CE +1×L BCE +.1×U空间pseudo；L-only .25干预；正确KNN索引/无额外/K；BNtrain | TRAIN-only NN5 overlap报告pair；固定epoch100；VAL72.3706/Macro71.1962；非官方完整复现精度证明。 |
| clean StageB C1/C2 | `.../stageb_seed0_selected_class_replay/C1/clean_sscbm_seed0_C1_final_epoch20.pt`、C2同名；C0 seed0的续训 | 20×74=1480步；C1每batch64 uniform；C2每batch48 uniform+16十类均衡replay；同原train增强 | 全网络；重新构造SGD lr=.01与scheduler；沿用合法StageA三loss；BNtrain | TRAIN固定pair/D；VAL终点：C1 Overall65.4424/Macro64.0681；C2 70.5342/68.8661；均不是独立StageA seed。 |
| Concept-Faithful F0 | `concept_consistent_reweight/runs/seed0_fp32_audit_repair/F0/model_epoch20.pt`；同clean C0严格450-tensor恢复 | 原TRAIN、合法600-L；CenterCrop299主视图+仅hflip副视图；额外20轮1500步、95920物理/191840视图曝光 | 7892233参数、228tensor：context/prob/head；backbone、空间fc、全部BN冻结eval；CE双视图均值+.05同视图C0 KL(T1)+.1主视图L BCE；Adam native1e-5/head1e-4 | 不选D、不合成、不重加权；固定epoch20、训练后才VAL；73.9566/72.9061。仅可归为额外训练配方整体效果。 |
| 原D-CGFS detached | Phase1等各自legacy parent；seed0 D历史输出SHA `1974eb0474fb66a03225a975749c22e49915724f51ca999e7ffaaa5116018d76`；部分旧权重已清理 | Step2 no_grad保存跨图cache；Step3旧zip可能预算不足，protocol_fixed改cycle匹配real步数 | real CE/native后层；synth CE只有head；BCE/proto无有效梯度；参数冻结但BN更新 | VAL pair/D/proto导向；不能拿源TRAIN声明全机制TRAIN-only；test内部比较不等于clean多seed。 |
| Phase3A V1/V2/V3 | 同各seed旧parent及相同源行，独立输出 | V1仅aligned_pool；V2仅online；V3两者；20×74/1480；源身份与数量匹配 | online CE/BCE/proto可达空间fc/context/prob；backbone冻结；额外源forward临时eval，real分支保留旧BN更新 | 仍旧pair/D及旧模型协议；仅解释修复的局部独立效应，非clean结果。 |

训练范围的源码依据：

- `models/sscbm.py:SSCBM._run_step:L341–375`；`clean_baseline/sscbm.py:CleanSSCBM._run_step:L79–105`。
- `step3_balance_training.py:hybrid_balance_train:L802–807,L853,L923,L944–966`；关键片段 `zip(train_loader_orig,train_loader_syn)`（legacy）对比 `cycle(train_loader_syn)`（protocol_fixed）。
- `clean_baseline/stagea_seed0.py:fresh_model:L173–184`、`train_stage_a:L529,L542–584`：全参数、100轮、7400步、BN、scheduler.step(last_loss)。
- `clean_baseline/stageb_seed0.py:optimizers:L84–90`：新SGD .01；`stageb_sampling.py:build_schedule:L22–40`：48+16与曝光；`.../final_metrics.csv:L2–4`：C0/C1/C2终点。
- `concept_consistent_reweight/native.py:configure_student:L42–59,base_objective:L97–124`；`protocol.json:L21–55`；实际预算 `runs/seed0_fp32_audit_repair/matched_training_budgets.json:L5–14`。

这里的“clean”表示已经修复并记录权限/实现/来源的项目基线，不表示VAL从未用于开发或不存在内容重复。历史SHA只是已存在的记录，本轮没有重新计算文件哈希。

## 3. 逐一复核失败实验

### E1. Phase1：协议修复后为何没超过 Fine-tune

- 原问题：收益是否只是更多真实样本训练、不同预算、混用源split或评估口径造成。
- 控制：`data/D-CGFS_Auxiliary_phase1_protocol_fixed_seed0/step1_protocol_config.json:L4–29` 记录TRAIN源图、eval CenterCrop299、同Normalize；`checkpoints/phase1_protocol_fixed/cub_seed0_dcgfs.pt.step3_protocol_config.json:L4–17` 固定20轮与同parent；`*.training_budget.csv:L2–3` 每轮74步、4736 real、1184synthetic。
- 观察：历史五seed D−FT Overall−.04pp、Target−3.38pp、Base+4.88pp、T→B+2.87pp，现有汇总载于 `synthesis_gradient_final/reference/PHASE2_MECHANISM_DIAGNOSTICS.md:L12`。这是**二级汇总引用，本轮没有重算均值**。primary每seed表仍在 `final_evaluation_results/phase1_cub_protocol_fixed_seed{0..4}_{dcgfs,sscbm_finetune}/model_summary.csv`；seed0 D表L2–3分别记录parent TEST69.1923与D69.3303，另含同pair hash。
- 机制解释：D真正增加的梯度主要是缓存合成head CE；真实分支额外训练本身即可改善。概念/proto标量不能产生所叙述的概念修复。**匹配后无独立优势是事实，把全部差异单独归于某一项仍不成立。**【源码确认】【既有实验支持】【合理推测】
- 限制：Phase1 protocol_fixed没有把其legacy Stage1变成clean；这些分数来自TEST入口，不能与后来的VAL72–74比较。

### E2. Phase2：Random-D、Random-pair为什么相近

- 控制：`diagnostic_results/phase2_cub/matched_control_commands.sh` 固定同seed parent/pair、每pair合成行数、20轮/1480步，比较Full、Random-D、Random-pair、Generic、No-localization。
- 已有五seed均值Full约69.74%、Random-D69.75%、Random-pair69.91%、Generic69.82%；同历史控制被 `diagnostic_results/phase3a_cub/phase2_control_reference_metrics.csv` 保留逐seed指标。数值属于旧协议、非clean；不据此声称严格等效。
- 直接梯度证据：`gradient_path_audit_seed0.csv:L3–5`，synthetic CE head norm=.008889，context/prob/backbone=0；BCE=4.37016但requires_grad=False；prototype=.173829且无图。五seed同方向汇总见 reference报告L18–28。
- 因果解释：默认head输入不使用空间F，使“空间定位更精确”无法按声称直接改变CE；多数上下文/概率仍是Base，不保证所选D比随机产生更合适的native增量。**空间分支被旁路是确认；这是否解释全部随机控制结果仍是推测。**【源码确认】【既有实验支持】【合理推测】
- 不应抹掉的正证据：`selector_intervention_seed0.csv`至seed4及reference报告L51–58，固定TEST图selected pair-margin变化11.873，random1.110，25/25 selected更大。该实验只能支持固定图像的GT干预敏感性；它也证明TEST已经被用于方法机制诊断。
- 对geometry报告的纠正：`cleanup/20261104/retired_code_and_attempts.zip!/phase2_mechanism_diagnostics.py:synthetic_feature_geometry:L232–249` 的dist比较在q概率/proto空间；before已使用同一个mixed pos/neg/p_b。故margin delta=0只证空间调用不变，**不证原Base z与mixed z相同**。

### E3. Phase3A/3A.1：梯度修复为何仍没收益

- 四格实现：归档 `phase3a_synthesis_gradient_repair.py:L48–51`；当前 `models/dcgfs_modules.py:differentiable_synthetic_forward:L150–202` 将当前student的F/contexts/p连到q_s，并以q_s建task embedding。不是仅把requires_grad标成True。
- 实测连接：`gradient_path_audit_v3_seed0.csv:L3–5` 的CE/BCE/proto确达fc/context/prob；CE也达head。修复成功这一点得到实际梯度支持。
- 数值：`diagnostic_results/phase3a_cub/go_no_go_paired_effects.csv:L2–8`，V3−V0 Overall+.013807pp，Target−.709423pp，区间均跨0；reference修复报告L70–74记录V1/V2也无稳定总体收益。
- 分解：`diagnostic_results/phase3a1_cub/seed_equal_mechanism_summary.csv:L18`，selected epoch20 context+.905401、概率route+22.052742、fusion−.422138、total+22.536006，单位logit margin。该“巨大合成margin变化”不等于真实类别准确率提升。
- 后续匹配：`paired_control_effects_pp.csv:L2–18` selected−randomD Overall−.024163pp，Target−1.098724pp；selected−randompair Overall+.113911pp，Target−.382344pp；区间跨0。
- 解释：模型能拟合修复后的合成路径，却没有证明这些混合特征形成可迁移的真实native边界。**排除“只有梯度断开一个问题”有直接依据；语义冲突/分布偏移仍需保留推测标记。**【源码确认】【既有实验支持】【合理推测】

### E4. Phase3B/3C：不能因为出现正局部数值就翻案

- `diagnostic_results/phase3b_cub/formal/paired_effects_pp.csv:L6`：B1−B0 Target +2.796767pp，CI[+.663902,+4.929631]，**有应保留的正证据**；但Overall−.148429pp区间跨0，T→B也不稳定。L10–17 B2−B1的这些分类指标全为0；L26–33 B3−B0 Overall−.100104pp、Target+2.347053pp且Target CI跨0。
- `go_no_go.json:L2–24` 固定决策NO-GO，B3 Target仅3/5方向获益，未达到联合门槛。不能说所有子实验都没有任何作用，也不能将其中一个Target结果冒充完整机制通过。
- Phase3C followup `diagnostic_results/phase3c_followup_cub/validation_results.json:L3–5`：NO_GO、winner=null、eligible=[]。例如L18–26的一个固定配置Target+2.989418pp同时Base−1.105006pp、最差seed Base−11.111111pp。
- selector审查 `selector_audit_summary.json:L6–28`：25pair仅2pair改变；22pair正候选池数量恰等K，平均Jaccard=.973333。它说明这轮selector更换的实际干预很弱，**不能据结果宣称任意边界感知选择都已充分验证失败。**
- 根因含义：恢复Target与保护Base存在经验上的冲突；广泛VAL后续探索的“最佳”不是确认性证据。【既有实验支持】因子归因仍受旧协议限制。【证据不足】

### E5. RC1：概念不是完全无用，但oracle不是方法效果

- `diagnostic_results/rc1_cub_seed0/oracle_summary.csv:L141,147,153,159`：旧模型、固定21张VAL Target，native0%，positive-D oracle66.67%，signed-D85.71%，all-GT95.24%。
- 这是同一图像contexts/head固定、用GT改概率的反事实。负判别信息还有作用，不支持“正D已充分解释全部错误”。
- 21张来自所选5个弱类，不是1198张全VAL；GT干预不等于可用推理协议，也不是未见数据上的训练收益。【既有实验支持】
- RC1并没有证明只要增加D BCE就能学到oracle修复，更没有证明跨图合成与同图p干预等价。【证据不足】

### E6. RC2/RC21：concept BCE提高拟合，为何VAL未同步

- 设计代码：归档 `phase_rc2_controlled_pilot.py:L30–36` 为2×2：synthetic vs real-target replay，native-D BCE off/on；`pilot_losses:L535–566` 作用在native p。`L368` 明确source-factor是整条synthetic分支替换，R2/R3同时移除了synthetic-D修复；**不是纯粹只换源图的单因子实验**。
- 结果 `diagnostic_results/rc2_cub_seed0/pilot_results.json:L90–165`：R2→R3 Target3/21→5/21，Base19/36不变，Overall67.1953→66.9449%。存在小样本Target正向，不存在全局改善证明。
- 原始RC21计数 `image_pair_aggregate.csv:L338,350,458,470`：TRAIN target D recall .6576→.7696，TRAIN task均129/129；VAL micro-D recall .376→.400，而image-macro .320635→.282143、pair-macro .341667→.250833。L352/472：Base negative recall .809211→.769737。
- 解释：以concept slots做micro平均可被大D、大类/特定图像主导；同一个“概念改善”在image/pair口径下可反向。native训练拟合是真实发生的，不能把micro提升当均匀修复。【既有实验支持】
- 尚不能排除初始化/有限支持/增强/优化共同作用，不能把结果单独归为“GT概念一定不泛化”。【证据不足】

### E7. RC22：pair-margin为什么不能代表实际分类改善

- `diagnostic_results/rc22_cub_seed0/pair_role_route_aggregate.csv:L122,126,130`：自然R2 Target3/21，pair margin均值+.703018，但true-vs-best均值−3.395809；自然R3为5/21，pair margin+.461627，true-best−3.247160。
- 同表A2（仅D概率从R3移到R2 contexts/head）的混合反事实truth-match6/21、true-best−2.713005；它比自然R3更好只能说明存在抵消/交互，**不能将6/21写成某个可部署模型准确率**。
- 个体Shapley原始行 `factorial_mobius_shapley.csv:L1469`（Chipping_Sparrow_0073_108881，true_best_margin）记录概率、context、head等因子及交互贡献；`full_factorial_responses.csv` 和 `per_concept_actual_competitor_contributions.csv` 保存全部竞争类路径。
- 机制含义：改变p的正作用可被context/head共同变化或竞争者切换抵消；只盯selected Base会漏掉另外198类。**这是反事实分解的支持，不是把训练参数分块干预当独立随机因果实验。**【既有实验支持】

### E8. RC3：双侧概念监督不是“补负概念就解决”

- 归档 `phase_rc3_dual_sided_supervision.py:L28–33,L398–422`：S0 Target-D BCE .1；S1增加Base-D BCE .1；S2 Target-D .2；相同real replay、CE/KL预算。只从合法first3/class抽取15Target+15Base概念GT，见L216。
- `diagnostic_results/rc3_cub_seed0/aggregate_contrasts.csv:L4–7,L125–140`：S0/S1 TRAIN target均129/129；VAL S0→S1 Target5/21→4/21，Base19/36→22/36，T→B7→9；Overall66.9449→67.9466%。所以既非“概念监督一无是处”，也非“Target改善且无代价”。
- 正负概念监督改变了类别间取舍，但没有解决所定义的弱类泛化。单seed21图只能支持该固定pilot的观察，不能作广泛无效性证明。【源码确认】【既有实验支持】

### E9. clean StageA/StageB：统一合法协议后依然有拟合与收益分离

- StageA完整回执：`clean_baseline/runs/stagea_seed0_numeric_repair/delivery_verification.json:L2–21`，100轮7400步、473600曝光、TEST未访问。
- `SSCBM_CLEAN_STAGEA_SEED0_NUMERIC_REPAIR_RESULTS.md:L19–32`：600-L matched task99.6667%，VAL task72.3706%；L native概念99.6071%，VAL概念92.1342%。它支持强训练/验证差距，**99.6071%不能误写全TRAIN task accuracy**。
- StageB `.../final_metrics.csv:L2–4`：C1统一续训65.4424%，C2选类replay70.5342%，均低于C0；C2某些D指标上升同时Base micro .590909→.454545。继续拟合或强调pair并不自动改善全类表现。
- C1/C2 reset SGD .01和BNtrain与F0不同；其下降不能单独归因“重放一定有害”或证明F0每个细节都必要。【源码确认】【既有实验支持】【证据不足】

### E10. NR-DCS：head-only鲁棒训练为何不显著

- `models/dcgfs_native_robust.py:freeze_except_head:L23–30` 只有head weight/bias训练；`native_robust_loss:L78–89` 在固定native z、p、context差上作概率box上界；`fixed_objective:L98–105` H0用CE，HR/HN各.5CE+.5bound，加相同KL。
- 实际 `diagnostic_results/nr_dcs_cub_seed0_v1/logit_perturbation_strength.csv:L2–3`：C0 TRAIN CE .0152626；random/selected upper excess仅.0005143/.0004186，selected平均h亦更小。不是完全零扰动，但平均额外训练信号很小；不能由这些均值宣称所有样本梯度都为零。
- `metrics.csv:L2–5`：C0 Overall72.3706/Macro71.1962；H0 72.7045/71.4775；HR72.6210/71.3468；HN72.6210/71.3903；Target均63.3333。HN没有超过最关键的H0控制。
- 解释：不能改变context/prob/backbone，且已高拟合TRAIN上的鲁棒上界增量有限，限制了该固定pilot；这不证明所有鲁棒训练都无用。【源码确认】【既有实验支持】【合理推测】

### E11. NACR与Concept-Faithful：最大的变化来自哪里

- 原 `nacr/runs/seed0/results_summary.json:L16–45`：F0 Overall71.8698/Macro70.5480；FR71.7863；FN72.1202。仍未清晰超过各自控制。
- 原增强源码可直接读ZIP：`nacr/runs/seed0/NACR_CUB_seed0_fixed_results.zip!/sources/nacr/data.py:make_views:L132–142`，weak随机crop/jitter、strong更强crop/jitter/grayscale/blur；`sources/nacr/native.py:base_objective:L131–145` 概念BCE同时监督weak和strong。
- Concept-Faithful改变为同中心crop+仅flip，且BCE只在主视图合法L；两因素一起变，不能单独归因增强。`concept_consistent_reweight/data.py:make_views:L134–142`、`native.py:base_objective:L112–117` 保存有效F0定义。
- 实际 `nacr_concept_faithful/runs/seed0/results_summary.json:L16–47`：F0 73.9566/Macro72.9061；FR74.0401/73.1815；FN74.0401/73.1422。FN与FR一样正确887/1198且Macro略低，没有判别概念对比项独立增益。
- 对比项原实现 `sources/nacr/native.py:rival_contrast:L112–119` 是选D native embedding与冻结Teacher类原型作温度对比；它不是F0。
- 解释：F0改善说明贴近有效native训练分布的配方有用；“几乎所有提升来自NACR判别概念”不被控制支持；“只改增强造成全部提升”也缺少隔离证据。【源码确认】【既有实验支持】【合理推测】

### E12. CW：选了不同样本，为什么还是F0

- `concept_consistent_reweight/weights.py:build_weight_plan:L18–45` 从600-L建GT类原型，以Teacher true-vs-best margin类内q25与p距离一致性选图，权重1/2；RW逐类同数量随机。
- 既有 `runs/seed0_fp32_audit_repair/weight_mechanism_checks.json:L12–38`：选916图，覆盖200类；CW/RW有1448图权重分配不同，Jaccard=.117073；1500batch均非均匀、彼此不同。**不是权重没生效或随机控制恰好选了相同图。**
- `native.py:base_objective:L103–117` 只对CE按batch均值归一化加权，KL/BCE保持相同；实际预算在matched_training_budgets.json。
- `results_summary.json:L16–47`：F0/RW/CW全886/1198=73.9566%；Macro72.9061/72.8658/72.9208。CW相对F0的极小差异没有全局净正确数收益。
- 支持的结论是这一个固定选择规则无清晰独立收益；不能据此认定全部样本选择永远无价值。【源码确认】【既有实验支持】

### E13. synthesis_gradient_final：强合成梯度为何仍NO-GO

- 这轮测的是**合法clean重新生成、未作旧空间quality过滤的默认base-probability CE等价输入**，不是完整旧缓存，更不是Phase3A online路径。`protocol.json:L23–24` 明确边界；`plan/cost.json:L3–22`：旧clean cache起初不存在，1255候选、168源图、1600anchor、600原型贡献者、optimizer steps0，未生成完整空间/过滤。
- `gradient_scope.csv:L2–6` 每pair230 eligible、只有head2tensor连接；空间CE不变性True。CE梯度median83.9696，不是消失；summary.json:L4–8数值/精度/竞争者/中位排名门均通过。
- `synthesis_gradient_final/influence.py:compute_report:L53–80` 真实margin为true-vs-best-rival；包含bias的解析内积：
  `dot=(v_s[y_a]-v_s[r_a])*(z_s·z_a+1)`，`predicted_delta=-eta*lambda*dot`。因此负dot才是margin改善方向。
- 原始dot分布见summary.json及FINAL_REPORT.md:L35–41：全候选×anchor负33.7011%、正32.4559%、近零33.8430%；同类100%为有利方向；全类平均预测Δ−9.15964e-5 logit。这是已存在报告值，未由本轮重算。
- 原始跨面板 `analysis/crossfit_comparison.csv:L2–3`：

| 量（logit） | A选→B评 | B选→A评 |
| --- | ---: | ---: |
| selected预测Δ | −.0001784368 | +.0000492350 |
| 匹配随机均值 | −.0002111828 | +.0000270372 |
| selected−random | +.0000327460 | +.0000221978 |
| 类别bootstrap95%区间 | [−.0000573695,+.0001327319] | [−.0001539706,+.0002206057] |
| 达到额外增益与绝对增益的Target | 3/5 | 2/5 |
| 非Target195类平均Δ | −.0005701059 | −.0002696667 |
| random exceedance | .00389105 | .00389105 |

- **不能说完全没有随机排序信号**：两方向选集均优于256个匹配随机集，但绝对/额外净收益、类别CI、覆盖与非Target保护失败。按预设规则NO-GO，而非事后修改门槛。
- `pair_stability.csv:L2–6`：五pair排名相关 .836658/.603753/−.723133/−.079483/.715893；中位数通过不等于所有pair稳定。
- `class_effects.csv:L44,86,103,128,156`及L244/286/303/328/356，五Base的两个方向均为负。以A→B的selectedΔ为例：42=−.0230845，84=−.0234973，101=−.0169077，126=−.0267386，154=−.0193684；目标类均值在相应记录为正。不是实际accuracy下降。
- 所有anchors已被StageA看过，源图不重叠只消除了同源直接匹配；两个TRAIN面板不构成未见样本泛化。预测只是C0处、参考SGD方向的一阶估计，不等同Adam更新或真实训练结果。【源码确认】【既有实验支持】
- 旧Phase2的synthetic CE梯度很小与本轮clean候选梯度较大并不矛盾：旧诊断加载的是已训练D checkpoint，本轮使用clean C0与未作旧quality过滤的候选池。不能跨这些条件宣称某次诊断算错，或把两种范数直接比较作因果证据。

## 4. 公平性问题：是否被现有证据解决

| 问题 | 原始代码/数据证据 | 已解决范围与未解决边界 |
| --- | --- | --- |
| U概念GT训练干预 | `models/sscbm.py:_after_interventions:L166–182` 对所有传入c行生成共享mask，无l权限；`_run_step:L345–353` 将c传入训练 | clean `CleanSSCBM._forward:L63–76` 仅索引c[l]且mask乘l，推理清除GT。旧Stage1权重不能被后续换loader“洗成clean”。 |
| KNN索引空间错误 | `data/cub_loader.py:nearest_neighbors_resnet:L881–893` 在labeled_features上fit却原样返local index；`__getitem__:L923–925` 直接索引full data | clean `cub.py:map_neighbor_indices:L9–17,L28–41` 正确映射，dataset provenance:L29211记录510个local/global mismatch。具体旧训练影响不能由计数直接算出。 |
| 已归一化权重又除K | loader:L890–891先sum=1，`models/sscbm.py:_run_step:L343` 再/K | clean `normalized_pseudo_concepts:L37–49` 只sum。改变pseudo标度是实质协议差异，不是新算法贡献。 |
| loss权重使用U概念GT | legacy `generate_data:L1118–1119` 从完整train.pkl统计属性imbalance | clean `cub.py:labeled_concept_imbalance:L54–63` 仅合法L。不能只检查BCE索引就声称整条GT权限无泄漏。 |
| VAL pair/D/prototype进入训练 | `find_weak_classes.py:_load_validation_loader:L153–173,collect_baseline_statistics:L207–234,select_target_base_pairs:L298–332` | Phase1 TRAIN源图仍携带VAL派生语义。clean TRAIN-only pair/D解决本轮来源，不使旧结果自动合法。 |
| TRAIN/VAL内容重复 | NR `preparation_checks.json:L9–15`身份不同而内容不隔离；既有重复SHA `96c64ec1d30fa7071f3809feea6caadd89b941ea5cbcde7133af4c89e27583a4`；TRAIN3340/VAL3310、class57 | F0保留1198主协议，另报1197敏感性。该敏感性不能抹去历史VAL开发。 |
| 冻结backbone但BN更新 | Step3:L806–807后L923 model.train | online额外源forward只临时eval；F0 `native.assert_frozen_modes:L52–59` 全部BN冻结。不同BN协议不能混写。 |
| checkpoint与训练epoch混用 | dataset_specs默认旧路径且strict=False；clean restore严格450state/epoch100/7400/SHA | clean只能认证一个StageA seed0；旧seed1–4不是clean；历史epoch不明写不明，不根据文件名推定。 |
| 不同真实训练预算 | legacy zip可截断；protocol_fixed cycle修正；C0无额外20轮，F0有 | F0−C0是训练配方整体效果，不是预算匹配的新算法因果贡献。 |
| 旧TEST vs clean VAL | Step4:get_test_loader:L131–136、main:L510–534用test_loader；Phase2 selector_intervention:L311直接test.pkl | 69%左右和72–74%左右不仅checkpoint/权限不同，连评估划分也不同。新clean脚本没读TEST，不代表整个项目TEST从未用于开发。是否据TEST挑最终超参尚缺完整决策日志。 |

去除重复图后的实际结果：`concept_consistent_reweight/runs/seed0_fp32_audit_repair/VAL1197_duplicate_sensitivity.csv:L2–3`，C0 Overall72.3475/Macro71.1724，F0 73.9348/72.8852。F0描述性提升仍在，但不是独立holdout或多StageA seed证明。

## 5. 对最终投稿审查报告的复核

`FINAL_SUBMISSION_DECISION.md` 是本审计的二级对象，不作为唯一事实来源。

| 旧报告判断 | 本次核实状态 |
| --- | --- |
| C0 72.3706/71.1962，F0 73.9566/72.9061 | 原始results_summary、final_metrics与重复敏感性CSV支持；F0训练源码不含D-CGFS合成。【源码确认】【既有实验支持】 |
| 只有一个可认证clean StageA seed | 现有inventory、完成回执及唯一StageA路径支持；没有认证seed1–4证据。StageB及同seed0重跑不计独立seed。【既有实验支持】【证据不足】 |
| Phase3A已接通仍无稳定收益 | 源码、actual gradient CSV、paired effects支持；不能再将所有失败仅写梯度断开。【源码确认】【既有实验支持】 |
| 旧69与新72–74不可跨协议比较 | 支持；本次补充**TEST/VAL划分不同**这一直接源码证据。 |
| 最终梯度NO-GO | 原始crossfit、class effects、门控JSON支持；但应保留“小幅优于随机排序”这一正证据，不能泛化为数学上无任何信号。 |
| F0不足以独立算法论文、D原创新未公平支持 | 是受现有证据约束的投稿判断，不是新颖性文献检索定理；原论文不可读/外部新颖性评议未进行。【合理推测】【证据不足】 |

## 6. 共同失败机制的证据排序

1. **干预对象与真正native决策链错位；原始优化范围过窄。** 直接依赖图、实际autograd和空间不变性支持。它解释原始配方为何没有实现所述学习，不足以独自解释所有修复后的失败。【源码确认】【既有实验支持】
2. **训练内概念/合成拟合与真实多类判别收益分离。** Phase3A、RC21/22/3、StageB及clean最终margin均有相关证据。是跨实验共同观察，不是一个已隔离到唯一原因的因果变量。【既有实验支持】
3. **Target优化与Base/其他类保护冲突。** clean局部预测、RC3与7pt平衡指标给出直接观察；“Base样语义贴Target硬标签导致冲突”是与源码一致的解释，未有逐候选GT语义证明。【既有实验支持】【合理推测】
4. **D/pair代理不等于真实错误机制。** 选择代码缺少逐图/rival/visibility条件；matched controls无稳定独立优势。但oracle敏感性是保留的反向证据，不能宣称选择完全随机或概念完全无关。【源码确认】【既有实验支持】
5. **“基础模型/数据集选错”尚无法强归因。** 当前设计不匹配SSCBM，任务定义不匹配严格长尾；没有跨架构/真实IR的公平证据证明换模型或数据就能成功。【证据不足】

## 7. 证据保存与交接边界

- 归档源码引用记法：`cleanup/20261104/retired_code_and_attempts.zip!/原文件名.py`；行号为IDE读取的归档成员行号，本轮未解包执行。
- 已清理的旧权重/特征不能因历史SHA仍存在而称“现存可加载”；本轮没有做二进制完整性认证。
- 历史MD汇总、原始CSV、配置和实际autograd的证据强度分别标明；凡没有现成数据的量不补算。
- 本矩阵不启动新训练、不重命名旧方法、不根据VAL修改规则；它用于解释已有证据支持到哪里。
