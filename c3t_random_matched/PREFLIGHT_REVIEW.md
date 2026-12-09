# C3T覆盖匹配随机竞争类别消融：方法与实现预审

日期：2026-11-16。结论：**PASS_STATIC_AND_CPU_ALGEBRA; OWNER_NATIVE_GATE_PENDING**。
仅新增 `c3t_random_matched/`。不修改既有C3T、B/C、Top-3、极性消融的代码、模型、协议或结果；不执行GPU检查、训练或正式推理。

## 1. 已有证据与本轮问题

实际阅读 `c3t/method.py::config/attributes/direction/extra_loss/derivative_and_route_gate`、`c3t/train.py::train_arm`、`c3t/protocol.json`、`c3t_finetune_seeds/train.py::train_arm`，以及 `c3t_polarity_ablation/{method,runtime,native,train,evaluate,protocol}`。

原始损失依据 `c3t/method.py::direction` L199–217、`extra_loss` L220–236：primary native logits的最高分非真实类；W.detach；合法L目标有效、与可靠真实类属性一致，且两类可靠相反；全批有效槽位的softplus均值。独立概率网络和head没有该辅助项的直接梯度，见同文件 `derivative_and_route_gate` L299–334。

现有真实结果来自 `c3t_polarity_ablation/runs/stagea0_ft0123/evaluation/RESULTS.md`、`summary_mean_sample_std.csv`、`paired_D_minus_ablation_summary.csv`：

| 已有方法 | 四FT种子VAL Overall % | Macro-F1 % |
|---|---:|---:|
| 原D / 本轮HARD | 77.4207 ± 0.7293 | 76.2276 ± 0.9041 |
| FLIP | 73.9357 ± 0.1721 | 72.8891 ± 0.1492 |
| SHUFFLE | 74.4783 ± 0.3500 | 73.5141 ± 0.3257 |
| 未匹配RANDOM_RIVAL | 77.4416 ± 0.9103 | 76.2795 ± 0.7654 |

标准差为样本标准差ddof=1。同目录 `TRAIN_supervision_coverage.csv` 显示原D逐种子有效槽195351/195645/193765/194749；随机竞争类为366445/367631/367390/365532；共同合法BCE槽预算均1344000。因此已有数据支持正确符号相对错误符号的重要性，**没有建立最高分竞争类优于随机类的证据**，也没有排除原随机竞争消融的覆盖混杂。本轮不保证HARD取得优势，不用上述VAL结果选择任何阈值、池或参数。

## 2. 唯一固定数学定义

对当前模型主视图，`rH_i = argmax_{r!=y_i} stopgrad(logits_i[r])`。直接调用原 `extra_loss("D",...)` 获得原mask `E`、符号 `t`、原q/v及原HARD损失；不重新解释合法条件。

只对 `(i,k)∈E` 构造：

```
C_ik = {r != y_i : reliable[r,k] and state[r,k] = 1-state[y_i,k]}
A_ik = C_ik \ {rH_i}
P_ik = A_ik, if A_ik is nonempty; otherwise C_ik
rR_ik ~ Uniform(P_ik)
vR_ik = stopgrad(W[y_i,k] - W[rR_ik,k])
qR_ik = vR_ik · (e_positive_ik - e_negative_ik)
L_RM = (1/|E|) sum_(i,k in E) softplus(-t_ik*qR_ik)
L_total = L_original_B + 0.1*L_RM
```

原mask保证 `rH_i∈C_ik`，故非空；若不成立直接FAIL，禁止填标签或扩充mask。只有不存在其他合法类别时才回退HARD。因为所有候选都具有同一相反二值状态，`state[y_i,k]-state[rR_ik,k]` 必须逐位置等于原t。

抽样实现为私有CPU Generator上对候选池单位权重调用一次 `torch.multinomial`；种子固定由FT seed/epoch/step的SHA256推导；不重抽、不根据q/排名/VAL接受或拒绝。候选只来自TRAIN-L600构造的200×112可靠属性。未知、分歧或未授权概念不进入池。

空E返回与原实现相同的正负Context连图零。mask、符号、有效数量、分母和0.1系数在**同一模型状态**下严格匹配；训练轨迹分化后不承诺原HARD与RM在每步有相同mask。匹配系数不匹配梯度范数。逐槽随机竞争关系也区别于原先每图只有一个随机竞争类，不能把全部差值称为单一类别语义的因果效应。

源码：`method.py::select_slot_rivals/objective`；完整固定设置在 `protocol.json`。

## 3. 梯度与数值检查

令 `N=|E|`、`delta=e_positive-e_negative`，有效槽有：

```
∂L_RM/∂q_ik = -t_ik*sigmoid(-t_ik*q_ik)/N
∂L_RM/∂e_positive_ik = [-t_ik*sigmoid(-t_ik*q_ik)/N] * vR_ik
∂L_RM/∂e_negative_ik = -∂L_RM/∂e_positive_ik
```

W、r、mask、t停止梯度；辅助项直接到正负Contexts及上游原Context generators和DINO adapter，不直接到独立p网络、p/z/logits输出或分类头。原CE/KL/BCE仍正常更新原模块，不能把“辅助无直接head梯度”误写成“分类头冻结”。

固定Contexts时，每个q是各自 `logit[y_i]-logit[rR_ik]` 对该 `p_ik` 的偏导。不同k的r可能不同，不能把整个q向量当成某一个共同r的margin梯度。`method.py::route_gate` 对真实线性native head逐槽取相应margin的偏导，并验证Context解析梯度、无越权路由与有限性。

**实际CPU执行已PASS（exit0，约1.66秒）**，记录 `runs/stagea0_ft0123/ALGEBRA_PASS.json`。仅合成CPU小型Context模块、112×32概念块及200类线性头，无真实骨干、checkpoint、图像或数据集。四FT种子各327个有效槽，324个必须换类、3个必须回退。检查包括原HARD损失/参数梯度严格相等、mask/t/分母、候选关系、私有RNG、全部112槽q偏导、autograd、中央有限差分、singleton精确恢复HARD、空集、U拒绝及基础损失U污染梯度不变性、极值softplus。有限差分步长1e-6、容差1e-8/1e-5预先固定；未根据失败或VAL调整。

本报告不把CPU smoke等同于真实模型可训练性或性能证据。原生检查由所有者运行，4FT种子各两个预定TRAIN面板，0次optimizer update；全部真实通过才生成新的TECHNICAL_PASS，否则保留FAIL及锁并停止。

修复前版本的CPU导入/绑定smoke已实际PASS（exit0）：9个Python文件语法解析、模块导入、4个原训练循环代码对象绑定、原globals不变，以及缓存子目录中的来源登记均通过。旧源码与快照SHA核验通过；F0仅精确文件许可也已检查，未读取该权重。原记录为 `runs/stagea0_ft0123/CPU_IMPORT_SMOKE.json`。没有调用训练函数、加载真实模型、读取真实TRAIN/VAL/TEST、执行optimizer更新或使用GPU；该记录不覆盖下面修复后的入口，也未检验训练目录创建边界，将随旧RUN归档。

## 4. 协议、初始化与代码复用

沿用clean StageA0 epoch100，SHA256 `84241643d9765c529fff2eacbc64fa124aedb2211db6015f06fb9dedc5398b8c`。四个FT seed不是四个独立StageA。冻结ResNet34、其FC和BN；官方DINO双视图CLS缓存不变；保持768→512残差、冻结FC512→1000、112组Context64/embedding32、native3584→200 head。

原F0/B损失：双视图任务CE均值；同视图冻结StageA0教师KL(T1，0.05)；主视图合法L概念BCE(0.1)。Adam native_lr1e-5/head_lr1e-4/adapter_lr1e-4，betas(.9,.999)、eps1e-8、weight_decay0；batch64，不drop_last，20轮×75=1500更新；不加外部KD、损失重标度、新参数或新视图。

`runtime.py::prepare` 直接复用已通过原生检查的极性分支数据认证代码对象，绑定新的来源登记与CPU门禁；继承其精确文件Guard，包括原B配置核验F0 SHA所需的单一文件许可。没有放宽TEST/VAL或subprocess权限。每次对旧RUN/源码快照及当前文件逐一核验，不改历史哈希。

`train.py::bind_loop` 直接复用 `c3t_finetune_seeds.train.train_arm` 同一个代码对象，仅在新函数独立globals绑定新objective、逐槽梯度门禁及记录回调。原模块不被修改。每步在optimizer前与同seed历史D及B的14项真实输入/像素/视图/CLS/RNG凭据匹配；原循环继续检查epoch预算、合法BCE曝光、Adam步数和冻结状态。额外只读VJP与记录会增加时间，不能声称墙钟预算相同。

内部arm=`D`只是复用原Context辅助路径，外层新protocol、日志前缀、目录与MATCHED_IDENTITY严格区分RANDOM_MATCHED。原循环的单r字段保留为Top1 mask参考；其pair CSV明确改名为 `TRAIN_Top1_mask_reference_pair_counts.csv` 并标记不是实际抽样。真实逐槽pair计数另存 `TRAIN_actual_sampled_rival_pairs.csv`，禁止混淆。

## 5. 门禁、评价与结论边界

原生门禁检查初始化重放、相同两视图/特征/损失、可靠相反状态、同状态mask/t/数量、确实换类、fallback、解析/实际head梯度、U权限、冻结和RNG；无模型参数或Adam更新。不能复制旧PASS。失败不能自动调公式、容差、候选池或换样本。

只训练4个新RANDOM_MATCHED端点，不重训HARD。全部20轮完成后才统一VAL1198；HARD使用已认证原始完整p/logits数组，校验checkpoint/audit SHA、ID、标签及所有原指标精确重放。1197敏感性固定剔除已知重复VAL3310；TRAIN3340同内容限制保留。

输出Overall、Macro-F1、Balanced、Worst、class-level概念Accuracy/F1，全部种子与样本标准差ddof1，逐图纠错/恶化、逐类200类、概念112维。排名按当批非真实类logit降序、同分按类ID升序；排名仅记录不参与抽样。报告fallback、候选池大小、实际覆盖、同状态HARD覆盖与原HARD轨迹覆盖，稀疏每轮首批梯度范数/内积/余弦及基础梯度比例。

预先把HARD-RM的四种子Overall均为正且平均Macro-F1差为正标记为“描述性稳定优势”；其他结果完整报告，无显著性/因果主张，无最佳seed/epoch选择，无后续自动搜索。类级概念F1不是图片级忠实性。新结果目前**NOT AVAILABLE**；不把已有随机组结果充当本轮结果。

## 6. 训练父目录创建修复（2026-11-16）

所有者已完成原版本真实原生检查，但正式训练在 `c3t_finetune_seeds/train.py::train_arm` L30–31失败：原循环只对 `seed_dir/D` 执行非递归 `mkdir(exist_ok=False)`，外层原实现负责先建seed_dir。新 `c3t_random_matched/train.py::run` 漏了这一步。此前CPU导入/代码对象绑定检查没有执行该目录边界，未能覆盖此缺陷。

最小修复为 `train.py::prepare_seed_directory`：在未完成端点进入原循环之前创建对应seed父目录，仍拒绝已有D目录，D自身仍由原循环独占创建；原循环代码对象与内部所有训练语句不变。该操作不消耗训练RNG，不修改任何模型、mask、采样、损失、优化器、1500更新或数据权限。

已有失败trace明确停在原循环L31，早于L33的seed配置、L34的学生构造及后面的optimizer；当前运行根目录没有任何finetune_seed端点，FORMAL_TRAIN退出记录为失败、0次Guard拒绝。不能把它描述成整个进程未加载任何模型：外层冻结StageA0教师恢复可能已经发生。没有正式学生checkpoint或optimizer更新的证据。

旧RUN已登记修复前train/runtime，不能直接删锁或改SHA后续跑。新增 `runtime.py::archive_failed_parent_directory_attempt` 仅供所有者显式执行：核对本次FT0缺父目录trace、旧CPU/原生门禁与源码快照，拒绝其他源码改动、正式端点、模型/训练产物和其他访问失败，然后完整改名归档并逐文件核对SHA。旧RUN、FAIL_LOCK、原TECHNICAL_PASS和TRAIN预检材料均保留；不重发PASS、不自动训练。随后重新执行CPU和完整原生0更新检查，新RUN登记修复后的源码。

目录边界CPU回归已实际PASS（exit0）：先用原循环L30–31的原始AST语句复现缺父目录错误，再验证FT0–3均由修复函数仅创建父目录，随后原始D目录创建语句成功；已有D端点被拒绝，且修复调用确实位于原循环调用之前。数学/protocol/CPU依赖源码SHA仍完全一致。记录为 `runs/repair_checks/parent_directory_1794819673108853407/CPU_PARENT_DIRECTORY_SMOKE.json`。此次纯文件目录测试未导入Torch/NumPy/PIL，未读数据或权重，0更新，未修改旧失败目录或重发旧PASS。

大模型未运行GPU检查、训练或正式推理；旧原生PASS不能作为修复后源码的认证。归档和修复后的完整原生检查须由所有者执行。恢复命令见README。
