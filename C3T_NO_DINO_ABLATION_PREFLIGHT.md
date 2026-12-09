# C3T_NO_DINO_ABLATION_PREFLIGHT

状态：**数学与人工静态审查有条件通过；数值检查NOT RUN；训练NOT STARTED；新结果NOT AVAILABLE。**

ROOT=/home/ubuntu/PycharmProjects/SSCBM-D-CGFS。
本轮只新增c3t_no_dino/及本报告；不修改F0/C3T/B、配置、旧RUN、checkpoint或历史结果。未执行shell/Python/CPU/GPU程序，未访问TEST，也未读取VAL数据来选择协议。

## 1. 唯一消融与可得结论

| 新臂 | 固定方法 | DINO/adapter/新增参数 |
|---|---|---|
| A | 从clean StageA0重新训练原Concept-Faithful F0 | 全部无 |
| B | 同F0 + 0.1额外普通主视图合法L BCE | 全部无 |
| C | 同F0 + 0.1原始Top-1 C3T极性损失 | 全部无 |

固定FT Seed0、共享StageA0 epoch100、20epoch/1500updates每臂，合计4500次新更新。只有这组消融，不重训StageA，不引入其它方法，不把FT Seed0称为独立StageA复现。

主要比较C−A、C−B，普通监督对照B−A。若C的Overall和Macro-F1都优于A与B，只能支持该固定单FT Seed、冻结骨干的无DINO设置存在独立增量信号；不宣称统计显著、跨数据集成立或解释忠实性提升。若C只胜A、不胜B，不能排除普通概念监督增强解释；若只有Overall提升，不能称宏平均表现同步改善。概念Acc/F1下降必须作为tradeoff报告。

**当前GO仅用于代码/协议审核与所有者技术检查准备；正式训练等待审核和技术PASS。任何技术或F0重放失败，停止，不用VAL解释或选择修补。**

## 2. 历史F0身份：不能只对照73.9566%

已核实当前DINO-Adapter引用的历史F0为：
concept_consistent_reweight/runs/seed0_fp32_audit_repair/F0/model_epoch20.pt。

| 证据 | 真实记录 |
|---|---|
| 端点SHA256 | 95309d2eb33c14fa973184881f83c81f542aa96b5015e538e31a53b1f9b9b1d5 |
| training_audit SHA256 | 2c1ab582b6556fb33aea4d81059c1c38ad7a4dd3da19dce3014b3a190ba0c33c |
| batch_receipts SHA256 | 7ff7c6ad41133c90460636c41422972057488c1744e4a6f4ba161e4b598f407e |
| 初始state SHA256 | 219612b598b33f877279b1b53a646250fbe47403498b37b2ede42f293ead2556 |
| 可训练参数 | 7,892,233 |
| updates/物理图像曝光/视图曝光 | 1500 / 95920 / 191840 |
| 合法主视图BCE曝光 | 12000张次；无上权样本，raw weights恒1 |

来源：dino_sscbe/protocol.json:135–140；
历史F0/training_audit.json、历史artifact_sha256.json:109–120；
对应源码concept_consistent_reweight/run.py:73–261 train_arm。

早期nacr_concept_faithful/native.py:131–146的F0使用两次CrossEntropyLoss均值；当前认证的concept_consistent_reweight/native.py:97–124使用逐元素CE再取均值、所有样本权重恒1。数学上是同F0目标，fp32归约写法可能存在末位差别；不能声称两版本端点必然逐位相同。另一个早期路径nacr_concept_faithful/runs/seed0/F0/training_audit.json在本次IDE读取中不存在，不能按名称补用或冒认。

**本次不直接复用历史A作为新配对端点。**
静态阅读尚不能认证新接入层在本机的数值行为，因此预注册重新配对A/B/C：
- A直接调用认证历史F0的train_arm；原native_forward、base_objective、configure_student不替换。
- 新A最终state_dict与上述历史端点的450个张量逐项严格比较；文件SHA不要求相等，因为新协议/arm元数据不同。
- A必须生成PASS_EXACT_STATE_REPLAY才允许B/C及VAL；失败保留差异名称与旧/新state哈希，不重选seed、放宽容差或删除结果。
- 这是额外保守的实现认证条件。历史CUDA配置允许非确定性，若因此不能逐位重放，仍先停止并审查；不把它称为方法性能差异。

即使新A成功重放，也保留真实新A端点，而非复制/改名历史F0。任何历史权重只用于端点对账，从不作为B/C初始化或KL教师。

## 3. 完整复用内容与唯一扩展位置

| 内容 | 实际复用/实现 |
|---|---|
| 原训练循环、Adam、步数和冻结检查 | concept_consistent_reweight/run.py:73–261 train_arm，不改文件 |
| strict clean C0恢复及训练参数范围 | concept_consistent_reweight/native.py:9–59 restore_clean/configure_student |
| 实际原生前向 | 同文件:62–83 native_forward，不重写骨干、概率器或分类头 |
| F0基本损失 | 同文件:97–124 base_objective，固定全1样本权重 |
| 两视图及随机种子 | concept_consistent_reweight/data.py:129–199 eval_transform/seeded_view/TrainViews/training_loader |
| 类别属性、Top-1方向、mask、极性loss | c3t/method.py:133–236 attributes/direction/extra_loss，直接调用不改公式 |
| 原辅助梯度与范数诊断 | c3t/method.py:239–351 diagnostics/derivative_and_route_gate/magnitude_probe |
| 新隔离接入 | c3t_no_dino/method.py:ContextCapture、ArmExtension；无新网络模块 |

B/C通过forward hooks观察同一次原生forward的112组真实Context。hooks返回None，不替换模块输出；辅助图用这些真实Context重新cat。p、z、logits仍是原F0函数原样返回的对象，没有第二次骨干/概念前向、DINO特征、CLS零填充或adapter。

原C3T助手函数通过model.core取分类头，所以只使用SimpleNamespace(core=原SSCBM)兼容接口；它不是nn.Module，不增加或复制参数。B映射到旧helper的C（额外BCE），C映射到旧helper的D（原Top-1 C3T）。helper中adapter梯度组为零的旧字段只是兼容占位，不能当作有效模块贡献。

训练时仅在声明的scoped patch内接入辅助loss与输入收据检查，退出恢复函数引用，不修改磁盘原源码。A不替换forward/loss/configure。原循环中单元权重的no_grad审计不参与优化，仍调用原base_objective。原生成的初始化记录中“仅CE样本权重不同”的旧文案在新文件首次写出时改为真实三臂差异，不改任何历史文件。

## 4. 原生路径、损失与梯度边界

同一图片两个视图a/b，骨干含原ResNet34 FC输出1000维；Context为112×64，正负各32维：
    z_ik=p_ik e⁺_ik+(1−p_ik)e⁻_ik
    logits_i=W flatten(z_i)+b，W为200×3584。

原F0：
    L_F0=(CE_a+CE_b)/2 + 0.05 KL(C0_teacher||student) + 0.1 BCE_L,a。
KL为相同视图、T=1、batchmean，教师是冻结C0，非DINO教师。
BCE为主视图合法L×112的**未加权**binary_cross_entropy。C0内部StageA的BCE权重buffer保留冻结，但F0不使用它计算该项；不得误套上一轮CEM的加权BCE。

A=L_F0；
B=L_F0+0.1 BCE_L,a，因此普通概念BCE有效系数为0.2；
C=L_F0+0.1 L_C3T。

对主视图，用detach后的当前logits选择最高分非真实类r（并列由argmax原行为处理）；只由三张合法TRAIN-L一致二值标签构造S_yk及可靠位R_yk。令：
    q_ik=(detach(W_yk−W_rk))ᵀ(e⁺_ik−e⁻_ik)
    t_ik=S_yk−S_rk
    M_ik=L_i ∧ valid(c_ik) ∧ R_yk ∧ R_rk ∧ (S_yk≠S_rk) ∧ (c_ik=S_yk)
    L_C3T=mean_{M=1} softplus(−t_ik q_ik)。
只在M位置使用t∈{−1,+1}。M为空则用原helper的Contexts连图零值，保留所有F0损失。不改为Top-3、每图均值或norm约束。

固定Contexts时，q等于原生真实类−r类margin对独立p_k的偏导；bias不依赖p，所以不出现在q。设N=sum(M)，选中位置：
    ∂L_C3T/∂e⁺_ik=−t_ik sigmoid(−t_ik q_ik) detach(W_yk−W_rk)/N
    ∂L_C3T/∂e⁻_ik=−∂L_C3T/∂e⁺_ik。

原辅助图不经过p/z/logits，r与W均停止梯度：
- C3T辅助损失直接更新Context generators；**不直接更新probability generator或分类头**。
- probability/head仍由原F0 CE/BCE/KL正常训练。Context改变后p可间接受影响，不等于辅助分支直接监督p。
- ResNet/FC/BN/空间辅助模块冻结；这里没有DINO adapter可接收辅助梯度。

0.1相同不代表B/C监督槽数量或梯度范数相同。B对全部合法主视图L×112求均值，C只对有效槽求均值；记录每批槽数、正/负方向、原始/加权loss及辅助与基础梯度范数比，不作梯度自动重缩放。epoch_curves沿用原F0按物理batch大小加权的日志口径，不能误称为整个epoch按C3T有效槽求均值；原始每批记录另存。

沿用原自由范数C3T。记录正/负、差异、中点范数与signed cosine，不增加norm penalty或归一化；新结果不能单独归因于方向变化。

## 5. 初始化、预算和训练流

- 固定clean_baseline/runs/stagea_seed0_numeric_repair/clean_sscbm_seed0_final_epoch100.pt。
- SHA256=84241643d9765c529fff2eacbc64fa124aedb2211db6015f06fb9dedc5398b8c；strict恢复450个state张量，epoch100/global_step7400/clean协议一致。
- 每臂仅native Context generators、共享probability generator及c2y训练，7,892,233参数；无新增参数。模型保持eval；骨干/FC/所有BN及未用空间模块逐位冻结。
- Adam：native_lr1e-5、head_lr1e-4、betas(.9,.999)、eps1e-8、weight_decay0，无scheduler/AMP/裁剪。
- FT Seed0、20×75=1500 updates；每轮4796张，每图两个视图，末批60、不drop_last、workers0。
- 主视图原CenterCrop299/ToTensor/Normalize(.5,2)；次视图同裁剪，只p=.5水平翻转。没有StageA随机裁剪、强增强或CS-HVA视图损失。
- schedule_seed_offset120031、augmentation_seed_offset240037及view_seed原公式不变；复用历史F0的20×4796 schedule和全1权重。

复制两个已认证TRAIN兼容artifact到新run：frozen_train_weights.npz、teacher_train_native.npz；它们来自同C0的合法TRAIN，并非DINO或legacy表示。只读取前者的labels、concept_L、weights_f0和schedule；不读取/启用RW/CW选择、阈值或权重。教师cache只供原训练函数逐轮完整性核验，训练KL仍在线重算同视图冻结C0 logits，不用缓存替代翻转视图教师。

每个实际batch核对历史F0索引/视图seed/L配额；新A/B/C还逐批核对主/次视图像素tensor SHA，20轮每轮逐图曝光均一次。旧历史文件只有每轮首批像素hash，不能声称历史已有全部batch像素hash；新三臂提供完整1500批输入收据。

## 6. 数据权限、VAL/TEST隔离及限制

TRAIN4796全部真实任务标签合法；认证L600来自clean_baseline/evidence/input_provenance.json，先使用真实全局索引权限再核查first3/class；U4196概念目标保持NaN。112顺序绑定原TRAIN文件字节及SELECTED_CONCEPTS，不重新映射；类别属性只用这600张，不用VAL、TEST或Oracle图片级概念。

三个同类标签一致是预处理class-level代理的一致性，不是三次独立图片级属性确认。TRAIN.pkl反序列化含U字段，不等于允许提取其概念GT；实现仅索引L字段。技术检查要求原helper拒绝有限U目标，并检查辅助梯度在U/次视图均为零、空有效集合不制造标签。

Guard只开放真实TRAIN图片及声明的C0/F0身份文件，直到三个末轮完成才开放VAL。DINO/R-CED权重、probe、任何特征缓存及其它runs的数据均不在允许读范围。导入c3t.method会导入一些DINO模块的**函数定义和源码**，但不调用config/make_student/feature loader，也不加载编码器/特征；不要把“阅读依赖源码”误写成“使用DINO资源”。

同C0仍继承StageA原来的ImageNet/KNN训练背景；无DINO不代表无预训练。已知TRAIN3340/VAL3310同字节(class57)保留，主VAL1198外另报1197敏感性。VAL长期参与开发，不能称新盲测；本轮不访问TEST，不用历史TEST决定方案或超参数。任务标签完整，半监督仅指概念标注稀缺，不宣称本轮为长尾分类实验。

## 7. 人工静态审查与所有者运行检查

| 项目 | 人工结论 | 数值证据状态 |
|---|---|---|
| 原F0循环/基础损失不重写 | PASS；run.py:train_one调用原train_arm | 未运行 |
| 所有初始权重及参数范围相同 | PASS；原restore_clean/configure_student，源与hash锁定 | strict加载/状态比较待执行 |
| 无DINO/adapter/新参数 | PASS；仅原CleanSSCBM，facade为namespace | 参数与读边界检查待执行 |
| Top-1/rival/head/mask原封不动 | PASS；method.py:original_extra调用c3t.method.extra_loss | 原derivative_and_route_gate待执行 |
| F0版本差异不混用 | PASS；以认证CW/F0为canonical，早期版本只做诊断 | 初始loss/梯度对照、末轮A精确重放待执行 |
| 数据/随机流/曝光 | PASS；原TrainViews/training_loader及逐批CheckedLoader | 原历史+新三臂收据待执行 |
| BCE/C3T梯度尺度与直接作用范围 | 数学PASS，记录不强制等大 | magnitude/route probes待执行 |
| 参数梯度不被诊断累积 | PASS；VJP不累积叶子grad，清除retained p/z诊断grad | 检查待执行 |
| VAL仅末轮、TEST不访问 | PASS；common.Guard及evaluate.execute完成门禁 | 未执行 |
| 新性能或显著性 | NOT AVAILABLE | 不作结论 |

技术检查固定32L+32U同batch、两视图；不优化参数：
- canonical F0与早期F0目标对照：loss atol1e-6/rtol1e-5；梯度atol1e-7/rtol1e-5，只量化初始数值差别，不据此替换canonical。
- hook捕获的Contexts重建z与原输出严格相等；原生logits路径按既有F0容差核对。
- 原C3T q偏导、解析Context梯度、detached head/probability边界，以及B BCE只作用主视图L的原检查。
- 空C3T集合安全零、有限U目标拒绝、所有基础梯度有限、0 optimizer updates、state/BN不变；另将U占位从NaN改为零，只对F0基本损失验证loss/梯度不变，再验证原C3T明确拒绝这种有限U目标。
- 固定检查batch若没有有效极性槽则停止，不用VAL换batch/阈值。

技术PASS只表示实现和权限检查通过。正式A精确重放是独立的后续门禁；未通过不进入B/C/VAL。所有失败保留FAIL/RUN/快照/权重，不篡改hash或放宽门禁。

## 8. 固定评价与结果报告

只在A/B/C都完成固定epoch20后统一VAL1198。模型全冻结、eval/no_grad；使用原native infer，不传GT给forward、不启用训练干预。源：concept_consistent_reweight/evaluation.py:14–51、108–128。

统一报告Overall、200类Macro-F1、Balanced=平均Recall、Worst=最低Recall；class-level概念Accuracy及112个正类F1的均值，阈值0.5。概念指标不是图片级Oracle忠实性。C−A/C−B/B−A均给pp差值、纠错、新增错误、净变化、200类及逐图结果；不择优epoch/seed、阈值或类别。

当前没有新增A/B/C训练/评价结果。历史F0只作为已认证对账对象；不拿旧DINO-C3T的增益直接当成这里的结果。最终如无明确优势，如实报告本固定设置未支持收益，不搜索loss系数或新机制。

## 9. 代码、路径和分阶段所有者命令

新增c3t_no_dino/{__init__.py,common.py,method.py,run.py,evaluate.py,protocol.json,README_RUN_BY_OWNER.md}。
结果：ROOT/c3t_no_dino/runs/stagea0_ft0/。
所有命令均未由助手执行；正式训练等待审核。

元数据/身份预检，无模型/CUDA调用，只TRAIN与已认证身份文件：

~~~bash
cd /home/ubuntu/PycharmProjects/SSCBM-D-CGFS && .venv/bin/python -B -m c3t_no_dino.run --stage preflight
~~~

审核允许技术检查后，TRAIN-only零更新检查：

~~~bash
cd /home/ubuntu/PycharmProjects/SSCBM-D-CGFS && .venv/bin/python -B -m c3t_no_dino.run --stage check --device cuda:0
~~~

仅审核和TECHNICAL_PASS通过后执行三臂；按A→精确重放→B→C顺序，中途失败即停止：

~~~bash
cd /home/ubuntu/PycharmProjects/SSCBM-D-CGFS && .venv/bin/python -B -m c3t_no_dino.run --stage train --arm all --device cuda:0
~~~

全部完成后仅统一VAL：

~~~bash
cd /home/ubuntu/PycharmProjects/SSCBM-D-CGFS && .venv/bin/python -B -m c3t_no_dino.evaluate --device cuda:0
~~~

没有自动串联预检到训练的命令。可单臂执行A/B/C，但B/C需要本run的A精确重放，完成臂只核验复用、不追加更新；部分失败不resume/覆盖。

先回传RUN.json、resolved_protocol.json、NO_DINO_INPUTS.json、TRAIN_ONLY_PREFLIGHT.json、TECHNICAL_PASS.json或FAIL_*.json。
完成后回传A/HISTORICAL_F0_REPLAY.json、三臂NO_DINO_COMPLETE/training_audit/输入与辅助梯度收据、ALL_TRAINING_COMPLETE.json及evaluation/全套CSV与RESULTS.md；大权重保留本地。
