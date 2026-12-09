# CS-HVA：由项目所有者运行

本次只新增cs_hva/下五份文件。助手只通过IDE阅读、编辑和人工静态核对；没有运行shell、Python、CPU/GPU程序、测试、模型、训练、推理或数据统计。以下运行时检查尚未被助手执行。旧F0、NACR、D-CGFS、数据和checkpoint未改动。

## 固定实现及F0核对

- 严格C0初始化：clean_baseline/runs/stagea_seed0_numeric_repair/clean_sscbm_seed0_final_epoch100.pt；SHA256为84241643d9765c529fff2eacbc64fa124aedb2211db6015f06fb9dedc5398b8c。复用F0的restore_clean，严格加载450个state tensor、ResNet34、112×32 native embedding及原3584→200线性头。
- F0事实：concept_consistent_reweight/native.py::base_objective 97–124行，真实CE为两个视图均值；Teacher KL对相同两视图计算，权重.05、T=1；无权重concept BCE仅作用于主视图合法L，权重.1。用全1权重直接调用该函数，不调用RW/CW权重计划。
- 复用F0的configure_numeric、configure_student、training_loader、TrainViews及其stateless seeded_view、task_metrics、concept_metrics、infer、C0重放函数。train.py的循环沿用原F0 train_arm的初始化、Adam、采样、反向更新及冻结检查结构，仅适配新辅助分支和配对记录；没有另建Trainer。
- 原F0 run.py::train_arm 111–258行确认每轮75步，20轮共1500步；每臂实际图片暴露95920、两视图暴露191840、合法L主视图BCE暴露12000。三臂合计4500次更新，无新增StageA训练。
- Adam native_lr=1e-5、head_lr=1e-4、betas=(.9,.999)、eps=1e-8、weight_decay=0、无scheduler/AMP/梯度裁剪。可训练参数7892233，scope和初始state摘要须匹配真实历史F0的TRAIN审计。
- 全模型eval；骨干、BN和未使用的空间模块冻结。native_outputs仅对骨干no_grad，p、positive/negative contexts、z、head保持计算图；无GT intervention。原生p与空间预测不混用。
- 主视图完全不改：CenterCrop299、ToTensor、Normalize(mean=.5,std=2)。新次视图在同一crop后水平翻转p=.5，再RandomAffine：±5度、平移比例各.02、缩放.98–1.02、BILINEAR、RGB填充值128，随后同一ToTensor/Normalize。这是相对历史F0的共同增强变化；不是原F0“仅翻转”的完全相同增强。
- TRAIN许可直接复用provenance L_membership的600个原始索引及SHA认证；不根据类别猜L身份。TRAIN-U targets保持NaN，只索引合法L。原pickle整体反序列化不可避免，但U概念不提取、不监督；不读取原始image_attribute_labels.txt或旧target/base、D、合成缓存。

固定算法：稳定槽abs(p_a−p_b)<=.1；当前C的主视图最强非真rival；d=(W_y−W_r)·(z_b−z_a)；选稳定集合中d<0的最负至多12槽。选择量全部detach、并列按概念索引。alpha=.75；无槽时使用同图真实z_b。原F0 loss外，仅加.25辅助CE。A用z_b；B用随机槽；C用负向贡献槽。没有额外BCE、KL、对比、原型、重加权或distribution loss。

## B/C如何严格匹配预算

执行顺序固定C→B→A。C在自身在线训练中记录每张图每一轮的稳定槽集合、所选槽mask及数量；B用自己的实时native表示，在记录的同一个C稳定集合内随机选同数量的槽。两者共享逐样本池、数量、alpha、fallback和辅助图片预算；不各自在已经不同的B/C模型上重新定义预算。B的随机数使用私有、按epoch/image_index固定的流，不消耗全局训练RNG。

这是**以C轨迹为条件的随机对照**，不是独立重新生成选择集合的B算法。C模型只被实际训练一次；B不加载C模型，不增加teacher或优化步骤。B当前模型可能与C有不同的概率稳定性，因此额外输出B_selected_unstable_in_own_model；不能声称记录的C稳定槽也必然满足B当前的.1门槛。若要改变这个对照定义，应在任何运行前先明确；不能看VAL后再改。

每个批次核对实际像素、图片顺序、标签、L许可、增强seed、CPU/CUDA RNG状态和学习率；B/A须逐批匹配C。最终逐图读取C/B保存的mask，核对每张图的槽数量及候选池。三臂各从同一C0独立开始。控制数据耦合关系写入checkpoint与审计。

## 单行完整运行命令

在项目既有.venv中执行，沿用已运行F0的PyTorch、torchvision、NumPy、Pillow、Lightning等依赖；不安装软件、不下载权重。默认新输出目录是：

/home/ubuntu/PycharmProjects/SSCBM-D-CGFS/cs_hva/runs/seed0/

严格不提取VAL概念GT的完整命令（任务指标正常，概念准确率为NA）：

~~~bash
cd /home/ubuntu/PycharmProjects/SSCBM-D-CGFS && .venv/bin/python -B -m cs_hva.train --arm all --device cuda:0 --evaluate
~~~

如果你明确允许**仅在三臂训练全部结束后**按原F0读取VAL.pkl预处理类级概念标签来计算概念指标，使用下面这一条完整命令，而不是两条都运行：

~~~bash
cd /home/ubuntu/PycharmProjects/SSCBM-D-CGFS && .venv/bin/python -B -m cs_hva.train --arm all --device cuda:0 --evaluate --allow-val-class-concepts
~~~

该flag只进入最终报告，不改变训练配置、选槽或loss。指标命名ClassLevel_native_concept_accuracy，不能冒充图片级Oracle准确率。默认task-only分支不索引VAL的attribute_label；读取原VAL pickle时仍会整体反序列化记录，概念值不被提取或使用。TEST始终禁止。若“完全不能读任何含概念值的pickle”是你的要求，先不要运行本命令，需另行明确原VAL任务身份的输入权限。

两条命令的区别仅为最终概念指标权限，训练完全相同。模型只能在三个固定epoch20均完成后访问VAL1198。不会逐轮评价、挑最佳epoch或自动搜索。

## 分臂执行与错误恢复

需要分开运行时按顺序执行；这些是四条各自可复制的单行命令：

~~~bash
cd /home/ubuntu/PycharmProjects/SSCBM-D-CGFS && .venv/bin/python -B -m cs_hva.train --arm C --device cuda:0
cd /home/ubuntu/PycharmProjects/SSCBM-D-CGFS && .venv/bin/python -B -m cs_hva.train --arm B --device cuda:0
cd /home/ubuntu/PycharmProjects/SSCBM-D-CGFS && .venv/bin/python -B -m cs_hva.train --arm A --device cuda:0
cd /home/ubuntu/PycharmProjects/SSCBM-D-CGFS && .venv/bin/python -B -m cs_hva.evaluate --run-dir cs_hva/runs/seed0 --device cuda:0 --allow-val-class-concepts
~~~

最后一条的概念权限flag同上，不允许则去掉。C尚未完成时B/A会拒绝开始；任何臂未完成时评价拒绝访问VAL。完整臂重调用只核对并复用完成记录，不增加训练更新；半轮失败不恢复优化器或覆盖目录。需要完整重跑同配置时，训练命令加--run-tag retry1，新目录为seed0_retry1；这不是新的StageA seed，也不改变科学配置。

若三臂已完成而导出阶段发生程序错误，可修复evaluate.py导出代码后使用新的--report-tag evaluation_retry1；train.py/method.py/protocol.json和原F0依赖必须保持训练时身份，不能改训练或判定规则。已经成功完成的评价只复用结果，不重复推理。没有CPU自动回退。

## 结果、审计和回传

每臂A/B/C/包含：
- model_epoch20.pt：唯一保存的最终checkpoint；不另存最佳epoch。
- initialization_and_scope.json、training_audit.json。
- batch_receipts.csv：任务CE、Teacher KL、主视图concept BCE、辅助CE、在线TRAIN准确率/真类概率、实际覆盖与梯度等。
- epoch_curves.csv、TRAIN_200_class_slot_coverage.csv、image_exposure_counts.npz。
- C/selection_epoch01..20.npz与B/random_epoch01..20.npz：实际配对池和mask，须在本机保留。

梯度审计在每轮首批单独对辅助CE求VJP，验证p、正/负contexts、两视图z、原生生成器与head连接；检查fallback主视图z辅助梯度为0，活动混合样本两视图有效。另检查BCE梯度仅在合法主视图L；这些只读探针均在retain_grad及唯一总loss.backward之前，不累积参数.grad，不增加optimizer步数。每轮逐tensor核对冻结参数、BN和Teacher不变，最终核对每个Adam参数恰好1500步且原生模块确实更新。检查尚待你的实际运行，不宣称已通过。

最终evaluation/包含：
- RESULTS.md、decision.json、evaluation_audit.json。
- metrics.csv、paired_deltas.csv、paired_image_changes.csv。
- all_200_class_metrics.csv、all_200_class_deltas.csv。
- VAL_image_predictions.csv、VAL_predictions.npz、VAL_confusion_matrices.npz。
- C0_strict_replay.json、historical_F0_prediction_replay.json。
- VAL1197_duplicate_sensitivity.csv及原TRAIN3340/VAL3310同内容重复限制。
- 获准后ClassLevel_all_112_concept_metrics.csv；否则concept_metrics_not_computed.json，禁止用0或代理真值补齐。

历史F0只在最后加载真实checkpoint作统一原生推理：
concept_consistent_reweight/runs/seed0_fp32_audit_repair/F0/model_epoch20.pt
SHA256：95309d2eb33c14fa973184881f83c81f542aa96b5015e538e31a53b1f9b9b1d5。
不使用FN/FR替代，不从它追加训练。C0和F0先核对旧1198张缓存的身份及原生预测。新训练/评价关键源码、完整固定配置、数据与模型SHA、来源快照、配对完成标记均保存在同一个新run目录。

成功后程序生成并打印回传路径：

/home/ubuntu/PycharmProjects/SSCBM-D-CGFS/cs_hva/runs/seed0/CS_HVA_SEED0_RESULTS_LITE.zip

精简ZIP含源码快照、固定配置、采样计划、完整指标、逐图/逐类结果、批次回执及梯度/冻结审计；不含大模型、C/B每轮mask或完整VAL_predictions.npz，这些保留在本机。--run-tag会相应改变上面的目录。失败时回传根目录failure_*.json、报错终端及对应臂batch_receipts.csv；缺失完成标记不算实验成功。

## 固定裁决

C−A和C−B的Overall、Macro-F1均严格为正，且C−历史F0 Overall≥1.0pp、Macro-F1>0，才报告本固定seed0设置的信号，后续仍须独立StageA seed及真实长尾协议验证，不自动创建这些实验。否则停止，不做K、alpha、权重或epoch搜索。配对纠错/新增错误/净变化和描述性McNemar均报告；不把单seed视为独立重复确认。

相对历史F0的提升同时包含共同次视图增强和额外CE的影响，不能全部归于概念选择。只有C对两个同期对照的比较能提供该固定对照定义下的选择证据。没有预先承诺任何性能提升或创新贡献。
