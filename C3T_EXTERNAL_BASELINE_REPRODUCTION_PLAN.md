# C3T_EXTERNAL_BASELINE_REPRODUCTION_PLAN

状态：**人工静态审查有条件通过；数值检查NOT RUN；训练NOT STARTED；CEM结果NOT AVAILABLE。**

项目ROOT：/home/ubuntu/PycharmProjects/SSCBM-D-CGFS。
仅新增本报告与c3t_external_cem/。未修改CBM/CEM/IntCEM原文件、C3T、B、checkpoint、RUN或历史结果；未执行shell/Python/CPU/GPU程序或访问TEST。本文是复现准备材料，不是新的方法设计。

## 1. 唯一选择及比较权限

选择 **Concept Embedding Models（CEM），NeurIPS2022**，论文：
[Concept Embedding Models: Beyond the Accuracy-Explainability Trade-Off](https://proceedings.neurips.cc/paper_files/paper/2022/hash/867c06823281e506e8059f5c13a57f75-Abstract-Conference.html)。
[官方实现仓库](https://github.com/mateoespinosa/cem)；本项目vendored目录cem/README.md:5–18给出相同出处。作者首位为Mateo Espinosa Zarlenga，第二位为Pietro Barbiero；本报告不转录公开准确率。

选择原因：CEM已有正负concept embeddings、共享概念概率生成器和原生embedding分类，与C3T实际优化的对象最接近。CBM以标量概念为瓶颈，容量差异更大；IntCEM另含干预策略和rollout目标，直接放入L600设定需要额外权限适配。只准备CEM，不并行启动其它模型。

**本轮定义：CEM/RandInt-L600、ImageNet ResNet34、E32、本地固定100epoch协议。**
是对正式文献架构在本项目合法标注预算下的适配，**不是原论文原始实验设置的逐项复刻，也不是第三方Foundation模型增强算法**。

原论文第5.1节讨论CUB的112概念与200类；第5节及其指向的附录实验中“部分概念”还包含减少概念维数的设定，不能等同本项目的“600张图片允许概念GT”。[原论文正文](https://proceedings.neurips.cc/paper_files/paper/2022/file/867c06823281e506e8059f5c13a57f75-Paper-Conference.pdf)。

本地vendored cem/experiments/configs/cub.yaml:117–136还包含150epoch、E16、ResNet18及概念权重列表，:3–4包含多次模型选择；该文件属于当前多论文仓库，不能推断为2022论文某个原实验的唯一配置。本轮仅存档、不运行其搜索或TEST入口。vendored源码对应上游commit尚未认证；由用户preflight锁定实际本地字节及快照，不编造commit。

**裁决：**
- GO：提交这个唯一CEM基线的固定协议和TRAIN-only技术检查，供所有者审核。
- 正式训练：等待所有者审核且TECHNICAL_PASS通过；当前没有启动许可的执行行为。
- NO-GO：把本轮CEM与DINO-C3T声称为“完全同视觉资源、同总预算”的比较，或声称已达到第三方SOTA。

## 2. 原项目实现的具体问题

| 实现/入口 | 源码依据 | 已确认问题与处理 |
|---|---|---|
| 本地CBM_SSL | models/cbm.py:377–418，_run_step | 先加权求和再除邻居数K。若邻居权重已归一化，目标又缩小K倍。不能直接当clean CBM |
| 本地CEM_SSL | models/cem.py:14；models/cbm.py:386–418 | 继承同一pseudo训练逻辑；不是“官方原始CEM直接复现” |
| 本地L/U权重 | models/cbm.py:409–418 | L BCE和U pseudo BCE先相加，再乘统一concept_loss_weight；没有在这里分别乘名为labeled/unlabeled的两个配置权重。不能仅凭yaml宣称分别为1和0.1 |
| 本地CEM干预权限 | models/cem.py:155–180 _after_interventions，:205–258 _forward | 自动RandInt掩码按整个batch展开，没有与l做交集；直接传整批c有U-GT使用风险 |
| vendored官方CEM默认训练 | cem/cem/models/cbm.py:615–675 _run_step；cem/cem/models/cem.py:234–274 _after_interventions | 默认概念BCE对整批c计算；自动干预亦无本项目L掩码，不能把全TRAIN直接交给默认training_step |
| IntCBM/IntCEM | models/intcbm.py:15–72；:285–325 _expected_rollout_y_logits；:1103–1149 _after_interventions | rollout中用c构造新干预状态；直接接全TRAIN概念GT不满足L600权限。存在实现不等于有当前合法端点 |
| 通用构造器 | models/construction.py:41–73 construct_model | CEM分支实际选CEM_SSL；IntCEM虽被import，该构造分支未提供它的对应选择 |
| 通用主入口 | main.py:53–62、80–98 | 构造test_dl并传入训练流程，本轮不得使用 |
| 激活监测工具 | cem/cem/train/utils.py:209–254 ActivationMonitorWrapper | dump_activations用self.test_dl调用predict；新入口不使用该wrapper |
| 原类的test_step | models/cbm.py:479–483；cem/cem/models/cbm.py:770–774 | 方法定义存在不证明数据已被访问；新入口既不构造test loader，也不调用这些方法 |

这里确认的是源码行为及直接复用风险，不据此推断所有历史实验都发生过泄漏。

本轮不修造一个带KNN的“CEM新算法”：官方CEM没有要求本地CBM_SSL的KNN pseudo目标，故隔离训练损失**没有pseudo项**。旧的额外除K路径被排除，而非带着其错误训练后再解释结果。

## 3. 数据、标注权限与顺序

| 项目 | 固定定义/来源 |
|---|---|
| TRAIN | data/CUB_200_2011/class_attr_data_10/train.pkl，4796张，全体真实任务标签合法 |
| TRAIN SHA256 | 442e22efbfdd655b5929792c8cf4af79a38585337c1300e57052e9bf25dcfa2c |
| VAL | 同目录val.pkl，1198张、200类，仅固定末轮评价 |
| VAL SHA256 | af8974727cdf58bf94182a7d8e0edb78128fbde360071529461329ea4674800a |
| L | clean_baseline/evidence/input_provenance.json中认证的chosen_global_indices，600张 |
| 许可文件SHA256 | 084693d2cad05bff22fab5216ff4b732ce4cf0c846ec7ccee79d0108e768499a |
| L核对 | 先按认证原始全局索引确定身份，再核对每类first3及图像ID/路径；不根据类别ID猜L |
| U | 4196张，只用任务标签；不提取其attribute_label、不伪监督其零占位值 |
| 概念 | 112维预处理类级属性代理；与原TRAIN字节及data/cub_loader.py的SELECTED_CONCEPTS顺序绑定，不重新排序 |
| 原始图片级概念 | 本轮不读，不使用Oracle标注或certainty筛选 |
| 图片字节 | 复用原knn_sources.json中的历史图片hash做身份核验；不读取KNN特征/邻居GT |
| 图片身份清单SHA256 | ca0bc4d4c7202424c36ec78f8f425e3970a6695c2214a3fbf2b9b93f3ad02d53；预检先认证清单字节 |
| TEST | 无路径参数、无loader、无评价入口；禁止再次访问 |

实现复用c3t_stagea1/common.py:227–277的train_inputs，仅复用元数据权限核对，不调用其SSCBM模型、StageA runner或knn_cache。它只在认证L索引读取attribute_label；U目标存储为NaN。新TrainImages在U分支不索引该目标，返回独立零占位；新objective对U既不算BCE，也不进行GT干预。

读取pickle本身会反序列化原记录，不能声称文件里没有U概念字段；权限主张是“不提取、不用于模型或监督”，技术检查用NaN毒化验证这一点。

源数据是细粒度分类且任务标签完整，半监督指概念标注稀缺；没有本轮长尾重采样，class_attr_data_10不是imbalance ratio=10。TRAIN类频数会写入TRAIN_PREFLIGHT.json，本轮不运行统计来生成新的分布结果。

已知TRAIN3340/VAL3310同字节(class57)保留；评价另报剔除VAL3310后的1197敏感性。元数据身份不重叠不代表内容独立。复用concept_consistent_reweight/data.py:222–259的既有核验。

## 4. 资源分层与公平性边界

| 项目 | 新CEM，当前仅准备 | clean SSCBM C0 | B / 原Top1 C3T |
|---|---|---|---|
| 划分、任务标签、L600、112顺序 | 相同 | 相同 | 相同 |
| ImageNet视觉骨干 | ResNet34 | ResNet34；另用ImageNet ResNet50产生KNN | 继承同SSCBM，另用冻结DINOv2 ViT-B/14 |
| DINO CLS | 无 | 无 | 有，官方权重/认证视图缓存 |
| KNN/空间pseudo训练 | 无 | 有 | StageA阶段继承其影响 |
| 概念embedding | 112×32，正负各32 | 原生相同；另有空间分支 | 原生相同；另有768→512 adapter |
| 初始化 | 仅严格ImageNet34；新随机概念模块/分类头 | 新训练的SSCBM StageA | clean StageA checkpoint；同源B/D配对 |
| 更新预算 | 100×74=7400 SGD | 100×74=7400 SGD | StageA7400后再20×75=1500 Adam |
| 数据增强 | 与clean StageA相同变换族、单视图 | StageA随机裁剪/翻转/ColorJitter | StageA后F0确定主视图+翻转次视图 |
| 参数/BN | 全部训练，BN train；末轮eval | StageA全部训练；空间路径有额外计算 | 微调冻结ResNet/FC/BN；native+adapter训练 |
| 基础训练目标 | Task CE + L概念BCE；L-only RandInt | 任务CE、L BCE、U空间pseudo、合法干预 | 两视图CE、L BCE、同StageA Teacher KL；D另有C3T |
| 评价 | 同原VAL1198/CenterCrop299/指标定义 | 已有固定结果 | 已有固定结果 |

CEM与C0也不是完全同计算资源：没有ResNet50 KNN、空间分支和相同的每步backbone调用次数。CEM随机初始化消费和训练样本随机流不声称与SSCBM逐位一致。单次CEM Seed0也不能与四次FT平均当作同样重复次数。

已有B/D的独立StageA1配对由所有者确认：B75.7930%，D77.7129%，差+1.9199pp；该证据保持冻结，不为新CEM选择参数。当前CEM的Overall/Macro-F1/均值/SD/显著性均为 **NOT AVAILABLE**。

容量：原生部分由112个1000→64 Context层、共享64→1概率层、3584→200分类头组成。其参数表达式为112×64×(1000+1)+(64+1)+200×(3584+1)，与当前F0原生模块同形。没有DINO adapter及SSCBM空间参数，不能声称总参数相同；精确总参数及可训练参数由TECHNICAL_PASS/TRAINING_COMPLETE运行回执输出，本轮未测量。

这能补“真实第三方文献架构在合法标注预算下的结果”，不能单独解决“同DINO资源第三方强方法”的缺口；不能用跨层差值宣称C3T损失胜过CEM或达到SOTA。

## 5. 原生公式、合法训练目标及梯度

设样本i的骨干输出h_i∈R1000，概念k的Context为v_ik=LeakyReLU(A_k h_i+b_k)∈R64；前32维e⁺、后32维e⁻。
共享线性概率器得到p_ik=sigmoid(w_p·v_ik+b_p)。

原生表示与任务：
    z_ik=p_ik e⁺_ik+(1-p_ik)e⁻_ik
    s_i=W flatten(z_i)+b，W∈R(200×3584)。

依据：cem/cem/models/cem.py:130–231构造模块，:298–327 _generate_concept_embeddings，:279–296 _construct_c2y_input，:276–277 _predict_labels，:340–448 _forward。
新method.py:native直接调用原_forward，逐batch核对重建的z及原c2y logits，不添加分类捷径。注意原官方代码有分支返回3D bottleneck，核对时使用flatten(1)，不假定所有分支原返回均为2D。

令L_i为认证合法图片权限，ξ_k~Bernoulli(0.25)为原CEM共享batch的112槽随机向量：
    I_ik=L_i ξ_k
    p'_ik=(1-I_ik)p_ik+I_ik c_ik。
仅L位置具有c；实际代码先构造safe零张量，再仅用c[L]赋值，避免0×NaN污染。U的零占位不被当作负概念标签。

任务CE使用全部合法TRAIN任务标签及按p'得到的embedding；概念BCE用干预前p及c[L]：
    w_k=600 / sum_{i∈TRAIN-L} c_ik - 1
    L_C = sum_{i∈batch-L,k} w_k BCE(p_ik,c_ik) / (|batch-L|×112)
    L = mean_i CE(s'_i,y_i) + 1×L_C。
w_k沿用clean StageA的L-only元素权重公式，**乘BCE正负两项，非pos_weight，亦非除以sum(w)**。空L批次L_C为连图的零值，保留任务CE；若L正样本计数为零则停止，不添加权重平滑。

依据：clean_baseline/cub.py:54–63；官方cem.py:215的BCELoss(weight=weight_loss)；新method.py:32–39 concept_weights、:82–100 objective。

固定Contexts时∂z/∂p'=(e⁺−e⁻)，训练RandInt时∂z/∂p=(1−I)(e⁺−e⁻)。设g=∂L_task/∂z：
    ∂L_task/∂p=(1−I)·gᵀ(e⁺−e⁻)。
Contexts既有直接混合梯度，也经概率器得到间接梯度；例如
    ∂L_task/∂e⁺=p' g+(1−I)·[gᵀ(e⁺−e⁻)]·∂p/∂e⁺。
对e⁻直接项为(1−p')g，其余同理。概念BCE直接训练概率器、Contexts及骨干，不依赖任务头W；CE正常更新W。没有detach native表示，没有C3T、KL、对比、合成或pseudo项。RandInt选中L槽的CE概率梯度为零是原干预的预期效果，不代表模块整体无梯度。

这些是计算图性质，不预言新CEM性能；只有所有者的真实梯度检查通过后才确认本机实现数值有效。

## 6. 固定协议与初始化

- Seed0，新构建官方vendored ConceptEmbeddingModel。保留ResNet34原512→1000 FC；strict=True加载唯一ImageNet文件；不恢复C0、B、C3T、legacy CEM或其它研究checkpoint。
- 文件：/home/ubuntu/.cache/torch/hub/checkpoints/resnet34-b627a593.pth。
- SHA256：b627a593bcbe140c234610266fe4f8ae95ea42fc881d091c9b6052e6b1d0590f。缺失/不符即停止，无下载、随机backbone回退或silent strict=False。
- 固定100epoch×74步=7400 updates，batch64，TRAIN shuffle=True/drop_last=True，4workers；每轮4736次图像曝光，共473600。实际L曝光因drop_last变化，完整收据记录，不能宣称每轮全部600均被监督。
- SGD lr0.01、momentum0.9、weight_decay5e-6；ReduceLROnPlateau factor0.1/patience10/min_lr0，监控每轮末个TRAIN batch的total loss，不读VAL。
- 这继承本项目clean StageA已冻结配方，不是从本次VAL重新选择；与vendored官方configure_optimizers默认min_lr1e-5不同（cem/cem/models/cbm.py:776–806），并移除旧verbose参数的版本兼容风险。新入口显式构造已记录的optimizer/scheduler。
- 图像变换：ColorJitter(brightness=32/255,saturation=(.5,1.5))→RandomResizedCrop299→HorizontalFlip→ToTensor→Normalize(mean=.5,std=2)。与clean_baseline/cub.py:66–86的StageA变换族一致，不声称采用F0的双视图微调协议。
- 全部ResNet34/FC/概念模块/分类头训练；BN训练。没有为了使用旧C0而伪装成独立CEM。
- fp32，无AMP/裁剪；CPU threads4、benchmark=False、cudnn deterministic=False、matmulTF32=False、cudnnTF32=True；未声明逐位确定性。
- 最后只评价epoch100；无早停、最佳epoch、最佳seed或超参数搜索。

## 7. 实现与静态审查矩阵

| 项目 | 状态 | 对应源码 |
|---|---|---|
| 真实第三方CEM架构，不是改名B | 人工静态PASS | 新method.py:fresh_model:42；验证导入真实路径及精确类型，直接调用官方类 |
| L身份及112维顺序 | 人工静态PASS，运行待核验 | 新common.py:train_inputs；复用旧common.py:227–277；输入文件与SELECTED_CONCEPTS源码均锁hash |
| U-GT不进入BCE/干预 | 人工静态PASS，NaN检查NOT RUN | 新method.py:24–29、82–100 |
| 正常native路径 | 人工静态PASS，数值检查NOT RUN | 新method.py:native:103；官方cem.py:_forward |
| CE连接骨干/Contexts/prob/head | 数学及源码PASS，真实梯度NOT RUN | 新run.py:gradients、technical_check中的CE单项梯度与总梯度检查 |
| BCE不直接更新任务头 | 源码PASS，真实梯度NOT RUN | 新run.py:technical_check的bce_head autograd.grad |
| 初始化同技术门禁绑定 | 人工静态PASS，严格恢复NOT RUN | 新run.py:train的initial_hash比较；新evaluate.py:execute严格恢复 |
| 正式预算7400 | 人工静态PASS，完成NOT AVAILABLE | 新run.py:train |
| VAL隔离/TEST禁止 | 人工静态PASS，真实执行NOT RUN | 新common.py:Guard；evaluate.py:execute先核验完成记录再开放VAL |
| 4-worker socket传输 | 复用已修短TMP helper；新Dataset传输NOT RUN | 新run.py:technical_check的4批CPU传输；新common.py:settings |
| 运行环境一致 | 静态PASS，真实运行NOT RUN | 复用rced.method:environment只记录环境；训练/评价与前阶段绑定，无教师模型调用 |
| 源码、权重身份与旧结果保护 | 人工静态PASS，所有者字节核验NOT RUN | 新common.py:register；所有输出用新目录、排他创建、不resume/覆盖 |
| 完全同DINO资源比较 | FAIL / 本轮不作此主张 | 第4节资源表 |

技术检查临时模型0 optimizer updates，不会保存为训练起点。检查恢复相同state/RNG后毒化U，比较loss、全部输出、mask及所有参数梯度；另检查无L批次。CUDA梯度比较使用atol1e-7/rtol1e-5，前向/损失毒化比较为零容差；native重构用z atol1e-5/rtol1e-5、logits atol3e-4/rtol1e-5。失败即停止，不按VAL放宽阈值或改公式。

## 8. 评价、输出和已有数据缺口

固定VAL1198，CenterCrop299→ToTensor→Normalize(.5,2)。模型eval、requires_grad_(False)、no_grad；不传任务/概念GT到forward，不进行随机或Oracle干预。concept_consistent_reweight/evaluation.py:14–51的task_metrics/concept_metrics用于相同指标定义：
Overall=正确率；Macro-F1=200类F1均值；Balanced=200类Recall均值；Worst=最低类Recall；类概念Accuracy=1198×112元素准确率；概念Macro-F1=112个正类F1均值，阈值0.5。

输出固定末轮checkpoint SHA、RUN与source_snapshot、数据manifest、逐batch梯度/损失/索引收据、epoch曲线、实际图像曝光、参数量、时间/显存，以及VAL逐图/200类/112概念和重复敏感性。没有模型内GT输入，类级概念指标不能称图片级忠实性。

当前不存在新CEM训练记录或分数；旧CEM其他数据集权重、joblib配置或公开跨协议准确率均不用于补空。同DINO条件下的第三方竞争力、多独立CEM初始化和现代更强文献方法仍未验证；本轮只选定这一个基线，不自动扩大实验范围。

## 9. GPU资源与实施风险

单张现有RTX3090环境可作为准备目标；真实CEM训练耗时及峰值显存目前NOT AVAILABLE。历史StageA1 PROVENANCE.json:755记录3695.4062469120836秒，:756–757记录其显存峰值；这是SSCBM参照，非CEM实测。工程排期可预留约1–2 GPU小时给一次7400更新，属于粗估，不保证时长，也不作为实验结果。

CEM少空间/KNN路径但每步仍训练骨干，不能用B冻结微调的分钟数代替成本。TECHNICAL_PASS记录参数量和检查时间；TRAINING_COMPLETE记录实际时间及显存。预计新权重为百MB量级，收据/快照另留磁盘；不复制原始数据或DINO缓存。

主要风险：vendored上游commit未认证；L600适配非原论文全协议；单Seed；长期开发VAL；已知内容重复；DINO与总预算不匹配；从头CEM与SSCBM初始化过程不同。代码门禁失败需要保留FAIL/RUN/快照，不通过删除结果、修改hash、补GT或搜索超参数“修好成绩”。

## 10. 所有者分阶段命令；正式训练暂不执行

1. 元数据与源码注册，不加载模型、不调用CUDA，只TRAIN与已有身份元数据：

~~~bash
cd /home/ubuntu/PycharmProjects/SSCBM-D-CGFS && .venv/bin/python -B -m c3t_external_cem.run --stage preflight
~~~

2. 审核允许技术检查后：TRAIN-only传输/模型/梯度检查，0更新：

~~~bash
cd /home/ubuntu/PycharmProjects/SSCBM-D-CGFS && .venv/bin/python -B -m c3t_external_cem.run --stage check --device cuda:0
~~~

3. **仅所有者审核通过且CEM_TECHNICAL_PASS出现后**，才可另行执行正式固定训练；本轮不启动：

~~~bash
cd /home/ubuntu/PycharmProjects/SSCBM-D-CGFS && .venv/bin/python -B -m c3t_external_cem.run --stage train --device cuda:0
~~~

4. 固定100轮完成后才允许VAL评价，不读TEST：

~~~bash
cd /home/ubuntu/PycharmProjects/SSCBM-D-CGFS && .venv/bin/python -B -m c3t_external_cem.evaluate --device cuda:0
~~~

不提供从预检自动串联到训练的命令。任一步失败即停止。新的RUN绑定全部实验源码；登记后修改代码必须先保留失败记录并独立审查，不能覆盖RUN/snapshot/PASS。

交付：c3t_external_cem/{__init__.py,common.py,method.py,run.py,evaluate.py,protocol.json,README_RUN_BY_OWNER.md}。
结果目录：ROOT/c3t_external_cem/runs/seed0/。
请先回传RUN.json、resolved_protocol.json、TRAIN_PREFLIGHT.json、TRAIN_identity.json、concept_order.json及TECHNICAL_PASS.json或FAIL_*.json；结果仍由所有者产生。
