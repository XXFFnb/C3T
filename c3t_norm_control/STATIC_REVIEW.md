# C3T固定Context半差异范数：实现静态审查

状态：**PASS_STATIC_WITH_OWNER_NUMERICAL_GATES_PENDING**。本文件仅表示人工阅读层面的设计与实现对应；不表示数值检查或实验已通过。

实施依据为项目根目录的[C3T_NORM_CONTROL_PREFLIGHT.md](../C3T_NORM_CONTROL_PREFLIGHT.md)。本轮仅新增 `c3t_norm_control/`，没有修改原B、C3T、StageA、缓存、历史结果或预审报告。助手未执行shell、Python、模型加载、训练、推理、自动检查或TEST读取。以下行号对应本次交付源码；函数名为稳定定位依据。

## 1. 唯一2×2设计

| 实际组别 | 原B损失 | 新增C3T项 | 实际半差异范数 | 本轮操作 |
| --- | --- | --- | --- | --- |
| B_free | 原样 | 无 | 自由 | 读取已有Seed0–3固定epoch20权重，不重训 |
| D_free | 原样 | 原0.1 | 自由 | 读取已有Seed0–3固定epoch20权重，不重训 |
| B_fixed | 原样 | 无 | 冻结C0同图同视图R | 新增四个微调种子训练 |
| D_fixed | 原样 | 原0.1 | 与B_fixed相同的R | 新增四个微调种子训练 |

全部端点的StageA初始化均为Seed0 epoch100，四个种子只改变微调随机流。旧普通额外BCE组C不加入本轮；不引入新的损失、教师、视觉资源或搜索。

新组从C0重新初始化，适配器零初始化；不能从已有B/D继续训练。新增总预算为8×1500次更新，已有8个自由范数端点不追加更新。

## 2. 数学及实际前向：PASS_STATIC

令原始Contexts为e+、e−，m=(e++e−)/2、d=(e+−e−)/2、ρ=||d||。冻结C0对相同实际图像视图提供R=||d_C0||。

非零情况下严格使用：

```text
d_hat = R*d/rho
e+_hat = e+ + (R/rho - 1)*d
e-_hat = e- - (R/rho - 1)*d
p_hat = sigmoid(original_probability_generator([e+_hat,e-_hat]))
z_hat = original_compute_concept_embedding(e+_hat,e-_hat,p_hat)
logits = original_c2y(flatten(z_hat))
```

修正量形式与m±d_hat在数学上等价，初始R=ρ时修正为零，保留原e±；没有额外可训练参数。所有概率模块都读取控制后的64维Context，并重新计算概率。原生分类仍是112×32→3584→200。

源码依据：

- [method.py](method.py) `projection`，第174行起：FP64范数/比例，最终FP32 Context误差及方向检查；不是范数上限。
- 同文件 `reference_forward`：独立冻结C0的同视图原生前向与半差异范数；没有使用学生关残差分支替代。
- 同文件 `make_student.FixedNormStudent.forward`：原B的ResNet pool512+CLS768→512残差→原冻结FC1000→112组Context；投影后调用原概率生成器、embedding和head。
- [train.py](train.py) `train_arm`，第133–168行：两视图CLS与实际翻转匹配，C0与学生使用同一拼接图像，基础损失仅接收受控p/logits。
- [models/sscbm.py](../models/sscbm.py) `compute_concept_embedding`，第184行；`predict_task_from_concept_embedding`，第206行：复用原计算函数，不重写分类规则。

原生概率和全部Task CE、概念BCE、Teacher KL、C3T都使用受控Contexts的后继量。未使用spatial分支或绕过概念的分类捷径。训练与末轮评价均施加相同投影。

## 3. 梯度与零值规则：PASS_STATIC；运行核验待完成

对非零d和R：

```text
J = (R/rho)*(I-u*u^T), u=d/rho
grad_raw_d = J^T*grad_d_hat
```

此Jacobian移除径向分量，同时保留按R/ρ缩放的切向通路。未引入straight-through、梯度倍增、学习率补偿或分母epsilon。共享网络和Adam仍可能令原始ρ漂移，故检查的是实际使用的受控Contexts。

| 情况 | 已实现行为 | 数值检查 |
| --- | --- | --- |
| R=0、原始d任意 | 两个受控Context均为同一个m，实际d严格为0；原C3T mask和均值分母不改 | 解析检查覆盖原始d为零与非零两种情况 |
| R>0、原始ρ=0 | 停止，报告批内视图/概念位置；不替换方向、不丢样本 | 必须捕获预期拒绝 |
| 非零极小ρ | 仍用原精确公式；检查比例、前向及VJP有限性 | 固定近零解析样例；训练逐批检查 |
| FP32实际受控范数超差 | 停止；不补epsilon、不放宽容差 | 检查最终Context差，而非临时FP64向量 |

R=0分支的安全分母1仅防止计算未选分支的0/0，非零R分支仍除以原ρ。优化器原有eps=1e−8没有改变；有限差分步长1e−6仅为检查工具，不是投影分母。

数值容差在[protocol.json](protocol.json)预先登记：实际半径相对误差≤1e−5、绝对容差0；m误差atol/rtol=1e−6；方向余弦atol=1e−6。这些阈值仅为固定精度检查，不根据VAL修改。若FP32表示不能满足，应报告技术失败。

C3T原式和权限不变：

```text
q = stopgrad(W_y-W_r) dot (e+_hat-e-_hat)
extra = mean_valid softplus(-t*q)
loss_D_fixed = original_B_loss + 0.1*extra
```

r取受控主视图logits最高非真实类，并停止梯度。W在辅助分支detach；分类CE仍训练head。辅助项不直接到p、probability generator或head，但通过受控Contexts及投影到原始Context生成器、适配器；基础CE/BCE/KL正常更新原native模块。固定半径不等于方向梯度轨迹与自由范数C3T完全相同。

源码依据：

- [c3t/method.py](../c3t/method.py) `direction` 第199行、`extra_loss` 第220行：直接复用原公式、属性mask和有效位置均值。
- 同文件 `derivative_and_route_gate` 第299行：复用对最终e±的条件p偏导及直接梯度权限检查。
- [method.py](method.py) `projection_route_gate`：新增原始e±的链式梯度检查，核验切向Jacobian与m的辅助梯度为零。
- [check.py](check.py) `algebra` 第13行：解析VJP、固定中心差分、零/近零规则。
- 同文件 `native` 第82行：实际原生路径、参数梯度有限性、BCE权限VJP及冻结状态检查。
- [train.py](train.py) `train_arm`：每轮首批及首次有效批检查梯度路径，每批检查实际半径与有限性，保留基础/新增梯度量级和覆盖度。

零切向信号可能有数学原因，不能自动判为程序错误。预定技术小样本若没有任何有效切向信号，入口停止并要求复核，不能为通过而换样本、加直通梯度或修改算法。

## 4. 训练协议及配对公平性：PASS_STATIC_WITH_RECEIPT_GATES

复用已执行的C3T配对训练循环及原B工厂、数据组件、基础损失、冻结检查和梯度诊断；隔离复制循环只插入共同投影、同视图C0半径和审计节点。

- 20epoch×75step=1500次Adam更新；batch64，末批60；每轮4796图、9592视图、600张主视图合法概念BCE。
- native lr=1e−5；head/adapter lr=1e−4；betas=(0.9,0.999)、eps=1e−8、weight_decay=0；无AMP、梯度裁剪、额外调度器。
- 原两视图Task CE、0.05 C0 Teacher KL（温度1）、0.1主视图合法L BCE不变；B_fixed不施加额外BCE或C3T。
- 可训练native 7,892,233、适配器395,264，共8,287,497，新增可训练参数0；名称、形状、优化器组和初始权重与对应旧B逐项核对。
- 原ResNet、FC、BN、未参与native路径的模块及C0参考均冻结。保留每轮及最终冻结参数逐位一致性检查。
- Seed0使用原B0 schedule；Seed1–3使用原B复现保存的schedule。逐批核对图像顺序、视图seed、两视图像素、翻转、CLS、RNG前后SHA等14项收据。不能仅凭“同seed”声称配对。
- 历史B1–3把CLS哈希放在cache_audit.CLS_sha256，B0使用cache_sha256；本实现仅统一读取返回的元数据字段，未改变旧文件或训练协议。
- R从原F0已有两视图C0 Teacher前向中保留，不增加训练中的另一遍C0前向；投影/诊断不调用随机采样。

源码依据：[train.py](train.py) `train_arm` 第21行、`execute` 第404行；[method.py](method.py) `seed_inputs`、`finish_all`；原[c3t_finetune_seeds/train.py](../c3t_finetune_seeds/train.py) `train_arm`；[concept_consistent_reweight/native.py](../concept_consistent_reweight/native.py) `base_objective` 第97行。

是否在本机满足哈希、环境、全部1500批配对和预算门槛，须由用户执行后确认；不能在静态审查中预先宣称已经满足。

## 5. 数据权限、参考及版本：PASS_STATIC_WITH_RUNTIME_GUARDS

C0固定路径：

`clean_baseline/runs/stagea_seed0_numeric_repair/clean_sscbm_seed0_final_epoch100.pt`

历史认证SHA256：`84241643d9765c529fff2eacbc64fa124aedb2211db6015f06fb9dedc5398b8c`。此值来自既有认证记录，本轮助手没有运行重新哈希程序；用户入口会核实实际文件。

仅复用原官方DINO主视图/翻转TRAIN CLS缓存，不下载教师、不提取新特征、不使用probe logits、Patch或旧合成样本。原依赖和旧模型哈希从已有RUN/gate记录写入protocol，用户运行时重验。

C3T类别状态仍由合法600张TRAIN-L、每类3张原标注一致性构造。TRAIN-U概念目标维持NaN，不提取其GT。R只使用图像与冻结C0，不依赖任何概念GT。类级属性的一致投票不代表独立图片级证据。

[method.py](method.py) `Guard`、`data_bundle`、`config`复用既有严格读权限和来源验证；训练阶段不开放VAL数据/旧VAL结果，显式禁止TEST与历史TEST输出目录。原数据权限参考knn_sources.json由原Guard合法注册，未删除权限验证来绕过错误。

VAL仅在8个新epoch20端点及TRAIN冻结诊断完成后，由`evaluate --stage val`开放；无中间VAL、最佳epoch/seed选择。VAL类级概念GT仅用于末轮指标，不进入模型输入、半径、方向坐标或训练。VAL保留既有1198张协议；已知TRAIN3340/VAL3310字节重复在划分审计中记录，不能声称1198张完全内容独立。

## 6. 技术检查与正式运行隔离：PASS_STATIC；RUNTIME_PENDING

1. `check --stage algebra`：CPU小张量，0模型、0更新、无VAL/TEST。源文件/来源收据的读取及哈希仍有I/O成本。
2. `check --stage native`：固定Seed0、epoch1 schedule中首8L+首8U并保留顺序，共16图32实际视图；与C0/原B进行前向回放和梯度检查。没有optimizer、参数更新或性能指标；对同一32视图有多次回放，不能把32当成总forward次数。
3. 全部通过才写`TECHNICAL_CHECK_COMPLETE.json`。正式`train`在runtime/CUDA模型加载前核查此凭证、关键源码与配置、检查产物及TRAIN身份；无凭证、哈希变化或FAIL均停止。没有force/skip入口。
4. 关键训练源码、投影规则、检查脚本、protocol和批准报告纳入技术门槛；评价/导出源码另记哈希，不将合法导出修复伪称重新通过训练验证。
5. 部分输出保留、不覆盖、不自动续训。只允许经人工确认的实现/I/O修复后重新进行技术检查；不能按性能改规则或挑成功种子。

本轮没有执行以上任何一步。因此目前只可先运行技术检查，尚不能声称允许正式GPU训练。

## 7. 末轮机制诊断、汇总及结论边界：PASS_STATIC

[evaluate.py](evaluate.py) `ready`、`load_model`、`references`、`infer`、`execute`：

- 先TRAIN-L600主视图冻结诊断，再一次VAL1198；16个模型均冻结，无训练。
- 共同方向坐标取固定C0的r/W及同一合法相反属性mask，不替换训练head/r。零R/零头差/零方向明确标记，不能补0进入余弦均值。
- 同时记录原始ρ、实际ρ、m、p、当前头差范数、固定C0竞争类native margin，避免把头旋转或m/p补偿误称纯Context转向。
- 四组共享同一C0半径审计。固定组推理需要C0额外前向；自由组只审计该R。C0推理成本如实计入，没有可训练新参数或额外预训练知识。
- 严格加载旧B/D并核对保存VAL逐图ID、logits、概率及分类/概念决策。回放不一致停止，不能覆盖旧结果或拼接预测。
- 逐槽检查实际半径；最终每图每槽R、rawρ、usedρ保存在几何数组，可复算误差。训练逐批检查全部两视图槽位并保存最大误差、最小范数/比例范围、零值计数及异常位置。
- 不读取TEST。

[summarize.py](summarize.py) `execute`仅读冻结导出，给出四组逐Seed指标、200类/112概念指标、逐图配对结果、四种子均值和样本标准差(ddof=1)，以及：

```text
Delta_free = D_free-B_free
Delta_fixed = D_fixed-B_fixed
interaction = Delta_fixed-Delta_free
constraint_on_B = B_fixed-B_free
```

正向Delta_fixed支持“同一实际半差异范数下C3T仍可有效”，不能证明原收益主要来自方向；负向结果也可能受梯度尺度、方向学习难度、m/p/head补偿和输入相关C0先验影响。禁止将增益比解释为方向/范数百分比，禁止用Seed0性能选择是否改变算法。技术PASS与性能验证结果必须分别报告。

## 8. 交付判定

**人工静态审查：有条件PASS。数值与性能：尚未执行、尚无证据。**

本交付严格维持预审唯一设计；任何初始化、范数、梯度、权限或收据门槛失败都应停止并回传failure及相关检查文件，不进入正式训练，不自动修改epsilon、半径、学习率、损失、轮数或种子集合。
