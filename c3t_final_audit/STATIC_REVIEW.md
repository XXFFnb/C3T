# C3T固定TEST复核与VAL范数匹配：人工静态审查

结论：**PASS_MANUAL_STATIC_WITH_OWNER_RUNTIME_GATES**。初版交付后，用户终端已显示TEST预测及报告完整完成；本次不重跑或重写TEST。VAL在图片身份清单权限检查处中断，本次只修复该I/O缺陷；修复后的VAL运行仍待用户执行。**助手没有执行shell、Python、检查脚本、模型加载、推理或训练，也没有读取TEST图片、原始标签文件或逐图预测容器。** 下列哈希均抄录自既有审计，不是助手重新计算所得。

## 1. 冻结对象与可追溯证据

| 对象 | 项目内路径 | 历史SHA256 |
| --- | --- | --- |
| B Seed0 epoch20 | `dino_sscbe/runs/seed0/B/model_epoch20.pt` | `39600ff064b927fce36dfdbac6cdbd7327794b8c584d8d31c50a072fa2062eb7` |
| C3T D Seed0 epoch20 | `c3t/runs/seed0/D/model_epoch20.pt` | `c5bb2f07f7671db8d0e3be875a19f7ff9b2efa05b6ff22b4cec52ad335e535b7` |
| 原TEST预测容器 | `pce_sscbm_final_test/runs/seed0_test_once/TEST_predictions.npz` | `8280964147648587a8b2ab44adb08bf05747f16817558b9e6831667b04d0fbfa` |
| 原TEST逐图身份清单 | 同目录 `TEST_manifest.csv` | `f15e67514a6c6884a72466b54aad6a42cbe1dbc091d8449dab41e3747706ab10` |
| 原TEST原始pickle | `data/CUB_200_2011/class_attr_data_10/test.pkl` | 既有首读指纹：`bacb03f72e5a9bc0bfe7c882b5d39ad62cab42b7ddf6f4eaba8cf25d9464ea49` |

依据为原TEST目录的 `DELIVERY_INPUT_SHA256.json`、`PREDICTIONS_COMPLETE.json`、`TEST_first_read_fingerprint.json`、`native_and_freeze_audit.json`，以及 `c3t/runs/seed0/ALL_TRAINING_COMPLETE.json`。没有打开上表NPZ、逐图CSV或TEST pickle来伪称已检查实际配对。

原 `report/TEST_metrics.csv` 已有B记录为4490/5794，Overall=0.7749395926820849，Macro-F1=0.7762252427624603。新脚本固定此原B基准，不用77.4940的四舍五入数代替原始配对预测。

原审计已经记录项目TEST暴露，本轮也明确披露；本次只能称为**冻结模型的TEST复核**，不能称为全新盲测。源码约束只能保证本轮没有TEST选择分支，不能证明未记录的历史人工决策从未受TEST影响。

## 2. 逐项审查

本表中的新文件路径均相对于 `c3t_final_audit/`。

| 项目 | 源码依据 | 人工静态结论／待运行边界 |
| --- | --- | --- |
| 不修改方法、训练配置或checkpoint | `protocol.json` 固定B/D SHA、epoch20、原1500更新及新增更新0；`common.py:205 config`、`:253 load_students` | PASS：只加载已有权重；没有optimizer、backward或训练入口。C3T0.1不被重设 |
| 严格加载与模型身份 | `common.py:253 load_students` 复用 `c3t/evaluate.py:12 load_final` | PASS：原core450个张量、adapter4个张量strict=True，校验full-state SHA、CleanSSCBM类型、200×3584 head、冻结FC1000×512、112×32布局；不使用strict=False |
| 原生概率与正负contexts来源 | `dino_sscbe/method.py:244 make_student`，新 `common.py:280 native_gate` | PASS：同一真实图像的原B/C3T原生分支；没有spatial p替换、额外视觉分类头或GT输入 |
| 原native embedding与头 | `models/sscbm.py:184 compute_concept_embedding`、`:206 predict_task_from_concept_embedding`；新 `native_gate` | PASS：实际调用原模型函数，逐批重建native z和c2y logits要求一致，不自行改写原模型 |
| TEST沿用旧确定性图像协议 | `evaluate_test.py:41 train_only_gate`、`:102 infer` 直接调用 `pce_sscbm_final_test/evaluate.py:61 images_loader` | PASS：旧CenterCrop299内容、学生Normalize(.5,2)、DINO Resize224 BICUBIC及官方归一化；batch64、无shuffle/AMP，官方CLS；当前B回放仍须运行通过 |
| TEST划分和类/ID验证 | `evaluate_test.py:154 execute` 调 `pce_sscbm_final_test/common.py:230 load_test_once` | PASS：只在新开始标记后读取TEST与官方注册表；固定既有pickle SHA和注册表SHA、官方5794完整成员、200类及原始顺序 |
| 与原B的严格逐图配对 | `evaluate_test.py:72 pair_saved_B` | PASS设计：原/新manifest字节SHA及所有行一致；ID、顺序、任务标签、概念GT、重复内容mask逐元素一致。无sort、join、取交集、补样或替换分支；实际数组匹配尚未执行 |
| 当前预处理与旧预测数值一致性 | `evaluate_test.py:102 infer` | 全部B任务top1与概念二值预测必须相同，p/logits用原认证容差比较；基准保留旧保存数组。若回放失败，停止且不保存完整D结果或导出配对指标 |
| TEST概念GT只作报告 | 原 `load_test_once` 检查112维二值、类内常量；新 `infer` 模型输入仅images/CLS，`report.py:103 export` 才算指标 | PASS：不传类别GT或概念GT入模型，不启用随机training intervention；指标命名为ClassLevel proxy，不能当图片级Oracle |
| TEST不用于选择 | TEST入口仅preflight/execute-once/export-only/device/report-tag；无epoch/方法/损失可调项 | PASS：固定D，B仅回放对照；无F0/C/P1/P2新候选，无中途TEST指标或停止择优。结果不支持也不能换模型 |
| VAL分析与TEST访问隔离 | `common.py:104 Guard`；`norm_match.py:13 train_identity_only`、`:29 val_inputs` | PASS设计：VAL入口拒绝TEST文件、注册表及旧/新TEST结果目录；只用TRAIN身份元数据作划分审计，不读TRAIN图片、TRAIN pickle或概念目标 |
| 同图片同概念的双向范数目标 | `norm_match.py:125 execute` 对同批B/D输出调用`:82 matched` | PASS：D→B与B→D按相同image_id及槽位一一对应；m、p、方向、各自分类头保持源模型设置，全部112槽参与 |
| m/d与原生式数值一致 | `norm_match.py:55 materials`、`:82 matched` | PASS设计：直接用原始e+/e−构造m/d，没有除以p；float64核对公式，回到原float32 head；原始重构还要求logits容差与top1一致。实际残差待运行 |
| 零范数、近零与epsilon | `norm_match.py:85 matched`，`report.py:20 export_norm` | PASS：固定eps=1e-12；零源不造方向，零目标置零，近零按固定式计算并导出所有异常槽/目标误差。无样本排除、eps调整或缩放搜索 |
| Context与margin报告 | `report.py:20 export_norm` | PASS：输出m/d、正负contexts、z范数分布；r为原B最高非真实类，全条件固定，margin在float64中从保存logits计算，逐图与有符号/绝对变化同时给出 |
| 无权重或BN更新 | `common.py:293 unchanged`；两个推理入口均torch.no_grad | PASS设计：参数requires_grad=False、BN eval、前后state SHA相同；TEST额外检查官方DINO冻结。实际检查由用户执行 |
| 指标公式与数据整理 | `report.py:103 export` 复用 `concept_consistent_reweight/evaluation.py:13 task_metrics` 及concept_metrics/compare | Overall、200类Macro-F1/Recall Balanced、Worst、类级概念accuracy；逐图纠错/新增错误/净变化及200类accuracy/F1。整理只读已保存结果，不加载模型或原始数据 |
| 历史文件保护 | `common.py:155 Guard.audit` 限制全部写操作到当前任务的新目录；新文件独占创建 | PASS设计：旧代码、配置、checkpoint及结果不写；中断现场保留，不删标记自动重试，不用修复导出来重选模型 |

原TEST预处理、划分检查与已存在的B权重可静态追溯；用户已提供TEST完成终端记录，助手未重新执行或读取其逐图数据。VAL修复后的实际运行仍为PENDING_OWNER_EXECUTION。若身份或数值校验失败仍会停止，不提供拼接结果。

## 3. 范数匹配的数学与零值边界

原生式由直接代入得到：

```text
p*(m+d)+(1-p)*(m-d) = m+(2p-1)*d
d_matched = d_source * target_norm/(source_norm+eps)
```

对非零源，比例非负；目标也非零时方向保持。带eps时：
`norm(d_matched)=target_norm*source_norm/(source_norm+eps)`。
因此它是给定公式的近似范数匹配，不冒称数学上的完全等范数；目标误差全部输出。

- source_norm=0、target_norm>0：不存在可保留的源方向，保留零并标记“不可匹配”。应用scale记为0，不填随机方向。
- source_norm=target_norm=0：保持零；方向未定义。
- source_norm>0、target_norm=0：d置零；不声称零向量仍有可观测方向。
- 0<source_norm<=eps：仍按固定式，记录epsilon衰减，不换公式、不剔除图像。

干预后e+=m+d_matched、e−=m−d_matched，p保持源模型原值。使用源模型的原compute_concept_embedding和原c2y，不重算p、不训练头。两方向的head各自保持冻结；即使竞争类别ID相同，也不能把不同模型的margin尺度直接视为同一个因果量。

## 4. 数据及结论边界

原TEST已审计为5794完整官方记录，历史字节审计未发现其与TRAIN/VAL重合；本轮仍要按原manifest和图片SHA验证。这不排除近重复或与DINO外部预训练数据重叠。

VAL原1198包含既有同类TRAIN/VAL重复字节记录，旧loader会再次核实并写入审计。本轮不按结果剔除或更改主集合，不声称VAL内容完全独立。当前两项没有训练过程，TEST GT不进入推理，VAL标签不决定任何缩放目标或超参数。

**范数匹配是训练后敏感性分析；不能独立证明Context范数变化的因果贡献，也不能替代公平训练期范数控制。** 改变d还会改变z分布与已学习分类头的配合；下降/上升都只按冻结模型敏感性报告。不因结果修改算法或追加实验。

现有四个微调Seed属于同一个StageA0，当前这两项只使用Seed0；不将它们改称独立StageA或新盲测。本次没有生成新的TEST/干预性能值，也未承诺C3T TEST提升。

完整用户命令、输出位置与回传文件见 [README_RUN_BY_OWNER.md](README_RUN_BY_OWNER.md)。

## 2026-11-11 I/O修复复核

直接原因：原 `concept_consistent_reweight/data.py:238 load_val_for_evaluation` 要读取认证StageA的 `config["image_reference"]`，但新Guard没有登记此路径，因而在VAL模型前向开始前停止。此次新增的只有这一文件的只读权限，未放开整个StageA目录，也不允许读取 `knn_provenance.npz` 或邻居数组。

身份JSON路径：`clean_baseline/runs/stagea_seed0_numeric_repair/knn_sources.json`；历史SHA256：`ca0bc4d4c7202424c36ec78f8f425e3970a6695c2214a3fbf2b9b93f3ad02d53`，来源为该StageA目录既有 `delivery_sha256.txt`。`common.config` 同时核对其路径与冻结B的image_reference字段以及实际SHA；本机诊断结束还再次核对SHA。本诊断只沿用其中的图片 `input_sha256`，没有启用KNN计算或读取概念监督。

原失败目录和TEST结果全部保留。新增 `--run-tag guardfix1` 只将VAL输出改为 `val_norm_match_guardfix1/`，不传给模型、随机数、数据或范数函数；TEST禁止使用run-tag。范数公式、eps=1e-12、四个条件、权重与头、GT权限均不改变。整理脚本透传同一run-tag，避免导出回旧失败目录。该修复仅经人工源码核对，未由助手执行。
