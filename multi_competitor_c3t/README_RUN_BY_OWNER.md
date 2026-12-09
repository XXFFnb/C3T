# Multi-Competitor C3T：由项目所有者运行

代码目录：

`/home/ubuntu/PycharmProjects/SSCBM-D-CGFS/multi_competitor_c3t/`

默认结果目录：

`/home/ubuntu/PycharmProjects/SSCBM-D-CGFS/multi_competitor_c3t/runs/stagea0_ft0123/`

**本交付只完成代码与人工静态核对。没有运行检查、训练、评价或打包。必须先完成阶段1/2并得到技术PASS，才能进入正式训练。** 本说明中的所有命令均由你本人运行。

## 文件与固定实验

| 文件 | 用途 |
| --- | --- |
| objective.py | 原生Top-3选择、合法mask、M/S归一化、解析梯度及覆盖/冲突诊断 |
| method.py | 原组件复用、数据/来源/权限、四seed输入与完成门槛 |
| check.py | CPU解析与TRAIN-only native数值门槛，0更新 |
| train.py | M/S配对微调，四个seed共8个端点 |
| evaluate.py | 冻结TRAIN方向诊断、固定epoch20统一VAL评价 |
| summarize.py | 保存结果汇总、停止判定与轻量结果ZIP |
| protocol.json | 已批准的唯一固定设置、旧来源/端点身份 |
| STATIC_REVIEW.md | 静态审查、源码依据、数值待验证项 |
| __init__.py | 无运行副作用的包入口 |

M：原B损失+0.1×Top-3全批有效三元组均值。

S：原B损失+0.1×同一Top-3合法覆盖、同一每(i,k)总系数，仅重复首个合法竞争证据。

原D：已有Top-1 C3T epoch20，只读，不重训、不续训。

全部新端点从同clean StageA0 epoch100初始化；微调Seed0–3不是四个独立StageA。每臂20epoch×75步=1500更新。无范数投影、KD、新视觉资源或额外损失；不读取TEST。

## 依赖与身份要求

沿用原B/C3T已成功运行的虚拟环境及原项目，不安装新依赖，不重新下载或提取DINO：

- clean C0：`clean_baseline/runs/stagea_seed0_numeric_repair/clean_sscbm_seed0_final_epoch100.pt`。
- 原B TRAIN原始/水平翻转CLS缓存：`dino_sscbe/runs/seed0/TRAIN_DINO_views.npz`，对应TRAIN身份、合法L名单及112维概念映射。
- 原B Seed0–3的schedule、逐批输入/视图/CLS/RNG收据、环境与训练审计。
- 原C3T类别属性文件及合法600张L身份；原F0基础协议、原B和C3T源码。
- 原D Seed0：`c3t/runs/seed0/D/model_epoch20.pt`。
- 原D Seed1–3：`c3t_finetune_seeds/runs/stagea0_ft123/finetune_seedN/D/model_epoch20.pt`。
- 原D四seed保存的VAL预测及原VAL CLS缓存，仅在最终阶段允许使用。

旧来源SHA已从已有RUN/gate记录写入protocol，入口会核验真实文件；助手没有自行运行重新哈希。任何缺失/变动均停止，不用其他权重或缓存冒充，不自动重训旧组。环境不符也停止，不默默改变数值协议。

本包依赖原项目组件，不是替代完整仓库的独立训练框架。

## 阶段1：CPU解析技术检查

```bash
cd /home/ubuntu/PycharmProjects/SSCBM-D-CGFS && .venv/bin/python -B -m multi_competitor_c3t.check --stage algebra
```

成功输出：`ALGEBRA_PASS`。文件：`ALGEBRA_CHECK.json`。

只用小张量与微型线性head，不加载真实SSCBM/backbone模型，0更新。检查合法mask、不同名次有效数量、部分/全空、U NaN、未知/无相反属性、确定性并列、重复不变性、解析梯度、稳定softplus以及预期的相反/三方向梯度抵消。

配置核验仍会读取原来源文件并哈希，不能把它理解成完全无文件I/O或保证瞬时完成。失败就停止，不进入阶段2/3，不改变公式或容差。

## 阶段2：TRAIN-only GPU原生技术检查

仅在阶段1成功后执行：

```bash
cd /home/ubuntu/PycharmProjects/SSCBM-D-CGFS && .venv/bin/python -B -m multi_competitor_c3t.check --stage native --device cuda:0
```

固定取原Seed0 epoch1 schedule首8L+首8U并保留顺序，16图32实际视图，多次C0/native回放及VJP；不按分类错误或margin挑样本，不计算准确率。

验证原B零适配器/C0初始化、原生3584维head回放、真正原Top-1代码的K=1一致性、三份复制loss/梯度不变性、M/S解析梯度与直接参数权限、合法BCE位置、总梯度有限性及BN/参数不变。

K=1的r/mask/t/W/q/M loss必须精确一致；梯度及重复累加采用protocol预先登记的浮点容差。相同数学目标不等于所有FP32求和逐位相同；失败时不能自动放宽。

该阶段无optimizer、0更新，不读VAL/TEST。成功输出：

`TECHNICAL_CHECK_PASS optimizer_updates=0`

主要输出：

```text
NATIVE_CHECK.json
TECHNICAL_CHECK_COMPLETE.json
RUN.json
resolved_protocol.json
source_snapshot/
TRAIN_INPUTS.json
TRAIN_manifest.csv
concept_order.json
TRAIN_ONLY_PREFLIGHT.json
TRAIN_L_attributes.npz
TRAIN_L_attribute_members.csv
TRAIN_L_class_attributes.csv
TRAIN_only_class_pair_coverage.csv
TRAIN_only_class_coverage.csv
FROZEN_TRAIN_L_IDENTITY.json
```

**只有两个检查JSON均PASS且TECHNICAL_CHECK_COMPLETE有效，才可训练。** 技术probe无多证据覆盖/新增名次有效VJP时停止并回传，不换样本、不制造梯度。技术PASS不证明性能有效，也不保证所有竞争约束兼容。

任何FAIL：保留`failure_check_*.json`及已有检查产物，先复核。不要执行正式训练，不调K/权重/温度/归一化/学习率或容差。

技术FAIL会另写`failure_TECHNICAL_LOCK.json`，该目录后续检查和训练均被锁止，即使有旧PASS文件也不放行。不要删除锁或改tag绕过；先回传复核，只有你明确批准实现/I/O修复及重新检查后，才另行准备新输出。

## 阶段3：正式配对训练，四seed共8个端点

仅在阶段2技术PASS后由你单独执行：

```bash
cd /home/ubuntu/PycharmProjects/SSCBM-D-CGFS && .venv/bin/python -B -m multi_competitor_c3t.train --seed all --arm all --device cuda:0
```

按Seed0、1、2、3各训练M/S，1500更新/臂。原D不重训。先核查技术凭证及关键源码，再加载GPU模型；缺失/失败/代码变动会拒绝启动，没有force或skip。

如果希望分seed顺序运行，分别执行以下命令，仍须完成全部8个端点才开放VAL：

```bash
cd /home/ubuntu/PycharmProjects/SSCBM-D-CGFS && .venv/bin/python -B -m multi_competitor_c3t.train --seed 0 --arm all --device cuda:0
```

```bash
cd /home/ubuntu/PycharmProjects/SSCBM-D-CGFS && .venv/bin/python -B -m multi_competitor_c3t.train --seed 1 --arm all --device cuda:0
```

```bash
cd /home/ubuntu/PycharmProjects/SSCBM-D-CGFS && .venv/bin/python -B -m multi_competitor_c3t.train --seed 2 --arm all --device cuda:0
```

```bash
cd /home/ubuntu/PycharmProjects/SSCBM-D-CGFS && .venv/bin/python -B -m multi_competitor_c3t.train --seed 3 --arm all --device cuda:0
```

不要对同一输出目录并发写入。每臂重新从C0初始化，重置对应微调seed，逐批匹配已有B的样本、视图、CLS和RNG；完成端点只读复用，部分端点不自动续训或覆盖。

M/S在同一模型状态共享支持及总质量，独立训练后r/mask可能变化，不承诺全程mask一致。旧普通BCE对照不加入本轮。

每轮首批增加只读梯度探针，不增加Adam更新；确有额外VJP计算成本。日志包含分名次覆盖、M/S同状态潜在loss、实际系数单位和不同证据数、Context范数、梯度与冲突。S的重复权重不能当成多个新标签。

全部成功后生成`ALL_TRAINING_COMPLETE.json`。只有Seed0完成时无法评价VAL，也不能据其表现改方案。

## 阶段4：末轮冻结TRAIN方向诊断

```bash
cd /home/ubuntu/PycharmProjects/SSCBM-D-CGFS && .venv/bin/python -B -m multi_competitor_c3t.evaluate --stage train --device cuda:0
```

这里`--stage train`表示读取原TRAIN-L600做冻结诊断，**不是训练**。所有参数冻结、0更新。

用共同C0头/r及相同合法属性mask比较12个D/M/S端点；在每个模型相同输出上同时诊断M/S覆盖、权重和loss，记录方向、范数、p与native margin。对原D计算的Top-3是事后诊断，不改变其原Top-1训练身份。

输出`train_diagnostic/`与`TRAIN_DIAGNOSTIC_COMPLETE.json`。这些TRAIN内结果不能代表未见图像泛化。

## 阶段5：固定epoch20统一VAL评价

```bash
cd /home/ubuntu/PycharmProjects/SSCBM-D-CGFS && .venv/bin/python -B -m multi_competitor_c3t.evaluate --stage val --device cuda:0
```

只读原VAL1198与原确定性CLS缓存，不读TEST。原D严格加载、回放历史逐图logits/概率及任务/概念决策，ID或身份不一致立即停止，不覆盖旧结果、不拼接预测。

模型推理不接收概念GT；VAL类级属性只用于末轮指标，不能称图片级概念忠实性。保留已知TRAIN/VAL字节重复审计。

输出`evaluation/`与`VAL_COMPLETE.json`。完整收集后再次调用只核验产物并复用，不重复推理。部分失败保留，不静默改模型/epoch或重试选结果。

## 阶段6：只读汇总与停止判定

```bash
cd /home/ubuntu/PycharmProjects/SSCBM-D-CGFS && .venv/bin/python -B -m multi_competitor_c3t.summarize
```

主报告：

`/home/ubuntu/PycharmProjects/SSCBM-D-CGFS/multi_competitor_c3t/runs/stagea0_ft0123/summary/SUMMARY.md`

主要文件：

```text
DECISION.json
SUMMARY.md
VAL_metrics.csv
VAL_paired_deltas.csv
VAL_paired_image_changes.csv
VAL_image_predictions.csv
VAL_all_200_class_metrics.csv
VAL_all_200_class_deltas.csv
VAL_class_level_112_concept_metrics.csv
group_mean_sample_std.csv
paired_mean_sample_std.csv
TRAIN_L600_fixed_coordinate_geometry.csv
TRAIN_L600_class_coverage.csv
M_S_training_curves.csv
VAL1197_duplicate_sensitivity.csv
summary_audit.json
```

报告D/M/S逐seed Overall、Macro-F1、Balanced、Worst、类级概念Accuracy/Macro-F1；M-D/M-S/S-D配对纠错/新增错误/净变化；四seed均值和样本SD(ddof=1)。fraction列为0–1、`*_pp`为百分点、`mean_percent`为百分数。

最低正向条件为四seed平均M-D与M-S的Overall/Macro-F1四项均>0；任一不满足即输出：

`NO_GO_STOP_ROUTE_NO_TOPK_WEIGHT_OR_TEMPERATURE_SEARCH`

正向也只是固定设置经验信号，不自动代表显著、纯方向因果贡献或独立StageA泛化。VAL1197敏感性仅从同一预测数组计算，为次要结果，不能用来挑模型。

## 阶段7：完整轻量结果打包命令

确认统一评价及汇总完成后，由你执行：

```bash
cd /home/ubuntu/PycharmProjects/SSCBM-D-CGFS && .venv/bin/python -B -m multi_competitor_c3t.summarize --bundle
```

只读已有导出，不再加载模型或读取原数据集。ZIP排除checkpoint、图片、DINO/CLS缓存及教师权重，包含代码、批准报告、冻结源码快照、检查凭证、全部新臂审计/训练收据/覆盖数组、最终预测/几何数组、汇总与SHA清单。原权重和缓存继续在本地原样保留。

**运行后应生成的压缩包绝对路径：**

`/home/ubuntu/PycharmProjects/SSCBM-D-CGFS/multi_competitor_c3t/runs/stagea0_ft0123/MULTI_COMPETITOR_C3T_RESULTS_LITE.zip`

旁边生成`BUNDLE_COMPLETE.json`，记录ZIP SHA256和大小；ZIP内有`BUNDLE_MANIFEST.json`。程序也会打印`DELIVERY_ZIP`及完整路径。**该ZIP目前尚未生成，须你运行以上命令后才存在。**

请回传这个ZIP；无需上传大checkpoint或CLS缓存。已完成ZIP再次调用仅核验后复用，不覆盖。部分ZIP保留，不能为交付而无提示删除或覆盖。

## 失败与输出标签

- 所有失败保存在本结果目录的`failure_*.json`，不得删除后冒充无失败。
- 缺失/失败技术凭证必须停止正式训练；不改数学目标、0.1、K、预算、mask或梯度路径。
- `--run-tag NAME`仅创建本目录下独立输出；所有阶段必须使用同一tag，不是新seed/算法，不得用于丢弃不利结果。
- 纯汇总导出失败可用`summarize --summary-tag summary_export_repair`写新导出目录，不重新训练/推理；保留原失败。技术/训练关键源码改变则凭证失效，不能靠改tag绕过验证。
- 冻结TRAIN诊断会额外使用C0前向及12个端点的只读前向；新增梯度审计有计算成本。没有实测时长或显存承诺。
- 局部负余弦不等于严格不可行；近反向标志不是冲突修复阈值。所有覆盖/范数/梯度诊断只用于报告，不反向改变训练规则。
- 没有TEST运行命令，不得用历史TEST结果选择新设置或决定继续搜索。
