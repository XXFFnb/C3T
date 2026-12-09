# 已冻结DINO-Adapter B：原生概念路径贡献分解

状态：**{{STATUS}}**

未填充占位符的版本仅为报告模板，不含本轮结果。填充后的数值只由所有者执行脚本生成，不代表助手已执行检查。

模型：`{{CHECKPOINT}}`  
Checkpoint SHA256：`{{CHECKPOINT_SHA256}}`  
结果目录：`{{OUTPUT_DIRECTORY}}`

## 固定研究对象与四种条件

同一个已经训练好的B Seed0 epoch20模型，所有权重及BN冻结，固定原VAL1198；无训练、无TEST、无配置选择。该VAL曾用于此前方案比较，本次是事后机制分析，不是新的独立泛化检验。R是**这个B模型内部关闭早期DINO残差的分支**，不是独立训练的F0或C0。B训练期间的DINO共同适应仍可能保留在R所用的共享权重中，因此D-A不是历史B-F0训练收益的分解。

| 条件 | 概念概率 | 正负Contexts | 含义 |
|---|---|---|---|
| A | pR | cR | 同一B模型的无残差路径 |
| B | pF | cR | 只替换概率；这里B是条件名 |
| C | pR | cF | 只替换正负Contexts |
| D | pF | cF | 原始完整DINO-Adapter B |

每组都调用原 `compute_concept_embedding(positive,negative,p)`，按原算术构造`z=p*e_positive+(1-p)*e_negative`，再调用同一个冻结的原生3584→200分类头。“+”不表示简单把概率与contexts相加。模型输入不含任务GT或概念GT，不启用training intervention。

## 正常任务指标与配对变化

{{METRICS_TABLE}}

四组逐图预测、固定竞争类margin及各分支自己的最强竞争类margin见`image_predictions.csv`；六组配对纠错/恶化/净变化见`paired_changes.csv`和`paired_image_changes.csv`。完整200类见`all_200_class_metrics.csv`。

## 对称分解

对同一个标量函数f，定义：

```text
P_base = f(B)-f(A)
C_base = f(C)-f(A)
I      = f(D)-f(B)-f(C)+f(A)

Phi_p = 0.5 * [(f(B)-f(A)) + (f(D)-f(C))] = P_base + I/2
Phi_c = 0.5 * [(f(C)-f(A)) + (f(D)-f(B))] = C_base + I/2

Phi_p + Phi_c = f(D)-f(A)
```

交互I已经各分一半给两条路径，**不能再把Phi_p+Phi_c+I相加**。不把这些量换算成强制相加100%的“因果贡献比例”，因为负值、抵消或接近零的总效应均可能出现。

以下为非线性任务指标的描述性对比，单位为百分点：

{{METRIC_CONTRAST_TABLE}}

准确率/argmax和Macro-F1是非线性统计量。这张表只能描述四个固定条件的有限差分；准确率交互并不等同于embedding或线性logit的交互，更不是相互独立的因果效应。

## 连续表示与固定竞争类别margin

每张图固定r为A分支中除真实类y之外logit最高的类别，四组均计算`s_y-s_r`。不在各组重新选r后把变化当作相同分类边界的线性贡献。各组自己的最强竞争类margin另外输出，仅作描述。

{{MARGIN_TABLE}}

完整组别、均值/绝对值均值、正负分布见`fixed_rival_margin_summary.csv`。逐图、200类及112槽结果见对应`fixed_rival_margin_by_*.csv`。应同时查看全体、A原先错误图片和D新增错误图片；均值可能掩盖相反方向的影响。

线性头允许核对如下逐概念恒等式：

```text
dp = pF-pR; de+ = eF+ - eR+; de- = eF- - eR-
P_base_k = dp_k * (eR+_k - eR-_k)
C_base_k = pR_k * de+_k + (1-pR_k) * de-_k
I_k      = dp_k * (de+_k - de-_k)
zD-zA = P_base + C_base + I
```

再将每个32维块与`W[y,k]-W[r,k]`点积，即得到固定竞争类margin的逐概念分量。正/负context项也分别输出，但没有新增训练臂。这些是指定模型和交换操作下的计算分解，不证明某概念具有真实语义因果作用。

## 概念概率与GT代理的关系

{{PROXY_TABLE}}

使用原VAL的112维**预处理类属性代理**，阈值固定0.5，另报BCE/Brier、正负标签分布、概率变化方向、逐概念/逐图/逐类纠正和恶化，以及按任务纠错状态分组的结果。来源与概念顺序绑定原B数据和源代码。

`proxy_concept_by_task_change.csv`中的分组是事后描述，不用于挑选概念、筛选图片或构造后续训练规则。即使pF更符合类属性代理，也不能据此宣称图片级概念忠实性或解释正确性。Contexts的32维连续值没有相应GT；不能把任务贡献或向量变化大小当成语义定位证明。

## 原生路径、数值重放与冻结审计

- D与原B保存的1198张预测对齐，任务指标及概念代理指标重放；最大logit误差：{{REPLAY_ERROR}}。
- 四组均使用同一个原生概念分类头；D与本次原B forward逐批逐元素重建一致。
- R首批与当前B core的无适配器native forward核对，不加载F0作参考。
- embedding交互恒等式最大误差：{{INTERACTION_ERROR}}。
- 解析逐概念margin与原生四组logits对比的最大误差：{{MARGIN_ERRORS}}。
- 全部参数和BN buffers在前后bitwise一致；无梯度、无optimizer、0次更新。官方DINO CLS使用已认证且匹配实际裁剪图像的只读VAL缓存，不下载或重新提取教师。
- 实际误差、预先固定的浮点容差和检查范围详见`native_path_and_freeze_audit.json`及`full_B_replay.json`。极小或数值不稳定的差值不能解释为实质贡献。

## 范围限制与最终可陈述结论

1. p本来由contexts生成，二者不是天然独立变量；混合pF/cR或pR/cF可能离开原模型联合表示分布。四组只揭示固定表示交换对本分类头的影响。
2. R不是F0，D-A不是B-F0；不能用本审计把独立训练协议的性能差直接分配给p或contexts。
3. 连续margin的对称分量与准确率对称对比必须分别解读。描述哪条路径在该固定计算对比中变化更大，可以；声称独立真实因果贡献，不可以。
4. VAL存在既有TRAIN3340/VAL3310同类同字节重复：1198为主结果，另报`VAL1197_duplicate_sensitivity.csv`，不声称VAL内容完全独立。
5. 不访问TEST，不调整模型，不依据本次结果继续选择模型或改变损失。
6. 如果数值重放失败或缺少`COMPLETE.json`，本报告不作为完整实验结果解释。

{{ASSISTANT_EXECUTION}}

需要研究者据数据填写的判断：  
- 在固定A竞争类margin、A错误样本和实际逐图纠错三者中，概率与Contexts的证据是否一致：________。  
- 交互是否主要表现为正向、负向或不同图片相互抵消：________。  
- 任务变化与类属性代理变化是否一致，以及代理标注带来的限制：________。  
- 能够支持的固定模型机制描述，以及仍无法判断的独立语义因果解释：________。
