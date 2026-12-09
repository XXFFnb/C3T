# 人工文件级静态审查；未执行程序

## float32 审查中断修复

用户日志显示 RW 第一轮尾批的跨设备权重差异最大2.3841858e-7，略超写死的2e-7门槛。修改为float64 CPU参考与4个float32 eps的相对核对（atol=0），不改变实际CE权重或任何训练超参数；原始样本权重仍逐元素精确核对。断言前移至Adam更新之前，每批及全程最大实际误差入审查记录。只对日志标量detach，不改变loss或native forward计算图。新增run-tag只提供隔离输出目录，旧失败记录/F0结果不覆盖；修复命令完整重跑同一协议，不实现半轮optimizer续训。助手未执行该修复的任何程序验证。

助手只阅读和编辑文件，没有执行shell、Python、CPU/GPU训练/推理/分析/验证/自检，没有声称AST或数值检查已运行通过。以下是源码层面的检查依据；已编写的程序检查只由用户命令执行。

1. `native.py` 的完整clean恢复、trainable scope、backbone/BN冻结、native_forward、原native路径核验和梯度范数函数直接保留Concept-Faithful F0。没有对比损失或新网络。`base_objective`仅改CE的逐图权重与batch均值归一化，TeacherKL与合法L主视图BCE源码保持原定义。
2. `data.py` 的合法L成员/身份清洗、两视图类、CenterCrop/Normalize及flip、随机种子、shuffle/DataLoader和原始VAL权限代码均沿用F0。原型权重函数从不接收VAL；TRAIN-U的attribute_label不提取，U只保留NaN。旧5类/target-base配置已从本实验移除。
3. `weights.py`只接收TRAIN清洗数据和冻结Teacher预测。每类L均值、真实类相对最强非真类margin、每真类q25(linear)、严格距离条件和1/2权重均按固定规则书写。112维均方欧氏距离无mask或归一化；RW只在每类全部TRAIN内按CW数量固定随机抽样，不强制分离或重抽。
4. 权重计划在创建任何新Adam训练臂之前完成、写盘并封存SHA。计划提前输出200类/逐图/按batch归一化统计，并对原始与有效权重差异进行门禁；退化直接停止，不调整阈值或权重。
5. `run.py`新F0/RW/CW各自严格恢复同一StageA全参数并创建同样Adam。数据/种子/增强SHA、1500步、每图20次、每类权重2真实计数逐轮核验；权重只传入CE，不影响BCE/KL。不调用已退休的实验代码或读取历史已训练模型。
6. `evaluation.py`仅在全部新臂固定epoch20完成后导入/调用。配对指标按相同VAL图片位置、标签与ID计算，纠错减新增错误核对总体准确率差。只读原C0参考用于最终严格重放，不反向选择权重或超参。已知历史同类重复图片身份仅用于最终划分审查/敏感性报告。
7. 写入路径全部为新目录；运行门禁拒绝TEST、提前VAL、历史trained checkpoint或特征缓存及对历史项目文件写入。原clean模型及一切历史实验结果不改。

已编写但助手未执行：新源码AST解析、F0核心/增强/权限合同AST对照、无对比模块检查、主视图BCE不变及batch-mean任务权重合同、固定参数/权限检查；以及用户运行时的Teacher严格恢复、真实梯度/冻结状态/实际加权曝光、数值稳定、耗时显存与最终VAL评价。
