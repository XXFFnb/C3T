# AwA2 TRAIN-L Resampling Implementation Audit

本次新源码仅在`awa2_c3t_fast/resampling/`。未改动原训练实现、既有checkpoint/指标或论文。可行性数值及采样定义见根目录`AWA2_CONCEPT_RESAMPLING_FEASIBILITY.md`；完整GPU命令见同目录`RUN_BY_OWNER.md`。

## 已完成检查

1. CPU确定性重放FT0–FT3全部采样：20×29,773位置、9,320物理更新；逐位置class_id不变；每batch≥1个授权L；batch内无重复图；原L曝光保留；类内donor新增曝光差≤1；所有U图均仍被训练曝光。
2. 对照初始化：相同StageA100 checkpoint（即StageA0来源）；seed0 Student零adapter构造、原冻结范围及原Adam工厂复用。
3. 损失/分母：新S-C与原C、S-E3与原E3在同一输入上损失逐位相同；全参数梯度用`rtol=1e-6, atol=1e-8`核对通过。沿用CE两视图均值、KL batchmean、BCE合法L×85均值及C3T有效triples均值；没有除以新分母或额外乘采样系数。
4. C3T路径：rival、head权重与极性仍detached。真实CPU样本的C3T梯度只流经context和adapter共享上游；head与probability直接梯度为0，teacher无梯度。S-C施加的C3T梯度为0。
5. 6更新/260曝光的微型合成fixture：重复样本跨batch曝光计数正确；持久化checkpoint后模拟中断，恢复后的模型参数与连续执行逐位一致；未提交trace归档/恢复通过。
6. 新源码均通过内存编译检查。生产入口在新进程中先安装原guard，再导入数值库；真实TRAIN四样本CPU入口完成，guard拒绝事件0。
7. 两组正式运行之前必须具有匹配当前源码的CPU smoke及ENTRY_CPU_CHECK收据。训练仅开放FT0；评价要求两组全预算epoch20及相同初始化、采样、缓存、优化设置全部封存后才能打开固定VAL。

## 可复核收据

- `awa2_c3t_fast/runs/awa2_concept_resampling_feasibility/FEASIBILITY_COMPLETE.json`。
- `awa2_c3t_fast/runs/awa2_concept_resampling_feasibility/CPU_SMOKE_PASS.json`。
- `awa2_c3t_fast/runs/awa2_concept_resampling_ft0/RESAMPLING_READY.json`。
- `awa2_c3t_fast/runs/awa2_concept_resampling_ft0/ENTRY_CPU_CHECK.json`，初始模型state SHA256：`9eb0999f9fd5f269961d2c28bb34a1092b5bdb1637b10f7cdf3fb7da13163ec6`。
- 同run下`access_audits/resampling_cpu_entry_*/EXIT.jsonl`：success=true、denied_requests=0、TEST_opened=false。

真实CPU检查未调用GPU或optimizer.step。合成fixture仅优化微型线性模型以检验引擎恢复，不是AwA2正式训练。训练和固定VAL评价仍待所有者执行，因此没有新的五项实验指标，也没有性能结论。

既有结果当前身份：旧全实验`evaluation/RESULTS.json` SHA256=`17d533ca43067c0b6fc22b5c1f27501183fbc9ef285644f151d3eb87316913b2`；旧E3 FT0同名文件SHA256=`01130e5133b3f4a9880d1d1f36482a69ec51a7492272df9cb97bb7cec9ab43b2`。

总任务类别直方图逐位置不变，但L监督类别组成随TRAIN分布重新分配：FT0每类L曝光76–358次、对原均匀分布总变差距离0.134907。该变化在S-C/S-E3之间完全匹配。新增监督频率、累计监督量、L类别组成同时改变；本设计可比较新采样下的C3T增量及描述性交互，不能单独识别频率与总剂量。FT0仍是开发种子，不能作为独立验证。
