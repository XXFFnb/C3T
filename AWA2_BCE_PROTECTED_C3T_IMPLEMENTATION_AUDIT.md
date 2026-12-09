# AwA2 BCE-Protected C3T：数学、实现与 CPU 审查

日期：2026-11-20。范围：FT0 的 P 与 N，固定 epoch20。结论：当前实现通过静态审查、合成 CPU smoke test，以及真实 TRAIN 上的只读梯度预审；已准备本机运行命令。**本次没有运行 GPU，没有在真实 TRAIN 数据上执行 optimizer.step，尚无 P/N 正式训练或评价结果。**

准备目录为 `awa2_c3t_fast/runs/awa2_bce_projection_ft0_v2`。之前的 `awa2_bce_projection_ft0` 仅为早期 CPU 准备目录，保留原样，本次命令使用 `v2`。

## 1. 冻结的假设与对照

检验共享 context/adapter 上 C3T 与 BCE 的方向冲突是否限制收益。沿用 [重采样失败诊断](AWA2_C3T_RESAMPLING_FAILURE_DIAGNOSIS.md) 的局部梯度证据，不把相关性当作已确认的因果机制。

| 组别 | 训练干预 | 本次处理 |
|---|---|---|
| S-C | CE + 0.05 KL + 0.20 BCE，无 C3T | 复用已有 FT0 结果，不重训 |
| S-E3 | S-C + 0.025 原始 Top-3 C3T | 复用已有 FT0 结果，不重训 |
| P | 保留 S-C 梯度，只投影 C3T 的冲突分量 | 新增一个完整 FT0 |
| N | 保留 S-C 梯度，保持原 C3T 方向，逐模块匹配同状态 P 范数 | 新增一个完整 FT0 |

P−N 为方向干预的主要对照；P−S-E3 同时包含方向变化与范数变化，不能单独用它宣称投影机制有效。P/N 参数轨迹分叉后，N 在**自身状态**计算匹配范数；不能声称两次实际训练全程累计辅助范数相等。两次训练每步都同时记录同状态的 raw/P/N，用于明确区分方向与剂量。

## 2. 数学定义与实际优化含义

令 `m` 分别表示所有 context generator 参数组成的一个完整向量，以及所有 adapter 参数组成的一个完整向量。**不是按单个 tensor、单个概念、单层分别投影。**

\[
L_{base}=CE+0.05KL+0.20BCE_L,\qquad
g_B^m=\nabla_m(0.20BCE_L),\quad
g_T^m=\nabla_m(0.025C3T_{Top3}).
\]

\[
\alpha_m=\begin{cases}
\langle g_T^m,g_B^m\rangle/\|g_B^m\|^2,
&\langle g_T^m,g_B^m\rangle<0\ \land\ \|g_B^m\|>0,\\
0,&\text{其他情况},
\end{cases}
\quad g_P^m=g_T^m-\alpha_m g_B^m.
\]

\[
g_N^m=\begin{cases}
(\|g_P^m\|/\|g_T^m\|)g_T^m,&\|g_T^m\|>0,\\
0,&\|g_T^m\|=0.
\end{cases}
\quad
g_{final}=\nabla L_{base}+g_{P\text{ 或 }N}.
\]

冲突时，理论上 `dot(gP,gB)=0`，`||gP||²=||gT||²−dot(gT,gB)²/||gB||²`；非冲突时保持原始辅助梯度。因而投影不会增加 C3T 范数。同状态下 `||gN||=||gP||`；N 的非零梯度方向仍为原始 C3T 方向。

实现位于 [gradients.py](awa2_c3t_fast/bce_projection/gradients.py)。内积与范数使用 float64 累加，输出梯度保持原参数 FP32。`autograd.grad(create_graph=False)`；所有梯度、投影系数及范数比例均 detached，不产生二阶梯度。`gB=0` 不投影；`gT=0` 两组辅助向量均为零；完全反向时允许辅助向量为零并计入低保留率。

该方法是优化器前的一阶向量干预，不宣称存在对应的固定标量目标。沿用旧训练 engine 的一次 `backward()` 接口，用以下 surrogate 输送已计算的最终梯度：

\[
L_{transport}=\operatorname{stopgrad}(L_{base}+0.025C3T)
+\sum_i\langle\theta_i-\operatorname{stopgrad}(\theta_i),\operatorname{stopgrad}(g_{final,i})\rangle.
\]

前向值仅用于日志，不能解释成 P/N 正在最小化相同的普通标量损失；反向恰为 `gfinal`。没有在此之外再次 backward BCE 或 C3T。

## 3. 原损失、梯度路径与数据权限

[train.py](awa2_c3t_fast/bce_projection/train.py) 调用原 `base_terms`、`labeled_bce`、`evidence(k=3)`，保持 S-E3 的运算顺序：`base.total + 0.10*extra_BCE`，其中 `base.total` 已含 `0.10*BCE`。用于保护的 BCE 为这两个原分支的加权和；未改成新的监督目标或归一化。

- CE/KL：仍为原两个实际视图的均值；KL 权重 0.05，冻结同视图 StageA 教师。
- BCE：仅主视图授权 TRAIN-L，分母为当前合法 L×85，合计权重 0.20。TRAIN-U targets 始终为 NaN。
- C3T：原主视图 Top-3 非真类竞争类排序、可靠相反属性 mask、TRAIN-L 权限、`softplus(−tq)` 及有效 triples 均值不变。任务 head 权重与 rival selection 保持 detached。
- C3T 附加梯度只进入 context 和 adapter。概率生成器、task head 无直接 C3T 梯度；它们仍接收原有 CE/KL/BCE 所允许的梯度。C3T 改变共享表示后，可能间接改变后续步骤的其他梯度，这属于正常轨迹分叉。
- 冻结视觉参数、冻结 FC、教师和 buffers 的规则不变。冻结 FC 运算仍保留向 adapter 输入反传的路径。
- 使用原 TRAIN-only guard，在数值库/模型导入前安装。没有放宽权限，也没有读取原始属性矩阵、VAL/TEST 来构造训练监督。

准备与真实 CPU 预审核验了 26 个旧源文件的前后 SHA256，包含原 checkpoint 和训练日志，全部保持一致。评价与汇总读取已有基准结果，写入只发生在新 run 下；旧训练代码、S-C/S-E3 产物和论文未由本次任务修改。

## 4. CPU 检查结果

机器可核查记录：

- [CPU_SMOKE_PASS.json](awa2_c3t_fast/runs/awa2_bce_projection_ft0_v2/CPU_SMOKE_PASS.json)
- [CPU_PREFLIGHT.json](awa2_c3t_fast/runs/awa2_bce_projection_ft0_v2/CPU_PREFLIGHT.json)
- [PROJECTION_READY.json](awa2_c3t_fast/runs/awa2_bce_projection_ft0_v2/PROJECTION_READY.json)

### 4.1 合成与实际模型梯度审查

| 检查 | 结果与范围 |
|---|---|
| 全部新 Python 文件编译 | 通过，使用 `compile()`，不生成旧文件改动 |
| 冲突、非冲突、零 BCE、零 C3T、完全反向 | 通过；输入向量没有原地改动 |
| 整模块投影，非逐 tensor 投影 | 两 tensor 构成一个模块的反例测试通过 |
| P/N 同状态逐模块范数匹配 | 通过；真实覆盖最大相对误差 `3.505e−8` |
| P 与 BCE 非负内积 | 通过浮点容差；全部真实覆盖最小余弦 `−2.569e−8`，属于数值残差 |
| CE/KL/BCE 原梯度保留 | 合成测试精确相等；实际模型与独立调用原 S-C 梯度 + 变换后原 S-E3 辅助梯度比较通过 |
| 梯度无重复或遗漏 | surrogate 实际 backward 后逐 tensor 检查；Adam step pre-hook 要求 `.grad` 与预计算最终梯度逐元素完全相等 |
| 真实模型图 | StageA0、S-C20、S-E320，各自检查 P/N；原 E3 前向 loss 完全一致，实际模型不执行 optimizer.step |
| Adam 计算与接收梯度 | 合成模型实际执行 5 次 optimizer.step，其中包含恢复后分支；Adam 公式最大逐坐标误差 `2.317e−8` |
| 完整状态断点恢复 | 使用原 checkpoint save/load，模型、Adam moments、sampler 和下一步更新精确一致 |
| 冻结与梯度路径 | 检查通过；真实教师无梯度，C3T 无 head/probability 直接梯度 |
| CPU 权限 | 拒绝事件 0；CUDA 未初始化；真实 TRAIN optimizer updates 0；VAL/TEST 未打开 |

### 4.2 投影过度清空的预设停止条件

基于固定的 20-epoch 重采样序列，每个物理 batch 均包含合法 L 与有效 triples。共 526 个不同的 L 多重集合，覆盖 9,320 个更新位置。对 StageA0、已有 S-C epoch20、已有 S-E3 epoch20 三个**冻结参数状态**分别覆盖全序列。

辅助项只使用固定主视图 L，原 Student 的所有模块均为 eval，操作与 rival selection 逐样本独立，因此可以对相同 L 多重集合复用一次计算。另在三个状态分别检查首批64、最多4张L的完整批64、尾批13：完整双视图 batch 与仅主视图 L 的 rivals/mask/count 完全一致；BCE 梯度相对 L2 差最大 `3.392e−6`，C3T 最大 `3.496e−7`，符合 FP32 批矩阵数值差异。

下表均值和触发率按该 L 集合在原序列出现次数加权；最小值跨全部集合。**不是训练过程的历史分布。**

| 冻结状态 | 模块 | 保留率均值 | 最小保留率 | 投影触发率 | 保留率<10%的更新位置 |
|---|---|---:|---:|---:|---:|
| StageA0 | context | 99.9508% | 99.3827% | 53.5086% | 0/9320 |
| StageA0 | adapter | 98.7749% | 88.6949% | 60.5579% | 0/9320 |
| S-C epoch20 | context | 99.9622% | 99.6262% | 55.0536% | 0/9320 |
| S-C epoch20 | adapter | 95.4446% | 79.8893% | 92.8219% | 0/9320 |
| S-E3 epoch20 | context | 99.5222% | 97.1646% | 89.8498% | 0/9320 |
| S-E3 epoch20 | adapter | 95.5271% | 81.4747% | 91.1373% | 0/9320 |

来源为本目录 `RETENTION_StageA0.json`、`RETENTION_S-C_epoch20.json`、`RETENTION_S-E3_epoch20.json`。当前预审没有触发“超过半数有效更新保留不足10%”的停止条件，可以准备 FT0。

未来 P/N 的中间状态尚不存在，不能用这些冻结快照证明整条未来轨迹通过。训练额外使用保守的**累计前缀**检查：任一模块累计低保留次数 `> 当前有效更新数/2`，就在本次 optimizer.step 前停止，写入 `PROJECTION_STOP.json`，禁止自动恢复或终点评价。这比只在末尾检查更严格，不设置事后宽限期。全部 batches 必须有有效 triples，否则直接停止。

## 5. Adam 更新方向：通过检查，但不是保护保证

`adam_descent()` 使用当前真实 Adam moments、step、每组 lr、betas 和 eps，非变异地计算下一步正下降向量 `D(g)`，实际参数变化为 `−D(g)`。对于当前相同参数和 optimizer 状态，计算：

\[
\Delta D_a=D(g_{base}+g_a)-D(g_{base}),\quad a\in\{raw,P,N\}.
\]

记录逐模块 `dot(gB, ΔD)`、余弦、增量范数和总下降向量余弦；正内积对应辅助增量对当前 BCE 的一阶下降贡献。这里比较同一个 optimizer 状态下的反事实下一步，包含本次梯度对 Adam 一阶/二阶矩的影响；不是把参数空间的梯度余弦当成 Adam 更新余弦，也不是训练的可加因果分解。

合成例子验证欧氏正交向量经不同坐标缩放后可能与 BCE 负相关。真实 CPU 预审还加载了两个已有最终 checkpoint 的原 Adam moments，对固定首批64做无更新探针：

| 冻结模型/原Adam状态 | 模块 | raw 的 Adam增量–BCE余弦 | P | N |
|---|---|---:|---:|---:|
| S-C epoch20 | context | −0.008963 | −0.007556 | −0.008963 |
| S-C epoch20 | adapter | −0.066937 | −0.007519 | −0.066937 |
| S-E3 epoch20 | context | −0.037775 | −0.007051 | −0.037775 |
| S-E3 epoch20 | adapter | −0.113650 | −0.010799 | −0.113650 |

这些单批结果只说明实现能够检测“欧氏保护之后 Adam 辅助增量仍冲突”；不能代表原历史或未来 P/N 的整段训练。所测批中 P 减弱负相关但未消除，故不宣称 BCE 单调下降、task 不降或泛化提升。若正式训练的 Adam 冲突没有减少，即使终点某些指标改善，也不能将其解释为已经验证 BCE 保护机制。

## 6. 固定协议、成本和记录

| 项目 | 固定值 |
|---|---|
| StageA0 来源 | `awa2_c3t_fast/runs/stagea_crop_first_v10`，沿用原实验定义；其内部文件命名包含 epoch100 |
| StageA checkpoint SHA256 | `287cca67f8b554c4c58ad06a964fbad0523b4eb665ac67bd32172a77acd76a90` |
| FT0 初始模型 tensor digest | `9eb0999f9fd5f269961d2c28bb34a1092b5bdb1637b10f7cdf3fb7da13163ec6` |
| 重采样 schedule SHA256 | `ed747f6a198ecef3332270913be753a14f80589d7ba23ee4882447192e5d944d` |
| Epochs / updates | 20 / 9320，每 epoch 465×64 + 原尾批13，不丢尾批 |
| 总图像曝光 / TRAIN-L曝光 | 595460 / 9751；150张唯一L，普通U曝光585709 |
| 采样与增强 | 原 FT0 schedule 字节复制，原 cached 双视图和 `flip_for(seed,epoch,index)`，P/N 完全相同 |
| 参数与模式 | 原 Student，5976819 trainable，全部 module/BN eval，FP32，AMP/TF32关闭 |
| Adam | native(context+probability) lr1e−5，head/adapter lr1e−4；betas(.9,.999)，eps1e−8，weight_decay0 |
| Loader与检查间隔 | 原组 num_workers0、pin_memory开启；diagnostic_every100、checkpoint_every500 |
| 终点 | 只接受两个预先声明的 `final_epoch20.pt`，均完成并封存后才开放固定 VAL3700 |

新增正式训练成本为 **2×FT0 = 18,640 optimizer updates**，不重训旧组，不准备 FT1–FT3。每步额外计算 BCE/C3T 分量梯度、投影统计和 base 梯度；固定审计点还计算 CE/KL 梯度与 Adam 反事实，因此墙钟时间会高于旧 S-E3，尚未用 GPU 测速。直接复用已验证特征缓存，不重新执行 DINO/视觉主干特征提取。

每个 arm 生成：

- `finetune_seed0/{P,N}/projection_trace.jsonl`：每步逐模块 raw/P/N 范数、BCE范数、余弦、内积、触发、比例、低保留标记及实际应用组别。
- `supervision_trace.csv`：每步 CE、raw KL、BCE、raw/weighted C3T、L/U loss 分量、曝光与有效 triples。
- 第1步、每100步及每 epoch 末：CE/KL 分量梯度诊断及 raw/P/N 的 Adam 方向指标。每次真正 Adam step 前，hook 精确核对 `.grad = base + 本组辅助梯度`。
- 原 engine 的 `diagnostics.csv`、`epoch_curves.json`、全状态断点、`TRAINING_COMPLETE.json`，以及新 `PROJECTION_COMPLETE.json`。超过停止条件不得生成有效终点。

## 7. 五指标、判定与现有锚点

固定原指标代码，概念阈值0.5，不使用 VAL/TEST 调阈值或筛 epoch。Overall 为 VAL3700 分类正确率；Task Macro-F1 按50类宏平均；Balanced Accuracy 按50类召回宏平均；Concept Accuracy 为 `3700×85` 二元槽正确比例；Concept Macro-F1 按85个概念宏平均，`zero_division=0`。概念参考仍为 TRAIN-L150 类级属性代理，不能称为图像级真实属性准确率，也不能与 Concept F1 混用。

| 现有 FT0 组 | Overall | Task Macro-F1 | Balanced Accuracy | Concept Accuracy | Concept Macro-F1 |
|---|---:|---:|---:|---:|---:|
| S-C | 93.7838 | 91.1926 | 90.4845 | 90.6728 | 82.2535 |
| S-E3 | 93.6757 | 91.1701 | 90.3811 | 90.3844 | 81.3013 |

来源：`awa2_c3t_fast/runs/awa2_concept_resampling_ft0/evaluation/RESULTS.json`。P/N 尚未运行，不填推算值。

汇总完整列出四组五项指标，以及 P−N、P−S-C、P−S-E3、N−S-C、N−S-E3 的五项配对差值（pp），保留所有负值。使用未四舍五入的原始值进行用户预设判断，只有以下条件全部满足才输出“由用户决定是否验证独立种子”：

1. P Overall 严格高于 S-C；
2. P Concept Accuracy 不低于 S-C；
3. P 其余三项指标均不低于 S-C；
4. P 相对 N 的 Overall、Concept Accuracy 均不下降，且至少一项严格提升。

否则输出 `STOP_NO_TUNING`，不调整权重、epoch、阈值或样本。FT0 属于开发种子，单种子通过门槛也不能视为独立泛化验证或机制已获证。

## 8. 本机正式运行命令

在项目根目录执行。当前 v2 准备已完成并封存，训练入口会核验源码、数据、初始化和 CPU PASS；无需再次准备。**以下 GPU 命令仅交付用户自行执行，本次未执行。**

P，完成后运行 N：

```bash
CUDA_VISIBLE_DEVICES=0 .venv/bin/python -B -m awa2_c3t_fast.bce_projection.train \
  --arm P --seed 0 --device cuda:0 \
  --stagea-run awa2_c3t_fast/runs/stagea_crop_first_v10 \
  --run-dir awa2_c3t_fast/runs/awa2_bce_projection_ft0_v2 &&
CUDA_VISIBLE_DEVICES=0 .venv/bin/python -B -m awa2_c3t_fast.bce_projection.train \
  --arm N --seed 0 --device cuda:0 \
  --stagea-run awa2_c3t_fast/runs/stagea_crop_first_v10 \
  --run-dir awa2_c3t_fast/runs/awa2_bce_projection_ft0_v2
```

仅普通中断且无 `BLOCKED.json` / `PROJECTION_STOP.json` 时，可给对应同一 arm 命令追加 `--resume`，恢复已提交的全状态；禁止删除停止文件来强行续跑。

两个完整终点都封存后，固定 epoch20 评价与 CPU 汇总：

```bash
CUDA_VISIBLE_DEVICES=0 .venv/bin/python -B -m awa2_c3t_fast.bce_projection.evaluate \
  --device cuda:0 \
  --stagea-run awa2_c3t_fast/runs/stagea_crop_first_v10 \
  --val-cache-run awa2_c3t_fast/runs/awa2_c3t_e3_ft0 \
  --run-dir awa2_c3t_fast/runs/awa2_bce_projection_ft0_v2 &&
CUDA_VISIBLE_DEVICES='' .venv/bin/python -B -m awa2_c3t_fast.bce_projection.summarize \
  --run-dir awa2_c3t_fast/runs/awa2_bce_projection_ft0_v2 \
  --baseline-run awa2_c3t_fast/runs/awa2_concept_resampling_ft0
```

评价入口复用原 E3 封存的 VAL 主视图特征，不重新提取视觉特征；只有两个完整固定终点通过核验后才能读取 VAL。禁止 TEST。汇总输出全部在新 v2 目录：

- `AWA2_BCE_PROJECTION_RESULTS.md`：四组五指标、配对增量、预设判断和限制。
- `metrics_FT0.csv`、`paired_deltas_FT0.csv`。
- `projection_diagnostics_by_epoch.csv`：每 epoch、每模块的投影触发、范数、保留率、训练损失及 Adam 方向指标。
- `SUMMARY.json`，以及评价原始 `evaluation/RESULTS.json` 和 P/N 预测文件。

## 9. 实现与证据索引

新增代码仅在 [awa2_c3t_fast/bce_projection](awa2_c3t_fast/bce_projection)：`protocol.py`、`gradients.py`、`prepare.py`、`smoke.py`、`preflight.py`、`train.py`、`evaluate.py`、`summarize.py`、`__init__.py`。

新目录的 `PREPARED.json` 保存旧产物、原数据与准备缓存 SHA256；`CPU_SMOKE_PASS.json`、`CPU_PREFLIGHT.json`、`PROJECTION_READY.json` 互相绑定并固定9个新源码文件。训练、评价会拒绝不匹配的源码或准备记录。新增本报告不改变这些源码封存。当前结论仅为实现/可行性通过，不是 P/N 的实验性能结论。
