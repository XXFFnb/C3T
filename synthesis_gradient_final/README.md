# D-CGFS 合成梯度路线：最后一次可行性分析

交付日期：2026-11-03。**最终决策：NO-GO，结束合成梯度改进路线，不启动训练。**
用户已完成恢复运行，状态COMPLETE。1255个clean候选、1600张TRAIN锚点的局部梯度分析未通过固定门槛；完整数值与限制见 [FINAL_REPORT.md](FINAL_REPORT.md)。原失败现场和成功运行的原始回执均保留。助手只读取文本结果、编写代码与报告，没有执行Python、CPU/GPU数值程序、模型加载、训练、推理或自检。

## 文件

| 文件 | 用途 |
| --- | --- |
| `FINAL_REPORT.md` | 已完成的用户运行结果、随机对照、类别覆盖、成本及最终NO-GO决策 |
| `STATIC_REVIEW.md` | 原默认路径、冻结、断图、Phase3A 失败证据和来源边界 |
| `run.py` | 仅用户运行：合法性、物理身份隔离、成本计划、clean 表示重建、实际 autograd 范围审计 |
| `influence.py` | CE 与真实 margin 梯度内积、双 TRAIN 面板、匹配随机对照、固定停止门槛 |
| `protocol.json` | seed0、数据/权重绑定、预算、门槛；本次分析前固定，不按结果调整 |
| `COST.md` | clean 候选缺失、必须重建的具体工作、数量和资源边界 |
| `RESULTS_TEMPLATE.md` | 用户运行后的报告模板；空格不是结果 |

不修改历史文件。新代码、用户运行后的缓存、日志性回执和结果均位于本目录。运行不覆盖已有 `runs/seed0/plan` 或 `analysis`，失败后保留现场；不建议通过改 seed、改规则或反复重跑追求通过门槛。

## 用户可复制的单行命令

**分析已经完成，以下命令只保留作复现记录，不要求再次运行或修改规则重试。** 已存在的输出目录拒绝覆盖。

在历史实验使用的同一个 `.venv` 下执行。命令中的解释器路径来自既有 `nacr/runs/seed0/environment.json`，今天未探测或执行该解释器。不需要安装新包。

**已经出现 `reset_peak_memory_stats: Invalid device argument` 的用户，应使用恢复命令：**

```bash
cd /home/ubuntu/PycharmProjects/SSCBM-D-CGFS && .venv/bin/python -B -m synthesis_gradient_final.run --stage all --device cuda:0 --batch-size 64 --run-name seed0_cuda_init_repair
```

原 `runs/seed0/` 的计划及失败现场不动；在新的 `runs/seed0_cuda_init_repair/` 重新生成同一 seed0 文件计划后继续分析。重新生成文件计划是为了让 source hash 绑定修复后的代码，不能直接用 `--stage analyze` 绕过旧计划的源码哈希检查。`--run-name` 只改变输出目录，两个允许值的 seed、候选规则、锚点、随机对照和门槛完全相同。此修复不启动训练。

**一次完成身份计划、成本回执和梯度分析（会重建 clean 表示，但不会训练）：**

```bash
cd /home/ubuntu/PycharmProjects/SSCBM-D-CGFS && .venv/bin/python -B -m synthesis_gradient_final.run --stage all --device cuda:0 --batch-size 64
```

如果希望先获取精确数量和成本计划，使用以下两条独立的单行命令。第一条不导入模型、不导入 torch、不调用 GPU；仍是 Python/CPU 文件处理，**也只能由用户运行**。

```bash
cd /home/ubuntu/PycharmProjects/SSCBM-D-CGFS && .venv/bin/python -B -m synthesis_gradient_final.run --stage plan
```

```bash
cd /home/ubuntu/PycharmProjects/SSCBM-D-CGFS && .venv/bin/python -B -m synthesis_gradient_final.run --stage analyze --device cuda:0 --batch-size 64
```

`all` 与 `plan`→`analyze` 二选一。恢复目录分阶段运行时，两条命令都要加 `--run-name seed0_cuda_init_repair`。除输出命名空间外，分析仅提供设备和执行批大小参数，没有 seed/筛选规则/预算搜索参数。`--batch-size 8/16/32` 仅用于适应显存；不自动降精度、不自动退回 CPU。若显式使用 `--device cpu`，计算内容不变，但本轮没有 CPU 耗时测量。

## 唯一分析对象

原默认 detached + base-probability 合成 CE：

```
pos_s = pos_b * (1-M_D) + pos_t * M_D
neg_s = neg_b * (1-M_D) + neg_t * M_D
x_s = flatten(pos_s * p_b + neg_s * (1-p_b))
logits_s = native_c2y(x_s)
L_s = CE(logits_s, y_target)
```

这是原默认 CE 的充分输入，**不是完整 Step2 空间特征/概念概率/质量过滤缓存**。不生成图片、不调用旧 runner、不进行 Phase3A 梯度修复。原默认 CE 不依赖 fused spatial feature，省略这条无关分支不改变被测 CE。用户运行时会用原 `predict_from_features` API 核对 logits 的等价性和空间输入不变性，并以实际 autograd 确认贡献模块。等价性或梯度范围不符就停止，不把不匹配的结果包装成结论。

没有找到可认证的 clean 候选；旧 checkpoint 的 context、概率、feature、mask、quality score 均不复用。旧 VAL 选出的 pair/D/候选排名也不复用。五对来自 StageA 训练前冻结的 TRAIN-only NN5 overlap 记录：零基 `(117,84),(102,101),(120,126),(173,42),(38,154)`，与 StageA provenance 双重核对。它们不是根据本轮结果新挑选的弱类。

D 仅由合法 TRAIN-L 每类 first3 的概念均值计算：正 target-minus-base gap 的 Top10；并列时概念编号升序。保持原数学选择规则，明确补全 tie-break，不声称与旧 VAL-D 按位相同。不用 StageB 的 signed-all-differences D 取代它。

## 锚点与对照

先从 TRAIN-U 按类别固定随机抽取 A/B 两面板，每面板 `200×4=800` 张；其任务标签合法，但不提取 U 概念 GT。StageA 已训练过这些图。选择 U 只是同时隔离600张合法概念原型贡献图，**不意味着 StageA 未见过锚点**。

按 image ID、规范路径、inode、文件 SHA256 隔离 A/B 与所有实际合成源图；候选源图池排除所有锚点同内容或同 inode 的别名。两个面板也不重复物理内容。每对从剩余合法 TRAIN 源图的笛卡尔积中无放回取最多256个不同源组合；不复制同一组合凑数量，少于64个就停止。

仅测量实际可训练并接收到 CE 梯度的 `c2y_model`（含 bias）。其他可训练模块会在 autograd 审计中记为未连接，不计入贡献。真实目标为 `m_a=f_y(x_a)-max_{j≠y} f_j(x_a)`，最强竞争类别在 C0 固定；不使用接近饱和的 TRAIN CE 梯度。

记 `g_s=∇CE_s`、`h_a=∇m_a`。保存原始内积 `g_s·h_a`：**负值是改善方向，正值是损害方向**。一阶 margin 变化为 `-η λ_syn g_s·h_a`，其中仅用于单位解释的参考 `η=1e-4, λ_syn=.5`。没有真实参数更新，不能把它当作 Adam 或20轮混合目标的效果。

以 A 的200类等权平均 margin 预测变化在每对内选前25%，只在 B 比较；再交换 A/B。对照从**同一 clean 候选池**均匀无放回抽取256组，每对、每标签、总数与梯度筛选完全匹配。随机指随机样本筛选，不是另造随机概念/另一个合成机制。随机抽样不使用 margin 排名。

报告全部200个真实类别的正负内积比例和 margin 影响，同时标明合成目标仅覆盖5/200类。所有候选共享源图、C0和类别结构；不把候选行、随机抽样或 bootstrap 当作独立训练 seed。

## 一次性停止门槛

以下为分析前固定的保守工程门槛，不是理论显著性界，不按运行结果放宽：

1. 每对至少64个不同源组合；至少90%候选的实际 fp32 CE 梯度范数 `>1e-8`。
2. fp32/fp64 残差及收缩检查的符号一致率和候选排名相关均至少 .99；最强竞争类别不出现 `≤1e-6` 的近并列。
3. 五对内 A/B 排名 Spearman 中位数至少 .5；常数排名视为缺乏选择信号。
4. **两个交叉方向都必须通过**：所选子集真实200类等权预测 margin 增益 `≥1e-4 logit`，相对随机均值额外增益也 `≥1e-4`；匹配随机子集超过所选值的描述性比例（加一修正）`≤.01`；按200类 bootstrap 的差值95%区间下界 `>0`。
5. 每方向至少4/5合成目标类的预测增益 `≥1e-4` 且超过同预算随机均值；非目标195类的平均预测损害不得低于 `-1e-4 logit`。

1000次 class bootstrap 与256组 random subsets 只处理固定 C0 的描述性稳定性；不提供未见样本泛化或独立统计显著性。绝对量、随机区别、跨锚点和数值稳定性任一不足，即 `NO_GO`，停止此路线，不启动新训练方法。

通过全部门槛也只输出 `PASS_LOCAL_SIGNAL_ONLY_PREPARE_ONE_SEED0_COMPARISON`，不是性能 GO。此时才依据结果另行准备唯一 seed0 对比：原 Concept-Faithful F0、F0+固定梯度筛选、F0+同类同数量随机筛选；共用合法 C0、同 F0 目标/增强/优化/固定20轮和曝光预算，仅额外 detached 合成 CE 作用于原 head。必须冻结候选、筛选规则和随机预算后才查看 VAL；不得用 VAL 调规则，不扩 seed、不加新 loss。本次未准备或执行训练 runner，因为当前没有这项必要的正向证据。

## 用户运行后的主要交付

以下为默认目录；恢复运行将 `runs/seed0/` 替换为 `runs/seed0_cuda_init_repair/`，文件结构相同。

- `runs/seed0/plan/{manifest.json,cost.json,candidate_identities.csv}`：来源、成员、D、物理隔离、准确数量与成本。
- `runs/seed0/analysis/gradient_scope.csv`：实际 autograd 范围及内积解析式核对。
- `clean_native_cache.npz` / `clean_CE_candidates.npz`：本次同一 clean 模型新生成，附结果 SHA256；不是旧缓存转换。
- `gradient_dots.npz`：逐合成样本×真实锚点原始内积、margin 一阶预测、竞争类及梯度范数。
- `candidate_scores.csv` / `pair_stability.csv`：样本分布、对内排名、跨面板稳定性。
- `matched_subset_indices.npz` / `random_controls.csv`：可复查的实际匹配随机子集。
- `class_effects.csv` / `crossfit_comparison.csv`：200类影响、类别覆盖、交叉面板与随机对比。
- `summary.json` / `RESULTS.md`：全部停止门槛、决策、模型/BN状态不变、来源绑定、实测时间及限制。

异常写 `runs/seed0/failure_*.json`，状态 `STOPPED`。异常不等于“已测得梯度有害”；它表示没有可用正向证据，仍不允许启动训练。报告模板保留对两者的区分。
