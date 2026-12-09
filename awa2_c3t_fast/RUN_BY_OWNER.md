# AwA2 v2：短时测速、切换决策、StageA → 16 FT → 固定最终 VAL

**2026-11-17 两次独占声明测速已完成：当前启动流程见
[START_AFTER_CONFIRM.md](START_AFTER_CONFIRM.md)。无需第三次 GPU 测速。**
该流程保留两次全部 60 批原始计时，修正总耗时估算；下面旧版 P95 决策入口保留为历史记录。

已修复深运行目录导致的 `AF_UNIX path too long`：临时 socket 使用短别名，
实际内容仍在对应运行目录的受审计临时区。保存失败目录，停止报错的旧 benchmark，
使用下方新的 `bench_restart_ipcfix` 目录。不能热修复已运行的旧进程。

本文件取代上一版“所有新 GPU 入口都等待原始 StageA100”的运行说明。
所有代码和新输出仅在 `awa2_c3t_fast/`。原始实验源码、配置、数据、日志和进程均保留。
Codex 没有执行 GPU 测速、训练或正式推理，也不会停止原进程。

先进入项目根目录：

```bash
cd /home/ubuntu/PycharmProjects/SSCBM-D-CGFS
```

## 当前情况：原任务已停止/退出且没有中途 checkpoint

你已确认原任务停止或退出；日志停在epoch52。旧实现只在epoch100保存，
所以这52轮不是可恢复进度，**不能再比较“等待剩余14小时”**。
现在比较的是两条完整重跑：原版100轮 vs 优化版100轮。
保留旧日志和配置，不覆盖它们，也不尝试从GPU内存抢救参数。

先自行确认目标GPU上没有别的计算，再运行独占零更新短测：

```bash
nvidia-smi --query-compute-apps=pid,process_name,used_gpu_memory --format=csv
.venv/bin/python -B -m awa2_c3t_fast.benchmark_only \
  --stage e2e --device cuda:0 \
  --run-dir awa2_c3t_fast/runs/bench_restart_ipcfix \
  --sharing exclusive --owner-confirm-exclusive \
  --batches 20 --warmup 3 --max-seconds 120 --num-workers 2
CUDA_VISIBLE_DEVICES='' .venv/bin/python -B -m awa2_c3t_fast.switch_plan \
  --benchmark awa2_c3t_fast/runs/bench_restart_ipcfix/BENCHMARK_ONLY.json \
  --original-unavailable --run-dir awa2_c3t_fast/runs/stagea_switch_v2
```

`--original-unavailable` 明确记录“旧任务无可恢复进度”；不要求陈旧日志继续刷新。
原版重跑参考时间使用**最后一次日志写入时**的历史秒/更新×46,500，
再减10%作为对原版更有利的估计，不会把退出后的空闲时间计成原版训练开销。
优化版仍按实测短时速度、完整100轮、准备/native/checkpoint及安全余量计算。
若原版最终checkpoint其实已存在，此分支会拒绝，应先审查复用。
批准后直接接下文第3节独立StageA，再执行第4、5节FT和最终验证，无需等待旧进程。

如果目标GPU仍被别的任务占用，使用`--sharing concurrent`，并发证据的限制与
显式2x方案见第2节。使用任何测速都不由程序停止其他进程。

## 0. CPU 检查和低开销进度监控

交付的 CPU 报告与当前源码绑定。若要重跑：

```bash
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  ionice -c 3 nice -n 19 .venv/bin/python -B -m awa2_c3t_fast.preflight
CUDA_VISIBLE_DEVICES='' .venv/bin/python -B -m awa2_c3t_fast.monitor
```

只检查长目录下的实际多进程 Tensor IPC，可单独执行：

```bash
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  .venv/bin/python -B -m awa2_c3t_fast.ipc_smoke
```

CPU 测试使用合成图像和小型冻结视觉替身，不加载真实图像或预训练张量。
包括原始/优化版三次 SGD 精确对照、多 worker 视图、完整断点恢复、C3T 梯度、
零更新 benchmark tripwire、切换公式，以及最终 VAL 的指标与权限测试。
受限沙箱可能禁止 worker 的本地 Unix socket；本机终端需要正常的本地 IPC。

## 1. 原 StageA 尚未完成时：独立、短时、仅 TRAIN、零更新测速

这是唯一专门允许在原任务未完成时开展的短时 GPU 性能入口。
不需要原版最终 checkpoint，不访问 VAL/TEST，不调用 optimizer.step()。
先核对 v2 数据 PASS、TRAIN/L150 清单、KNN、原始源码锁定、官方 ResNet34 和软件环境。
只对本次使用的 TRAIN 图像做文件 SHA256，并保存完整样本清单。

请本人执行：

```bash
.venv/bin/python -B -m awa2_c3t_fast.benchmark_only \
  --stage e2e --device cuda:0 \
  --run-dir awa2_c3t_fast/runs/bench_shared_v2 \
  --sharing concurrent --batches 20 --warmup 3 --max-seconds 120 --num-workers 2
```

若目录已运行过，使用新的 `bench_shared_v3` 等目录，不覆盖先前结果。
正式 batch 仍为64图像；不允许通过缩小 batch 绕过显存不足。
最多40个测量 batch、5个 warmup，循环软时限最高180秒；初始化、文件核验、
零更新数值对照及一次完整尺寸 checkpoint 代理写入另计并记录。不是硬实时抢占器。

端到端 wall time 包含真实 DataLoader 等待/解码/随机增强、H2D、清梯度、FP32
损失前向、反向、全部必要梯度检查、到点诊断及 GPU 完成等待。不是只测前向。
SGD 更新耗时无法在“禁止 optimizer.step”下实测，决策脚本明确单独预算；默认20ms/更新。
checkpoint 代理分配完整大小的零动量状态以测量序列化开销，仍然0次更新，
不能作为正式初始化、native PASS 或恢复 checkpoint。

输出 `BENCHMARK_ONLY.json` 包含每 batch wall time、mean、p95、保守统计量、
数据/环境/源代码指纹、数值误差、完整样本哈希及 checkpoint 代理耗时。
`conservative_seconds=max(p95, mean+2*SE)` 是描述性预算值，不是共享负载下的严格置信界。

并发测试会争抢算力、CPU/I/O，可能拖慢原任务，不代表独占速度。脚本要求至少8GiB
空闲显存，并把**自身** PyTorch allocator 限为最多6GiB，留下至少2GiB余量；
这不保证原进程不会遇到其他显存峰值，也不限制非 PyTorch allocator 的全部开销。
显存不足或 OOM 时停止自己的测速，不改变原进程，不降 batch，不自动重试。
GPU 是否独占由你核实，代码不会伪称已经独立核验：

```bash
nvidia-smi --query-compute-apps=pid,process_name,used_gpu_memory --format=csv
```

## 2. 比较原版剩余时间与从头重跑时间

本节的“保留旧任务剩余时间”只适用于原任务确实仍在运行的情况；
已退出且未保存时使用上方`--original-unavailable`完整重跑分支。
先用真实并发结果做条件性比较：

```bash
CUDA_VISIBLE_DEVICES='' .venv/bin/python -B -m awa2_c3t_fast.switch_plan \
  --benchmark awa2_c3t_fast/runs/bench_shared_v2/BENCHMARK_ONLY.json \
  --run-dir awa2_c3t_fast/runs/stagea_switch_v2
```

默认并发结果只产生比较报告，不发放正式训练凭据。并发较慢也不能证明独占较慢。
若并发结果已经非常快，且你本人愿意以**至少双倍总时间预算**承担剩余不确定性：

```bash
CUDA_VISIBLE_DEVICES='' .venv/bin/python -B -m awa2_c3t_fast.switch_plan \
  --benchmark awa2_c3t_fast/runs/bench_shared_v2/BENCHMARK_ONLY.json \
  --run-dir awa2_c3t_fast/runs/stagea_switch_v2 --accept-concurrent-upper-bound
```

这仍是“共享测速 ×2 的保守场景”，不是独占速度实测。只有满足节省门槛才写
`SWITCH_APPROVAL.json`；失败/不确定不会创建训练凭据。不要手改 JSON。

另一条路径：若你有空闲同型号 GPU，或已自行决定释放原任务占用的 GPU，做独占短测。
Codex 不会替你停止旧任务。所有旧日志保留。明确核实资源后才使用 exclusive 声明：

```bash
.venv/bin/python -B -m awa2_c3t_fast.benchmark_only \
  --stage e2e --device cuda:0 \
  --run-dir awa2_c3t_fast/runs/bench_exclusive_v2 \
  --sharing exclusive --owner-confirm-exclusive \
  --batches 20 --warmup 3 --max-seconds 120 --num-workers 2
CUDA_VISIBLE_DEVICES='' .venv/bin/python -B -m awa2_c3t_fast.switch_plan \
  --benchmark awa2_c3t_fast/runs/bench_exclusive_v2/BENCHMARK_ONLY.json \
  --baseline-benchmark awa2_c3t_fast/runs/bench_shared_v2/BENCHMARK_ONLY.json \
  --run-dir awa2_c3t_fast/runs/stagea_switch_v2
```

若共享方案已经生成不可变批准文件，独占方案请换一个新的 fresh-run 目录。
指定之前的共享 baseline，是为了在原任务已被你停止后，仍按**测速干扰前**的
原任务预计结束时间比较，不能把测速造成的拖慢算作切换收益。
共享测量开始前原日志若已超过120秒未刷新，应先获得有效的未干扰 baseline。

判定公式：

- `A = 原任务测速前预计完成时刻 - 当前时刻`，不会因测速拖慢原任务而抬高A。
- `Braw = 46,500 × (保守端到端秒/batch + SGD开销预算)`。
- `C = TRAIN审计准备 + GPU native检查 + 193次checkpoint代理开销 + 100次epoch审计预算`。
- `Bupper = (Braw+C) × 安全系数`；独占声明默认1.25，共享显式接受至少2.0。
- 必须 `Bupper ≤ A - max(1小时, 15%×A)`，才支持切换。

默认准备15分钟、native5分钟、epoch审计2秒/轮；checkpoint 用实测代理。
这些是时间预算假设，不是已经测得的正式训练耗时。参数可在查看性能分数前声明：
`--prepare-minutes`、`--native-minutes`、`--optimizer-overhead-ms`、
`--epoch-audit-seconds`、`--safety-factor`。只影响耗时决策，不改变科研训练协议。

如果A=14小时、checkpoint代理每次2秒：原始打平阈值约1.084秒/batch；
加上述开销、安全系数及最少节省15%后，独占门槛约0.679秒，
共享×2场景门槛约0.402秒。以实际 JSON 计算结果为准。
纯假设演算命令，不会发放训练凭据：

```bash
CUDA_VISIBLE_DEVICES='' .venv/bin/python -B -m awa2_c3t_fast.switch_plan \
  --remaining-hours 14 --fast-seconds 0.6 --checkpoint-seconds 2
```

共同下游成本 `TRAIN特征缓存 +16 FT +最终VAL` 在两条方案中使用同一优化流水线，
所以在 StageA 切换比较中抵消；在绝对总完成时间中仍须加上它们。
未实测这些阶段前，不虚报整个研究的预计结束时刻。

## 3. 批准切换后：完整审计、新目录、GPU零更新检查，再从头 StageA100

先确认新目录已有匹配、未过期的正向 `SWITCH_APPROVAL.json`。
原任务是否继续保留/何时释放其 GPU，必须由你自行决定和安排；下列命令不停止它。
启动正式训练时应有相应 GPU 资源，不能把两个正式训练同时塞入同一块已满的 GPU。

```bash
CUDA_VISIBLE_DEVICES='' .venv/bin/python -B -m awa2_c3t_fast.prepare \
  --fresh-stagea --run-dir awa2_c3t_fast/runs/stagea_switch_v2
.venv/bin/python -B -m awa2_c3t_fast.stagea \
  --stage native --fresh-stagea --device cuda:0 --num-workers 2 \
  --run-dir awa2_c3t_fast/runs/stagea_switch_v2
.venv/bin/python -B -m awa2_c3t_fast.stagea \
  --stage train --fresh-stagea --device cuda:0 --num-workers 2 \
  --run-dir awa2_c3t_fast/runs/stagea_switch_v2
```

完整 TRAIN 文件哈希、已有 v2 跨划分重复审计、TRAIN-L150 和 KNN 权限均不放松。
正式 native PASS 绑定新目录的完整输入审计与批准文件；benchmark 不能代替它。
native/正式训练的 worker、诊断和 checkpoint 设置必须与测速一致，目标 GPU/软件也匹配。
如果准备/等待耗时后已经不满足节省门槛，fresh 启动会拒绝，避免晚切换反而更慢。

StageA 保持 seed0、100 epochs、batch64/drop_last、46,500 SGD updates、
FP32无AMP/TF32/裁剪、相同初始化/增强/损失/权重/参数/学习率。
只复用同一次冻结前向的 layer4 图，不用固定图像特征代替随机增强。
每500次更新且每轮保存完整 checkpoint，保存最近两份原子快照；只选最终epoch100。
保留原任务的所有日志和可能已经存在的结果，不拷贝其未保存的中途状态。

断点续训仍用原设置：

```bash
.venv/bin/python -B -m awa2_c3t_fast.stagea \
  --stage train --fresh-stagea --device cuda:0 --num-workers 2 --resume \
  --run-dir awa2_c3t_fast/runs/stagea_switch_v2
CUDA_VISIBLE_DEVICES='' .venv/bin/python -B -m awa2_c3t_fast.audit --stage checkpoint \
  --checkpoint awa2_c3t_fast/runs/stagea_switch_v2/stagea/latest.pt
```

恢复已经开始的有效训练不重新用“从头重跑”的时间门槛否决，但仍核验批准记录、
数据、源码、环境、native PASS、随机数、sampler、优化器、scheduler和已消费位置。
`latest.pt` 是指向完整二进制快照的小型原子 JSON 指针，不是模型本体。

## 4. 优化版 StageA 完成后：同一初始化，完整16组FT

**已补齐优化版 final_epoch100.pt 到 FT 的来源验证**，不再强制依赖原版 StageA 完成。
在另一个独立目录做输入审计、实际中心裁剪/翻转特征缓存、零更新技术检查和全部16模型：

```bash
CUDA_VISIBLE_DEVICES='' .venv/bin/python -B -m awa2_c3t_fast.prepare \
  --run-dir awa2_c3t_fast/runs/full_experiment_v2 \
  --stagea-run awa2_c3t_fast/runs/stagea_switch_v2
.venv/bin/python -B -m awa2_c3t_fast.cache --stage build --device cuda:0 \
  --run-dir awa2_c3t_fast/runs/full_experiment_v2 \
  --stagea-run awa2_c3t_fast/runs/stagea_switch_v2
.venv/bin/python -B -m awa2_c3t_fast.train --stage native --device cuda:0 \
  --run-dir awa2_c3t_fast/runs/full_experiment_v2 \
  --stagea-run awa2_c3t_fast/runs/stagea_switch_v2
.venv/bin/python -B -m awa2_c3t_fast.train --stage train --device cuda:0 \
  --run-dir awa2_c3t_fast/runs/full_experiment_v2 \
  --stagea-run awa2_c3t_fast/runs/stagea_switch_v2
```

需要续训时最后一条加 `--resume`：验证已完成模型，恢复未完成模型，完成全部预定组。
不提供按性能筛选 seed/arm 的选项。FT0–3，每个 B/C/D/M，20轮×466更新，
每模型9,320更新，总149,120更新；最后一个 batch13图像。
四组参数数目、基础 CE/KL/BCE、0.1辅助系数不变，C3T仅辅助分支detach分类头。
缓存是两种真实合法视图的 ResNet pool512 和 DINO CLS768（约305 MB），
训练按原始种子公式选择实际翻转；冻结编码器不在每个FT batch重复前向。

如果决定保留原版 StageA：等其完成后，使用新的 `keep_original_v2` 运行目录，
上述 prepare/cache/train/evaluate 命令去掉 `--stagea-run` 即使用原版最终StageA100。
两条方案都使用相同固定数据/FT协议，不允许因为结果好坏改换初始化或挑种子。

## 5. 固定最终 checkpoint 的最终 VAL、汇总、ZIP

评估入口已实现。**先验证全部16个最终epoch20模型的预算、SHA、共同初始化、
数据/源码及native记录，之后才开启固定VAL读取权限。** 缺任何模型就停止。
不读取TEST；不使用VAL选epoch、调权重或改变seed。VAL特征只提取一次，供16模型复用。

```bash
.venv/bin/python -B -m awa2_c3t_fast.evaluate --stage final-val --device cuda:0 \
  --run-dir awa2_c3t_fast/runs/full_experiment_v2 \
  --stagea-run awa2_c3t_fast/runs/stagea_switch_v2
CUDA_VISIBLE_DEVICES='' .venv/bin/python -B -m awa2_c3t_fast.audit --stage status \
  --run-dir awa2_c3t_fast/runs/full_experiment_v2
CUDA_VISIBLE_DEVICES='' .venv/bin/python -B -m awa2_c3t_fast.audit --stage zip \
  --run-dir awa2_c3t_fast/runs/full_experiment_v2
```

输出 `evaluation/metrics_per_seed.csv`、`metrics_mean_sample_std.csv`、
`paired_per_seed.csv`、`paired_mean_sample_std.csv`、`resources_and_coverage.csv`。
报告 Overall Accuracy、Task Macro-F1、Balanced Accuracy、Concept Accuracy、
Concept Macro-F1；四种子均值与样本标准差(ddof=1)，以及D-B、M-B、D-C、M-C逐种子差值。
概念指标基于从TRAIN-L获得的类别级属性代理，不是独立图像级真值或概念忠实性指标。
资源/覆盖报告保留实际更新数、耗时、显存、参数量、TRAIN-L比例、合法监督覆盖，
诊断日志保留辅助梯度范数；native记录保留梯度路由审计。

ZIP 默认包含代码、报告、模型/环境/权限审计和结果CSV/JSON，不包含图像或特征张量。
需要大体积checkpoint时打包加 `--include-checkpoints`。
整个流程无测试集推理；负结果和不稳定结果完整保留，不筛seed/类别/指标。
