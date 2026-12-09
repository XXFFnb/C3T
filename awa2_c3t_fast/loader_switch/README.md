# 保留已保存进度，将 StageA 的数据加载 worker 从2切换到4

当前证据：两个 worker 各约100% CPU，GPU 多数时间低利用率。
这强烈提示 CPU 侧数据供给受限，不能仅凭 `ps` 确定全部耗时来源。
本方案只增加并行数据加载数量，不修改随机增强、图像、batch64、FP32、模型、
损失、SGD、学习率调度、StageA初始化、100轮或46,500次更新预算。
不保证 worker 翻倍带来速度翻倍；正式续训前必须做 GPU 端到端实测。

本目录位于独立子目录。运行中的25个原 `awa2_c3t_fast/*.py` 文件完全不改，
其 source identity 与原 CPU/native/训练记录继续有效。不会停止、重启或修改旧进程。
仅在你本人决定暂停后，迁移到新目录；原目录及 checkpoint 完整保留。

## CPU 审查

合成图像验证2与4 worker的输入像素、样本ID和随机增强种子逐位一致。
在第1、3、4次更新切断，验证迁移后模型、SGD动量、scheduler、随机数、
DataLoader generator、sampler位置、损失序列完全一致。
另外实际调用原生产engine，验证epoch边界2→4恢复的最终状态一致。
这些结果不等于声明真实GPU浮点计算逐位一致；必须由你另做原生零更新检查。

```bash
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  .venv/bin/python -B -m awa2_c3t_fast.loader_switch.preflight
```

`prepare --stage plan` 仅读取小型训练/数据审计记录和当前checkpoint侧写，不加载模型张量。
Codex可以生成计划，不能迁移真实checkpoint、运行GPU或替你停止进程。

## 你本人切换

1. 确认计划与CPU检查已完成。你决定暂停时，在原训练终端按 Ctrl+C，等待退出。
   程序不能热改 worker，也不会自行发送停止信号。
2. 迁移检查旧PID已不存在；旧任务还活着时即使加确认参数也会拒绝。
3. 从最近完整落盘checkpoint恢复，不保留尚在内存的更新。
   未保存部分可能需要重算，最多不足500次更新；不用从epoch1重跑。
4. 旧任务若已完成epoch100，直接复用结果，不进行迁移。

计划文件由Codex已生成时跳过这条：

```bash
CUDA_VISIBLE_DEVICES='' .venv/bin/python -B -m awa2_c3t_fast.loader_switch.prepare \
  --stage plan --num-workers 4 --run-dir awa2_c3t_fast/runs/stagea_workers4_v6
```

确认原进程退出后执行：

```bash
CUDA_VISIBLE_DEVICES='' .venv/bin/python -B -m awa2_c3t_fast.loader_switch.prepare \
  --stage migrate --owner-source-stopped --num-workers 4 \
  --run-dir awa2_c3t_fast/runs/stagea_workers4_v6
```

原checkpoint先原样复制并核验SHA；新checkpoint仅更新执行身份，保留所有张量、
优化器、scheduler、RNG、DataLoader generator、sampler、曝光计数、轮内损失累计和总更新数。
整个原payload除identity外逐字段重新加载比较。TRAIN凭据和文件元数据重新核验，
不重新读取VAL/TEST或概念属性原表，不重置任何模型参数。

确认GPU空闲后，由你运行原生检查及测速，成功后才继续训练：

```bash
.venv/bin/python -B -m awa2_c3t_fast.loader_switch.stagea \
  --stage native --owner-confirm-exclusive --device cuda:0 --num-workers 4 \
  --run-dir awa2_c3t_fast/runs/stagea_workers4_v6 &&
.venv/bin/python -B -m awa2_c3t_fast.loader_switch.stagea \
  --stage train --resume --device cuda:0 --num-workers 4 \
  --run-dir awa2_c3t_fast/runs/stagea_workers4_v6
```

native从迁移checkpoint进行同一状态的损失/梯度对照，前向/反向/有限性检查，
然后对2、4 worker各做3批预热+20批端到端计时，全部不调用optimizer.step。
比较相同TRAIN样本与视图；冻结模型和BN状态须完全不变。
仅当均值至少快10%，且剩余更新预计节省至少600秒时发布native PASS。
这是短时性能门槛，不是长期耗时保证，更不是模型准确率筛选。
任何数据、梯度、环境或状态检查失败均STOP，不得修改保护文件强行继续。

如果worker4没有明显收益，target会停止。原run未改，可由你恢复原2-worker任务：

```bash
.venv/bin/python -B -m awa2_c3t_fast.stagea \
  --stage train --fresh-stagea --resume --device cuda:0 --num-workers 2 \
  --run-dir awa2_c3t_fast/runs/stagea_restart_throughput_v5_guardfix
```

## 完成后的16组FT和固定最终VAL

新目录保留完整StageA协议，仍累计到epoch100/46,500更新。
先做额外来源审计，再使用原FT流水线；全部四种子B/C/D/M共享这个最终初始化，
不得按性能选择用旧或新StageA。下面命令各自成功后才执行下一条。

```bash
CUDA_VISIBLE_DEVICES='' .venv/bin/python -B -m awa2_c3t_fast.loader_switch.prepare \
  --stage verify-complete --run-dir awa2_c3t_fast/runs/stagea_workers4_v6
CUDA_VISIBLE_DEVICES='' .venv/bin/python -B -m awa2_c3t_fast.prepare \
  --run-dir awa2_c3t_fast/runs/full_experiment_workers4_v6 \
  --stagea-run awa2_c3t_fast/runs/stagea_workers4_v6
.venv/bin/python -B -m awa2_c3t_fast.cache --stage build --device cuda:0 \
  --run-dir awa2_c3t_fast/runs/full_experiment_workers4_v6 \
  --stagea-run awa2_c3t_fast/runs/stagea_workers4_v6
.venv/bin/python -B -m awa2_c3t_fast.train --stage native --device cuda:0 \
  --run-dir awa2_c3t_fast/runs/full_experiment_workers4_v6 \
  --stagea-run awa2_c3t_fast/runs/stagea_workers4_v6
.venv/bin/python -B -m awa2_c3t_fast.train --stage train --device cuda:0 \
  --run-dir awa2_c3t_fast/runs/full_experiment_workers4_v6 \
  --stagea-run awa2_c3t_fast/runs/stagea_workers4_v6
.venv/bin/python -B -m awa2_c3t_fast.evaluate --stage final-val --device cuda:0 \
  --run-dir awa2_c3t_fast/runs/full_experiment_workers4_v6 \
  --stagea-run awa2_c3t_fast/runs/stagea_workers4_v6
CUDA_VISIBLE_DEVICES='' .venv/bin/python -B -m awa2_c3t_fast.loader_switch.prepare \
  --stage zip --run-dir awa2_c3t_fast/runs/full_experiment_workers4_v6
```

独立ZIP入口额外包含本子目录的执行源码/CPU证明及迁移StageA审计。
默认不含图像、特征张量和大型checkpoint。
所有GPU技术检查、正式训练、缓存和评价均由你执行，Codex没有运行这些操作。
