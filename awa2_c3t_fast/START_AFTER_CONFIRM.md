# 两次测速确认后：从头 StageA100 → 16 FT → 最终固定 VAL

此次 native 结尾审计故障已修复，详见 [NATIVE_GUARD_FIX_REVIEW.md](NATIVE_GUARD_FIX_REVIEW.md)。
主人完成的 TRAIN 哈希凭据已经校验并复制，可直接重跑 native，无需再次 prepare。
当前新目录为 `awa2_c3t_fast/runs/stagea_restart_throughput_v5_guardfix`。
原 StageA 已停止/退出且无可恢复 checkpoint，保存其旧目录和日志。
两次测速已足够；不要重跑旧 `switch_plan` 的 P95 分支或再测 GPU。
完整耗时依据见 [THROUGHPUT_REVIEW.md](THROUGHPUT_REVIEW.md)。

CPU 复核及两次测速批准文件可按下列命令生成；若 Codex 已生成该目录的
`SWITCH_APPROVAL.json`，不重复创建。当前 v5 的 `INPUTS_READY.json` 也已迁移校验，
直接执行 native 即可；下方 prepare 仅供新环境首次准备：

```bash
cd /home/ubuntu/PycharmProjects/SSCBM-D-CGFS
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  .venv/bin/python -B -m awa2_c3t_fast.preflight
CUDA_VISIBLE_DEVICES='' .venv/bin/python -B -m awa2_c3t_fast.timing_review \
  --benchmark awa2_c3t_fast/runs/bench_restart_ipcfix/BENCHMARK_ONLY.json \
  --benchmark awa2_c3t_fast/runs/bench_restart_confirm/BENCHMARK_ONLY.json \
  --run-dir awa2_c3t_fast/runs/stagea_restart_throughput_v5_guardfix
```

先执行一次完整 TRAIN 哈希及权限审计，然后由主人执行 native 零更新检查，
通过后训练。各命令成功退出才执行下一条：

```bash
CUDA_VISIBLE_DEVICES='' .venv/bin/python -B -m awa2_c3t_fast.prepare \
  --fresh-stagea --run-dir awa2_c3t_fast/runs/stagea_restart_throughput_v5_guardfix
.venv/bin/python -B -m awa2_c3t_fast.stagea \
  --stage native --fresh-stagea --device cuda:0 --num-workers 2 \
  --run-dir awa2_c3t_fast/runs/stagea_restart_throughput_v5_guardfix
.venv/bin/python -B -m awa2_c3t_fast.stagea \
  --stage train --fresh-stagea --device cuda:0 --num-workers 2 \
  --run-dir awa2_c3t_fast/runs/stagea_restart_throughput_v5_guardfix
```

保持原模型、初始化、数据/增强、batch64、FP32、100轮和46,500更新。
同一次冻结前向的结果复用，不用固定特征代替 StageA 随机增强。
每500更新及每轮保存完整状态。恢复用同一 train 命令加 `--resume`：

```bash
.venv/bin/python -B -m awa2_c3t_fast.stagea \
  --stage train --fresh-stagea --device cuda:0 --num-workers 2 --resume \
  --run-dir awa2_c3t_fast/runs/stagea_restart_throughput_v5_guardfix
CUDA_VISIBLE_DEVICES='' .venv/bin/python -B -m awa2_c3t_fast.audit --stage checkpoint \
  --checkpoint awa2_c3t_fast/runs/stagea_restart_throughput_v5_guardfix/stagea/latest.pt
```

完成固定 epoch100 后，另建目录完成冻结视图缓存、FT 技术检查和全部16组：

```bash
CUDA_VISIBLE_DEVICES='' .venv/bin/python -B -m awa2_c3t_fast.prepare \
  --run-dir awa2_c3t_fast/runs/full_experiment_v3 \
  --stagea-run awa2_c3t_fast/runs/stagea_restart_throughput_v5_guardfix
.venv/bin/python -B -m awa2_c3t_fast.cache --stage build --device cuda:0 \
  --run-dir awa2_c3t_fast/runs/full_experiment_v3 \
  --stagea-run awa2_c3t_fast/runs/stagea_restart_throughput_v5_guardfix
.venv/bin/python -B -m awa2_c3t_fast.train --stage native --device cuda:0 \
  --run-dir awa2_c3t_fast/runs/full_experiment_v3 \
  --stagea-run awa2_c3t_fast/runs/stagea_restart_throughput_v5_guardfix
.venv/bin/python -B -m awa2_c3t_fast.train --stage train --device cuda:0 \
  --run-dir awa2_c3t_fast/runs/full_experiment_v3 \
  --stagea-run awa2_c3t_fast/runs/stagea_restart_throughput_v5_guardfix
```

四种子每个 B/C/D/M，20轮×466更新=9,320/模型，共149,120更新。
固定 epoch20，不按中途指标选择；FT 恢复用最后一条加 `--resume`。
全部16个最终模型通过预算及来源审计后，才打开最终 VAL；不访问 TEST：

```bash
.venv/bin/python -B -m awa2_c3t_fast.evaluate --stage final-val --device cuda:0 \
  --run-dir awa2_c3t_fast/runs/full_experiment_v3 \
  --stagea-run awa2_c3t_fast/runs/stagea_restart_throughput_v5_guardfix
CUDA_VISIBLE_DEVICES='' .venv/bin/python -B -m awa2_c3t_fast.audit --stage status \
  --run-dir awa2_c3t_fast/runs/full_experiment_v3
CUDA_VISIBLE_DEVICES='' .venv/bin/python -B -m awa2_c3t_fast.audit --stage zip \
  --run-dir awa2_c3t_fast/runs/full_experiment_v3
```

输出逐种子5项指标、样本标准差、D-B/M-B/D-C/M-C配对差值、覆盖率及资源审计。
Concept 指标是类别属性代理，不代表独立图像级忠实性。
所有 GPU 命令由主人执行。当前估算只覆盖 StageA；后续缓存与 FT 另计。
