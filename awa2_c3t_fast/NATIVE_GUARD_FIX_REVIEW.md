# 原生检查结尾的保护快照读取修复

主人在 v4 上的 native GPU 数值检查完成，但完整 CLI 之后因读取
`awa2_c3t_fast/ORIGINAL_PROTECTION_BEFORE.json` 被拒绝而退出。
v4 中的 PASS 是原代码过早写入的文件，不能用于正式训练。
保留 v4 的全部 PASS、失败、BLOCKED、输入哈希和权限日志，不删除失败锁。

修复只发生在独立 `awa2_c3t_fast/`：

- `guard_for` 增加上述唯一 JSON 的精确只读授权；父级写入规则保持原样。
  不授权整个目录、其他 JSON、VAL/TEST、原始属性表、网络或新 checkpoint。
  共享该 guard 的后续 FT 最终保护快照检查同样得到修复。
- StageA native 先完成模型/梯度对照、原始文件来源比较和 guard 正常退出，
  然后写 PASS 并输出成功提示。任一环节失败即保留 STOP，不能出现提前成功提示。
- 模型、前向/反向、损失、权重、SGD、数据增强及训练预算没有改动。

新增 `native_guard_cpu` 使用合成图像和小型视觉替身，实际运行 StageA native
入口及最终快照检查，mock 的仅为 GPU、真实输入/模型及正式批准服务。
CPU fixtures 不作为真实 GPU 技术 PASS。两个独立进程验证：

1. `--case pass`：实际受审计读取保护快照，零更新，并在全部审计后发布成功。
2. `--case final-audit-fail`：故意返回不一致快照，验证停止且无 PASS 文件/提示。
3. 精确路径可读，但写入、其他 JSON、VAL/TEST 和原始属性表均仍拒绝。

可复现 CPU 命令：

```bash
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  .venv/bin/python -B -m awa2_c3t_fast.native_guard_cpu --case pass
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  .venv/bin/python -B -m awa2_c3t_fast.native_guard_cpu --case final-audit-fail
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  .venv/bin/python -B -m awa2_c3t_fast.preflight
```

保留两次原始 GPU 测速报告，不要求重新测速。
测量来源衔接只接受 `timing_review.AUDIT_ONLY_TRANSITIONS` 中列出的两份文件
精确前后 SHA256；不把 guard 或 StageA 代码整体加入忽略名单。
其余模型、数据、增强、梯度、优化器、批循环、IPC 和运行时仍须逐文件原样匹配。
后续 GPU native 仍须对当前完整代码重新执行，不能复用失败 v4 的 PASS。

新的正式目录为 `runs/stagea_restart_throughput_v5_guardfix`。
复用主人已经完成的 TRAIN 文件哈希审计前，校验 v4 INPUTS_READY、
TRAIN_file_stats 的哈希、全部文件 size/mtime、固定数据/协议指纹及 L150。
只复制来源相同且验证成功的两份准备凭据，另写输入复用记录；不读取图像像素，
不复制任何失败 native PASS 或环境/模型状态。若凭据或文件元数据变化即停止。

主人在新目录仅需重新执行 GPU native，然后正式训练：

```bash
.venv/bin/python -B -m awa2_c3t_fast.stagea \
  --stage native --fresh-stagea --device cuda:0 --num-workers 2 \
  --run-dir awa2_c3t_fast/runs/stagea_restart_throughput_v5_guardfix
.venv/bin/python -B -m awa2_c3t_fast.stagea \
  --stage train --fresh-stagea --device cuda:0 --num-workers 2 \
  --run-dir awa2_c3t_fast/runs/stagea_restart_throughput_v5_guardfix
```

第一条须成功退出再运行第二条。GPU 操作由主人执行，Codex 只运行 CPU 回归和元数据核验。
正式100轮/46,500更新、每500更新及每轮 checkpoint、全部16个配对 FT 不变。
