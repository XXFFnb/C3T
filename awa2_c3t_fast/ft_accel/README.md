# 当前 AwA2 后续实验入口

当前有效目录：`awa2_c3t_fast/runs/full_experiment_v14`。
初始化固定为 `awa2_c3t_fast/runs/stagea_crop_first_v10/stagea/final_epoch100.pt`。

已完成 29,773 张 TRAIN 图像的两种真实 canonical view 特征缓存：
ResNet pool512 与 DINO CLS768，仅提取一次，四种子/四方法共享。
缓存构建使用16个图像worker；微调只读内存映射特征，使用0个图像worker，避免重复解码、
多进程传输和视觉编码器前向。微调同时运行四个独立seed进程，每个进程固定执行B/C/D/M。
每个模型保持batch64、20轮、9,320次Adam更新，共16个模型、149,120次更新。

原85个概念生成器的逐层FP32前向、原损失、Adam参数组、随机视图公式和样本顺序均保留。
日常梯度有限性检查改为拼接后一次检查，仍拒绝NaN、Inf、缺失梯度及冻结参数收到梯度。
每100次更新及每轮末仍使用原方法记录梯度范数；checkpoint每500更新及每轮末保存。
零正式更新的native检查覆盖四方法、完整batch、末尾13图像batch和无L图像batch，
对照副本的全部参数及缓冲值逐位相同。证据见 `FT_NATIVE_PASS.json`。

尝试过的概念层合批在16步可丢弃副本中超出预先固定的参数容差，未用于正式FT，
其失败证据保留在 `full_experiment_v12`。`execution.py:from_features`仅保留实验参考，
`install()`不安装它；正式运行明确记录 `experimental_context_batching_enabled=false`。
并行进程的短暂IPC初始化使用文件锁，数值训练不串行。

`resources.py`仅额外注册DINO身份文件已逐个固定SHA的精确源码文件，修复原缓存校验读取
LICENSE被拒的问题；没有放开目录、VAL、TEST、原始属性表或其他模型文件权限。
原25个fast核心文件和原项目的保护文件均未修改。

流水线已实际启动，依次执行：缓存完成检查、native一致性检查、四seed的全部B/C/D/M、
原全16模型固定终点封存、统一VAL3700评价及统计、审计ZIP。TEST始终关闭。
出现任何子进程失败会停止整个训练组并保留checkpoint，不自行修改参数或挑选种子。

查看状态与日志：

```bash
cat awa2_c3t_fast/runs/full_experiment_v14/PIPELINE_STATUS.json
tail -f awa2_c3t_fast/runs/full_experiment_v14/FT0_console.log
```

FT1/FT2/FT3对应同目录的其他三份日志。`workflow_console.log`记录阶段切换。
`EXECUTION_EXTENSION.json`固定全部扩展源码哈希，`execution_source/`保留启动时源码。
实测训练轮耗时读取各模型的 `epoch_curves.json`；梯度检查的局部测速不能代替完整训练吞吐。

只在当前workflow确实退出、已审查故障原因且扩展源码未变化时，才恢复同一目录：

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  .venv/bin/python -B -m awa2_c3t_fast.ft_accel.workflow --resume \
  --device cuda:0 --run-dir awa2_c3t_fast/runs/full_experiment_v14 \
  --stagea-run awa2_c3t_fast/runs/stagea_crop_first_v10
```

最终结果位于 `full_experiment_v14/evaluation/metrics_per_seed.csv`、
`metrics_mean_sample_std.csv`、`paired_mean_sample_std.csv`。
当前训练阶段的GPU利用率采样达到99%，不据此宣称持续满载或全局最优速度。
