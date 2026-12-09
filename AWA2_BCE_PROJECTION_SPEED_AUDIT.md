# AwA2 P/N 运行加速审查

2026-11-20。用户已明确授权从完整断点切换并继续当前 P/N GPU 正式训练。保留原科学协议、源码与准备封存；加速代码独立放在 `awa2_c3t_fast/bce_projection_speed/`，运行 provenance 放在新 run 的 `runtime/speed/`。

实际改动为梯度记账的批量化：逐模块打包 FP64 投影统计，减少大量小张量归约与 CPU 标量同步；单个 custom autograd 节点传递 detached 最终梯度；将逐参数 Adam receipt 相等检查与非有限梯度检查打包。模型 forward、原 CE/KL/BCE/C3T 公式和 component autograd 没有改动。原 Adam 实现、FP32、TF32/AMP 关闭、模型/冻结范围、FT0 schedule、双视图、20 epochs/9320 updates、尾批13与固定epoch20评价全部保留。各步的原诊断及原停止条件仍执行。

CPU 对照覆盖 StageA0 和原 S-E3 epoch20，完整批64与尾批13，P/N 共8组。前向 loss terms 与最终梯度均逐元素完全一致。原 synthetic smoke 使用批量化实现再次通过，包括实际 Adam 接收梯度及全状态 resume 检查。CPU 的打包实现本身更慢，因此不把 CPU 耗时当作 GPU 加速证据。机器记录：`awa2_c3t_fast/runs/awa2_bce_projection_ft0_v2/runtime/speed/CPU_SPEED_PASS.json`。

已向原 P 进程发送 SIGINT；原串联命令因此未启动 N。P 在完整第4000步 checkpoint 恢复，原日志第4001–4005步未提交记录按既有恢复逻辑归档，恢复模型、Adam moments、RNG、sampler及已提交曝光，重放这5步，不增加最终优化预算。`OWNER_PARITY_P.json` 记录首次真实 GPU batch 的原/新实现对照：前向 terms 精确相等，最终梯度最大绝对误差0、相对L2误差0，无额外 optimizer step。N 启动后同样先运行对照，通过才更新。

运行脚本：`awa2_c3t_fast/runs/awa2_bce_projection_ft0_v2/runtime/speed/run_owner_fast.sh`，由 nohup 保持运行。执行顺序为 P断点续跑 → N → 两个固定epoch20评价 → 五指标汇总。每100步生成 `SPEED_PROGRESS_{P,N}.json`。源代码哈希、CPU校验、切换断点与来源保存于 `ACTIVATION_*.json`；不得将运行优化隐藏成原始实现。

GPU实测切换后前300步为 **5.3529 updates/s**（包含首次额外对照与既有诊断）；切换前首两个完整epochs为 **3.69–3.85 updates/s**。当前吞吐提高约39%–45%。这不是完整训练端到端计时，后续以 `SPEED_PROGRESS_*.json`、完整epoch计时和训练receipt为准，不承诺固定倍数或GPU利用率达到100%。所测GPU利用率低于满载；当前主要工作仍为缓存特征上的小型模型计算与梯度审计，不能仅用显存占用或利用率断言速度。

尝试将P/N改为并行调度时，自动审批拒绝了向串行runner发送SIGTERM：审批指出该信号可能中断已授权流程，且未将之前的接管授权视为并行切换授权。该命令没有执行；未通过其他方式绕过。已保留顺序运行的安全方案，删除未执行的并行启动脚本。

没有改旧 S-C/S-E3 checkpoint、日志、指标或论文。没有减少预算、关闭预设停止检查、利用VAL/TEST调整训练或修改五指标定义。P/N结果尚待完整训练与固定终点评价，性能提升在此仅指执行吞吐。
