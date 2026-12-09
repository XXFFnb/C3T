# CUDA 内存统计初始化顺序修复

用户首次执行 `--stage all --device cuda:0 --batch-size 64` 已完成文件计划：1768张不同图、168张源图、1600张锚点、1255个候选，分对为256/256/256/247/240；文件计划实测2.3913208049998502秒。以上是用户提供的运行结果，不是助手测量。

随后在 `torch.cuda.reset_peak_memory_stats(device)` 报 `RuntimeError: Invalid device argument`。该行在 `restore_model` 之前，旧 `analysis/` 目录为空；没有加载 clean 模型、提取表示、计算梯度或执行 optimizer step。此次基础设施异常不能解释为合成梯度有害。

静态读取当前 `.venv/lib/python3.11/site-packages/torch/cuda/memory.py` 可见，`reset_peak_memory_stats` 直接调用 `_cuda_resetPeakMemoryStats`，不会自行进行 CUDA lazy initialization。原代码只有 `is_available()` 就重置 allocator 统计，遗漏了显式初始化。修复将设备规范化为 `torch.device` 并检查编号，先 `torch.cuda.init()`、`set_device()`、`synchronize()`，随后才重置峰值统计并加载模型。

另增加仅用于保存修复运行的输出名称 `seed0_cuda_init_repair`。保留旧计划与 `failure_*.json`，在新目录重建相同 seed0 文件计划，以让源码哈希绑定新代码；不篡改旧 manifest、不忽略其哈希检查、不复用未生成的缓存。protocol.json、随机种子、候选与锚点构造、随机对照、数值设置和停止门槛均未调整。

用户恢复命令：

```bash
cd /home/ubuntu/PycharmProjects/SSCBM-D-CGFS && .venv/bin/python -B -m synthesis_gradient_final.run --stage all --device cuda:0 --batch-size 64 --run-name seed0_cuda_init_repair
```

新结果位置：`synthesis_gradient_final/runs/seed0_cuda_init_repair/analysis/summary.json`。新目录同样拒绝覆盖。

助手仅进行了文本阅读与代码编辑，没有执行 Python、CUDA、模型加载、推理、训练或自检。修复未经过运行验证。当前没有可用梯度证据，仍为不启动训练的 NO-GO。
