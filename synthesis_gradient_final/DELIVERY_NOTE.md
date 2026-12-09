# 交付包说明

打包日期：2026-11-04。最终结论：**NO-GO，结束 D-CGFS 合成梯度改进路线，不启动训练。**

首先阅读 `FINAL_REPORT.md`。成功运行原始结果位于 `runs/seed0_cuda_init_repair/analysis/`，关键文件为 `summary.json`、`crossfit_comparison.csv`、`class_effects.csv`、`gradient_scope.csv` 和 `pair_stability.csv`。保留全部 NPZ，供有需要的接收者复核逐项梯度与匹配子集；不要求重新运行。

交付包包含：

- 本目录的必要代码、固定 protocol、静态审查、成本说明、CUDA 修复记录、报告模板及最终报告。
- 成功运行的完整 plan 和分析结果，包括新生成的 clean native/CE 输入及梯度内积 NPZ。
- 原 `seed0` 的文件计划及 CUDA 初始化失败回执，保留故障来源。
- `reference/` 中的相关模型源码及历史证据文本副本，保持原相对路径，供离线阅读。它们不替代原仓库，不改变运行时导入。

排除 `runtime/`、`__pycache__/`、`.pyc` 等运行缓存。未打包原始图片、数据集 pickle、227 MB clean checkpoint、legacy 权重或完整 Python 环境；因此本包可以直接审阅结果，单独解压后不能脱离原项目加载模型。README 中的命令依赖既有项目环境及指定数据/权重。源码/protocol/checkpoint/结果绑定哈希见成功运行的 `summary.json`。

`reference/` 中不含训练或验证数据标签文件，不复用旧实验的合成特征。打包只进行了文件复制、归档和 SHA256 文件校验，没有执行 Python、模型或实验程序。
