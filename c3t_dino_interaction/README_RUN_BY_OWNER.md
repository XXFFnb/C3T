# 冻结结果的离线交互整理

主审计报告在项目根目录 `C3T_DINO_INTERACTION_AUDIT.md`。本目录只新增一个标准库离线整理程序；不训练、不加载权重、不推理，不读取原始图片/数据划分/原始概念标注、DINO特征缓存或TEST。保存的合法TRAIN-L属性表仅用于身份一致性核对，VAL概念指标只引用现有汇总。

由项目所有者执行：

```bash
cd /home/ubuntu/PycharmProjects/SSCBM-D-CGFS && .venv/bin/python -B c3t_dino_interaction/analyze_saved.py
```

新结果位于：

`/home/ubuntu/PycharmProjects/SSCBM-D-CGFS/c3t_dino_interaction/results/seed0_saved_only/`

先检查 `OFFLINE_SUMMARY.md`、`identity_and_protocol.json`、`availability.json`；逐图和全部200类表分别为 `image_interactions.csv`、`class_interactions.csv`，梯度/监督整理为 `matched_train_probes.csv`、`auxiliary_gradient_groups.csv`、`train_coverage_by_epoch.csv`。

遇到不一致即停止，保留原文件，不配平数据、不修补历史哈希。输出目录已存在也会停止。仅重复整理时，可追加 `--output c3t_dino_interaction/results/seed0_saved_only_repeat1` 指定新目录；分析口径不改变。

Checkpoint SHA来自既有认证记录；该程序不重新hash权重字节。它核对关键源码快照、保存收据和冗余预测表，并记录本次实际读取文件的SHA。未保存的逐样本梯度或动态概念mask无法恢复，保持NOT AVAILABLE；因果中介与跨种子交互仍不可识别。1197敏感性仅剔除事先登记的重复VAL ID3310，不进行样本搜索。

交付时仅做了人工静态阅读，未执行程序或自动检查。没有GPU命令或新训练入口。
