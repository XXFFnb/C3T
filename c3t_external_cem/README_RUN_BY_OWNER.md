# 单一外部CEM基线：所有者运行说明

当前仅交付代码、协议与人工静态审查。**没有执行预检、模型加载、训练、VAL评价或TEST访问。**
先审阅项目根目录C3T_EXTERNAL_BASELINE_REPRODUCTION_PLAN.md。

唯一模型：NeurIPS2022 CEM原生架构在L600预算下的固定适配；ImageNet ResNet34、112概念、E32、RandInt仅L。无DINO、KNN pseudo、KL或C3T。与C3T只能做资源分层参照，不能称完全公平或复现原论文公开分数。

## 1. 本地依赖与身份

使用现有.venv的PyTorch/torchvision、Lightning、NumPy、Pillow、scikit-learn、joblib等现有依赖；不新增下载步骤或安装命令。
官方CEM类必须来自cem/cem/models/cem.py，而不是models/cem.py中的CEM_SSL，也不是其它site-packages版本。

只加载：
/home/ubuntu/.cache/torch/hub/checkpoints/resnet34-b627a593.pth
SHA256=b627a593bcbe140c234610266fe4f8ae95ea42fc881d091c9b6052e6b1d0590f。

合法L名单来自clean_baseline/evidence/input_provenance.json；112顺序与原TRAIN pickle和data/cub_loader.py锁定。
复用c3t_stagea1/common.py的train_inputs与短IPC临时路径函数；不复用其模型或训练runner。不要修改这些历史依赖绕过哈希核验。

## 2. 分阶段单行命令

预检仅登记源码、权重字节身份和TRAIN元数据；不构造模型：

~~~bash
cd /home/ubuntu/PycharmProjects/SSCBM-D-CGFS && .venv/bin/python -B -m c3t_external_cem.run --stage preflight
~~~

所有者审核后运行TRAIN-only技术检查；先真实四worker传输，再混合32L/32U的模型/损失/梯度与U目标NaN毒化、空L检查，0次optimizer更新：

~~~bash
cd /home/ubuntu/PycharmProjects/SSCBM-D-CGFS && .venv/bin/python -B -m c3t_external_cem.run --stage check --device cuda:0
~~~

必须出现CEM_TECHNICAL_PASS并生成TECHNICAL_PASS.json。此时只是技术验证，不代表分类性能有效。

**正式训练等待审核。** 只有所有者批准固定计划且技术检查通过后，另行复制这一行：

~~~bash
cd /home/ubuntu/PycharmProjects/SSCBM-D-CGFS && .venv/bin/python -B -m c3t_external_cem.run --stage train --device cuda:0
~~~

固定100epoch/7400更新。全程不读取VAL，不保存最佳epoch；不从已有SSCBM权重开始。L以外的零目标仅为占位，不参与BCE/GT干预。

完成后才运行固定末轮VAL：

~~~bash
cd /home/ubuntu/PycharmProjects/SSCBM-D-CGFS && .venv/bin/python -B -m c3t_external_cem.evaluate --device cuda:0
~~~

任一步失败立即停止，保留所有FAIL/RUN/快照/训练记录。没有自动resume、覆盖、重跑评价或修改超参数的入口；不要用旧main.py。没有TEST命令。

## 3. 本地结果位置与回传

目录：/home/ubuntu/PycharmProjects/SSCBM-D-CGFS/c3t_external_cem/runs/seed0/

先回传：
- RUN.json、resolved_protocol.json、TRAIN_PREFLIGHT.json；
- TRAIN_manifest.csv、TRAIN_identity.json、concept_order.json；
- TECHNICAL_PASS.json，或FAIL_*.json。

完成后另回传：
- training/TRAINING_COMPLETE.json、epoch_curves.csv、batch_receipts.csv；
- evaluation/RESULTS.md、VAL_metrics.csv；
- evaluation/VAL_200_class_metrics.csv、VAL_112_ClassLevel_concept_metrics.csv；
- evaluation/VAL_image_predictions.csv、VAL_manifest.csv；
- evaluation/VAL1197_duplicate_sensitivity.csv、EVALUATION_AUDIT.json；
- FINAL_VAL_COMPLETE.json及source_snapshot/。

本地保留training/cem_seed0_final_epoch100.pt、TRAIN_exposure_counts.npz、evaluation/VAL_predictions.npz；无需默认发送大权重。

只有一个新Seed0。所有真实成绩、时间、显存和参数量等待用户运行；不填入虚构均值/SD。类级概念指标不是图片级忠实性，开发VAL与重复内容限制随结果保留。

