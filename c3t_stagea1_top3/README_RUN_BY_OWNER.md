# StageA1 / FT0：历史Top-3 M对照已完成Top-1 D

先阅读项目根目录 `C3T_STAGEA1_TOP3_PREFLIGHT.md`。结论是PASS_STATIC，运行期检查尚未执行；没有M性能结果。

只新增一个M训练端点，历史 `objective.py::extra_loss("M")` 原样调用。初始化是已完成的独立StageA1 epoch100，不是StageA0，也不是从D继续训练。原D只读、不会重训。所有程序由项目所有者执行。

初始checkpoint：

`/home/ubuntu/PycharmProjects/SSCBM-D-CGFS/c3t_stagea1/runs/stagea1_ft0/stagea/clean_sscbm_seed1_final_epoch100.pt`

固定Top-1对照：

`/home/ubuntu/PycharmProjects/SSCBM-D-CGFS/c3t_stagea1/runs/stagea1_ft0/D/model_epoch20.pt`

依赖沿用当前项目 `.venv`、PyTorch/torchvision及原有DINO-Adapter训练依赖。官方DINO不下载、不重提取，直接按ID/视图核对原认证TRAIN CLS缓存。无TEST入口。

## 严格按顺序执行

1. 文件与TRAIN权限预检，无模型/CUDA调用（会读取TRAIN、核对图片/权重文件哈希及缓存身份）：

```bash
cd /home/ubuntu/PycharmProjects/SSCBM-D-CGFS && .venv/bin/python -B -m c3t_stagea1_top3.train --stage preflight
```

2. 原历史algebra检查，合成张量、零优化更新、不加载真实模型：

```bash
cd /home/ubuntu/PycharmProjects/SSCBM-D-CGFS && .venv/bin/python -B -m c3t_stagea1_top3.check --stage algebra
```

3. StageA1 TRAIN-only原生技术检查，零优化更新、不评价VAL：

```bash
cd /home/ubuntu/PycharmProjects/SSCBM-D-CGFS && .venv/bin/python -B -m c3t_stagea1_top3.check --stage native --device cuda:0
```

必须出现 `NATIVE_TECHNICAL_PASS optimizer_updates=0`，且没有FAIL锁，才执行下一条。检查K=1原Top-1等价、重复不变性、解析梯度/权限、冻结参数/BN、初态重放，以及D首批原Top-1 loss/梯度重放。不依据任何性能数值决定是否修改算法。

4. 唯一M正式训练，20轮、1500更新，不读取VAL：

```bash
cd /home/ubuntu/PycharmProjects/SSCBM-D-CGFS && .venv/bin/python -B -m c3t_stagea1_top3.train --stage train --device cuda:0
```

5. M的epoch20完成后，统一VAL1198评价与固定1197敏感性；重新推理已有D仅用于严格重放/配对，无训练：

```bash
cd /home/ubuntu/PycharmProjects/SSCBM-D-CGFS && .venv/bin/python -B -m c3t_stagea1_top3.evaluate --device cuda:0
```

主要指标预注册为VAL1198 Overall(M−D)百分点差；同步报告Macro-F1、Balanced、Worst、类级概念Acc/F1、逐图与全部200类。Overall未提升即记录失败并停止；不搜索K、loss、LR、epoch或子集。没有新增S，不能据此单独归因多个方向的机制收益。

## 新文件在哪里

全部新运行文件：

`/home/ubuntu/PycharmProjects/SSCBM-D-CGFS/c3t_stagea1_top3/runs/stagea1_ft0/`

- `PREFLIGHT_PASS.json`、`ALGEBRA_PASS.json`、`TECHNICAL_PASS.json`：身份与技术检查。
- `RUN.json`、`resolved_protocol.json`、`source_snapshot/`：冻结来源与全部本轮配置。
- `M/model_epoch20.pt`、`M/training_audit.json`、`M/batch_receipts.csv`、`M/epoch_curves.csv`。
- `M/q_derivative_and_gradient_routes.json`、`M/auxiliary_gradient_magnitudes.json`、`M/TRAIN_exposure_counts.npz`：真实训练诊断。
- `evaluation/RESULTS.md`：主结论；`VAL_metrics.csv`、`VAL_paired_M_minus_D.csv`：完整指标与配对差。
- `evaluation/VAL_paired_image_changes.csv`、`VAL_image_predictions.csv`、`VAL_predictions.npz`。
- `evaluation/VAL_all_200_class_metrics.csv`、`VAL_all_200_class_deltas.csv`、`VAL_all_112_ClassLevel_concept_metrics.csv`。
- `evaluation/VAL1197_duplicate_sensitivity.csv`、`VAL1197_paired_M_minus_D.csv`、`EVALUATION_AUDIT.json`。

回传以上审计/CSV/JSON/报告即可；epoch20权重和缓存保留本机，避免把大文件放入轻量结果包。

`FINETUNE_INPUTS.json`保留原StageA1 B/D的输入合同字段以供逐字匹配，不表示本轮训练B/D；本轮只有M，所有新checkpoint明确登记StageA1/FT0/Top-3 M。

## 失败与已有文件

任一步失败均保留FAIL记录并写 `FAIL_LOCK.json`，后续训练拒绝启动。不得删除锁、改RUN、更新旧hash或另换run-tag重试到正结果。需要技术修复时先保留证据并人工审查；不改数学目标、容差、数据流或预算。

正式训练不支持部分恢复。已完整认证的M再次调用只会核对后返回 `additional_updates=0`。评价目录已存在则停止，不自动覆盖或重新选择模型。

D的旧报告曾因NameError在报告写入阶段中断，原预测已通过独立脚本恢复。新评价检查恢复时的已登记文件指纹并重放D；保留旧FAIL/恢复报告，不宣称旧尾部审核已经重新运行。

交付时只做人工静态核对，助手没有执行任何程序、训练、推理或自动检查。
