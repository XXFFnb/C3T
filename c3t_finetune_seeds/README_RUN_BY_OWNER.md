# C3T：同一StageA0下的配对微调Seed1–3

本目录只增加复现入口、身份校验和结果导出。成功的 `c3t/`、`dino_sscbe/` 及所有历史权重/结果保持原样。C3T公式、0.1权重及所有训练超参数冻结。

**已交付代码，尚未运行。先阅读 [PREFLIGHT_REVIEW.md](PREFLIGHT_REVIEW.md)。实际哈希、逐批输入流、梯度和评价须由本人执行后核验。**

## 固定内容与身份

- 初始化：`clean_baseline/runs/stagea_seed0_numeric_repair/clean_sscbm_seed0_final_epoch100.pt`。
- 历史SHA256：`84241643d9765c529fff2eacbc64fa124aedb2211db6015f06fb9dedc5398b8c`。
- StageA始终为0。Seed1/2/3只决定微调训练顺序及视图随机性，不能称为独立StageA复现。
- C：原B全部损失 + 0.1 × 合法TRAIN-L主视图普通概念BCE。
- D：原B全部损失 + 0.1 × 已成功Seed0的C3T。直接导入原 `c3t.method.extra_loss`，不改公式、不加范数正则。
- 每臂20 epoch、75步/epoch、1500 Adam更新；batch64，末批60。新训练共6臂、9000更新。
- 原B的CE双视图、0.05冻结C0 Teacher KL、0.1合法600张TRAIN-L概念BCE全部保留。C额外BCE使其普通概念项总系数为0.2；D保留0.1普通BCE再加0.1 C3T。
- Adam：native lr=1e-5，head/adapter lr=1e-4，betas=(0.9,0.999)，eps=1e-8，weight_decay=0；不加调度、AMP、裁剪或新损失。
- 同一原B结构、768→512早期CLS适配器、冻结原FC、112×32 native表示及200类原线性分类头。可训练参数8,287,497。
- 原骨干、FC、BN、未用空间模块和C0 teacher保持冻结/eval。
- 主视图CenterCrop299；次视图仅原协议水平翻转。原始及翻转CLS来自已有认证缓存，不重新提取DINO，不加载probe、不用Patch。
- 类别属性仍仅由原StageA0的600张合法TRAIN-L构建；三样本一致、正负相反位置规则完全沿用Seed0。TRAIN-U概念目标保持NaN。

已有B Seed1–3直接引用：

`bp1_finetune_seeds/runs/stagea0_ft123/finetune_seed{1,2,3}/B/model_epoch20.pt`

配对直接借用每个Seed已经保存的 `TRAIN_schedule.npz`，不重新生成顺序。C/D逐批核对同Seed B的样本、视图种子、像素、翻转、实际两视图CLS特征和RNG收据，任一不符即停止。静态审查不能预先宣称1500批实际匹配。历史数值后端保留cuDNN deterministic=False；不承诺跨运行权重逐位相同。

## 用户本人执行的命令

以下每条均为一行，助手没有执行任何一条。先完成TRAIN-only身份准备，再决定运行训练。

1. TRAIN-only元数据准备（不加载模型，不调用CUDA，不读取VAL/TEST；会读取TRAIN图片身份、已有CLS缓存和schedule）：

```bash
cd /home/ubuntu/PycharmProjects/SSCBM-D-CGFS && .venv/bin/python -B -m c3t_finetune_seeds.train --stage preflight
```

2. 六个C/D端点依次训练；B和Seed0不重训，训练期间不评价VAL：

```bash
cd /home/ubuntu/PycharmProjects/SSCBM-D-CGFS && .venv/bin/python -B -m c3t_finetune_seeds.train --stage train --seed all --arm all --device cuda:0
```

也可分种子启动；三条全部成功后才评价。完整训练审计存在时会校验并复用；没有审计的中断目录不会覆盖或恢复：

```bash
cd /home/ubuntu/PycharmProjects/SSCBM-D-CGFS && .venv/bin/python -B -m c3t_finetune_seeds.train --stage train --seed 1 --arm all --device cuda:0
```

```bash
cd /home/ubuntu/PycharmProjects/SSCBM-D-CGFS && .venv/bin/python -B -m c3t_finetune_seeds.train --stage train --seed 2 --arm all --device cuda:0
```

```bash
cd /home/ubuntu/PycharmProjects/SSCBM-D-CGFS && .venv/bin/python -B -m c3t_finetune_seeds.train --stage train --seed 3 --arm all --device cuda:0
```

3. 六个新端点均完成后统一评价VAL1198；只读回放旧B Seed1–3和Seed0 B/C/D，以获得同定义Context诊断，并要求旧预测与指标复现。总计12个固定epoch20端点，每端点一次VAL前向：

```bash
cd /home/ubuntu/PycharmProjects/SSCBM-D-CGFS && .venv/bin/python -B -m c3t_finetune_seeds.evaluate --device cuda:0
```

4. 汇总原开发Seed0、新Seed1–3，以及所有Seed0–3；不加载模型，不读取图片：

```bash
cd /home/ubuntu/PycharmProjects/SSCBM-D-CGFS && .venv/bin/python -B -m c3t_finetune_seeds.summarize
```

运行环境继承原B：PyTorch/torchvision/numpy/Pillow、GPU和数值后端必须与认证记录一致。脚本使用项目已有虚拟环境和依赖，不下载模型、不替换缓存。缺失或不一致时保留失败记录并停止，不能静默改变协议。

如有未完成目录，需要保留其内容。可为**相同冻结配置**使用新的输出标签 `--run-tag retry1`；训练、评价和汇总三种入口必须使用同一标签。输出标签不改变算法/随机种子；不得借此依据VAL反复筛选运行。已完成的评价会校验并复用，不反复新增评价。评价导出中断时仅可用新的 `--report-tag evaluation_retry` 保存同一组固定权重的导出，不能改模型。

## 输出位置

默认全部新结果位于：

`/home/ubuntu/PycharmProjects/SSCBM-D-CGFS/c3t_finetune_seeds/runs/stagea0_ft123/`

每个 `finetune_seedN/{C,D}/` 保存：

- `model_epoch20.pt`、`training_audit.json`、`initialization_and_scope.json`。
- `batch_receipts.csv`、`epoch_curves.csv`、20份epoch收据。
- `q_derivative_and_gradient_routes.json`、`auxiliary_gradient_magnitudes.json`、`gradient_and_freeze_audit.json`。
- 合法监督位置/类别/概念/类对覆盖和样本暴露记录。

主要回传文件：

- `summary/SUMMARY.md`。
- `summary/all_four_finetune_seed_metrics.csv`。
- `summary/D_B_D_C_and_C_B_seedwise_deltas.csv`。
- `summary/group_mean_sample_std.csv`、`summary/paired_delta_mean_sample_std.csv`（样本标准差ddof=1）。
- `summary/per_seed_context_norm_direction_and_concept_accuracy.csv`。
- `summary/context_scale_direction_comparisons.csv`、`summary/B_C_D_actual_training_pairing.csv`、`summary/summary_audit.json`。
- `evaluation/metrics.csv`、`paired_deltas.csv`、`paired_image_changes.csv`。
- `evaluation/all_200_class_metrics.csv`、`all_200_class_deltas.csv`。
- `evaluation/VAL_context_direction_norm_summary.csv`、`TRAIN_final_epoch_context_diagnostics.csv`。
- `evaluation/ClassLevel_all_112_concept_metrics.csv`、`VAL1197_duplicate_sensitivity.csv`。
- `evaluation/checkpoint_identities.json`、`historical_replay_audit.json`、`audit.json`。
- 根目录 `RUN.json`、`resolved_protocol.json`、`student_environment.json`、`REPLICATION_PREFLIGHT.json`、`FROZEN_TRAIN_L_IDENTITY.json`、三个完成标记及六份训练审计/梯度审计。

保留 `evaluation/VAL_predictions.npz` 供逐图独立复核；回传轻量报告时可不附权重、大收据及NPZ，但本机不得删除其原件。

## 范数判读边界

Context差异定义为 `e_positive−e_negative`（不是之前极性分解的一半）。分别报告所有概念块范数及有效位置范数。

有符号归一化方向余弦为
`t*((W_y−W_r)·(e_positive−e_negative))/(||W_y−W_r||*||e_positive−e_negative||)`。
固定同Seed B的竞争类别后，B/C/D使用相同的可靠相反属性位置；另保留各自竞争类别诊断。

若C3T诊断损失下降、范数增加但归一化方向没有改善，不能排除尺度解释。余弦改善也不能完全排除范数放大或分类头协同变化的贡献。类级概念准确率与概念Macro-F1单列，不能称为图片级概念忠实性；VAL只用于末轮报告，禁止据此调参。TEST结果与算法继续冻结。
