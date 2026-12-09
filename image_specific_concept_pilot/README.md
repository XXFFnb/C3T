# Image-Specific Concept Supervision Pilot：静态审查与运行

当前仅完成源码阅读、隔离实现及人工静态核对。**没有执行shell、Python、数据统计、自检、模型加载、训练或评价；没有新实验数值。** 运行时的SHA/预算/梯度检查尚待你本人执行。

## 静态审查结论

1. **真实预算是75步/轮，20轮共1500步/臂**。历史F0的 `concept_consistent_reweight/run.py::train_arm` 111、233–235行及真实 `concept_consistent_reweight/runs/seed0_fp32_audit_repair/F0/training_audit.json` 6–10行支持这一点。两臂合计3000次更新，不是每轮1500步。每臂实际训练图片暴露95920、两视图暴露191840；无新增StageA训练。
2. **F0概念BCE不是StageA加权BCE**。`concept_consistent_reweight/native.py::base_objective` 97–124行实际为：
   ```python
   target = concept_targets[concept_L]
   bce = F.binary_cross_entropy(p[:n][concept_L], target)
   total = ce + config["teacher_weight"] * teacher_kl + config["concept_weight"] * bce
   ```
   默认mean覆盖当前批合法L的全部112维，仅主视图；不使用model里保留的concept loss weight buffer。固定teacher_weight=.05、concept_weight=.1。任务CE为两个视图均值；TeacherKL对拼接后的相同两视图计算，temperature=1。原F0权重全为1，无样本重加权。
3. **优化与模型直接复用F0**。`concept_consistent_reweight/native.py::restore_clean` 9–39、`configure_student` 42–49、`native_forward` 62–83及`run.py` 90–93行：ResNet34、112×32 native embedding、原3584→200头；只更新concept_context_generators、concept_prob_generators和c2y_model。真实F0审计记录可训练参数7892233，并提供初始化state及scope SHA。新实现运行时必须精确匹配这些历史记录。所有模块保持eval，骨干/BN/未用空间模块冻结；不启用GT intervention。
4. **图像与随机流不变**。`concept_consistent_reweight/data.py::make_views/TrainViews` 129–179行：同一CenterCrop299，主视图ToTensor+Normalize(mean=.5,std=2)，副视图仅p=.5的水平翻转；不是随机裁剪或ColorJitter。直接复用原Dataset、view_seed和training_loader。原schedule为私有RandomState(120031)的20次排列，见`weights.py` 49–50行；只复用这个排列公式，不调用任何重加权构建。每轮样本/seed摘要及第一批像素必须匹配真实F0的TRAIN receipts；FM/FI逐批实际像素、mask、seed、CPU/CUDA随机流另作精确配对。
5. **L身份以原始名单为准**。`concept_consistent_reweight/data.py::provenance_membership/load_train` 46–126行读取 `SSCBM_CLEAN_STAGEA_SEED0_NUMERIC_REPAIR_PROVENANCE.json::L_membership`（12467行起），并与SHA固定的 `clean_baseline/evidence/input_provenance.json::dataset.chosen_global_indices` 对照。每类3张只是额外一致性检查，不能替代600个原始索引。随后核对TRAIN pickle SHA、图片字节SHA及官方images.txt/image_class_labels.txt中的ID/路径。
6. **模型数值设置沿用训练F0源码**。`concept_consistent_reweight/run.py::configure_numeric` 36–45行：seed0，4个CPU线程，cudnn benchmark=False、deterministic=False、cudnn TF32=True、matmul TF32=False、fp32，无AMP/梯度裁剪。与上次Oracle程序的backend设置不完全相同，所以最终会对真实F0 checkpoint统一推理并报告实际值，不抄用或凑齐历史舍入指标。

实际优化器固定Adam：native LR=1e-5、head LR=1e-4、betas=(.9,.999)、eps=1e-8、weight_decay=0、无scheduler；batch64、drop_last=False、num_workers=0。模型构造器中保存的StageA SGD属性不是本次实际优化器。

## FM/FI唯一受控差异

新文件均位于 `image_specific_concept_pilot/`，没有覆盖原代码、配置、checkpoint或结果。

- `common.py`：固定配置/SHA、原F0源文件与训练receipt身份、读写权限。
- `annotations.py::image_labels/prepare_supervision`：只为真实TRAIN-L提取GT，构造共用mask、固定schedule及正负/有效预算审计。
- `training.py::masked_objective/train_arm`：同一原F0 native forward、CE/KL、参数组和更新预算。
- `export.py::evaluate_final`：全部训练结束后的统一评价与结果导出。
- `run.py`：只执行FM和FI，随后评价；失败不自动重试或恢复。
- `fixed_config.json`：本次全部固定设置，并逐项对照SHA固定的原F0配置。

FM取合法TRAIN-L预处理类级标签；FI取同一图片的原始MTurk二值标签。mask完全相同：certainty仅3/4且高置信值一致，冲突或无法确认的slot排除。112维顺序与前次Oracle相同：SHA固定的 `data/cub_loader.py::SELECTED_CONCEPTS/CONCEPT_SEMANTICS`，逐项匹配原312维语义名；raw属性ID=零基索引+1，不搜索映射。

BCE先通过mask收集有效元素，再 `sum / 有效元素数`；不先对NaN做BCE再乘0。无有效维度的L图片只跳过concept BCE，任务CE和KL照常保留。U和无效位置在两套训练target中都保持NaN；**FI不以类级标签补齐**。两臂每个批次、每轮、20轮的有效元素暴露必须一致；正负比例因标签定义不同而允许不同，并分别报告。不人为匹配梯度数值或另加重加权。

原TRAIN pickle整体反序列化不可避免，但沿用F0，仅在已认证L索引读取/转换attribute_label，U概念不被提取或用于目标。原始image_attribute_labels.txt是共享文件：先按600个L图片ID及模型112个属性ID过滤，再解释value/certainty；不解析其他TRAIN、VAL或TEST的概念值，也不解释未选中属性的取值。VAL标注仅在两臂epoch20完成后为报告读取；TEST始终禁止。不读取旧Target/Base、D、prototype、合成候选或Oracle结果文件来训练。

运行时逐批检查native梯度有限/非零和冻结参数无梯度；每轮首个有效BCE批单独验证p梯度只在合法主视图mask内，之后才进行唯一优化backward。每轮精确比较所有冻结参数及BN buffer、Teacher全部state。只保存epoch20；两个最终checkpoint和配对预算审计齐全后，才开放VAL。

## 本机单行运行命令

沿用已运行F0/Oracle的项目 `.venv` 及其PyTorch、torchvision、NumPy、Pillow、Lightning等既有依赖；不安装软件、不下载预训练权重。

```bash
cd /home/ubuntu/PycharmProjects/SSCBM-D-CGFS && .venv/bin/python -B -m image_specific_concept_pilot.run --device cuda:0
```

所有结果生成于：

`/home/ubuntu/PycharmProjects/SSCBM-D-CGFS/image_specific_concept_pilot/runs/seed0/`

目录必须尚不存在；如只是输出名称冲突，可加 `--run-tag retry1` 创建独立新目录，不能恢复中途优化器或改变科学协议。没有自动CPU回退或batch-size/epoch/seed搜索。精确耗时及显存尚未测量；逐批像素/RNG配对审计会有CPU开销，但不增加优化步骤。

### 首次运行缺少csv导入后的重跑

首次 `runs/seed0/failure.json` 记录 `NameError: name 'csv' is not defined`，发生在FM首批优化更新后写入CSV的位置，尚未保存epoch20权重或进入VAL评价。已在 `training.py` 补充标准库 `import csv`；没有改变训练协议。保留原失败目录及源码快照，使用下面的命令在新目录中从同一个C0重新完成两个训练臂：

```bash
cd /home/ubuntu/PycharmProjects/SSCBM-D-CGFS && .venv/bin/python -B -m image_specific_concept_pilot.run --device cuda:0 --run-tag retry1
```

本次重跑的输出目录为 `/home/ubuntu/PycharmProjects/SSCBM-D-CGFS/image_specific_concept_pilot/runs/seed0_retry1/`，回传文件为该目录下的 `REPORT_BUNDLE.zip`。原 `runs/seed0/REPORT_BUNDLE.zip` 仅为失败记录，不能作为完成结果。此修复仅通过IDE阅读和编辑，未执行程序或运行自检。

训练初始化仅允许：

`clean_baseline/runs/stagea_seed0_numeric_repair/clean_sscbm_seed0_final_epoch100.pt`  
SHA256：`84241643d9765c529fff2eacbc64fa124aedb2211db6015f06fb9dedc5398b8c`

历史F0仅在最终评价加载：

`concept_consistent_reweight/runs/seed0_fp32_audit_repair/F0/model_epoch20.pt`  
SHA256：`95309d2eb33c14fa973184881f83c81f542aa96b5015e538e31a53b1f9b9b1d5`

严格加载完整450-tensor state，不使用silent strict=False；不会从F0继续训练，也没有其他权重替代。C0历史全VAL预测文件只用于训练结束后的1198张复现核对，不消费其所在旧目录的任何类别配对规则。

## 评价和预定判定

全部训练结束后，C0（上下文）、真实历史F0、FM、FI在同一原VAL1198上各作一次最终统一评价；不根据VAL选择epoch或修改规则。模型输入只有图像，无GT intervention。

任务Overall、Macro-F1、Balanced、Worst和全部200类；`ClassLevel_concept_*` 表示原预处理类级概念指标，`ImageHighConfidence_concept_*` 表示原始图片高置信有效维度指标，两者不能混称。没有有效图片标注时该图的图片概念指标为空，任务结果保留。另给FI−FM、FI−F0、FM−F0和逐图纠错/新增错误。

本pilot在训练前采用F0所在历史实验协议中的1pp描述性门槛：FI相对FM及F0的Overall和Macro-F1均至少提升1pp，并且两项主比较的双侧exact McNemar经固定family=2校正后p<.05，才报告该固定设置下图片级概念监督有收益证据。McNemar只检验任务正确性，不等于Macro-F1显著性或跨seed确认。否则报告“监督定义改动没有验证出任务性能收益”，停止，不进行参数搜索。这个门槛在训练前固定，并非训练超参数。

FI−FM控制相同mask下的标签定义；FI−F0同时包含mask和归一化预算变化，不能全部归于图片级标签。任何正向结论也不能声称D-CGFS合成成功。原图MTurk不等于无噪声裁剪后真值；保留原数据及TRAIN3340/VAL3310同内容重复的既有限制。

## 需回传的文件名

主命令结束后打印 `RETURN_FILE`。正常或失败都会尝试生成：

`/home/ubuntu/PycharmProjects/SSCBM-D-CGFS/image_specific_concept_pilot/runs/seed0/REPORT_BUNDLE.zip`

**回传这个ZIP即可**。它包含下列报告、配对凭据、预测、固定配置及实际源码快照，不含大体积模型权重和.cache：

```text
resolved_protocol.json
protocol_audit.json
paired_training_audit.json
supervision_audit.json
supervision_plan.npz
train_manifest.csv
train_class_budget.csv
train_concept_budget.csv
execution.log
artifact_sha256.json
source_snapshot/**

FM/initialization_and_scope.json
FM/training_audit.json
FM/epoch_curves.csv
FM/batch_receipts.csv
FM/image_exposure_counts.npz
FI/initialization_and_scope.json
FI/training_audit.json
FI/epoch_curves.csv
FI/batch_receipts.csv
FI/image_exposure_counts.npz

evaluation/RESULTS.md
evaluation/metrics.csv
evaluation/all_200_class_metrics.csv
evaluation/all_200_class_deltas.csv
evaluation/all_112_concept_metrics.csv
evaluation/VAL_image_predictions.csv
evaluation/VAL_predictions.npz
evaluation/paired_deltas.csv
evaluation/paired_image_changes.csv
evaluation/C0_strict_replay.json
evaluation/evaluation_audit.json
evaluation/decision.json
```

本地另保留 `FM/model_epoch20.pt`、`FI/model_epoch20.pt`，不要删除。失败时还会有 `failure.json`；缺失的完成报告不伪造，须检查ZIP内状态，而不能将“ZIP已生成”当实验成功。

仅当两臂训练已完成、报告阶段失败时，可用独立导出入口，不重训、不选择新epoch；写入新的evaluation_retry1目录：

```bash
cd /home/ubuntu/PycharmProjects/SSCBM-D-CGFS && .venv/bin/python -B -m image_specific_concept_pilot.export --run-dir image_specific_concept_pilot/runs/seed0 --report-tag evaluation_retry1 --device cuda:0
```

导出入口必须核对完成标记、训练源码/配置、计划和最终checkpoint SHA；不会覆盖旧报告，也不会恢复或执行训练。
