# AwA2 TRAIN-L Resampling: FT0 Owner Run

可行性报告：项目根目录 `AWA2_CONCEPT_RESAMPLING_FEASIBILITY.md`。CPU审查、轻量合成检查和真实TRAIN四样本入口检查均已完成；没有执行GPU或正式训练。当前已准备目录：`awa2_c3t_fast/runs/awa2_concept_resampling_ft0`。

新组S-C/S-E3仅改变TRAIN采样；StageA0、FT0、原损失、模型、Adam、两视图规则及预算固定。每个标准batch64张，保留原13张尾批。两组共18,640 updates；不重训旧C/E3。当前入口拒绝FT1–FT3和任何损失/采样超参数覆盖。

## 本机GPU命令

从项目根目录运行。以下命令仅供所有者执行；Codex未执行。

```bash
CUDA_VISIBLE_DEVICES=0 .venv/bin/python -B -m awa2_c3t_fast.resampling.train \
  --arm S-C --seed 0 --device cuda:0 \
  --stagea-run awa2_c3t_fast/runs/stagea_crop_first_v10 \
  --run-dir awa2_c3t_fast/runs/awa2_concept_resampling_ft0 &&
CUDA_VISIBLE_DEVICES=0 .venv/bin/python -B -m awa2_c3t_fast.resampling.train \
  --arm S-E3 --seed 0 --device cuda:0 \
  --stagea-run awa2_c3t_fast/runs/stagea_crop_first_v10 \
  --run-dir awa2_c3t_fast/runs/awa2_concept_resampling_ft0 &&
CUDA_VISIBLE_DEVICES=0 .venv/bin/python -B -m awa2_c3t_fast.resampling.evaluate \
  --device cuda:0 \
  --stagea-run awa2_c3t_fast/runs/stagea_crop_first_v10 \
  --val-cache-run awa2_c3t_fast/runs/awa2_c3t_e3_ft0 \
  --run-dir awa2_c3t_fast/runs/awa2_concept_resampling_ft0 &&
CUDA_VISIBLE_DEVICES='' .venv/bin/python -B -m awa2_c3t_fast.resampling.summarize \
  --run-dir awa2_c3t_fast/runs/awa2_concept_resampling_ft0 \
  --baseline-run awa2_c3t_fast/runs/full_experiment_v14 \
  --e3-run awa2_c3t_fast/runs/awa2_c3t_e3_ft0
```

若用户主动中断某组，针对该组用同一train命令加`--resume`。恢复使用完整optimizer/RNG/已提交batch游标，丢弃未提交trace的显示行并留存归档；不重置预算。已有完成组可复用。普通运行错误会保留BLOCKED审计，需要查明错误后修复，不应强行绕过。

评价器在两组固定epoch20 checkpoint及完整trace全部封存前拒绝打开VAL。它复用旧E3已封存且协议一致的VAL特征，只对新student做固定评价；不重新提取ResNet/DINO特征。TEST保持关闭。原五项指标及0.5概念阈值不变。

## 汇总产物

全部位于`awa2_c3t_fast/runs/awa2_concept_resampling_ft0/`：

- `AWA2_CONCEPT_RESAMPLING_RESULTS.md`：四组FT0全部五项指标、配对差值、监督曝光及逐epoch损失/梯度。
- `metrics_FT0.csv`、`paired_deltas_FT0.csv`：主要差值S-E3−S-C；描述性差值S-C−旧C、S-E3−旧E3；原E3−C及采样×C3T交互。
- `training_diagnostics_by_epoch.csv`、`supervision_counts.csv`：CE/BCE/KL/C3T梯度范数、余弦、L/U损失、监督覆盖。
- `finetune_seed0/{S-C,S-E3}/supervision_trace.csv`：每个实际更新的L曝光及L/U损失、potential/applied C3T triples。
- 各组`diagnostics.csv`：每100更新和epoch末的梯度审计，含C3T参数组路径；`exposure.npy`为真实图像曝光计数。
- `evaluation/RESULTS.json`：不可变固定评价；`predictions_*.npz`保存对齐图像身份的logits和概念概率，供后续离线审查。

S-C实际C3T梯度及applied updates均为0。其potential C3T方向是相同模型上额外计算的诊断，不进入优化。不能将potential triples记成S-C实际施加的C3T监督。

L/U CE与KL按曝光样本数聚合，L BCE按每图85概念平均；C3T是原有效triples均值。审计梯度平均只代表固定检查点。总任务类别分布完全不变，但FT0的L监督类别分布由每类60次变为76–358次，对原均匀分布TV=0.134907。两新组严格匹配该变化；新旧协议同时改变频率、累计监督剂量及L类别组成，不能将跨协议差值解释为C3T的独立贡献。

## CPU准备复现

当前工作区已完成以下步骤。若复制到另一份相同项目，按顺序执行；无GPU和正式优化器更新。

```bash
CUDA_VISIBLE_DEVICES='' .venv/bin/python -B -m awa2_c3t_fast.resampling.feasibility &&
CUDA_VISIBLE_DEVICES='' .venv/bin/python -B -m awa2_c3t_fast.resampling.smoke &&
CUDA_VISIBLE_DEVICES='' .venv/bin/python -B -m awa2_c3t_fast.resampling.prepare \
  --source-run awa2_c3t_fast/runs/full_experiment_v14 \
  --stagea-run awa2_c3t_fast/runs/stagea_crop_first_v10 \
  --run-dir awa2_c3t_fast/runs/awa2_concept_resampling_ft0 &&
CUDA_VISIBLE_DEVICES='' .venv/bin/python -B -m awa2_c3t_fast.resampling.entry_check \
  --stagea-run awa2_c3t_fast/runs/stagea_crop_first_v10 \
  --run-dir awa2_c3t_fast/runs/awa2_concept_resampling_ft0
```

真实入口检查只使用4张TRAIN缓存行，进行CPU前向和梯度核对，不调用optimizer.step。它不是正式实验或VAL评估。
