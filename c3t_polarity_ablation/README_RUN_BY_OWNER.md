# C3T极性监督必要性消融：运行说明

项目：`/home/ubuntu/PycharmProjects/SSCBM-D-CGFS`。

先阅读 [PREFLIGHT_REVIEW.md](PREFLIGHT_REVIEW.md)。CPU数学检查已在本项目解释器上真实通过；GPU原生检查、正式训练及VAL评价均未由大模型执行。首轮CPU夹具dtype错误和对应源码已完整归档，详见预审报告。

## 唯一固定实验

- 原D：正确极性Top-1 C3T，复用FT0–3的冻结checkpoint和认证VAL预测，不重训。
- FLIP：同状态原D的r/mask/v/q不变，只翻转有效符号。
- SHUFFLE：同状态原D的r/mask/v/q不变，只对本批全部有效符号做一次置换，保留正负总数。空集、全同号或偶然不变时不重抽。
- RANDOM_RIVAL：对每张图从非真实199类均匀选择一个r，再重新计算合法mask/t/v/q；覆盖率不匹配，必须报告。

全部新模型从相同StageA0 epoch100独立开始，FT seed0、1、2、3。原DINO-Adapter结构、CE/KL/BCE、0.1辅助系数、20epoch/1500更新、数据和冻结策略保持不变。没有外部强教师KD、Top-3损失、梯度投影、额外参数、合成数据或TEST入口。

原训练函数 `c3t_finetune_seeds.train.train_arm` 的代码对象被直接复用，在新函数自己的globals中绑定objective/记录回调；原模块globals和源码均不修改。内部沿用arm=`D`才能走原Context辅助路径。因此新checkpoint位于 `FLIP/finetune_seed0/D/` 等路径，**该内部D标签不代表原正确极性模型**；外层目录、专属protocol、auxiliary_loss和 `ABLATION_IDENTITY.json` 明确区分变体。评价脚本同时严格检查这些身份。

## 依赖和冻结输入

使用已有 `.venv` 的PyTorch、Torchvision、NumPy、Pillow及原项目依赖，不自动安装、下载或切换解释器/模型。GPU阶段要求与原B缓存记录相同的数值backend。

必须保留原C0、原D四checkpoint、原D/B逐batch凭据、原四seed schedule、TRAIN图像、L600名单及112维映射、官方DINO原图/flip CLS缓存、原source_snapshot/RUN/协议及认证VAL数组。缺失或哈希不符即停止，不伪造缓存兼容。

StageA初始化：

```text
clean_baseline/runs/stagea_seed0_numeric_repair/clean_sscbm_seed0_final_epoch100.pt
SHA256=84241643d9765c529fff2eacbc64fa124aedb2211db6015f06fb9dedc5398b8c
```

所有概念目标只来自原合法TRAIN-L600，U保留NaN；类别属性是原class-level代理属性。原主视图CenterCrop299，次视图同裁剪随机水平翻转，使用实际对应视图的DINO CLS。训练全程不读VAL或TEST。

训练曝光和optimizer预算严格相同；新增梯度方向诊断会增加只读VJP和日志成本，不能声称墙钟时间完全相同。实际时间、显存和参数更新审计由原循环在各端点保存。

## 四条完整单行命令

### 已发生F0白名单失败时，先保留旧记录

如果已出现本次 `concept_consistent_reweight/runs/seed0_fp32_audit_repair/F0/model_epoch20.pt` 的Guard拒绝，先执行以下一次性命令，再从下面第1条重新开始。不要直接删除FAIL_LOCK或修改RUN哈希。

```bash
cd /home/ubuntu/PycharmProjects/SSCBM-D-CGFS && .venv/bin/python -B -m c3t_polarity_ablation.runtime --archive-failed-native-preflight
```

该入口只接受已审查的prepare阶段F0读取拒绝，确认无正式端点/模型张量、无技术PASS并核验旧源码快照；不符合条件就停止。成功后完整旧目录位于 `c3t_polarity_ablation/runs/stagea0_ft0123_NATIVE_F0_GUARD_FAIL_<时间戳>/`，旧RUN/FAIL/锁/访问记录保留，归档回执逐文件记录哈希。它不会复制旧PASS到新运行，不会启动数值检查或模型。随后第1条创建新输出并真实重做CPU数学检查，第2条重新登记修复后源码并执行完整0更新检查。

本次仅修复原B配置所需的一个F0文件读取登记，没有改变数学、超参或原Guard。归档及修复后的原生检查均须由所有者运行。若此次归档成功，不要再次执行归档命令。

1. **CPU数学检查**。只用合成Tensor/小型Context模块和线性头，不读数据集、checkpoint或GPU。若同源码已通过会验证哈希后复用真实PASS。

```bash
cd /home/ubuntu/PycharmProjects/SSCBM-D-CGFS && CUDA_VISIBLE_DEVICES='' .venv/bin/python -B -m c3t_polarity_ablation.check --stage algebra
```

2. **GPU原生技术检查，0次optimizer update**。仅由所有者运行；四个FT seed均检查原实际首批及预先固定的首8张L/首8张U技术面板。检查不改变正式训练数据顺序和曝光。读取TRAIN，禁止VAL/TEST；全部通过后才生成新的 `TECHNICAL_PASS.json`。

```bash
cd /home/ubuntu/PycharmProjects/SSCBM-D-CGFS && .venv/bin/python -B -m c3t_polarity_ablation.check --stage native --device cuda:0
```

3. **正式四种子训练**。技术检查真实通过后执行；共12个新增端点，严格按FLIP四seed→SHUFFLE四seed→RANDOM_RIVAL四seed完成。不训练原D，不中途评价，不选择epoch/seed。

```bash
cd /home/ubuntu/PycharmProjects/SSCBM-D-CGFS && .venv/bin/python -B -m c3t_polarity_ablation.train --device cuda:0
```

4. **统一末轮VAL评价、四seed汇总、审计和轻量ZIP**。只有全部12端点完成才允许评价；旧D使用已认证完整native p/logits数组，重放其身份、ID和原指标，不重新训练或选择模型。

```bash
cd /home/ubuntu/PycharmProjects/SSCBM-D-CGFS && .venv/bin/python -B -m c3t_polarity_ablation.evaluate --device cuda:0 --package-lite
```

任一关键检查失败时保留 `FAIL_*.json`、`FAIL_LOCK.json` 和访问审计并停止。不得自行删除锁、改RUN哈希、改公式/权重/容差/样本/seed以追求通过。正式训练不自动恢复部分端点。已认证完整端点可按哈希复用，不新增更新；已完成评价重跑第四条只复核和打包，不再推理。

## 结果位置

```text
/home/ubuntu/PycharmProjects/SSCBM-D-CGFS/c3t_polarity_ablation/runs/stagea0_ft0123/
```

每个新端点：`<FLIP|SHUFFLE|RANDOM_RIVAL>/finetune_seed<0|1|2|3>/D/`，含checkpoint、原逐batch凭据、类别/概念/图像监督覆盖、epoch曲线、辅助梯度与方向、冻结审计及外层变体身份。

最终核心文件：

- `ALGEBRA_PASS.json`、`PREFLIGHT_PASS.json`、`TECHNICAL_PASS.json`、`ALL_TRAINING_COMPLETE.json`、`RUN.json`及源码快照。
- `evaluation/RESULTS.md`、`DECISION.json`、`EVALUATION_AUDIT.json`。
- `metrics_per_seed.csv`、`summary_mean_sample_std.csv`：全部四方法、四seed，标准差ddof=1。
- `paired_vs_D_per_seed.csv`：新组减D；`paired_D_minus_ablation_summary.csv`：D减新组，两种符号方向明确区分。
- `paired_image_changes.csv`、`VAL_image_predictions.csv`、`all_200_class_metrics.csv`、`all_112_concept_metrics.csv`。
- `VAL1197_metrics.csv`、`VAL1197_paired_vs_D.csv`：剔除固定重复VAL3310的敏感性，不替代1198主结果。
- `TRAIN_supervision_coverage.csv`：历史D轨迹、各消融实际轨迹及同状态D的监督量分开。
- `TRAIN_auxiliary_gradient_direction_probes.csv`：每轮首批的辅助梯度范数、缩放后范数、相对基础梯度、与同状态正确D的真实参数内积/余弦。
- 完整p/logits保存在本机 `evaluation/VAL_predictions.npz`，不会被轻量回传规则删除。

第四条成功后，回传这个ZIP即可：

```text
/home/ubuntu/PycharmProjects/SSCBM-D-CGFS/c3t_polarity_ablation/runs/stagea0_ft0123/C3T_POLARITY_ABLATION_RESULTS_LITE.zip
```

ZIP包含新代码、预审、执行源码快照、身份与技术记录、结果表、配对预测、覆盖及梯度记录；排除checkpoint、DINO缓存、完整p/logits NPZ、逐batch大日志和运行缓存。`LITE_PACKAGE_MANIFEST.json` 明确列出纳入文件、哈希及保留在本机的大文件；`ZIP_DELIVERY.json`记录真实包大小和SHA256。

## 解释边界

相同系数不代表相同辅助梯度范数；不同训练轨迹的当前rival和mask可以不同。同状态D/FLIP/SHUFFLE位置完全一致，不强行冻结历史D的rival。随机竞争类同时改变覆盖，不能将差值单独归因于竞争语义。

同StageA0下四个FT seed不是四个独立StageA。类级概念指标不证明图片级忠实性；概念Macro-F1沿用112个概念各自正类F1均值、阈值0.5。TRAIN3340/VAL3310同内容和历史TEST访问限制保留，本轮完全不读TEST。

预先将D对FLIP、SHUFFLE的四seed Overall差均为正且平均Macro-F1差为正标记为“描述性稳定支持”。所有非正向、混合和覆盖变化结果完整报告，不选择有利seed，不声称统计显著性或独立因果证明，不据结果追加变体。
