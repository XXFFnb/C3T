# C3T覆盖匹配随机竞争类别消融

目录：`/home/ubuntu/PycharmProjects/SSCBM-D-CGFS/c3t_random_matched/`。
先读 [PREFLIGHT_REVIEW.md](PREFLIGHT_REVIEW.md)。CPU数学已实际通过；GPU技术检查、训练、VAL和结果打包由所有者执行，大模型未执行。

唯一新组是RANDOM_MATCHED，FT0–3从相同StageA0 epoch100独立开始，共4个新端点。原HARD/D四端点保持冻结，不重训。不使用TEST或VAL调参。

原Top1 mask和t逐槽保留；只在同一有效位置替换成可靠相反属性的均匀随机竞争类，有其他候选时排除Top1。仅剩Top1才回退并记录。不同训练轨迹的mask/梯度范数不声称匹配。候选只由合法L600构造，不用U概念GT。

## 依赖与权限

沿用现有`.venv`中的PyTorch/Torchvision、NumPy、Pillow及项目依赖，不安装、下载或替换模型。必须保留原C0、原D四checkpoint/audit/逐batch receipts、B四seed输入记录及schedule、认证DINO原图/flip CLS缓存、TRAIN图像与L600身份、112维映射、旧源码快照和原D的认证VAL数组。缺失/哈希不同即停止。

保持原B架构及全部CE/KL/BCE、学习率、batch64、20epoch/1500updates、冻结范围与BN。原循环代码对象复用，原文件/globals不修改。内部D标签仅表示原Context辅助路由；日志前缀与专属protocol/MATCHED_IDENTITY表示真实RANDOM_MATCHED。

## 四条单行命令

### 已发生FT0父目录错误时，先归档失败尝试

若报错目标为 `.../stagea0_ft0123/finetune_seed0/D`，必须先执行一次以下恢复命令，再从第1条重新检查。不要手动删除FAIL_LOCK、修改RUN哈希或复制旧TECHNICAL_PASS。

```bash
cd /home/ubuntu/PycharmProjects/SSCBM-D-CGFS && .venv/bin/python -B -m c3t_random_matched.runtime --archive-failed-parent-directory-attempt
```

恢复入口只接受已审查的原循环L31缺父目录错误；检查旧源码快照、数学协议和原生记录，并确认没有正式微调端点/训练产物。成功后旧目录完整保存在 `c3t_random_matched/runs/stagea0_ft0123_PARENT_DIRECTORY_FAIL_<时间戳>/`，含旧RUN、FAIL、锁、旧技术PASS和逐文件SHA回执。它不会启动检查/训练，也不会生成新PASS；如有其他失败、checkpoint或部分训练端点，直接停止，不自动处理。

修复后的新入口会在每个seed开始前创建父目录，原循环继续独占创建D目录。模型、采样、损失、RNG和训练预算不变。归档后重新执行第1、2条；只有新的原生检查真实通过才运行第3条。归档成功后不要重复执行恢复命令。

1. CPU数学检查：仅合成Tensor，不读取真实数据/权重，不使用GPU。

```bash
cd /home/ubuntu/PycharmProjects/SSCBM-D-CGFS && CUDA_VISIBLE_DEVICES='' .venv/bin/python -B -m c3t_random_matched.check --stage algebra
```

2. GPU原生技术检查：四个FT seed、原首批和固定首8L+首8U面板，**0次optimizer update**。包含真实输入重放和新的逐槽竞争偏导验证。只有全部真实通过才生成新的TECHNICAL_PASS。

```bash
cd /home/ubuntu/PycharmProjects/SSCBM-D-CGFS && .venv/bin/python -B -m c3t_random_matched.check --stage native --device cuda:0
```

3. 技术检查真实通过后，正式四种子训练。不重训HARD，不中途评价。

```bash
cd /home/ubuntu/PycharmProjects/SSCBM-D-CGFS && .venv/bin/python -B -m c3t_random_matched.train --device cuda:0
```

4. 全部四个新端点完成后，统一固定末轮VAL、汇总、审计及轻量ZIP。

```bash
cd /home/ubuntu/PycharmProjects/SSCBM-D-CGFS && .venv/bin/python -B -m c3t_random_matched.evaluate --device cuda:0 --package-lite
```

出现关键错误会保存FAIL/FAIL_LOCK并停止。不能删锁、伪造PASS、改RUN哈希、改公式/容差/候选来继续；部分端点不自动恢复。已认证完整端点可按哈希复用且不追加更新；完成评价后重跑第4条只复核和打包，不再次推理。

## 输出与回传

结果根目录：

```text
/home/ubuntu/PycharmProjects/SSCBM-D-CGFS/c3t_random_matched/runs/stagea0_ft0123/
```

新模型位于 `finetune_seed0/D/` 至 `finetune_seed3/D/`，该D不是历史正确极性端点。包含原训练审计、输入凭据、逐batch覆盖与私有seed、候选池、逐槽rival排名、fallback、真实竞争对及每轮梯度诊断。

`TRAIN_Top1_mask_reference_pair_counts.csv`只描述决定mask的Top1参考，真实抽样竞争证据在`TRAIN_actual_sampled_rival_pairs.csv`；不要混用。

评价目录 `evaluation/` 包含：

- `RESULTS.md`、`DECISION.json`、`EVALUATION_AUDIT.json`。
- `metrics_per_seed.csv`、`summary_mean_sample_std.csv`：HARD/RANDOM_MATCHED四种子，ddof1。
- `paired_RANDOM_MATCHED_minus_HARD_per_seed.csv`、`paired_HARD_minus_RANDOM_MATCHED_summary.csv`：正负方向在名称中明确。
- `paired_image_changes.csv`、`VAL_image_predictions.csv`、`all_200_class_metrics.csv`、`all_112_concept_metrics.csv`。
- `VAL1197_metrics.csv`、`VAL1197_paired_changes.csv`：预先固定重复敏感性。
- `TRAIN_supervision_coverage.csv`、`TRAIN_sampled_rival_rank_distribution.csv`、`TRAIN_candidate_pool_size_distribution.csv`、`TRAIN_class_coverage.csv`、`TRAIN_concept_coverage.csv`。
- `TRAIN_auxiliary_gradient_direction_probes.csv`：每轮首批，包含RM辅助、同状态HARD辅助与基础梯度；不是所有batch的总体梯度统计。
- `VAL_predictions.npz`：完整native p/logits仅留本机，不放进轻量包。

第4条成功后，回传：

```text
/home/ubuntu/PycharmProjects/SSCBM-D-CGFS/c3t_random_matched/runs/stagea0_ft0123/C3T_RANDOM_MATCHED_RESULTS_LITE.zip
```

ZIP含代码、方法审查、真实执行源码快照、身份/技术记录及结果表；排除checkpoint、DINO缓存、完整概率NPZ、逐batch大日志和运行缓存。`LITE_PACKAGE_MANIFEST.json`与`ZIP_DELIVERY.json`记录内容、大小和SHA256。所有原始大文件继续保留本机。

匹配更新预算不等于相同墙钟成本：新增只读梯度诊断与记录有开销。四FT seed仍只有一个StageA初始化；概念指标采用类级代理属性，不能解释成图片级概念忠实性。历史TEST访问及TRAIN3340/VAL3310重复限制保留，本轮不读取TEST。
