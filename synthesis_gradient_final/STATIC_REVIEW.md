# 静态审查：原默认合成 CE 能改变什么

审查方式：只读仓库源码、JSON/CSV/Markdown 及目录；未解包或加载权重/特征，没有运行 Python、推理、自检或训练。结论范围是本地可读代码与既有历史回执，不把历史结果当作本次新测量。

## 1. 实际分类路径

| 环节 | 源码位置 | 实际行为 |
| --- | --- | --- |
| 合成来源 forward | [`step2_synthesize_data.py:955`](../step2_synthesize_data.py#L955)、:1171 | `@torch.no_grad()` 包围合成；由源图获取 native 正/负 contexts、native p 和空间 feature |
| 概念 context 运输 | [`step2_synthesize_data.py:1182`](../step2_synthesize_data.py#L1182) | D 上 target pos/neg 替换 base pos/neg，非 D 保留 base；不是完全不变的 base embedding |
| 存盘/重载 | [`step2_synthesize_data.py:694`](../step2_synthesize_data.py#L694)、[`step3_balance_training.py:270`](../step3_balance_training.py#L270) | 保存 CPU payload，再 `torch.load`；模型生成源图表示的计算图不跨缓存保存 |
| 原默认任务概率 | [`step3_balance_training.py:654`](../step3_balance_training.py#L654) | 默认 `synthetic_task_concept_source=base`，使用缓存 `concept_probs_base`，不是空间预测的合成概念概率 |
| native head 入口 | [`models/sscbm.py:184`](../models/sscbm.py#L184)、:206、:439 | `z=pos*p+neg*(1-p)`；flatten 112×32=3584，输入原 `c2y_model`（200类线性层，含 bias） |
| 空间 feature 的边 | [`models/sscbm.py:472`](../models/sscbm.py#L472) | fused feature 仅用于 heatmap pooling 的 `c_pred_unlabeled`；默认任务 embedding 不消费它 |
| 原合成 CE | [`step3_balance_training.py:1094`](../step3_balance_training.py#L1094) | 缓存 `z_s` 对 target 标签 CE，更新 head；不能沿缓存逆向更新 context/probability generators |

**不能把“空间 feature 传进了 `predict_from_features`”理解为“原默认 CE 通过空间 fusion 学习”。** 函数同时返回两个输出，CE 只取任务 logits；默认该输出不依赖空间 feature。D 的 context 替换仍会改变 head 输入，但这与空间融合的效果是两回事。

原 `base` 路径的等价充分输入为：

```
x_s = flatten((M*pos_t+(1-M)*pos_b)*p_b
            + (M*neg_t+(1-M)*neg_b)*(1-p_b))
```

因此本次可以只重建这个输入，精确测量被要求的默认合成 CE 梯度，无需为不影响该 CE 的空间分支重新生成 mask/图片。这个等价性不延伸到 `predicted`、`predicted_disc_mix`、on-the-fly 或 concept-repair 路径。

## 2. 参数冻结与梯度贡献

原 Step3 在 :806 冻结 `pre_concept_model`，:853 将 `requires_grad=True` 的其余参数放入 Adam，:923 调用 `model.train()`。**冻结参数并不冻结 BN running statistics**；原训练还有真实图像 forward，不能据此称旧 backbone 状态完全不变。

| 默认合成损失 | 是否有数值 | 实际有效参数贡献 |
| --- | --- | --- |
| Synthetic task CE | 有 | `c2y_model.weight/bias` |
| Synthetic D concept BCE | 有 | 缓存路径中不连接模型可训练参数 |
| Prototype loss | 有 | 同上，不计为有效模型更新 |
| Synthetic distribution regularization | 有 | 经默认 synthetic logits，主要仍是 head；不属于本次单样本 CE 分析 |
| Original task / teacher / base preservation | 有 | 真实图像路径可连到 native context/probability/head；不与单样本 synthetic CE 混算贡献 |

历史实测佐证：[`PHASE2_MECHANISM_DIAGNOSTICS.md:16`](reference/PHASE2_MECHANISM_DIAGNOSTICS.md#L16) 表中 synthetic task 到 c2y 平均范数 .027（5/5），context/probability/backbone 为0；synthetic concept/prototype 全0。该诊断对真实任务测出了 backbone 梯度，不能借此反推实际 Step3 的冻结配置；冻结配置以训练源码为准。Phase3A 的训练 scope 审计也记录 frozen backbone 为0。

本次分析保留“原 Step3 冻结 backbone，其他参数可训练”的 scope 做实际 autograd 审计，而不是先只开放 head 后自证 head-only。只有实际收到 CE 梯度的 head 进入内积。模型保持 eval，BN 和全部 state 最后逐 tensor 对照 C0；使用 `autograd.grad`，无 optimizer、无 `.backward()` 累积、无更新。

## 3. 已验证失败，不重复的修复

历史文件 [`PHASE3A_SYNTHESIS_GRADIENT_REPAIR_RESULTS.md:66`](reference/PHASE3A_SYNTHESIS_GRADIENT_REPAIR_RESULTS.md#L66)：五 seed、20轮、1480步、配对/数量/原始与合成曝光预算匹配。

| 对照 | 修复内容 | 相对 V0 Overall | Selected Target |
| --- | --- | --- | --- |
| V1 | 仅 aligned_pool | −.03 ± .05 pp | +.26 ± .78 pp |
| V2 | 仅 on-the-fly 梯度路径 | −.03 ± .29 pp | −.75 ± 1.78 pp |
| V3 | aligned_pool + on-the-fly | +.01 ± .24 pp | −.71 ± 1.81 pp |

[`models/dcgfs_modules.py:134`](../models/dcgfs_modules.py#L134) 的修复会重新 forward 当前模型的 source images，运输带图的 contexts，并以空间预测的 synthetic concept probabilities 重新组合 task embedding；故其 CE 可以连到 native generators。该实现还为冻结 backbone 的额外 source forward 临时使用 eval，恢复原模式。**本次不重新实现或训练这条路径。**

Phase3A :190–192 已明确 NO-GO：fusion-only ΔM 的95%区间 `[-.681276,-.162999]`。Phase3A.1 [`结果:385`](reference/PHASE3A1_CAUSAL_DECOMPOSITION_RESULTS.md#L385) 进一步分解 V3 full ΔM 22.536006：context .905401、concept-route 22.052742、fusion −.422138；“总 margin 增长”不证明 fusion 有用。Selected 比 generic_mix 的 target accuracy −1.778 pp，区间跨0（:390）。

历史 Concept-Faithful F0 从 C0 的 Overall 72.3706%、Macro-F1 71.1962% 改善到 73.9566%、72.9061%。同协议 FN 相对 F0 只多1张正确，未满足其独立收益门槛；见 [`nacr_concept_faithful/runs/seed0/results_summary.json`](../nacr_concept_faithful/runs/seed0/results_summary.json)。NR-DCS 为 `NO_EXPANSION_SIGNAL`（[`报告`](reference/diagnostic_results/nr_dcs_cub_seed0_v1/RESULTS.md)）；CW−F0 Overall 0、Macro-F1 +.0147 pp（[`报告`](../concept_consistent_reweight/runs/seed0_fp32_audit_repair/RESULTS.md)）。这些记录不支持再加合成损失/加权/梯度修复作为下一条探索路线。

## 4. 合法 clean 资产与不可兼容资产

**唯一初始化**：`clean_baseline/runs/stagea_seed0_numeric_repair/clean_sscbm_seed0_final_epoch100.pt`，本地目录可见238,014,095 bytes；历史 provenance 记录 SHA256 `84241643d9765c529fff2eacbc64fa124aedb2211db6015f06fb9dedc5398b8c`、epoch100、7400步、无 historical checkpoint 初始化。今天没有重新计算二进制哈希或加载它。用户运行时先校验 SHA，再 `weights_only=True`、显式取 `state_dict`、核对包装元数据、450 tensors 和 `strict=True`，拒绝旧 `build_sscbm(... strict=False)` 静默兼容。

**clean 合成候选：未找到可认证的可用缓存。** 在可读 `generated_data` 的配置/manifest/provenance 文本里没有找到该 clean 权重的绑定；既有 native/NACR/NR-DCS cache 也不等同于默认 D-CGFS 的合成 contexts。没有打开旧 `.pt/.npz` 猜兼容。不能从“同维度/同模型名称/可加载”推断来自同一个模型。

`generated_data/phase2_cub_seed0_full_legacy_dcgfs/step2_protocol_config.json` 明确绑定 `checkpoints/CUB-200-2011_seed0/SemiSupervisedConceptEmbeddingModel.pt`。旧 sources 的 TRAIN 限制只证明图像来自 TRAIN；**不证明 pair、D 和合成标签选择也完全 TRAIN-only**：[`find_weak_classes.py:153`](../find_weak_classes.py#L153) 读取 `val_dl`，`labeled_ratio=1.0`，:201–234 从 VAL 概念标签求 prototype；:377 将这些统计交给 pair selector。因此本次不使用旧 pair/D、source-row shortlist、quality rank、mask 或 payload。

可复用的是 clean StageA **训练前**冻结的 `train_only_overlap_candidates.json` 五对，和 provenance 的 `overlap_diagnosis.pairs`，二者一致。其规则是 TRAIN pretrained NN5 class overlap，并非使用 C0/VAL 错误重新挑对。D 要重新按原 positive-gap Top10 从合法600-L计算，不复用 StageB 的 all-signed-differences。

## 5. 任务边界与今天的决策

用户给定 TRAIN 99.60% 与 VAL 72.37% 的差距提示训练内与泛化脱钩。历史 StageA 报告另有600张 train-L 的 task accuracy 99.6667% 和 concept accuracy 99.6071%；这些不同域/指标不能混称全 TRAIN 类别准确率。本次不执行复测来补出新的数值。

在干净的新候选不存在且没有新梯度分析结果时，**今天的决策为 NO-GO：没有证据支持启动梯度筛选训练。** 当前交付允许用户只执行最后一次局部可行性分析；如果数值极小、跨 TRAIN 面板不稳或不能明显超过同预算随机筛选，直接关闭该合成梯度路线。不会把训练内 margin 变化写成 VAL 泛化，也不会把线性一阶估计写成真实更新收益。
