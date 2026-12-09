# C3T CVPR 2027 补充材料整合计划与一致性审查

首版于 2026-11-23 完成。2026-11-24 已将四项封存的 CUB 分析排成独立英文 LaTeX 增补稿并完成数值、来源与编译核验。增补预览共 11 页、12 张表、4 幅图。投稿版补充材料的主文件、依赖及同次提交的正文仍待取得。最终合稿、原章节逐项保留及 AwA2 正文逐句核对待完成。[增补预览 PDF](c3t_supplement_integration/preview.pdf) · [可移入原稿的 LaTeX 入口](c3t_supplement_integration/c3t_additions/sections.tex) · [AwA2 一致性风险清单](AWA2_SUPPLEMENT_CONSISTENCY_RISKS.md)

## 1. 当前版本边界与交付范围

当前工作区可定位的 C3T 稿件材料是 [c3t_cvpr_materials/README.md](c3t_cvpr_materials/README.md) 所列的 LaTeX 片段、方法说明及来源索引。未定位到包含这些片段的“已提交 Supplementary Material”主文件、完整 CVPR 模板或包含 AwA2 结果的已提交正文源码。因此：

- 下文逐项覆盖当前可见的原有材料；不能把它称为对已提交补充材料全部章节的完整盘点。实际章节名称、编号、额外实验、引用和篇幅仍须与提交版本核对。
- 新章节相对投稿稿件的位置、整册编号和整册页数均为拟定。第 10 节列出独立预览的实际编号。当前尚未核验投稿工程版式或整册页数。
- 第一阶段交付本计划与 [AwA2 一致性风险清单](AWA2_SUPPLEMENT_CONSISTENCY_RISKS.md)。续作使用只读的封存 CSV、审计记录和实验图排写新章节。正文与原补充实验的接入点以实际投稿工程为准。
- 找到提交版本后，先绑定该版本的路径和文件哈希、展开其 input/include 依赖并补齐逐节映射，再实施 LaTeX 整合。不能用现有片段重建一个文件后称其为原提交版本。

第一阶段只读核对了 CSV 字段、记录范围、已有审计和图表来源。续作直接由封存表排版，独立复算同种子差值及样本 SD，逐项核验见第 10 节。模型权重、训练及推理均未调用。

## 2. 原有材料逐项保留/修改计划

以下“原章节/材料”来自当前可见片段及配套说明，不是推定的已提交目录。原有实验结果均保留，主要改动仅为增加协议限定、交叉引用和新增审计。

| 原章节/材料 | 当前文件 | 保留及修改计划 |
|---|---|---|
| 原始 Top-1 方法、极性公式、梯度路径 | c3t_cvpr_materials/latex/method.tex；METHOD_AND_ALGORITHM.md | 保留原方法及条件偏导说明。强调固定 contexts 下的敏感度不等于实际总优化梯度，也不保证多类别准确率改善。 |
| 原始训练算法 | c3t_cvpr_materials/latex/algorithm.tex | 保留；与新增离线评估算法明确区分，不把干预/审计描述成训练步骤。 |
| 原生 CEM/Adapter 路径图 | c3t_cvpr_materials/figures/native_c3t_path.tex | 保留为计算结构示意图；注明不是实验数据图，不作为机制获证的证据。 |
| CUB B/C/D 四种子主表、任务与概念指标 | c3t_cvpr_materials/tables/main_results.tex；EXPERIMENTS_AND_TABLES.md | 原 VAL1198 结果不替换。补充指向 VAL1197/1196 的敏感性表，保留 D−B、D−C、C−B 逐种子差值及负向项。 |
| 训练期范数 2×2 控制 | c3t_cvpr_materials/tables/norm_2x2.tex | 完整保留 B_free/D_free/B_fixed/D_fixed、交互效应、概念 Macro-F1 下降和约束 B 的退化；不把收益分解成已证实的“方向贡献占比”。 |
| 逐种子范数/Top-3 配对图 | c3t_cvpr_materials/figures/paired_ablation_plots.tex | 保留四面板与所有负值；只能由现有真实 E07/E12 数据生成，不能换入 smoke 图。 |
| Top-3 与 Single-Evidence 补充消融 | c3t_cvpr_materials/tables/top3_supplement.tex | 保留 D/M/S、M−D、M−S、S−D 及不稳定性。Top-3 不替代原 Top-1 主方法；旧 DECISION 标记不作新的研究裁决。 |
| 训练后范数敏感性 | c3t_cvpr_materials/EXPERIMENTS_AND_TABLES.md 中 seed0 posthoc norm 段落 | 保留四种冻结模型设置、原 eps 和固定概率约定；与训练期 2×2 控制分开，不因缺少独立 tex 表而遗漏。 |
| 历史固定 seed0 TEST 复核 | c3t_cvpr_materials/tables/frozen_test.tex | 保留原聚合表、纠错/新增错误/净变化及单种子限制；改进披露历史暴露，不能称为首次独立盲测。不重读逐图 TEST 预测。 |
| 复现协议、数据权限与局限 | c3t_cvpr_materials/PROTOCOL_AND_LIMITATIONS.md | 扩充上游 proxy 未认证、历史 TEST 暴露、StageA 的 VAL 监控、两种跨 TRAIN–VAL 重复及 CPU/GPU 差异。 |
| 既有图注与结论段 | c3t_cvpr_materials/FIGURE_CAPTIONS_AND_CLAIMS.md | 保留原实验描述；新增结论只引用下列封存证据，不将局部极性提升写成因果忠实性或普遍干预收益。 |
| 数据与身份来源 | c3t_cvpr_materials/SOURCE_INDEX.md；evidence/ | 保留 E01–E19、M01–M10。新来源另编号；原始结果优先于转录副本，不声称转录副本与原文件字节哈希一致。 |

如果提交版还有当前片段未包含的章节或实验，默认保留并补入此表；不擅自以“与新材料重复”为由删除。

## 3. 建议新增位置与篇幅

以下 S 编号仅为整合草案，最终服从提交版既有结构和编号。

| 草案位置 | 内容 | 预计双栏页数 |
|---|---|---:|
| S1 | 共同协议、种子统计与证据边界 | 1 |
| S2 | 原方法、算法及结构示意 | 1.5 |
| S3 | 原 CUB 四种子结果与配对对照 | 1 |
| S4 | 原范数 2×2、Top-3/S、posthoc norm 控制 | 2.5 |
| S5（扩充） | Data Integrity & Leakage Audit，包括历史 TEST 访问 | 2 |
| S6（新增敏感性子节） | 固定排除 3310/10474 的 VAL1196，并列 VAL1198/1197 | 1.5 |
| S7（新增） | Held-out Concept Polarity Analysis，两套固定 B rivals 分列 | 3 |
| S8（新增） | Concept Intervention Behavior，预算 1/3/5 和三套 VAL mask | 3 |
| S9 | 保留原 seed0 TEST 聚合复核，并交叉引用 S5 | 0.5 |
| S10 | 数值重放审计、研究局限及结论范围 | 1 |
| S11 | 四种子完整表、分层和失败案例详表 | 3–5 |

合计估计 **20–22 页**；表格换页和模板可能使其增至约 24 页。此数值未编译验证，不是官方页数上限。原论文中已有的表不必在补充材料无理由重复，但原补充实验不能据此删除。若版面超限，先压缩重复文字、调整表格排版；完整种子、负向项与协议披露不得静默移除。机器可读 CSV 可作附带证据，不能代替正文中关键结果和局限。

## 4. 权威数据目录

以下路径均相对项目根目录 /home/ubuntu/PycharmProjects/SSCBM-D-CGFS。后续表图来源中的前缀按此展开。

| 前缀 | 真实目录 |
|---|---|
| A | c3t_finetune_seeds/runs/stagea0_ft123/summary/ |
| N | c3t_norm_control/runs/stagea0_ft0123/summary/ |
| M | multi_competitor_c3t/runs/stagea0_ft0123/summary/ |
| T | c3t_final_audit/runs/seed0/test_review/report/ |
| H | pce_sscbm_final_test/runs/seed0_test_once/report/ |
| Q | c3t_final_audit/runs/seed0/val_norm_match_guardfix1/report/ |
| P0 | cub_heldout_polarity/runs/stagea0_ft0123/ |
| I | cub_data_integrity/runs/audit_v1/ |
| V | cub_val1196/runs/sensitivity_v1/ |
| P1 | cub_concept_intervention/runs/stagea0_ft0123/ |
| AW | awa2_c3t_fast/runs/full_experiment_v14/evaluation/ |

### 4.1 每张计划表对应的数据

表号为计划号；跨页长表可以分面板，数据口径不得改变。

| 计划表 | 保留/新增内容 | 直接真实数据文件 |
|---|---|---|
| T01 | 原 B/C/D 四种子主结果与逐种子值 | A/group_mean_sample_std.csv；A/all_four_finetune_seed_metrics.csv |
| T02 | 原 D−B、D−C、C−B 配对统计 | A/paired_delta_mean_sample_std.csv；A/D_B_D_C_and_C_B_seedwise_deltas.csv |
| T03 | 原范数 2×2 与交互、半差异范数 | N/group_mean_sample_std.csv；N/paired_effect_mean_sample_std.csv；N/seedwise_factorial_effects.csv；N/VAL_radius_statistics.csv |
| T04 | 原 D/M/S、配对及全部种子 | M/group_mean_sample_std.csv；M/VAL_metrics.csv；M/paired_mean_sample_std.csv；M/VAL_paired_deltas.csv |
| T05 | 原 seed0 posthoc norm 四设置 | Q/VAL_metrics.csv |
| T06 | 原 seed0 历史 TEST 聚合与配对纠错 | T/TEST_metrics.csv；T/TEST_paired_deltas.csv；H/TEST_metrics.csv（历史 F0 参照，不混入新方法/多种子表） |
| T07 | 精确/近重复、筛查覆盖与复核状态 | I/duplicate_scan/duplicate_summary.csv；I/duplicate_scan/duplicate_candidates.csv；I/duplicate_scan/PROTOCOL.json；I/reviewed_duplicate_pairs.csv；I/manual_duplicate_review_status.csv；I/MANUAL_REVIEW_AUDIT.json |
| T08 | 概念权限与历史 TEST 访问证据、未决事项 | I/concept_permission_findings.csv；I/CONCEPT_PERMISSION_AUDIT.json；I/endpoint_permission_and_budget_audit.csv；I/historical_TEST_step4_experiments.csv；I/historical_TEST_fixed_reviews.csv；I/historical_TEST_metric_inventory.csv；I/historical_TEST_influence_assessment.csv |
| T09 | 三套 VAL mask 下 Accuracy/Macro-F1/Balanced Accuracy | V/task_per_seed.csv；V/task_summary.csv；V/VAL1196_mask.csv；V/PREDICTION_AND_MASK_AUDIT.json |
| T10 | 三套 mask 的 D/M−B/C 同种子配对 | V/task_paired_per_seed.csv；V/task_paired_summary.csv |
| T11 | Held-out polarity 四方法，两套固定 B rivals | P0/per_seed.csv；P0/summary.csv；P0/ATTRIBUTE_AUDIT.json；P0/PROTOCOL.json |
| T12 | Polarity 四个主要配对、正向种子数及分布 | P0/paired_per_seed.csv；P0/paired_summary.csv；P0/per_seed.csv（signed q、范数、零槽、分位数、违反率） |
| T13 | VAL1196 polarity 敏感性，完整并列 1198/1197 | V/polarity_per_seed.csv；V/polarity_summary.csv；V/polarity_paired_per_seed.csv；V/polarity_paired_summary.csv；V/P0_REAGGREGATION_AUDIT.json |
| T14 | 概念/竞争类别的退化，以及 TRAIN-L 只读对照 | P0/subgroups_per_seed.csv；P0/subgroup_paired_per_seed.csv；P0/subgroup_paired_summary.csv；P0/summary.csv（TRAIN-L，不作为 held-out 证据） |
| T15 | 干预 1/3/5：pre/post Accuracy、gain、纠错/新增错误、margin、Macro-F1/Balanced | P1/per_seed.csv；P1/summary.csv；P1/fixed_B_selections.csv；P1/VAL_masks.csv |
| T16 | 干预配对差值、三套 mask、共享与各自正确/错误分层 | P1/paired_per_seed.csv；P1/paired_summary.csv；P1/per_seed.csv；P1/polarity_behavior_consistency.csv |
| T17 | CPU/GPU 重放差异、决策变化与解析 margin 误差 | P0/REPLAY_AUDIT.json；P0/historical_GPU_geometry_crosscheck.csv；P1/NUMERICAL_AUDIT.json；P1/historical_GPU_baseline.csv |
| T18（待正文版本核对） | AwA2 初步/完整协议及完整四种子负向结果 | AWA2_CROSS_DATASET_INTERIM_RESULTS.md；AW/metrics_per_seed.csv；AW/metrics_mean_sample_std.csv；AW/paired_mean_sample_std.csv；见单独风险清单，不暗中替换旧表 |

T09/T10 的原有 1198/1197 内容与旧完整性审计 I/val_per_seed.csv、I/val_mean_sample_SD.csv、I/val_paired_per_seed.csv、I/val_paired_mean_sample_SD.csv 交叉核对。新表引用 V 的已封存三 mask 结果，不覆盖旧 I/P0 表，也不为正文临时重算不同协议。

### 4.2 每张计划图对应的数据与现有真实文件

| 计划图 | 内容及使用边界 | 源数据与可复用文件 |
|---|---|---|
| F01 | 原计算路径示意；非实验图 | c3t_cvpr_materials/figures/native_c3t_path.tex；源码依据见 SOURCE_INDEX.md 的 C01–C09 |
| F02 | 原四面板配对消融；保留负值 | N/seedwise_factorial_effects.csv；M/VAL_paired_deltas.csv；现有 figures/paired_ablation_plots.tex（在 c3t_cvpr_materials 下，尚未编译） |
| F03 | Held-out sign/alignment/norm 总览，VAL1198 | P0/per_seed.csv（连线、散点和四种子均值及样本 SD），P0/summary.csv 可对照，原图 P0/figures/heldout_polarity_overview.pdf 及同名 svg |
| F04 | Held-out 同种子配对变化 | P0/paired_per_seed.csv；P0/paired_summary.csv；P0/figures/heldout_paired_changes.pdf 及同名 svg |
| F05 | VAL1198 固定 B Top-3 的有效三元组分布 | 核对 `cub_heldout_polarity/summarize.py` 的 `figures` 后更正。直接输入是 P0/seed{0,1,2,3}_{B,C,D,M}.npz 的 mask、signed_q、alignment、delta_norm，在每个种子内求经验 CDF 后等权平均。真实图为 P0/figures/heldout_geometry_distributions.pdf 及同名 svg。逐图 CSV 和种子分位数都不能还原此图。 |
| F06 | 全部干预预算与三 mask 的曲线 | P1/summary.csv 的 all 层（四种子均值及样本 SD），原图 P1/figures/intervention_curves.pdf 及同名 svg |

上述既有 P0 图仅代表其原先标注的分区/参考规则，不能把图中的 VAL1198/1197 改标题后冒充 VAL1196。VAL1196 以 T09/T10/T13 和已有 P1 三 mask 曲线报告；若需新增图，只允许从 V 的真实封存 CSV 另存生成，记录来源，不覆盖原图。完整性审计本计划使用表，不强行加入图像示例或新读 TEST 图片。

严禁使用任何 smoke、preflight_v1、SYNTHETIC_ONLY_* 路径的表图，尤其不能误用 P1/smoke/figures/intervention_curves.pdf。原生结构示意是方法图，不能伪装为真实实验测量。

### 4.3 现成英文片段的使用

- P0/supplement_tables.tex、P0/supplement_analysis.tex。
- I/integrity_tables.tex、I/integrity_analysis.tex。
- V/CUB_VAL1196_SUPPLEMENT.tex、V/CUB_VAL1196_ANALYSIS.tex。
- P1/supplement_tables.tex、P1/supplement_analysis.tex。

这些文件是封存来源，整合时只读取并在新整合目录组织排版，不直接覆写。不能不经核对直接拼接：它们可能重复协议、只突出某一 mask、使用不同表标签或未展示全部分层。数字回到权威 CSV；负向项和限制随表保留。

## 5. 新增章节必须固定的协议

### 5.1 数据完整性和 VAL1196

VAL1198 保留原定义；VAL1197 固定排除 image_id=3310；VAL1196 固定排除 3310、10474。对应 TRAIN:3340↔VAL:3310 的字节重复，以及 TRAIN:10428↔VAL:10474 的同拍摄放缩近重复。排除只作离线敏感性 mask，不修改训练、官方/原始划分或旧指标，也不形成新的独立盲测。

完整性审计覆盖 11,788 张图像、69,472,578 个无序图像对的候选筛查；方法包括文件 SHA256、解码 RGB 像素 SHA256、原图/镜像 pHash（63 个有效位，Hamming≤6）、dHash64（Hamming≤4）。119 个候选复核为 6 个 exact visual、4 个 same-capture near、108 个 distinct、1 个 uncertain；这不等于发现 6 个字节/像素完全重复。跨 TRAIN–TEST、VAL–TEST 也存在视觉重叠记录，不能仅报告 TRAIN–VAL。

披露阈值、候选数、人工复核记录和 uncertain 项；不能由有限筛查推断完全无泄漏。这里只引用既有 TEST 审计聚合和访问记录，不进行新 TEST 性能评价。

### 5.2 Held-out polarity

每个 FT seed 使用冻结 B 的同一 VAL 预测固定 Top-1 或 Top-3 非真实竞争类，四方法共用 image–rival–concept 三元组和有效 mask。两套参考分别报告，不能用各模型动态 rival 作主要比较。TRAIN-L600（每类 3 张）推导可靠类属性：遵循原一致性判定，不读取 VAL/TEST 概念标注构造参考，不改阈值。

$v=W_y-W_r$，$\Delta=e^+-e^-$，$q=v^\top\Delta$，$t=a_y-a_r\in\{-1,+1\}$。主指标为 $R_{\rm sign}=\operatorname{mean}[tq>0]$ 与 $R_{\rm align}=\operatorname{mean}[t\cos(v,\Delta)]$。零范数槽保留、alignment 记为 0 并单列数量；严格违反 $tq<0$ 与未一致 $tq\leq0$ 分开，不能静默删除零槽。完整差异范数与旧范数控制中的半差异范数不可混用；有效三元组加权的范数与所有 image–concept 槽范数分列。

结果先给 VAL1198/1197 原封存主表，再给固定 VAL1196 重聚合；另保留 TRAIN-L 只读对照，但不把它当 held-out 支持。概念/类对退化项按原输出和支持数披露，不根据 VAL 重新定义概念子集。

### 5.3 Proxy-based oracle intervention

固定模型的 $z_k=p_ke_k^++(1-p_k)e_k^-$，只把选中的 $p_k$ 替换成 TRAIN-L600 推导的 $a_{y,k}$，contexts、其他概率和分类头不变。真实类别只用于离线 oracle 评价。它不是图像级属性干预，也不证明图像级因果忠实性。

同 seed 冻结 B 的最高非真实 rival、合法属性差异概念、按 $|q_{B,k}|$ 降序且概念 ID 打破平局的排序，供所有方法共享。预算 1/3/5 全部报告；不足候选使用全部，无候选保持原预测且报告比例。不能因某个预算更有利而只展示该预算。

分别列出：polarity improvement、干预增益（同一路径 post−pre）、post-intervention accuracy。同一模型的初始正确/错误分层用于纠错与伤害描述；跨模型主要分层比较另用共享 B-correct/B-wrong 图像，不能将不同模型自身错例集合当作相同样本。

保留 Accuracy、Macro-F1、Balanced Accuracy 的 pre/post/change，纠错数、伤害数、true-vs-fixed-rival margin 及全体/初始正确/错误层；不只展示成功案例。

### 5.4 四种子统计

共同 StageA0、FT0–FT3 固定 epoch20；CUB 每端点 1500 updates。FT0 参与开发；四种子不是四个独立 StageA 或四套独立验证图像。按 seed 等权求均值与样本 SD（ddof=1）；配对差值先同 seed 相减再求均值/SD，不能相减两组 SD，不把重复使用的图像/槽/种子当作独立样本做夸大推断。

每个主要比较保留 D−B、M−B、D−C、M−C，逐种子值、均值±样本 SD 及正/负/零种子数。D=原始 C3T Top-1，M=Top-3；B/C/D/M 命名全篇一致。

## 6. 现有结果允许与不允许支持的结论

以下只转录封存结果，作为写作边界，不构成新实验结论。

| 核对点 | 真实证据 | 整合时的表述限制 |
|---|---|---|
| held-out 极性均值提升 | VAL1198 固定 B Top-1，D−B 的 R_sign 为 +9.0390±0.0517 pp，R_align 为 +0.093825±0.001349；来源 P0/paired_summary.csv | 可报告共同三元组上的平均提升。固定 Top-3 参考另列，不能汇合挑选有利规则。 |
| 纯正比例放缩不足以解释 sign/alignment | sign/cosine 与差异向量的正范数放缩有数学区分；P0 同时报告范数 | 不可据此排除分类头与 context 共适应，也不可给出已识别的因果贡献比例。 |
| 局部退化仍存在 | 固定 B Top-3 下 concept 0 has_bill_shape::dagger：D−C R_sign −1.3217 pp，M−C −0.3540 pp；P0/subgroup_paired_summary.csv | 与总体提升同页披露；稀疏类对附支持数，不宣称所有概念/竞争类都改善。 |
| 排除重复后的任务均值方向 | VAL1196 D−B Accuracy +1.7140±0.6636 pp；M−B +2.2575±0.4923 pp；V/task_paired_summary.csv | 这是固定排除敏感性，不能宣称解决全部数据泄漏。D−C 的 Macro-F1/Balanced、M−C 的 Macro-F1 仍有负向种子。 |
| 干预增益与 post accuracy 不等价 | VAL1198、5 概念：D 增益 4.090±0.457 pp、post 81.511±0.941%；M 增益 3.568±0.267 pp、post 81.532±0.619%；P1/summary.csv | Top-3 的 polarity/post 均值更高不等于干预增益更高；不能合写成“全面干预优势”。 |
| 预算 1 的 D−B 干预增益 | FT2 在三个 mask 下两方法均纠错 11 张、新增错误 0 张。按整数净纠错计，均为三正一平。浮点 CSV 在 FT2 依次记录 +1.42×10⁻¹⁴、0、−1.42×10⁻¹⁴ pp，原始正/负/零数依次为 4/0/0、3/0/1、3/1/0。P1/per_seed.csv、paired_per_seed.csv、paired_summary.csv、polarity_behavior_consistency.csv | 同时披露原始符号与整数平局。C 在预算 3/5 有实际新增错误，B/D/M 的零新增错误只限本次协议。 |

## 7. CPU/GPU 重放差异必须保留

原阈值：logits atol=3e−4、rtol=1e−5；concept probabilities atol=3e−6、rtol=0。P1 的 16 个端点对历史 GPU 的两种容差检查均未通过；最大绝对差约 0.01267815（logits）、0.00281769（概率）。不同预测为：

| 端点 | image_id | 历史 GPU 类索引 → CPU 类索引 |
|---|---:|---|
| FT1 C | 9937 | 168 → 156 |
| FT2 C | 431 | 29 → 28 |
| FT3 C | 5286 | 182 → 195 |

类索引按原审计记录保留，不能未经核对改写成数据集 image/class ID。P1 的 C 干预前 CPU 均值约 75.730%，历史 GPU 为 75.7513%。干预前后只能使用同一 CPU 路径；不将 CPU gain 接到历史 GPU baseline 上。P0 几何来自封存 CPU 路径，固定 B rivals/历史任务指标来自历史预测，来源分别标注。P1 对封存 P0 CPU 的原容差核对通过，不等于它精确重现了 GPU。

不得放宽原容差后改称完全复现；P1 解析 margin 位移与原生 FP32 头的舍入差异也保留在数值审计。封存旧结果不覆盖、不合并成一个看似一致的新表。

## 8. 与提交正文的潜在冲突及未决科研问题

| 事项 | 当前能确认的事实 | 需要保留/核实的范围 |
|---|---|---|
| AwA2 初步值与最终值 | 初步 FT0/5 epochs/2330 updates；完整 FT0–3/20 epochs/9320 updates，数值与结论边界不同 | 已生成单独风险清单；正文源码缺失，不能声称已逐行确认正文错误或已完成修正。 |
| “独立/无泄漏” | 已确认 TRAIN–VAL 重复/近重复；VAL 长期用于开发，历史 TEST 已暴露 | 补充材料不能继续无条件称全新盲测、完全无泄漏或完全独立验证。 |
| 类级 proxy 来源 | 当前训练/评估参考的运行权限限 TRAIN-L；上游继承的 112 维二元 proxy 生成过程未认证 | 无法证实原始生成完全未用 VAL/TEST；不能由运行权限 PASS 推导上游干净。 |
| 上游来源线索 | clean_baseline/reference/official/README.md 指向 vanilla-CBM/CodaLab 的 class_attr_data_10；原生成脚本、输入成员、版本及阈值收据不足 | 通用 CUB data_processing.py 不是已认证的 proxy 生成脚本；不得读 TEST 属性反推来源。 |
| 历史 TEST 时间与影响 | 有 136 个 legacy Step4 结果目录及后续 F0/B/P1、B/D 固定复核记录 | 目录数不是访问事件数；mtime 不是可靠访问时间；无法排除对后续研究的间接影响。 |
| 静态 TEST 属性路径 | 档案 paper_submission/D-CGFS_Code_and_Data_Supplement/eval/local_parts.py 有 TEST 类属性索引代码 | 仅静态线索，尚不能证明执行；既不能抹去风险，也不能把它写成已确认的 C3T 训练泄漏。 |
| StageA 与种子 | 共同 StageA0，StageA 历史上监控过 VAL；FT0 用于开发 | 固定 epoch20 不会使整个 VAL/StageA 选择史变成盲测。FT1–3 只是后续微调种子验证。 |
| 机制与干预解释 | held-out polarity、固定 rival margin、proxy oracle 是不同证据层次 | 不写“极性提高必然导致准确率提高”或“证明图像级因果忠实性”。 |
| 格式/保留原实验 | 当前只有片段，无完整提交依赖图与页数限制 | 不能认证没有遗漏提交版其他实验，也不能声称通过模板编译。 |

详细权限审计引用 I/CONCEPT_PERMISSION_AUDIT.json、I/HISTORICAL_TEST_AUDIT.json、V/PROXY_PROVENANCE_FINDING.json、V/proxy_provenance_inventory.csv。当前“未认证”是未解决事项，不应改写成已证明泄漏或已证明清白。

## 9. LaTeX 实施与验收顺序

1. 绑定真实提交主文件及其依赖、当前版本与参考文献；补齐第 2 节中未知的原章节，记录原表图/实验保留清单。当前缺失这一步，不能标记已完成提交版整合。
2. 在独立整合目录组织新片段与真实 PDF 图；原正文、旧结果目录和旧素材保持只读。所有表格数字绑定第 4 节的来源、分区、参考规则、单位和种子组。
3. 先放入完整性及数值限制，再加 polarity/intervention 协议与结果，避免强结论先于限制。原表保留原结果，新敏感性以独立表给出。
4. 全量检查 4 方法×4 seeds×3 masks；polarity 两种固定参考分别报告，intervention 预算 1/3/5 全部报告。主表与完整种子/负向明细交叉引用。
5. 检查 pp 与 fraction、R_align 与百分数、完整/半差异范数、样本 SD 与配对 SD，以及历史 GPU baseline/CPU pre/post 的标注。不引入新显著性或因果推断。
6. 检查 figure 路径中没有 smoke/synthetic/preflight 结果；检查模型命名、重复 ID、未决 proxy 和历史 TEST 披露均出现在最终 PDF，不能只留在外部 CSV。
7. 用真实提交模板编译并检查缺引用、越界、截断表和页数；排版不能导致只显示正向行。生成最终来源清单与整合变更记录。

## 10. 续作交付与验收（2026-11-24）

独立增补稿依次排入完整性审计、固定排除敏感性、held-out polarity、概念干预、CPU/GPU 重放和四种子明细。采用通用双栏 LaTeX 预览，实测 **11 页**。第 3 节的 **20–22 页**仍为整册初估。项目里可见的 8 个旧 TeX 片段与既有素材压缩包逐字节一致。现有素材包不含投稿主文件或完整章节目录。

### 10.1 实际表图与证据

前缀见第 4 节。页码和表图号仅用于独立预览。任务表保留历史 GPU 预测，极性表使用固定历史 B rivals 与 CPU 几何，干预表的前后值都使用同一 CPU 路径。

| 预览表图 | 页 | 内容 | 直接来源 |
|---|---:|---|---|
| 表 1 | 2 | 六种划分配对的候选、哈希与人工判定 | I/duplicate_scan/duplicate_summary.csv、I/MANUAL_REVIEW_AUDIT.json，逐对核查 I/reviewed_duplicate_pairs.csv |
| 表 2 | 2 | 三套 mask 的任务绝对值及四种配对均值与 SD | V/task_summary.csv、V/task_paired_summary.csv |
| 表 3 | 3 | 两套 B rivals 的符号一致率、方向对齐、两种范数及有效三元组支持 | V/polarity_summary.csv、V/polarity_per_seed.csv |
| 表 4 | 6 | 四方法、三个 mask 和预算 1/3/5 的 CPU 前后准确率、增益、纠错、新增错误及 margin | P1/summary.csv，all 层 |
| 表 5 | 6 | 16 个端点的 GPU 重放误差、解析 margin 误差和三次类别变化 | P1/NUMERICAL_AUDIT.json，对照 P0/REPLAY_AUDIT.json 及 P1/historical_GPU_baseline.csv |
| 表 6 | 7 | 三个 mask 上 Accuracy、Macro-F1 和 Balanced Accuracy 的逐种子配对 | V/task_paired_per_seed.csv |
| 表 7 | 8 | 全部预设 polarity 配对的 FT0–FT3 及样本 SD | V/polarity_paired_per_seed.csv、V/polarity_paired_summary.csv |
| 表 8 | 8 | TRAIN-L600 使用各自分区 B rivals 的样本内对照 | P0/summary.csv，TRAIN_L600 行 |
| 表 9 | 8 | 两套 B rivals 下，各种分组的支持数和下降数 | P0/subgroup_paired_summary.csv，VAL1198、四种子均有支持的组。数据包另含支持不足四种子的所有组 |
| 表 10 | 9 | 干预后准确率差和干预增益差的逐种子值、样本 SD 及原始正负零计数 | P1/paired_per_seed.csv、P1/paired_summary.csv，FT2 平局核对 P1/per_seed.csv |
| 表 11 | 10 | 干预前后 Macro-F1、Balanced Accuracy 及增益 | P1/summary.csv，all 层 |
| 表 12 | 11 | 共享 B 正确/错误分层与各模型自身分层的纠错、伤害 | P1/summary.csv，四类初始正确/错误分层，全部分母见 P1/per_seed.csv |
| 图 1 | 3 | VAL1198 各方法的极性与完整差异范数 | P0/per_seed.csv → P0/figures/heldout_polarity_overview.pdf |
| 图 2 | 4 | VAL1198 每种子的四个极性配对差 | P0/paired_per_seed.csv → P0/figures/heldout_paired_changes.pdf |
| 图 3 | 4 | VAL1198 固定 B Top-3、逐槽经验分布后按种子等权 | P0 下 16 个 seed{0,1,2,3}_{B,C,D,M}.npz → P0/figures/heldout_geometry_distributions.pdf |
| 图 4 | 7 | 三个 mask、三个预算的干预曲线 | P1/summary.csv → P1/figures/intervention_curves.pdf |

原计划 T08 的概念权限和历史 TEST 证据写入预览第 1 页审计正文。T18 的 AwA2 版本对照单列在风险清单，含 16 个完整端点、四个配对、负向指标和初步到完整结果的方向变化。原补充实验 T01–T06、F01–F02 保留在原素材目录，预览只收录此次增补部分。

### 10.2 核验与可交接文件

- 比对三套图像 ID 掩码，1198/1197/1196 的排除集合分别为空、{3310}、{3310, 10474}。人工复核的 119 对均可从既有记录追溯。
- 核对 48 条任务方法–种子行和 48 条配对行，96 条极性方法–种子–rival 行和 96 条配对行。干预核对 720 条方法明细、720 条配对明细及两类汇总共 9,720 行。对可定义统计使用四种子等权平均与样本 SD，保留空分母、浮点原始符号和对应的整数净纠错数。
- 四幅 PDF 均与真实运行的封存哈希一致。另核对绘制分布图所依赖的 16 个几何归档的 SHA-256。LaTeX 仅从增补稿目录读取这四幅图。随附 39 个机器可读文件，包括全部分层与配对的逐种子数据。[封存表数据包](c3t_supplement_integration/CUB_source_tables.zip) · [43 项输入校验和](c3t_supplement_integration/sources.sha256)
- [独立 LaTeX 源码包](c3t_supplement_integration/C3T_CUB_additions_latex.zip) 以 [preview.tex](c3t_supplement_integration/preview.tex) 为预览主文件。包内包含可直接接入的 `c3t_additions/`、排版后的表和四幅原图。表格的数值排版可由项目内的[排表脚本](c3t_supplement_integration/render_tables.py)从封存输入复现。
- 源码包在独立临时目录中解压后通过两遍 pdfLaTeX 编译，生成的 11 页与交付 PDF 的逐页文本一致。已核对全部 16 个表图标签及页码、图文件加载清单和页面边界。此次仅处理文稿及既有实验产物，未启动 GPU、模型推理、训练或新的 TEST 性能评价。

归并到投稿稿件仍需要**已提交补充材料源码包**（含入口、被引用的章节、样式与图表）及**同次提交的正文 PDF 或源码**。取得后以原目录逐节登记保留项，将完整性段落接入原审计章节，在新增位置引入其余片段，并把 AwA2 实际页码、表号和原句补入单独风险清单。
