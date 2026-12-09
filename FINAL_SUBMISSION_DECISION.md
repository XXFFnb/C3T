# D-CGFS 最终投稿可行性审查

2026-11-04；**最终判定：NO-GO，当前不以 D-CGFS 合成创新或 F0 新算法论文投稿。** F0保留为训练基线。补充随机种子只能改善可信度，不能补出已经缺失的创新贡献。本轮仅用IDE读取、检索和编辑；未执行shell、Python、CPU/GPU实验、模型加载或自检。SHA均引用历史记录，本轮未重新计算二进制哈希。

## 1. 当前最强可信结果

同一合法clean StageA seed0初始化、同一1198张VAL的配对报告：

| 方法 | Overall | Macro-F1 | Balanced Acc | Worst-class | 正确图数 |
| --- | ---: | ---: | ---: | ---: | ---: |
| C0：StageA固定epoch100 | 72.3706% | 71.1962% | 73.4323% | 0% | 867/1198 |
| Concept-Faithful F0：额外固定20轮 | **73.9566%** | **72.9061%** | 74.8496% | 0% | 886/1198 |
| F0−C0 | +1.5860 pp | +1.7099 pp | +1.4173 pp | 0 pp | 净+19（修正24、新增错误5） |

来源：[最终指标](concept_consistent_reweight/runs/seed0_fp32_audit_repair/final_metrics.csv)、[配对变化](concept_consistent_reweight/runs/seed0_fp32_audit_repair/paired_deltas.csv)。有效F0权重为 `concept_consistent_reweight/runs/seed0_fp32_audit_repair/F0/model_epoch20.pt`。

**允许的结论**：这套固定两阶段训练配方在CUB一个StageA seed0上改善了已有开发VAL结果。**归因限度**：提升属于额外F0训练配方的整体效果，不能归给NACR、D-CGFS合成、某一个单独loss或新颖机制。另一次相同seed0配置的F0记录不是第二个独立StageA seed。

## 2. clean StageA真实checkpoint盘点

IDE含excluded文件的两组glob搜索（`clean_sscbm_seed*_final_epoch*.pt`、`*clean*.pt`）均只返回一个StageA和两个StageB文件；`clean_baseline/runs/`也只有seed0相关目录。未加载任何权重。

| StageA Seed | 可认证真实checkpoint | epoch/steps | 历史SHA256 | 已有VAL Overall / Macro-F1 |
| --- | --- | --- | --- | --- |
| 0 | `clean_baseline/runs/stagea_seed0_numeric_repair/clean_sscbm_seed0_final_epoch100.pt` | 100 / 7400 | `84241643d9765c529fff2eacbc64fa124aedb2211db6015f06fb9dedc5398b8c` | 72.3706% / 71.1962% |
| 1 | **未找到可认证的独立StageA权重/完成回执** | — | — | 无 |
| 2 | 同上 | — | — | 无 |
| 3 | 同上 | — | — | 无 |
| 4 | 同上 | — | — | 无 |

seed0历史记录的文件大小为238,014,095 bytes。来源：[StageA结果](SSCBM_CLEAN_STAGEA_SEED0_NUMERIC_REPAIR_RESULTS.md)、[provenance](SSCBM_CLEAN_STAGEA_SEED0_NUMERIC_REPAIR_PROVENANCE.json)、[交付核对](clean_baseline/runs/stagea_seed0_numeric_repair/delivery_verification.json)。完整可机读清单见 [stagea_inventory.json](submission_review_20261104/stagea_inventory.json)。

两个真实StageB文件 `.../stageb_seed0_selected_class_replay/C1/clean_sscbm_seed0_C1_final_epoch20.pt`、`.../C2/clean_sscbm_seed0_C2_final_epoch20.pt` 都从seed0继续训练，**不是StageA seed1/2**。`stagea_seed0_final`、`stagea_seed0_execution`等旧尝试目录也不能重复计数。legacy CUB seed0–4的名称不证明clean权限；本轮不接收legacy、复制改名或修改包装元数据的seed0。

seed0的训练配置：ResNet34 / 112 concepts / embedding32 / 200类；batch64、shuffle、drop_last，74步/轮；100轮；SGD lr=.01、momentum=.9、weight_decay=5e-6；任务CE + 1×合法L概念BCE + .1×U空间pseudo BCE；KNN K=3、reference只来自合法L，修复索引和归一化、数值边界；训练干预概率.25且仅L；全部网络可训练，训练时BN更新。ReduceLROnPlateau factor=.1/patience10实际监控**最后一个training batch loss**，不监控VAL；固定epoch100不按VAL挑轮次。配置与真实路径以 `clean_baseline/stagea_seed0.py`、`clean_baseline/{sscbm,cub}.py` 和回执为准，不能只看YAML的monitor名称。

## 3. F0与C0的协议与公平性

| 项目 | C0 StageA | 从C0开始的F0 |
| --- | --- | --- |
| 初始化 | ImageNet预训练ResNet34，native模块训练；无legacy研究权重 | 同一seed的完整C0严格恢复；Teacher也为同一C0 |
| 可训练参数 | 全网络，包含backbone及空间分支 | 7,892,233参数：112个context generators、共享probability generator、原c2y head；228个tensor；无新模块 |
| Backbone / BN | 参数训练，BN更新；每训练batch两个backbone路径 | backbone全冻结，所有BN保持eval，unused spatial fc不更新；Teacher全冻结 |
| 训练增强 | ColorJitter(brightness32/255,saturation.5–1.5)+RandomResizedCrop299+水平翻转 | 两视图共用C0的CenterCrop299；primary原像素，secondary仅p=.5水平翻转；ToTensor/Normalize(mean=.5,std=2)相同 |
| 类别监督 | 全TRAIN任务标签合法 | 两视图CE均值；所有样本权重恒1，无选择/重加权 |
| 概念监督 | 每类first3，共600-L；U只取合法L邻居pseudo；L-only随机干预 | **仅primary的600-L**，未加权native BCE，系数.1；U概念为NaN且不索引；secondary不做BCE；无pseudo和GT干预 |
| Teacher KL | 无此F0项 | 同视图冻结C0 Teacher；两视图batchmean KL，T=1，权重.05 |
| 优化/预算 | SGD100轮，7400步；每轮4736图 | Adam20轮1500步；native lr1e-5、head lr1e-4，betas(.9,.999)、eps1e-8、wd0；无scheduler/AMP/裁剪；drop_last=false |
| F0曝光 | — | 95,920物理图曝光、191,840视图曝光、12,000次合法L BCE；所有200类每轮参与 |
| 评估 | 每轮报告VAL，终点固定100 | 训练完成后才读取VAL；终点固定20；同C0中心裁剪与完整200类argmax |

具体依据：`concept_consistent_reweight/{native,data,run,evaluation}.py`，以及有效运行 `F0/training_audit.json`、`final_inference_checks.json`、`reference/F0_protocol.json`。F0的精确目标是两视图CE均值 + .05×同视图Teacher KL + .1×primary合法L BCE，额外配方的各项贡献没有被独立归因。

划分为4796 TRAIN / 1198 VAL；概念L由历史权限固定，不是所有TRAIN概念GT。**TRAIN3340 / VAL3310（class57）文件内容相同**：主结果保留1198协议，另报告剔除VAL3310后的1197敏感性。该子集C0为72.3475% / 71.1724%，F0为73.9348% / 72.8852%（Overall / Macro-F1）；没有根据此敏感性改训练或筛选。两结果都不能宣称原VAL内容独立。来源：`VAL1197_duplicate_sensitivity.csv`。

现有结果足以作**同C0、同VAL的描述性训练基线比较**；不足以作预算匹配的算法机制归因、独立StageA seed稳健性、独立测试泛化或官方SSCBM完整复现声明。VAL经历了长期开发与反复审查；本次“训练中未用VAL”不能抹去已有development使用。真实类别概念为class-level binary attributes，不应称逐图可见属性验证。

## 4. 旧D-CGFS证据分级

| 材料 | 分类 | 可用范围与限制 |
| --- | --- | --- |
| 这次合法clean梯度分析COMPLETE/NO-GO | **可直接使用** | 只支持训练内局部一阶方向与停止决策；1255候选、1600已见TRAIN anchors。目标同类方向正，但5个base类两个方向的平均预测均受损；不是更新或VAL效果 |
| Phase3A/3A.1固定旧协议的修复、分解与失败结论 | **可直接使用（历史负证据）** | 五seed未稳定收益、fusion-only负；限定其旧协议，不转写为clean新结果 |
| 旧69%左右的匹配基线/消融表 | **可保留历史报告；clean确认性结论需要重跑** | 只在同一旧协议内解释；清理后部分权重/特征已删除，复查可能需重建，不能说现有表已经是clean多seed |
| VAL选pair/D，VAL概念prototype导向TRAIN合成标签/监督 | **不可作为严格TRAIN-only公平算法提升证据** | `find_weak_classes.py:153–173`用val_dl、labeled_ratio=1；:201–234累积VAL概念GT，再用于selector。仅把源图片改成TRAIN没有解决VAL派生语义来源 |
| legacy checkpoint的U概念GT干预、错误KNN索引/额外除K等权限/实现问题 | **不可作为clean半监督提升证据** | 需合法初始化和整条监督来源重建；不能把旧权重、context、mask或quality cache带进clean比较 |
| 旧69%与新C0/F0的72–74%相减 | **不可使用** | checkpoint、监督权限、预处理、预算、参数冻结/BN、目标均有差异；不允许称D-CGFS大幅提升 |

旧Step1/2配置确实绑定 `checkpoints/CUB-200-2011_seed0/SemiSupervisedConceptEmbeddingModel.pt`，没有绑定本次认证clean C0的路径/SHA；本轮未重新计算旧权重SHA，不能假设兼容。`source_split=train`只约束源图片。默认合成缓存CE只有效更新head，concept/prototype损失断图；在线接通和空间对齐已做过且没有稳定收益。证据见 `synthesis_gradient_final/reference/PHASE2_MECHANISM_DIAGNOSTICS.md`、`PHASE3A_SYNTHESIS_GRADIENT_REPAIR_RESULTS.md` 及 [最终梯度报告](synthesis_gradient_final/FINAL_REPORT.md)。其他完整旧Markdown已归档于 `cleanup/20261104/historical_markdown_20261104.tar.gz`，本轮未运行shell解包。

**原始D-CGFS创新贡献没有得到足以支持投稿主张的公平独立实验支持。** “需要重跑”表示旧表的证据等级，**不是建议重启已NO-GO的合成路线**。

## 5. 新颖性与最关键缺口

F0使用原网络、冻结backbone/BN、温和两视图CE、合法L概念BCE和冻结Teacher KL。仓库证据支持其作为强基线，**未展示足够独立的新方法贡献**；性能优于C0不能替代新颖性和预算匹配证据。本轮是代码/已有实验审查，没有做新的外部文献检索，不声称穷尽文献证明其绝对不新颖。

最关键缺口依次是：①可被公平实验支持的D-CGFS独立贡献目前缺失且已有反证；②没有独立StageA seeds的配对F0结果；③没有锁定方案后的独立最终评估及外部数据复核；④F0整体配方的收益不是单组件因果结论。历史 `PHASE2_MECHANISM_DIAGNOSTICS.md:51` 已明确使用TEST图像做25对概念干预，不能把原TEST再称为整个项目从未查看过的终局测试；本轮没有打开TEST。最低成本的种子复现可以补②，不能补①。保留负结果/复现材料不等于已经满足独立方法论文投稿条件。

## 6. 固定最低成本计划与交付

**若目标仍为D-CGFS新方法投稿，最低成本决定是停止追加训练，新增GPU成本0，维持NO-GO。** 以下仅为用户需要保留F0复现证据时的可选固定工作，不触发自动执行或搜索。

| 工作 | 固定预算 | 成本依据/解释 |
| --- | --- | --- |
| 原seed0 F0精确协议重跑一次 | 同StageA0，FT RNG0，20轮1500步 | 历史F0 loop926.9268秒、整臂928.3551秒，约15.5分钟；是重复执行而非新的独立Seed证据 |
| 同C0的FT RNG1、2 | 两次20轮，各1500步；共同对C0配对 | 历史同机估算约31分钟加加载/最终评估；**只有1个StageA，3个FT RNG**，不能写3个独立StageA seeds |
| 最小独立StageA复现 | 额外StageA seeds1、2，各100轮7400步，再各F0 20轮1500步 | 当前epoch1/100记录约39.73/39.67秒每轮；按100轮约66分钟/StageA，再加15.5分钟/F0，两个额外配对约2.7 GPU小时；是规模推算，不是未存在的新seed实测，不含初始化/KNN认证/日志与工程接入 |
| 补齐StageA seeds1–4 | 四个额外独立StageA及各自F0 | 同口径约5.4 GPU小时，另加前置成本；不是现有五seed结果 |

历史环境为RTX3090；F0 peak allocated1,938,312,704 bytes、reserved2,581,594,112 bytes，约2–3GB；StageA全网络训练的显存峰值本轮未测，不用F0峰值替代。每个新增StageA文件约227MiB（含optimizer）、F0约114MiB，两个额外配对至少约682MiB权重空间，另需cache/log。

旧 `clean_baseline/stagea_seed0.py` 的seed、路径、provenance和fresh_model都固定0，且拒绝额外参数/覆盖；**不存在可用的 `--seed 1` 独立StageA命令**。新增StageA必须先完成真正的seed参数化、预训练/合法L/KNN认证及独立完成回执；不能改文件名、改包装字段或直接复用seed0随机state。本轮不伪造这一入口。

即使将来补齐独立StageA训练，其数据划分仍固定；first3/class若保持不变，独立训练Seed也不等于独立划分或独立抽取概念L集合。当前自然CUB每类16–29张训练图，也不能据此宣称严格长尾基准。

已准备但**未运行**：`submission_review_20261104/reproduce_f0.py` 和 `f0_reproduction.json`。只调用既有F0原生网络、原增强/权限和原目标函数，权重恒1；不调用旧三臂runner，不构造任何新选择规则。每次新建输出，不覆盖已有结果；所有请求的F0训练结束后再读VAL；同时报告全1198和固定1197敏感性。

用户单行命令（二选一，可均不执行；不是投稿GO条件）：

```bash
cd /home/ubuntu/PycharmProjects/SSCBM-D-CGFS && .venv/bin/python -B -m submission_review_20261104.reproduce_f0 --mode reproduce --device cuda:0
```

```bash
cd /home/ubuntu/PycharmProjects/SSCBM-D-CGFS && .venv/bin/python -B -m submission_review_20261104.reproduce_f0 --mode conditional-repeats --device cuda:0
```

分别写到 `submission_review_20261104/runs/stageA0_FT0/`、`stageA0_FT1_FT2/`。脚本未运行验证；本轮没有新增性能、统计显著性或创新点。**最终投稿结论保持NO-GO；F0作为基线保留。**
