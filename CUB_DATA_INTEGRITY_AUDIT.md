# CUB Data Integrity & Leakage Audit

**当前交付：已有记录/固定 VAL 预测的轻量审计已完成；完整原图 SHA/像素/感知哈希扫描已由本机执行，人工复核状态见下文。**

本任务没有训练、模型推理、GPU、TEST 新性能评估，也没有修改原始划分、旧 checkpoint、论文正文或已封存的 held-out polarity 文件。后者的文件 size/mtime 清单和小型哈希封印逐项核对保持不变。

## 1. 已有审计覆盖与本次增量

| 要求 | 已有证据 | 本次处理 / 当前状态 |
| --- | --- | --- |
| 三划分身份与字节重复 | TRAIN/VAL manifest；历史 TEST split_and_duplicate_audit | 重核 SHA 封印及官方 ID/path/类别/划分注册表；汇总全部划分对 |
| 解码像素重复、近重复 | 既有报告明确 near_duplicate_checked=false | 实现独立图像扫描、固定阈值、全候选复核；IMAGE_SCAN_COMPLETE_REVIEWED_WITH_UNCERTAIN_CANDIDATES |
| 四方法×四种子×两分区 task 三指标 | 原始 logits 与部分历史 CSV | 只读重算 32 行，96 个 task 指标与旧值逐一一致；无新推理 |
| 概念标注权限 | clean StageA provenance、C3T L 属性计划和训练 receipts | 核查 112 列、L 成员、L-only BCE 权重及 16 个终点；上游 proxy 来源未解决 |
| 历史 TEST 访问 | 旧科研审计、PCE/C3T access/freeze/completion | 列举 136 个旧结果目录与两次固定复核，导出指标和时间证据；不重读 TEST 预测 |
| 已有极性结果 | 上项 P0 已封存 | 仅保护性 stat/小封印核对，不重新生成任何极性结果 |

## 2. 数据划分、图像身份与精确重复

| 划分 | 图像数 | 身份来源 |
| --- | --- | --- |
| TRAIN | 4796 | c3t/runs/seed0/TRAIN_manifest.csv |
| VAL | 1198 | multi_competitor_c3t/runs/stagea0_ft0123/evaluation/image_manifest.csv |
| historical TEST | 5794 | c3t_final_audit/runs/seed0/test_review/TEST_manifest.csv |

11788 个官方 image_id 和 physical_key 均唯一，三划分 ID/路径交集为 0；TRAIN+VAL 恰好覆盖官方 train，TEST 恰好覆盖官方 test。注册表 SHA 与历史 TEST fingerprint 中的记录一致。**身份不重叠不代表内容不重叠。**

已确认同字节重复：**TRAIN image_id=3340 ↔ VAL image_id=3310；零基 class_id=57**。SHA256=`96c64ec1d30fa7071f3809feea6caadd89b941ea5cbcde7133af4c89e27583a4`。不删除原始图像或改写划分；VAL1197 只在离线统计中明确排除 ID3310。

| 划分对 | 实测字节重复对 | 实测规范像素重复对 | 筛查候选对 | 非精确近重复候选对 |
| --- | --- | --- | --- | --- |
| TRAIN–TRAIN | 0 | 0 | 16 | 16 |
| VAL–VAL | 0 | 0 | 0 | 0 |
| TEST–TEST | 0 | 0 | 32 | 32 |
| TRAIN–VAL | 1 | 1 | 16 | 15 |
| TRAIN–TEST | 0 | 0 | 43 | 43 |
| VAL–TEST | 0 | 0 | 12 | 12 |

| 划分对 | 视觉相同 | 同拍摄近重复 | 相似但不同 | 不确定 | 未复核 |
| --- | --- | --- | --- | --- | --- |
| TRAIN–TRAIN | 0 | 1 | 15 | 0 | 0 |
| VAL–VAL | 0 | 0 | 0 | 0 | 0 |
| TEST–TEST | 3 | 1 | 28 | 0 | 0 |
| TRAIN–VAL | 1 | 1 | 14 | 0 | 0 |
| TRAIN–TEST | 1 | 1 | 40 | 1 | 0 |
| VAL–TEST | 1 | 0 | 11 | 0 | 0 |

以下是人工标为视觉相同、同拍摄近重复或不确定的具体图像对；完整 119 行见 `reviewed_duplicate_pairs.csv`。

| 图像对 A | 图像对 B | 人工判断 | 文件 SHA 相同 | 规范像素相同 | 备注 |
| --- | --- | --- | --- | --- | --- |
| TRAIN:72 | TRAIN:97 | near_duplicate_same_capture | False | False | 调色 |
| TRAIN:10428 | VAL:10474 | near_duplicate_same_capture | False | False | 放缩 |
| TRAIN:10379 | TEST:10371 | exact_visual_duplicate | False | False | 完全相同 |
| TRAIN:11594 | TEST:11592 | near_duplicate_same_capture | False | False | 裁剪 |
| TRAIN:9749 | TEST:9758 | uncertain | False | False | 无法确定 |
| TRAIN:3340 | VAL:3310 | exact_visual_duplicate | True | True | 完全相同 |
| VAL:1460 | TEST:1413 | exact_visual_duplicate | False | False | 完全相同 |
| TEST:1211 | TEST:6106 | exact_visual_duplicate | False | False | 完全相同 |
| TEST:4890 | TEST:4879 | near_duplicate_same_capture | False | False | 放缩 |
| TEST:6701 | TEST:6711 | exact_visual_duplicate | False | False | 完全相同 |
| TEST:8215 | TEST:8207 | exact_visual_duplicate | False | False | 完全相同 |

## 3. 近重复协议、阈值、候选与复核

- 文件 SHA256：完全相同的文件字节。规范像素 SHA256：EXIF 方向归一化、首帧、RGB 后，对 `RGB\0 + big-endian width/height + pixels` 哈希；不 resize。
- pHash：32×32 LANCZOS 灰度图，正交 DCT-II 取左上 8×8，DC 不进入中位数且该 bit 固定为 0；63 个有效 bit，Hamming ≤ 6。
- dHash：9×8 LANCZOS 灰度图，横向 `right > left`，64 bit，Hamming ≤ 4。
- 每端均有原图与水平镜像，取四种组合的最小 Hamming。候选为字节精确 / 像素精确 / pHash 命中 / dHash 命中的并集。
- 穷举全部 `11788×11787/2 = 69472578` 个无序图像对，含划分内和划分间；不按类别、模型正确率或 margin 筛选。不设置只导出前 K 的截断。
- 阈值在新扫描之前固定于 `PROTOCOL.json`，仅用于发现候选；不以 VAL 性能选择阈值，不自动把相似鸟类判成近重复。
- 全部候选导出 CSV、无预测的 HTML 并排缩略图及原图链接。复核标记：`exact_visual_duplicate`、`near_duplicate_same_capture`、`similar_distinct`、`uncertain`、`unreviewed`。确认项必须填写 reviewer、UTC 日期和备注。
- 同一原始拍摄/图像的重编码、裁剪、镜像或编辑才可确认为重复/近重复；相似个体、同类姿态本身不够。只给不确定结论的候选保留，不强制清零。
- 不使用新的预训练视觉特征；本版本提供有限的 pHash/dHash 覆盖。大幅裁剪、视角/光照变化、外部预训练重叠仍未排除；候选过多或难以判定时应报告残余风险，不擅自改变阈值或补做模型性能评价。

**当前候选/复核状态：** IMAGE_SCAN_COMPLETE_REVIEWED_WITH_UNCERTAIN_CANDIDATES。共 119 对候选；全部人工填写决策分布为 `{'near_duplicate_same_capture': 4, 'similar_distinct': 108, 'exact_visual_duplicate': 6, 'uncertain': 1}`。仍有 1 对不确定；不得按不同图像处理。所有候选均有人工判断记录。

近重复筛查严格隔离于性能分析：`scan` 进程只允许登记图像字节和身份清单，禁止 TEST pickle/NPZ/模型库；`prepare`/`report` 不读取 TEST 原图或预测。审计完成后也不自动根据新候选筛选 VAL、重算有利子集或产生训练监督。

## 4. 四种子 VAL1198 / VAL1197 完整对照

只使用既有原始 GPU logits 的 argmax，不复用上一项 P0 的 CPU 重放分类。Overall=正确数/N；Macro-F1 为 200 类 `2TP/(2TP+FP+FN)` 等权均值；Balanced 为 200 类 recall 等权均值。两分区每类都存在，不静默改变类别分母。所有均值/SD 单位为百分比，SD=样本 SD（ddof=1）。

| 分区 | 方法 | Overall (%) | Task Macro-F1 (%) | Balanced (%) |
| --- | --- | --- | --- | --- |
| VAL1198 | B | 75.7095 ± 0.2640 | 74.8079 ± 0.2561 | 76.7257 ± 0.3275 |
| VAL1198 | C | 75.7513 ± 0.3885 | 74.9217 ± 0.3903 | 76.7784 ± 0.4459 |
| VAL1198 | C3T Top-1 | 77.4207 ± 0.7293 | 76.2276 ± 0.9041 | 78.0471 ± 0.8167 |
| VAL1198 | C3T Top-3 | 77.9633 ± 0.6134 | 76.2687 ± 0.7240 | 78.3676 ± 0.6762 |
| VAL1197 | B | 75.6892 ± 0.2642 | 74.7913 ± 0.2561 | 76.7019 ± 0.3275 |
| VAL1197 | C | 75.7310 ± 0.3889 | 74.9051 ± 0.3903 | 76.7546 ± 0.4459 |
| VAL1197 | C3T Top-1 | 77.4018 ± 0.7299 | 76.2160 ± 0.9067 | 78.0352 ± 0.8167 |
| VAL1197 | C3T Top-3 | 77.9449 ± 0.6139 | 76.2568 ± 0.7240 | 78.3557 ± 0.6762 |

| 分区 | FT | 方法 | 正确数/N | Overall (%) | Task Macro-F1 (%) | Balanced (%) |
| --- | --- | --- | --- | --- | --- | --- |
| VAL1198 | 0 | B | 905/1198 | 75.5426 | 74.6472 | 76.4413 |
| VAL1198 | 0 | C | 907/1198 | 75.7095 | 74.9038 | 76.7470 |
| VAL1198 | 0 | C3T Top-1 | 933/1198 | 77.8798 | 76.7091 | 78.3655 |
| VAL1198 | 0 | C3T Top-3 | 938/1198 | 78.2972 | 76.6321 | 78.6992 |
| VAL1198 | 1 | B | 908/1198 | 75.7930 | 74.9625 | 76.9133 |
| VAL1198 | 1 | C | 906/1198 | 75.6260 | 74.8231 | 76.6649 |
| VAL1198 | 1 | C3T Top-1 | 934/1198 | 77.9633 | 76.9274 | 78.7163 |
| VAL1198 | 1 | C3T Top-3 | 937/1198 | 78.2137 | 76.2936 | 78.4607 |
| VAL1198 | 2 | B | 904/1198 | 75.4591 | 74.5398 | 76.4571 |
| VAL1198 | 2 | C | 914/1198 | 76.2938 | 75.4492 | 77.3857 |
| VAL1198 | 2 | C3T Top-1 | 915/1198 | 76.3773 | 74.9183 | 76.8590 |
| VAL1198 | 2 | C3T Top-3 | 923/1198 | 77.0451 | 75.2485 | 77.3927 |
| VAL1198 | 3 | B | 911/1198 | 76.0434 | 75.0822 | 77.0913 |
| VAL1198 | 3 | C | 903/1198 | 75.3756 | 74.5108 | 76.3161 |
| VAL1198 | 3 | C3T Top-1 | 928/1198 | 77.4624 | 76.3553 | 78.2477 |
| VAL1198 | 3 | C3T Top-3 | 938/1198 | 78.2972 | 76.9005 | 78.9179 |
| VAL1197 | 0 | B | 904/1197 | 75.5221 | 74.6306 | 76.4175 |
| VAL1197 | 0 | C | 906/1197 | 75.6892 | 74.8872 | 76.7232 |
| VAL1197 | 0 | C3T Top-1 | 932/1197 | 77.8613 | 76.7021 | 78.3536 |
| VAL1197 | 0 | C3T Top-3 | 937/1197 | 78.2790 | 76.6202 | 78.6873 |
| VAL1197 | 1 | B | 907/1197 | 75.7728 | 74.9458 | 76.8895 |
| VAL1197 | 1 | C | 905/1197 | 75.6057 | 74.8064 | 76.6411 |
| VAL1197 | 1 | C3T Top-1 | 933/1197 | 77.9449 | 76.9155 | 78.7044 |
| VAL1197 | 1 | C3T Top-3 | 936/1197 | 78.1955 | 76.2817 | 78.4488 |
| VAL1197 | 2 | B | 903/1197 | 75.4386 | 74.5231 | 76.4333 |
| VAL1197 | 2 | C | 913/1197 | 76.2740 | 75.4325 | 77.3619 |
| VAL1197 | 2 | C3T Top-1 | 914/1197 | 76.3576 | 74.9029 | 76.8471 |
| VAL1197 | 2 | C3T Top-3 | 922/1197 | 77.0259 | 75.2366 | 77.3808 |
| VAL1197 | 3 | B | 910/1197 | 76.0234 | 75.0655 | 77.0675 |
| VAL1197 | 3 | C | 902/1197 | 75.3551 | 74.4941 | 76.2923 |
| VAL1197 | 3 | C3T Top-1 | 927/1197 | 77.4436 | 76.3434 | 78.2358 |
| VAL1197 | 3 | C3T Top-3 | 937/1197 | 78.2790 | 76.8886 | 78.9060 |

### 同种子配对差值（pp；mean ± sample SD）

| 分区 | 配对 | ΔOverall | ΔMacro-F1 | ΔBalanced | 正向种子 Overall/F1/Balanced |
| --- | --- | --- | --- | --- | --- |
| VAL1198 | C3T Top-1 − B | 1.7112 ± 0.6625 | 1.4196 ± 0.7779 | 1.3214 ± 0.6995 | 4/4 / 4/4 / 4/4 |
| VAL1198 | C3T Top-3 − B | 2.2538 ± 0.4915 | 1.4608 ± 0.5730 | 1.6419 ± 0.5542 | 4/4 / 4/4 / 4/4 |
| VAL1198 | C3T Top-1 − C | 1.6694 ± 1.0624 | 1.3058 ± 1.2316 | 1.2687 ± 1.2108 | 4/4 / 3/4 / 3/4 |
| VAL1198 | C3T Top-3 − C | 2.2120 ± 0.9865 | 1.3470 ± 1.1020 | 1.5892 ± 1.1110 | 4/4 / 3/4 / 4/4 |
| VAL1197 | C3T Top-1 − B | 1.7126 ± 0.6631 | 1.4247 ± 0.7808 | 1.3333 ± 0.6995 | 4/4 / 4/4 / 4/4 |
| VAL1197 | C3T Top-3 − B | 2.2556 ± 0.4919 | 1.4655 ± 0.5730 | 1.6538 ± 0.5542 | 4/4 / 4/4 / 4/4 |
| VAL1197 | C3T Top-1 − C | 1.6708 ± 1.0633 | 1.3109 ± 1.2340 | 1.2806 ± 1.2108 | 4/4 / 3/4 / 3/4 |
| VAL1197 | C3T Top-3 − C | 2.2139 ± 0.9873 | 1.3517 ± 1.1020 | 1.6011 ± 1.1110 | 4/4 / 3/4 / 4/4 |

| 分区 | FT | 配对 | ΔOverall pp | ΔMacro-F1 pp | ΔBalanced pp |
| --- | --- | --- | --- | --- | --- |
| VAL1198 | 0 | D-B | +2.3372 | +2.0619 | +1.9242 |
| VAL1198 | 1 | D-B | +2.1703 | +1.9649 | +1.8030 |
| VAL1198 | 2 | D-B | +0.9182 | +0.3785 | +0.4019 |
| VAL1198 | 3 | D-B | +1.4190 | +1.2732 | +1.1564 |
| VAL1198 | 0 | M-B | +2.7546 | +1.9849 | +2.2580 |
| VAL1198 | 1 | M-B | +2.4207 | +1.3311 | +1.5474 |
| VAL1198 | 2 | M-B | +1.5860 | +0.7087 | +0.9356 |
| VAL1198 | 3 | M-B | +2.2538 | +1.8183 | +1.8266 |
| VAL1198 | 0 | D-C | +2.1703 | +1.8053 | +1.6185 |
| VAL1198 | 1 | D-C | +2.3372 | +2.1043 | +2.0514 |
| VAL1198 | 2 | D-C | +0.0835 | -0.5309 | -0.5267 |
| VAL1198 | 3 | D-C | +2.0868 | +1.8445 | +1.9316 |
| VAL1198 | 0 | M-C | +2.5876 | +1.7283 | +1.9522 |
| VAL1198 | 1 | M-C | +2.5876 | +1.4705 | +1.7958 |
| VAL1198 | 2 | M-C | +0.7513 | -0.2006 | +0.0070 |
| VAL1198 | 3 | M-C | +2.9215 | +2.3897 | +2.6018 |
| VAL1197 | 0 | D-B | +2.3392 | +2.0716 | +1.9361 |
| VAL1197 | 1 | D-B | +2.1721 | +1.9697 | +1.8149 |
| VAL1197 | 2 | D-B | +0.9190 | +0.3798 | +0.4138 |
| VAL1197 | 3 | D-B | +1.4202 | +1.2779 | +1.1683 |
| VAL1197 | 0 | M-B | +2.7569 | +1.9896 | +2.2699 |
| VAL1197 | 1 | M-B | +2.4227 | +1.3359 | +1.5593 |
| VAL1197 | 2 | M-B | +1.5873 | +0.7135 | +0.9475 |
| VAL1197 | 3 | M-B | +2.2556 | +1.8231 | +1.8385 |
| VAL1197 | 0 | D-C | +2.1721 | +1.8150 | +1.6304 |
| VAL1197 | 1 | D-C | +2.3392 | +2.1091 | +2.0633 |
| VAL1197 | 2 | D-C | +0.0835 | -0.5296 | -0.5148 |
| VAL1197 | 3 | D-C | +2.0886 | +1.8493 | +1.9435 |
| VAL1197 | 0 | M-C | +2.5898 | +1.7330 | +1.9641 |
| VAL1197 | 1 | M-C | +2.5898 | +1.4753 | +1.8077 |
| VAL1197 | 2 | M-C | +0.7519 | -0.1959 | +0.0189 |
| VAL1197 | 3 | M-C | +2.9240 | +2.3945 | +2.6137 |

去除该重复图的最大逐 seed/方法绝对变化：Overall 0.020572 pp, Macro_F1 0.016667 pp, Balanced 0.023810 pp。四个预设配对的平均 Overall 增益均保留；这仅说明对已知一张重复图的敏感性较小，不能据此排除其他泄漏或开发偏差。

**负向 seed 不隐藏：** VAL1198/FT2/D-C Macro_F1 -0.5309 pp, Balanced -0.5267 pp; VAL1198/FT2/M-C Macro_F1 -0.2006 pp; VAL1197/FT2/D-C Macro_F1 -0.5296 pp, Balanced -0.5148 pp; VAL1197/FT2/M-C Macro_F1 -0.1959 pp

FT0 是开发种子，FT1–FT3 是同一 StageA0 的 FT 重复；不是四个独立 StageA，更不是四份独立验证图像。本表不作把 4792 张 image×seed 当独立观察的显著性推断，不进行最佳 seed、epoch 或阈值选择。

## 5. Concept attribute proxies 与监督权限

| 项目 | 有证据支持的事实 | 仍未解决的边界 |
| --- | --- | --- |
| 112 列来源/顺序 | loader.SELECTED_CONCEPTS 固定原 312 属性中的 112 列；每列 native slot/raw id/name 逐项对上 | “original CBM”代码注释不是选择过程训练数据范围的独立凭证 |
| 代理标签定义 | 已有 class_attr_data_10 中每类单一二元向量；旧审计 TRAIN/VAL 200 类向量一致 | 不是图像级可见属性事实；无法由同类一致倒推出标签由哪个划分生成 |
| TRAIN-L600 | 冻结 TRAIN 顺序每类前 3 张，ceil(0.1×4796/200)=3；600/4796=12.5104%，所有 FT 共用 | 目录名 _10 不能当作实际 10% 图像比例，也不能推断为长尾比率 |
| TRAIN-U | 当前 load_train 只索引 L 的 attribute_label，U 为 NaN；StageA 清零 U 和修正 donor 索引 | pickle 含有旧属性记录；权限结论是操作路径约束，不是 U 概念在数据文件中不存在 |
| BCE 类权重/伪标签/干预 | 从合法 L 计算权重；认证 L donor；StageA 训练 intervention 限 L；当前 FT 无 GT 推理 intervention | 旧 legacy 训练存在 U GT intervention / all-TRAIN imbalance / KNN 索引问题，不能洗成 clean 结果 |
| C3T 类属性 | 每类合法 3 张有限二元且全体一致才可靠；保存的 200×112 属性计划和 SHA 对上 | 三份类代理的一致不代表三份独立图像级证据 |
| 当前 16 个终点 | 20 epochs/1500 updates、StageA SHA、同 seed 初始化/采样 SHA/曝光预算一致；receipts 中 U GT=0、VAL/TEST=False | 布尔记录不是完整外部访问证明；本机已完成 16 个 checkpoint 文件 SHA 核对，全匹配；仅重哈希，未加载模型。 |
| 上游 proxy 生成 | 已读的通用 CUB extractor 提取 312 个 image labels 并切分；未给出当前 112 类代理的生成凭证 | 实际聚合成员划分、二值阈值、来源版本/下载来源均未认证；不能宣称 TRAIN-only proxy 生成 |

**权限结论：** 当前 clean 训练实现与 16 份 SHA 绑定 receipts 支持 L-only 运行权限；**不能据此证明继承的 class-level proxies 没有在上游聚合 VAL/TEST 信息。** 需要原数据制作者的生成代码、输入成员/来源 SHA、阈值和变换回执才能解决；本次不新读 TEST 属性来逆向重建或挑选一种吻合的生成方案。

StageA0 固定 epoch100，并逐 epoch 观察过 VAL 任务/概念指标。实际 scheduler monitor 是 `last training batch loss; original training_step on_step=True/on_epoch=False`，源码为 `scheduler.step(last_loss)`，不是由配置字符串 `val_loss` 推断调度依据。当前 FT 的 epoch20 固定终点不会抹去历史 VAL 开发使用；VAL 不能称从未观察过的全新确认集。

## 6. 历史 TEST 访问与影响审计

本次仅审核旧元数据、汇总指标、freeze/access/completion 和代码路径；不读取 TEST 原始标签、逐图预测或进行新评价。Step4 的直接调用链是 `get_test_loader → generate_data 的第三个返回值 → cub_loader 的 test.pkl`，不是因变量名含 test 就判定。执行元数据与非空 model_summary.csv 支持旧测试确有发生。

| 历史系列 | 现存结果目录数 | 时间证据 | 已记录的指标 |
| --- | --- | --- | --- |
| phase1 | 20 | 旧元数据文件 mtime；非可信访问时间戳 | Overall/Concept accuracy、Macro-F1、Balanced、Worst、Target/Base acc、T→B及条件混淆率 |
| phase2 | 25 | 旧元数据文件 mtime；非可信访问时间戳 | Overall/Concept accuracy、Macro-F1、Balanced、Worst、Target/Base acc、T→B及条件混淆率 |
| phase3a1 | 25 | 旧元数据文件 mtime；非可信访问时间戳 | Overall/Concept accuracy、Macro-F1、Balanced、Worst、Target/Base acc、T→B及条件混淆率 |
| phase3a | 20 | 旧元数据文件 mtime；非可信访问时间戳 | Overall/Concept accuracy、Macro-F1、Balanced、Worst、Target/Base acc、T→B及条件混淆率 |
| phase3a_sanity | 4 | 旧元数据文件 mtime；非可信访问时间戳 | Overall/Concept accuracy、Macro-F1、Balanced、Worst、Target/Base acc、T→B及条件混淆率 |
| phase3b | 35 | 旧元数据文件 mtime；非可信访问时间戳 | Overall/Concept accuracy、Macro-F1、Balanced、Worst、Target/Base acc、T→B及条件混淆率 |
| phase3b_sanity | 7 | 旧元数据文件 mtime；非可信访问时间戳 | Overall/Concept accuracy、Macro-F1、Balanced、Worst、Target/Base acc、T→B及条件混淆率 |

合计 **136 个 Step4 结果目录**；这不是独立 TEST 打开次数，也不去重成独立训练模型数。观察到的元数据 mtime 范围（UTC）是 `2026-09-28T13:10:05.495634+00:00` 至 `2026-10-03T20:30:07.629303+00:00`。完整实验名、candidate/baseline 路径、seed、各指标列、文件 SHA 和 mtime 在 historical_TEST_step4_experiments.csv。

| 之后的固定复核 | 模型 | marker mtime (UTC，仅弱时间证据) | 真实访问时间戳 |
| --- | --- | --- | --- |
| PCE_F0_B_P1 | F0, B, P1 | 2026-11-10T02:00:11.621725+00:00 | marker 内未记录 |
| C3T_B_D | B_FROZEN_REPLAY, D_C3T_FIXED | 2026-11-11T06:52:13.393354+00:00 | marker 内未记录 |

F0/B/P1 固定 TEST 复核和 B/D 固定 TEST 复核的既有汇总值逐项转录到 historical_TEST_metric_inventory.csv，不新评价；包括任务三指标、Worst、类级 Concept Accuracy/Macro-F1。B/D 的旧 interpretation 已明确 `historical_project_TEST_exposure=true`、`pristine_blind_TEST_claim_allowed=false`、结果后不得再选方法/参数。

**是否影响后续方案/参数：** 旧 TEST 指标曾进入跨方案对照表和科研结论，不能把它们当作从未被研究者看到。固定复核的冻结凭证支持“该次复核前 checkpoint 已固定”；当前 16 个 FT receipts 未记录 TEST 读取。但这都不等于完整的人类决策轨迹。旧指标对后续思路、权重/超参数、停止/继续选择的间接影响无法排除；无法从现有记录证明每个决定与 TEST 无关，也不能反过来仅凭时间先后断言某个参数由 TEST 选择。

时间限制：上述访问标记缺少内嵌可信 wall-clock 时间，mtime 可因复制/恢复变化，所以只报告可观察 mtime，不冒充精确 TEST 首次访问时间。删除文件、未记录操作、机器外运行与旧压缩包内未穷尽的操作仍未排除。提供额外本机文本发现脚本，命中只作为待核查线索，不自动等同于已执行访问。

**结论：historical TEST 已暴露，禁止写成全新独立盲测。** 后续补充材料应保留“fixed-checkpoint historical TEST review”的口径。

## 7. 已确认问题、可靠性边界与未排除风险

- 已确认：TRAIN3340/VAL3310 同字节；人工图像复核另标出 6 对视觉相同、4 对同拍摄近重复，其中存在 TRAIN–TEST 与 VAL–TEST 内容重叠；另有 1 对非精确候选不确定。旧 TEST 多次比较及两次后续固定复核；继承概念标签为类级代理；只有一个共用 StageA0。
- 已核对：32 个固定 VAL 方法/seed/分区行的 96 项 task 指标与历史值一致；所有指标定义固定；去掉已知重复图的配对平均分类收益保留。
- 概念权限：当前 clean runtime 有代码与 receipts 支持，不能扩张为上游代理生成完全无泄漏。旧 legacy 的已知权限问题单独披露。
- 图像审计状态：全量原图 SHA/解码像素/pHash/dHash 实测已完成；候选人工复核已完成，但仍有 1 对不确定。
- Checkpoint 身份：本机已完成 16 个 checkpoint 文件 SHA 核对，全匹配；仅重哈希，未加载模型。
- 未排除：未记录/删除/机器外 TEST 接触、TEST 知识对后续选择的间接影响、proxy 生成跨划分输入、外部预训练重叠及哈希漏检的近重复。
- 不因本审计重训、改阈值、改原 split、筛选新“干净”有利子集、选择 checkpoint 或改写任何旧结果。

## 8. 交付及完整本机命令

新交付目录：`cub_data_integrity/runs/audit_v1`。完整目录内含三划分身份/字节审计、逐 seed/均值/配对 CSV、112 概念列来源、16 个 endpoint 权限/预算核对、历史 TEST 实验及旧汇总指标清单、审计输入 SHA。本机已完成 16 个 checkpoint 文件 SHA 核对，全匹配；仅重哈希，未加载模型。

先运行全量检查（项目根目录；四条均无训练、无推理、无 GPU；`scan` 才会打开 TEST 图像用于重复检测）：

```bash
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  .venv/bin/python -B -m cub_data_integrity.scan --workers 4 --block-size 64 &&
CUDA_VISIBLE_DEVICES='' .venv/bin/python -B -m cub_data_integrity.verify_checkpoints &&
CUDA_VISIBLE_DEVICES='' .venv/bin/python -B -m cub_data_integrity.history --discover-only &&
CUDA_VISIBLE_DEVICES='' .venv/bin/python -B -m cub_data_integrity.report
```

扫描后打开 `cub_data_integrity/runs/audit_v1/duplicate_scan/review_candidates.html`。复核表可以在电子表格软件中打开；CSV 模板另存为 `.xlsx` 也可，`--reviews` 同时支持 CSV 和单工作表 XLSX，脚本只读工作簿，不会改写。逐行填写 decision/reviewer/review_date_UTC/notes；不要编辑封存模板或候选文件。允许 uncertain，不能为得到“零近重复”强行标 distinct。

人工复核后更新报告（只更新本次新增的审计与 LaTeX，不触碰上一项 P0）：

```bash
CUDA_VISIBLE_DEVICES='' .venv/bin/python -B -m cub_data_integrity.report \
  --reviews cub_data_integrity/runs/audit_v1/duplicate_scan/reviews.xlsx &&
CUDA_VISIBLE_DEVICES='' .venv/bin/python -B -m cub_data_integrity.validate
```

如需从零复现轻量记录统计，可先运行 `CUDA_VISIBLE_DEVICES='' .venv/bin/python -B -m cub_data_integrity.prepare`；smoke 命令为 `CUDA_VISIBLE_DEVICES='' .venv/bin/python -B -m cub_data_integrity.smoke`。全量扫描完成再次调用 scan 只验证/复用完成凭证，不重新读取原图；新扫描中发现源图与旧清单 SHA 不一致会停止，协议不一致也会停止。

可复制英文材料：`integrity_tables.tex` 和 `integrity_analysis.tex`。所有数值由真实旧预测/记录生成，未完成的图像扫描/上游来源问题在英文文字中明确保留。

