# Clean SSCBM Stage A — Pseudo Target Numerical Repair and Seed0 Training

日期：2026-10-12。状态：**COMPLETE — 已完成固定 epoch100，停止等待审查。**

实际完成 **100 epochs、7400 optimizer steps、473600 training image exposures**。59/59 CPU checks 与全部真实 integration gates PASS。只运行 seed0 Stage A；未执行 test、seed1–4、Stage B 或新 D-CGFS 方法。

独立输出目录：`clean_baseline/runs/stagea_seed0_numeric_repair/`。旧失败报告、CSV/JSON、cache 与历史 checkpoint 未覆盖。

## 1. 最终 checkpoint 与主要指标

实际 checkpoint：`/home/ubuntu/PycharmProjects/SSCBM-D-CGFS/clean_baseline/runs/stagea_seed0_numeric_repair/clean_sscbm_seed0_final_epoch100.pt`。

SHA256：`84241643d9765c529fff2eacbc64fa124aedb2211db6015f06fb9dedc5398b8c`；大小：238014095 bytes。

这是固定第100轮 checkpoint，含 state_dict、SGD optimizer、scheduler、epoch=100、global_step=7400、protocol 和初始化 state hash；没有按 validation 选最佳轮。

| 域 | images | Overall Acc | Macro-F1 | Balanced Acc | Worst-Class Acc |
| --- | ---: | ---: | ---: | ---: | ---: |
| train online（L-only intervention/随机增强） | 4736 | 91.7863% | 91.8043% | 91.7890% | 76.9231% |
| train-L matched eval（无GT intervention） | 600 | 99.6667% | 99.6571% | 99.6667% | 66.6667% |
| validation native inference | 1198 | 72.3706% | 71.1962% | 73.4323% | 0.0000% |

| 域/概念路径 | accuracy | positive recall | FNR | FPR | positive support | negative support |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| train-L matched native | 99.6071% | 98.4736% | 1.5264% | 0.1010% | 13758 | 53442 |
| validation native | 92.1342% | 77.6701% | 22.3299% | 4.1262% | 27564 | 106612 |
| train-L matched spatial | 90.5893% | 59.2601% | 40.7399% | 1.3454% | 13758 | 53442 |
| validation spatial | 86.1704% | 39.2614% | 60.7386% | 1.7015% | 27564 | 106612 |

匹配 eval BN、CenterCrop/Normalize、无 GT intervention 的 **native accuracy generalization gap = 7.4729 pp**；spatial accuracy gap = 4.4189 pp。gap 来自600张合法L与1198张validation，不混用online训练指标。

空间 q 与 native p 指标独立报告。当前 GT 是112维 class-level binary attributes，不能声称验证了逐图可见属性泛化。validation 已用于历史 development；本轮不作新鲜独立 test 证据，不与旧非clean分数宣称方法优势。

## 2. epoch100 loss、梯度与训练预算

| 指标 | 实际值 |
| --- | ---: |
| train epoch mean task_loss | 0.342580217 |
| train epoch mean c_loss_labeled | 0.150700837 |
| train epoch mean c_loss_unlabeled | 1.771142352 |
| train epoch mean loss | 0.670395296 |
| validation task_loss | 1.426256752 |
| validation labeled_concept_loss | 1.330124355 |
| validation unlabeled pseudo loss | N/A |

validation 不存在训练 U/ref 权限，不用 validation GT 构造 pseudo supervision。验证集 native BCE仅用于报告，推理边界调用 `model(x)`，不输入GT。

epoch100 gradient norm mean/max：4.220303850/10.794554525。全部7400 steps mean/max：6.083056539/35.939502555，全部finite。

实际 L/U exposures：59267/414333，合计473600；epoch100 L/U=591/4145。4796个物理训练图的曝光次数范围为 93–100，逐图计数与7400条batch中的global image indices逐项重建一致。

正式训练出现空L batch=1、空U batch=0；集成阶段另对真实all-L/all-U各64张执行finite forward/backward。

固定 batch64、shuffle/drop_last、74 steps/epoch；SGD initial lr=.01、momentum=.9、weight_decay=5e-6；lambda_L=1、lambda_U=.1；cosine KNN K=3，reference仅合法L；未改网络、采样、augmentation或BN策略。

每个训练batch原有两个backbone路径使全部36个BN counters增加2，每epoch增加148，最终14800；eval期间BN hash不变。

原 ReduceLROnPlateau（factor=.1、patience=10）继续监控最后一个training batch loss，不监控validation。最终学习率=1e-07。自动变化：epoch35: 0.01→0.001, epoch58: 0.001→0.0001, epoch71: 0.0001→1e-05, epoch83: 1e-05→1e-06, epoch94: 1e-06→1e-07。

## 3. 最小数值修复与日志

完整路径：`CleanSSCBM._run_step → normalized_pseudo_concepts(nbr_c,nbr_w) → repair_pseudo_boundary → loss_concept_unlabeled(spatial_q[~l],pseudo[~l])`。数学仍为归一化加权和 `(nbr_c*nbr_w[...,None]).sum(1).float()`，没有额外除K。

修复前：仅粗检weights，原allclose隐含相对容差；合法float32加权和可能略大于1，直接进入BCE触发CUDA target断言。修复后：neighbor concepts严格[0,1]且finite；weights非负finite，row sum绝对容差1e-6/rtol=0；raw pseudo全部finite；绝对边界误差>1e-6即报错；只有已验证的小边界误差才clamp[0,1]，内部值逐项不变；进入BCE前再做严格range检查。

没有epsilon bias、label smoothing、新loss、权重调整或legacy SSCBM修改。每个batch记录raw/corrected min/max、above/below数量、max_correction、合法值不变以及BCE-U范围。诊断数量涵盖batch的全部neighbor targets；BCE只消费U行。

全训练累计数值修正记录（按曝光重复，包含L/U neighbor target诊断）=196396 concept slots；最大修正幅度=1.1920928955078125e-07。

## 4. 原43项与新增16项CPU检查

59/59 PASS，10.443秒；证据：`checks/cpu_checks.log/json`。原15项clean、3项fresh import、13项pretrained、12项runner state全部重跑。实际python -m和constructor独立新进程继续PASS。

新增16项：给定真实舍入输入+BCE finite backward、全0、混合0/1、内部值bitwise不变、小幅下边界、合法0/1边界、NaN/Inf concepts、NaN/Inf weights、负权重、错误归一化、严格绝对归一化容差、非法neighbor concepts、超过容差raw越界、raw NaN/Inf、空L、空U。非法输入必须raise，不能被clamp掩盖。

给定float32 weights `[0.36591655015945435,0.33254435658454895,0.3015391528606415]` 与三个全1邻居，raw=1.0000001192092896，修正后恰为1；BCE及backward finite。

## 5. 认证缓存与全部4796张pseudo复核

优先复用了上一轮KNN特征，而非重新提取。先核验NPZ SHA256、sources manifest SHA256、全部输入图像/metadata bytes、图像顺序、L membership、原legacy/clean loader源码、ResNet50/34 checkpoint文件、preprocessing、K=3/cosine和inverse-distance+1e-6的原weights。cached local结果仍由Clean loader映射成global，未经认证的cache不能使用。

新进程重新创建并严格验证ResNet50实际state；旧feature来源有原267-tensor校验和eval/no_grad/BN不变证明。ResNet34实际state在integration和正式初始化各严格核验；允许额外BN counters仅为int64 scalar zero，没有忽略fc/conv/running statistics。

| 全量算术复核 | raw min/max | >1 slots | <0 slots | corrected min/max | 最大修正 |
| --- | --- | ---: | ---: | --- | --- |
| NumPy独立复核 | 0 / 1.0000001192092896 | 1985 | 0 | 原始诊断 | 1.1920928955078125e-7 |
| 本次torch CPU | 0 / 1.0000001192092896 | 1985 | 0 | 0 / 1 | 1.1920928955078125e-7 |
| 本次新CUDA进程torch GPU | 0 / 1.0000001192092896 | 1985 | 0 | 0 / 1 | 1.1920928955078125e-7 |

1985中U=1622、L=363。全部finite，neighbor reference仅合法L，GT-U未使用。本次CPU/GPU corrected数组逐项相等，max difference=0；**这不是上一轮未捕获的失败GPU batch tensor的逐项证明**。证据：`all_training_pseudo_numeric.json`及`all_training_pseudo_corrected.npz`。

## 6. 全部真实integration gates

| Gate | 结果/实际证据 |
| --- | --- |
| ResNet50/34严格tensor | PASS，分别267+53 BN counters、182+36 BN counters；所有原始tensor精确匹配 |
| Clean loader+CleanSSCBM / KNN | PASS；4796/1198，600合法L reference，4796×3映射完全一致 |
| U GT权限 / poison | PASS；dataset/BCE weights不变，U intervention为零，U GT input gradient精确零；参数grad max abs difference=3.3527612686157227e-8，在预先固定rtol=1e-5/atol=1e-7内 |
| 完整runner目标 | PASS；ObservedSSCBM._run_step → CleanSSCBM._run_step → CleanSSCBM._forward → SSCBM._forward |
| 三loss finite及合计backward | PASS；task=5.371562958，native-L=4.658023357，spatial-U=4.090703487，total=10.438656807，total grad norm=13.989526837 |
| 三条独立梯度 | PASS；task/native-L/spatial-U分别338/336/338个connected参数grad finite；c2y/prob-generator/spatial fc required grad均非零 |
| 真实空L/空U | PASS；all-L64与all-U64，空subset loss=graph-connected零，合计loss/grad finite |
| validation无GT | PASS；改concept为NaN、改y/l后predict输出不变，eval BN hash不变 |
| optimizer/scheduler/BN/augmentation | PASS；原SGD、ReduceLROnPlateau、原train299增强和val299CenterCrop、workers4、原sampler/BN |
| optimizer预算与隔离 | PASS；gate期间step=0、5次backward/4次autograd_grad，parameter hash前后完全一致；test/历史学习checkpoint/旧报告写入尝试均0 |

实际首batch L=5/U=59，x=[64,3,299,299]，c=[64,112]，neighbor=[64,3,112]，weights=[64,3]；native/spatial=[64,112]，embedding=[64,3584]，task=[64,200]，spatial features=[64,10,10,32]。只5张L提供直接concept GT，59张U提供合法邻居pseudo。

完整调用file/line/tensor shape/权限/loss记录：`integration_checks.json`、`checks/real_integration/recovery_execution.json`。

## 7. 改动、hash、初始化与历史保护

实际diff：`clean_baseline/patches/stagea_pseudo_numeric_repair.patch`；SHA256 `ac9359a91bf58c4f7a3d17f35478c661b214022f09a69e6061bcf63ba1b88528`。修复前源码在`source_before/`。

| 源码 | 改动 | SHA256 |
| --- | --- | --- |
| clean_baseline/sscbm.py | 仅数值验证/允许边界修正和日志属性；保留原clean目标 | `8614a9d8cafd359401611c0a197c72e81ba1c0ccdf6c431d93072e4a959db924` |
| clean_baseline/stagea_seed0.py | 新输出、认证缓存、全量pseudo审计、真实poison梯度/三loss coverage与batch数值记录 | `6004b60fbcf517fdaf847b053dfe489971666f2d34e3845089109355797cb2ef` |
| clean_baseline/import_regression_checks.py | 仅改证据输出位置 | `34ca76411ad9e9982f1cf0d6c957ab61e5fdc74af7580950061c44d8529fa26d` |
| clean_baseline/runner_state_checks.py | 仅改证据输出位置 | `ac7487bb63585e97e41d665a0af7698cf25a7c6122bf32f4c3ecbd1e0227d731` |
| clean_baseline/pseudo_numeric_checks.py | 新增16项数值CPU回归 | `8bd14235f41d62dcc7fc9e6c03c1f120c33271b50b27be1a2977c7664fd384c2` |
| clean_baseline/verified_knn_cache.py | 新增严格缓存来源和数据权限核验 | `3fc4aa977535b7c21f8e634b35d045d25355ab49a46b04608b69056f8df4f920` |

初始化state SHA256：`6c8466109f55efcb07ed6e7b804218979753abf0d8c85249dabcff023b518fed`。不加载旧SSCBM/Phase1/RC学习参数；head/concept模块重新初始化，仅使用同一ImageNet backbone。

| ImageNet原文件 | SHA256 |
| --- | --- |
| resnet34 | `b627a593bcbe140c234610266fe4f8ae95ea42fc881d091c9b6052e6b1d0590f` |
| resnet50 | `0676ba61b6795bbe1773cffd859882e5e297624d384b6993f7c9e683e722fb8a` |

交付复核：100个旧文件bytes不变，16个clean源码hash不变，6005个输入hash不变，5737项历史stat inventory不变，预训练cache文件不变；`delivery_verification.json`记录PASS及checkpoint bytes/SHA。独立交付核对不加载checkpoint、不运行模型。

## 8. 冻结困难类别诊断与数据分布

使用训练前冻结的train-only pretrained NN5 overlap规则，排除同物理图，distance/global-index处理ties。仅train image/task labels，不用validation准确率或concept GT。它度量视觉混淆，不能称为类别频数不平衡。

| target（0-based） | base（0-based） | overlap | target train support |
| ---: | ---: | ---: | ---: |
| 117 | 84 | 0.968000 | 25 |
| 102 | 101 | 0.946154 | 26 |
| 120 | 126 | 0.936000 | 25 |
| 173 | 42 | 0.933333 | 21 |
| 38 | 154 | 0.930435 | 23 |

全部200类实际train计数见`train_class_counts.csv`；范围16–29，每类合法L=3、总600。当前自然CUB不声明为严格长尾。

## 9. 文件索引与停止点

- `SSCBM_CLEAN_STAGEA_SEED0_NUMERIC_REPAIR_RESULTS.md`：本报告。
- `SSCBM_CLEAN_STAGEA_SEED0_NUMERIC_REPAIR_PROVENANCE.json`：全部代码/输入/初始化/缓存/预训练/访问与预算provenance，及最终指标。
- `SSCBM_CLEAN_STAGEA_SEED0_NUMERIC_REPAIR_CURVES.csv`：100条epoch曲线，含三loss、全部任务指标、native/spatial各域指标、gap、梯度、预算、lr与BN。
- 独立目录`class_accuracy.csv`：60000条，100轮×200类×train-online/validation/train-L-matched-eval，每类准确率与support。
- 独立目录`concept_metrics.csv`：44800条，100轮×112概念×native/spatial×validation/train-L-matched-eval，保留TP/FN/FP/TN与分母。
- 独立目录`epoch_001.json`–`epoch_100.json`：完整每轮监测，包括train-online native-L/spatial-L/U-pseudo统计。
- 独立目录`batch_receipts.csv`：7400条实际调用/三loss/数值修正/梯度/L-U/物理图曝光；`physical_image_exposure_counts.npy`：逐图实际曝光。

没有test读取尝试、没有历史学习checkpoint加载，没有seed1–4/Stage B/C3。原RC-3探索性STOP结论保持。仅一seed基线不支持新方法优势或seed稳健性宣称。本轮已完成并停止，等待用户审查。
