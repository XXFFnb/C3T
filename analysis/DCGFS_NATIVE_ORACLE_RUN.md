# C0/F0 native概念 Oracle：本机运行说明

本次只新增独立诊断脚本和本说明；没有修改旧模型、配置、权重或结果。编写者仅通过IDE阅读和人工核对源码，**没有执行shell、Python、静态检查程序、模型加载或推理**。Oracle数值尚未产生；下述门禁由你执行命令时实际验证。

运行一次：

```bash
cd /home/ubuntu/PycharmProjects/SSCBM-D-CGFS && .venv/bin/python -B analysis/dcgfs_native_oracle_diagnostic.py --device cuda:0 --batch-size 64 --output-dir /home/ubuntu/PycharmProjects/SSCBM-D-CGFS/diagnostic_results/dcgfs_native_oracle_seed0_coverage_v2
```

以上命令输出的完整绝对路径：

`/home/ubuntu/PycharmProjects/SSCBM-D-CGFS/diagnostic_results/dcgfs_native_oracle_seed0_coverage_v2/`

该目录须尚不存在。旧 `diagnostic_results/dcgfs_native_oracle_seed0/` 的停止结果保留不变；脚本默认路径仍是旧路径，因此本次命令明确使用新目录。脚本拒绝覆盖任何旧目录；后续重跑须指定另一个尚不存在的目录。没有自动删旧结果、恢复运行、改规则或CPU回退。批大小只改变执行分批；协议预算、随机排列、标签资格和checkpoint不可由命令行更换。

v1实际停止原因已从用户生成的audit核对：所选维度没有原始记录缺失或高置信冲突，但35张图片所有112维均不满足certainty3/4；246张图片全部112维有效。v1把一张图无有效标注扩大成全局停止，门禁过严。v2在任何Oracle预测前修正覆盖处理，置信标准、随机种子、预算、模型及native路径均不改变。

v2保留原1198张和200类：零有效标注图片不做Oracle，固定复用native logits，标记不可诊断；不填标签、不降低certainty、不删除图片。其概念错误数/率和MAE为空，不进入概念错误关系分层或“概念已正确”类别。主任务指标仍按1198张报告；另列有有效标注子集的任务准确率、纠错率和改错率，并逐类报告标注可用数。不得把这35张的无变化当作Oracle修复失败；本诊断仍不是完整112维Oracle。

## 固定checkpoint及身份

| 模型 | 项目内路径 | 历史SHA256 |
|---|---|---|
| C0 | clean_baseline/runs/stagea_seed0_numeric_repair/clean_sscbm_seed0_final_epoch100.pt | 84241643d9765c529fff2eacbc64fa124aedb2211db6015f06fb9dedc5398b8c |
| F0 | concept_consistent_reweight/runs/seed0_fp32_audit_repair/F0/model_epoch20.pt | 95309d2eb33c14fa973184881f83c81f542aa96b5015e538e31a53b1f9b9b1d5 |

F0真实文件位置已通过IDE核实；SHA是已有记录，**尚未在本次执行中计算**。C0身份依据 `SSCBM_CLEAN_STAGEA_SEED0_NUMERIC_REPAIR_PROVENANCE.json` 的 `final_checkpoint`；F0依据其运行目录 `artifact_sha256.json` 和 `concept_consistent_reweight/run.py` 保存metadata的逻辑（244–246行）。

执行时逐一校验文件SHA、C0/F0协议metadata、epoch/global_step、F0的arm/seed/初始C0 SHA，再用原有 `CleanSSCBM` 和 ResNet34构造器恢复整个state_dict，`strict=True`。要求历史450个state tensor、112×32 native embedding、原3584→200线性头全部匹配；缺失/额外参数及非有限值均停止。ResNet34使用 `weights=None`，不下载初始权重；没有实例化优化器或恢复优化器状态。

F0不存在时完成C0并明确标记跳过F0；F0存在但身份/严格加载失败时保留已完成C0，停止F0。不会替换成FN、FR、CW、NACR或legacy权重，也不训练新F0。

## 标注资格是首个门禁

原 `class_attr_data_10/val.pkl` 的112维 `attribute_label` 是预处理类级属性，**不作为逐图Oracle输入**。脚本读取其内容只为核对固定VAL身份、类别、112维格式及记录类级属性限制。

真正干预来源固定为：

- `data/CUB_200_2011/attributes/image_attribute_labels.txt`：按image_id记录的逐图二值标注、certainty和标注时间。
- `data/CUB_200_2011/attributes/certainties.txt`：1不可见、2猜测、3probably、4definitely。
- `data/CUB_200_2011/attributes.txt`：原312维属性名；与训练时SHA固定的 `data/cub_loader.py` 中 `SELECTED_CONCEPTS`（231行起）及 `CONCEPT_SEMANTICS`（347行起）逐项匹配。raw属性ID=零基索引+1；112个模型slot保持历史声明顺序，不搜索或重排。
- `images.txt` / `image_class_labels.txt`：只核对VAL的图片ID、路径与任务标签。共享文件按VAL ID过滤后才解释标注或类别值；不打开任何TEST/TRAIN split或非VAL图片。不会调用可能构造KNN或TEST的数据加载器。

执行时核对原VAL1198张、200类、VAL pickle SHA及每张图片的历史SHA。完整逐图原始标注覆盖必须实际通过，不能凭IDE的大文件截断预览认定覆盖完整或缺失。

资格规则在预测前已固定：certainty仅接受3/4；同一image/slot的高置信标注必须一致；不可见、猜测和冲突维度排除。某图片没有有效维度时，仅停止该图的概念诊断、保留native预测；若全部图片均无有效维度，停止整个Oracle。任何VAL图片/所选slot没有原始记录、某slot完全无有效支持、未观察到任何类内图片级取值差异、语义名称/维度顺序不匹配，仍停止Oracle，**不填类级标签补齐**。无效数值或格式也停止。

每张图的有效mask、标签0/1/x、缺失/冲突slot以及类内变化写入audit。如果部分标注无效，B明确称“所有有效维度Oracle”，不冒充全部112维真值。原始MTurk仍有标注噪声，且是原图报告，并非CenterCrop后可见性真值；模型本身训练于类级属性，故干预存在监督定义差异，必须连同结果解释。

本次没有独立重建历史预处理；顺序依据是SHA固定的历史loader语义表和原始312个属性名，不依赖VAL分类表现猜映射。若这些资格证据不能成立，返回STOPPED，不绕过门禁。

## 原生计算与固定条件

源码依据：`models/sscbm.py::_after_interventions`（156–182），`compute_concept_embedding`（184–204），`predict_task_from_concept_embedding`（206行起），`_forward`（237–330）；`models/cbm.py::forward`（329–356）；`clean_baseline/sscbm.py::_forward`（59–77）。

每批只进行一次无GT普通forward，取得 `p`、原生logits、同图正/负contexts；不使用第三个输出的spatial概率。先通过原方法重算native embedding和logits，要求每张图logits在 `atol=3e-4, rtol=1e-5` 内一致且argmax完全一致；flatten embedding也核对。之后仅替换选定概率，再调用原两函数，固定contexts与分类头：

```text
z_native = flatten[p*e_positive + (1-p)*e_negative]
logits = c2y_model(z_native)
```

全程 `model.eval()`、`torch.no_grad()`、fp32，无AMP、无随机training intervention、无BN更新；最终所有参数和BN buffer与checkpoint逐tensor精确比较。预处理沿用历史VAL：RGB、CenterCrop299、ToTensor、Normalize(mean=.5,std=2)，依据 `clean_baseline/cub.py` 77–85行。

- A：native，无替换。
- B：所有有效逐图标注维度，一次。
- C：10、20、40个有效slot；随机种子20261104，预先生成10次112维排列；每张图取排列中前k个有效slot，不足k则取全部有效。预算在每次排列中嵌套，C0/F0共用，模型预测前保存计划，不按VAL任务结果选掩码。

主配对比较固定为每模型B对A：双侧exact McNemar、两模型Bonferroni、alpha=.05；效应大小同时报告百分点、纠错及改错张数。C全部重复只描述均值/标准差，不挑最佳，不当独立模型seed。模型构造器普通forward内部仍计算原有空间分支，但Oracle不重算contexts、不用spatial替代native p。

原D-CGFS五对类别仅在全部预测结束后读取 `data/D-CGFS_Auxiliary/target_base_pairs.csv` 的pair_id及类别ID，核对官方一基pair：(65,62)、(59,62)、(144,141)、(74,15)、(176,163)。不读入D或原型用于干预；5个Target对应4个不同Base，共享Base不重复计作独立类别。pair核对失败只停止该事后表，不换用后来的pair。

## 依赖、耗时与回传

沿用项目已运行clean/F0的 `.venv`。直接依赖NumPy、PyTorch（支持 `weights_only=True`）、torchvision、Pillow；导入原模型还需要项目现有pytorch-lightning、scikit-learn、Matplotlib、joblib及原loader的已有依赖。不自动安装软件，不访问网络或下载权重。精确耗时/显存未测；本次没有训练。脚本会打印模型/VAL分批进度。

运行后回传该目录内六个文件：

1. `ORACLE_SUMMARY.md`
2. `oracle_metrics.csv`
3. `oracle_image_predictions.csv`
4. `oracle_class_metrics.csv`
5. `oracle_concept_error_analysis.csv`
6. `oracle_protocol_audit.json`

`_runtime/` 仅隔离库缓存，不必回传。完成状态为 `COMPLETE_C0_F0` 或 `COMPLETE_C0_ONLY_F0_MISSING`，存在零有效标注图片时追加 `_PARTIAL_ANNOTATIONS`，表示程序完成而概念诊断覆盖不完整。停止时同样写audit/summary和CSV表头，错误写在audit；没有完成的模型不虚填数值。进程返回2表示有停止/执行异常，不能把表头或部分结果当完整Oracle结论。

CSV类ID及concept slot从0开始；class CSV另有official_class_id从1开始。Balanced为200类平均召回，Worst为最小类召回。error分析只统计有效维度，threshold固定 `p>=0.5`；“threshold概念已正确”不代表原概率已等于0/1，单独区分校准变化纠错。margin同时报告真实类相对当前最强竞争类和相对原始竞争类的差值。

保留原VAL全部1198张，历史TRAIN/VAL内容重复的局限不消失。Oracle改善或不改善都须结合有效覆盖、原图/裁剪差异、类级/图片级目标差异解释；不得将结果用于训练、概念规则优化、调参或后续新算法构建，也不能据此宣称D-CGFS有效。
