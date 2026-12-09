# C3T：固定Seed0第一次实验，由所有者运行

交付整个目录：

```text
/home/ubuntu/PycharmProjects/SSCBM-D-CGFS/c3t/
```

共6个文件：`PREFLIGHT_REVIEW.md`、`method.py`、`train.py`、`evaluate.py`、`protocol.json`、本说明。只新增c3t，不修改B、F0、StageA checkpoint或既有诊断/实验结果。

人工静态结论为**PASS_STATIC_WITH_RUNTIME_GATES**。请先阅读PREFLIGHT_REVIEW；范数无上界风险确实存在，并未通过改损失消除。助手未执行任何shell/Python、自动静态检查、模型加载、训练、推理或统计程序；本轮尚无覆盖率、数值检查通过或新性能结果。

## 所有者执行的顺序与完整单行命令

### 1. TRAIN-only权限/属性/缓存预检

```bash
cd /home/ubuntu/PycharmProjects/SSCBM-D-CGFS && .venv/bin/python -B -m c3t.train --stage preflight
```

这一步只读合法TRAIN及已有TRAIN缓存、生成属性与覆盖记录，不加载模型，不主动执行CUDA操作，不读取VAL/TEST。

先查看`TRAIN_ONLY_PREFLIGHT.json`、`TRAIN_L_attribute_members.csv`、`TRAIN_L_class_attributes.csv`、`TRAIN_only_class_coverage.csv`和`TRAIN_only_class_pair_coverage.csv`。只有PASS且来源符合要求才继续；潜在覆盖不等于训练中实际覆盖。若FAIL，不越过检查，不改标签或竞争类别规则补齐监督。

### 2. 训练C、D两个臂

```bash
cd /home/ubuntu/PycharmProjects/SSCBM-D-CGFS && .venv/bin/python -B -m c3t.train --stage train --arm all --device cuda:0
```

按C然后D执行，二者分别从同一个clean StageA0 epoch100初始化，每臂20epoch、75步/epoch、1500更新。训练前再次核验属性、源代码和缓存。首批实际更新前检查q偏导和C3T路由；首个有效监督批次检查选中槽解析梯度。核心检查失败返回FAIL_STOPPED，不自动修复或继续。只完成一个臂时，禁止提前评价VAL。

如需分别执行，同一目录下将`--arm all`换成`--arm C`或`--arm D`。已完成且身份通过的臂只读复用，不追加更新；部分臂不恢复/覆盖。

### 3. 两臂固定末轮统一VAL评价

```bash
cd /home/ubuntu/PycharmProjects/SSCBM-D-CGFS && .venv/bin/python -B -m c3t.evaluate --device cuda:0
```

脚本强制检查C/D均完成第20轮后才读取原VAL1198。原B使用已有Seed0 epoch20权重，只读前向以补充同定义的范数/方向诊断并重放原1198张预测，**不重新训练B**。不读取TEST，不搜索最佳epoch。

默认运行目录：

```text
/home/ubuntu/PycharmProjects/SSCBM-D-CGFS/c3t/runs/seed0/
```

主结果：`evaluation/RESULTS.md`、`evaluation/metrics.csv`、`evaluation/decision.json`。已有报告不会重算VAL；失败的纯导出修复可使用`--report-tag evaluation_export_repair1`写入新报告目录，不重新训练或调整配置。训练源代码发生修正后，使用新的`--run-tag implementation_repair1`从同一C0重新开始，评价时对应指定`--run-dir c3t/runs/seed0_implementation_repair1`。tag只改变输出名，不提供超参数搜索选项。

## 固定目标与权限

- B是原DINO-Adapter：原LayerNorm768+Linear768→512早期残差、冻结ResNet FC512→1000、原112组正负Contexts、native112×32 embedding及3584→200头。
- 原F0/B损失逐字复用既有`base_objective`：两视图CE、0.05冻结C0同视图Teacher KL(T=1)、0.1 primary合法TRAIN-L普通BCE。不调用其他历史方法的训练loss。
- C额外0.1普通BCE，覆盖全部primary合法L槽；D额外0.1指定C3T，仅覆盖同一合法L中真实/竞争类可靠且相反的槽。新增项均不作用于次视图。
- 每类属性只使用C0 provenance认证的3张TRAIN-L；三值有效且完全一致才有状态，任何缺失、不一致或非二值状态都不形成对立监督。锚点真实概念标签还必须匹配该状态。
- r为当前模型primary原生logits最高非真实类，停止梯度，不换r来追求可用概念。W在C3T分支detach；C3T直接更新Contexts/Context生成器/原DINO适配器，不直接更新p输出、概率生成器或分类头。原损失继续训练这些原生模块。
- 三份一致的预处理类级属性不等于三份独立图片级可见性证据。没有TRAIN-U概念GT、VAL/TEST概念原型或历史Target/Base。
- empty mask时额外C3T为连接到Contexts的零，原任务监督保留，不制造伪标签。全局没有潜在对立属性时preflight直接FAIL；全程没有实际有效监督或没有观测到有效C3T梯度时，不将结果写成机制成功。
- C/D同一C0、FT seed0、固定20轮，属于单个独立StageA下的一轮微调比较，不冒充多StageA或多Seed结论。
- C/D原生可训练参数和Adam组、lr、两视图、原B TRAIN顺序与翻转CLS缓存、冻结/BN、1500预算全部保持；逐批核对B的数据/RNG收据。损失审计VJP有计算开销，但不增加optimizer更新。

## 必需现有资产

沿用项目原虚拟环境的PyTorch/torchvision/NumPy/Pillow及SSCBM依赖，不新增库，不下载或重新提取DINO。

- C0：`clean_baseline/runs/stagea_seed0_numeric_repair/clean_sscbm_seed0_final_epoch100.pt`，SHA固定`84241643d9765c529fff2eacbc64fa124aedb2211db6015f06fb9dedc5398b8c`。
- 原B模型及TRAIN身份/缓存：`dino_sscbe/runs/seed0/`下B/training_audit、B/batch_receipts、TRAIN_manifest、TRAIN_DINO_views及cache_audit、TRAIN_schedule及schedule_audit、student_environment、RUN。
- 只在末轮评价使用：该目录B/model_epoch20、evaluation/VAL_DINO_features、VAL_predictions、evaluation_audit。
- 原B/F0源代码及原F0训练audit用于核对相同参数范围、原数据/视图收据；这些模块只借用已确认的基础功能，不启用CW、R-CED等额外方法。
- 原TRAIN/VAL数据、图片身份参考和clean StageA L-membership provenance。

SHA由既有记录固定，所有者运行时重算。缺失或不符直接停止，不静默使用legacy权重、别的teacher/cache、strict=False或改名Seed。C/D不从已训练B继续微调。

## 重点读哪些审计

1. `q_derivative_and_gradient_routes.json`：q与固定Contexts下原生margin偏导；head/p/probability-generator无C3T梯度；合法槽/primary范围；真实非零组。
2. `auxiliary_gradient_magnitudes.json`：base和新增loss的模块范数、0.1缩放值与比值。系数相同不代表C/D的有效位置或梯度量相同。
3. `batch_receipts.csv`、`epoch_curves.csv`：正/负/差/中点/z范数、q/|q|/signed q、signed cosine和有效数量。范数与余弦只是诊断，不进入损失。空均值留空，不填虚构数值。
4. `TRAIN_actual_*supervision.*`：实际类别、竞争类、概念正负方向与逐图槽暴露。C对应的C3T数据仅是潜在诊断，未作为C的训练loss。动态r造成两臂实际mask不同，不能声称mask预算匹配。
5. `VAL_context_direction_norm_summary.csv`：原生正常末轮预测下的范数，及TRAIN-L属性定义的事后方向诊断。固定B rival来自**完整已训练B**的VAL原生logits，只用于末轮诊断；不是此前关闭DINO残差R分支的rival，也不参与训练。
6. `norm_tradeoff_diagnostics.json`：D与B/C的Context差、W差、q幅度及signed cosine差异。softplus变小/q变大可能来自尺度扩大，不能单凭它声称语义方向或任务泛化成功。

## 结果回传

回传`c3t/runs/seed0/`中的：

- `RUN.json`、`resolved_protocol.json`、`source_snapshot/`、`TRAIN_manifest.csv`、`train_identity.json`、`concept_order.json`、`TRAIN_ONLY_PREFLIGHT.json`、`TRAIN_L_attributes.npz`及上述4份TRAIN属性/覆盖CSV；
- C、D各自的`initialization_and_scope.json`、`training_audit.json`、`batch_receipts.csv`、`epoch_curves.csv`、`epoch??_receipt.json`、`gradient_and_freeze_audit.json`、`q_derivative_and_gradient_routes.json`、`auxiliary_gradient_magnitudes.json`、`zero_adapter_C0_replay.json`、`TRAIN_200_class_exposures.csv`、全部`TRAIN_actual_*supervision.*`、`image_exposure_counts.npz`；
- `ALL_TRAINING_COMPLETE.json`、`student_environment.json`、`FINAL_EVALUATION_COMPLETE.json`；
- 整个`evaluation/`：RESULTS、metrics、paired_deltas、paired_image_changes、逐图/200类/112概念、方向范数、norm_tradeoff、decision、audit、unchanged_B_replay、VAL_predictions及混淆矩阵、VAL1197敏感性、重复内容审计。
- 失败时回传`failure_*.json`及现有审计，不把部分运行当成有效对照。保留checkpoint供复现，轻量交付包无需包含权重、图片或DINO缓存。

只有D在正常任务指标上优于B和C且有实际新增监督/梯度，才可称该固定Seed的描述性任务信号；仍须披露概念指标变化、选择偏差和范数风险，不将其当成独立因果、尺度无关或论文创新证明。无有效收益不据VAL改规则或搜索权重。

## 所有者可选打包命令

完成后由所有者执行，排除权重和运行缓存：

```bash
cd /home/ubuntu/PycharmProjects/SSCBM-D-CGFS && zip -r -9 c3t/C3T_SEED0_RESULTS_LITE.zip c3t/runs/seed0 -x '*/.cache/*' '*.pt'
```

助手没有执行打包，也没有提前创建结果包。
