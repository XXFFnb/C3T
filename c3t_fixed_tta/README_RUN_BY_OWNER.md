# C3T固定原图+水平翻转TTA：所有者运行

实现及报告只经人工静态核对。助手未执行任何shell、Python、技术检查、模型加载、推理、训练或打包程序。预审见项目根目录 `C3T_FIXED_TTA_PREFLIGHT.md`。

当前入口已加入导入阻塞修复，详见 `C3T_FIXED_TTA_IMPORT_REPAIR.md`。旧 `runs/fixed_5_members_val/` 的预检、FAIL、CPU诊断和翻转缓存保留原样。修复版只写新目录 `runs/fixed_5_members_val_import_repair1/`，必须重新预检和完整技术检查；不复用旧FAIL为PASS，不从旧缓存跳过本轮技术前向。

`run.py` 在导入NumPy和真实模型依赖前安装审计。NumPy testing的精确SVE探测及Matplotlib的精确字体帮助探测，在已核对SDK源码/调用者的受控作用域中使用各库原有OSError回退，不启动子进程。真实NumPy断言、真实模型和全部数值门槛保持不变；Popen、网络和未知请求继续被禁止。旧 `diagnose_guard` 为旧故障取证入口，修复后使用下面的统一入口。

## 固定范围

- 15个已有epoch20权重：B、原Top-1 D、历史Top-3 M，各5个固定端点（StageA0/FT0–3和StageA1/FT0）。使用上一轮 `c3t_top3_ensemble/registry.py` 的真实路径和原SHA，不选择成员。
- 原图CenterCrop299及同一裁剪的水平翻转。每模型两个T=1 softmax概率按0.5/0.5平均，随后同组五成员按1/5平均。没有可调温度、视图、成员权重或组合参数。
- 原图CLS复用认证VAL缓存；翻转CLS从官方冻结DINOv2对实际翻转裁剪**新提取**。TRAIN翻转缓存、原图CLS、probe logits、Patch Tokens均不能替代。
- 所有模型`.eval()`、参数冻结、`torch.no_grad()`；没有optimizer、backward、训练或BN更新。仍经过原生112×32/3584维概念分类路径。
- 只读既定VAL1198；同时保留预注册的排除重复ID3310后的1197敏感性。无TEST入口，不读取任何split pickle或TRAIN/VAL概念GT。

## 依赖与文件保留

沿用项目现有 `.venv`、CUDA和原评估的软件/硬件环境。程序不安装依赖、不下载、不替换模型。需保留：

1. `c3t_top3_ensemble/`原交付源码和报告，其registry及只读认证函数在本轮复用。
2. 其中登记的15个末轮checkpoint、StageA0/1初始化权重、既有训练/评价审计、RUN、manifest与四份完整200类logits。
3. `dino_sscbe/runs/seed0/evaluation/VAL_DINO_features.npz`及`VAL_DINO_cache_audit.json`。
4. `rced/runs/seed0/teacher/assets/`下已认证官方repo、identity和ViT-B/14权重，以及`teacher/train_features_audit.json`元数据。不会训练或使用R-CED模型。
5. 既定1198张原VAL图片。按保存manifest和图片字节SHA核对，禁止替换成其他划分。

## 按顺序执行

第一步：CPU文件及依赖导入预检，不实例化模型、不反序列化checkpoint、不打开原图或初始化CUDA：

```bash
cd /home/ubuntu/PycharmProjects/SSCBM-D-CGFS && .venv/bin/python -B -m c3t_fixed_tta.run --stage preflight
```

成功标志：`FIXED_TTA_METADATA_PASS`。新预检同时保存SDK探测源码指纹、完整调用链和原协议对照；任何未知访问立即STOP。这不等于原图推理重放已通过。

第二步：GPU技术检查（由你本人执行）：

```bash
cd /home/ubuntu/PycharmProjects/SSCBM-D-CGFS && .venv/bin/python -B -m c3t_fixed_tta.run --stage check --device cuda:0
```

此步骤会新提取全部1198张翻转CLS，复核前64张原图DINO特征，并对**全部15个模型、全部1198张原图、全部200类任务概率**核对历史输出。每模型另做固定前64张翻转的技术前向。不会计算或公布TTA性能，也不会挑选成员。

重放要求：原图top1完全相同；logits沿用历史atol3e-4/rtol1e-5；任务softmax概率另须绝对误差≤1e-6、rtol0。逐位logits/概率是否相同会分别记录，不能将数值容差内一致说成逐位一致。不通过即停止，不放宽容差、不更换权重或成员。

只有打印 `FIXED_TTA_TECHNICAL_PASS`、保存 `TECHNICAL_CHECK_PASS.json` 后，才执行第三步：

```bash
cd /home/ubuntu/PycharmProjects/SSCBM-D-CGFS && .venv/bin/python -B -m c3t_fixed_tta.run --stage evaluate --device cuda:0
```

第三步对15个冻结模型完成全部1198张翻转推理，再统一计算全部单模型和集成指标。原图分支使用已通过全量重放认证的历史原图概率。不会重新生成原图缓存或根据结果改配置。

## 输出位置

```text
/home/ubuntu/PycharmProjects/SSCBM-D-CGFS/c3t_fixed_tta/runs/fixed_5_members_val_import_repair1/
```

| 文件 | 内容 |
|---|---|
| `PREFLIGHT_AUDIT.json`、`PREFLIGHT_COMPLETE.json` | 15个成员、权重/源码/输入指纹、原资源与backend身份 |
| `import_audits/<阶段_时间戳>/` | 从首次依赖导入起的审计、精确隔离的两种可选探测、SDK源码指纹及128帧调用链；未知拒绝即时落盘 |
| `historical_single_model_costs.csv` | 原单模型记录及缺失计时的如实标记 |
| `technical/VAL_flipped_DINO_CLS.npz` | 全1198张真实翻转CLS及ID/label/image SHA绑定 |
| `technical/VAL_view_identity.csv` | 299裁剪、翻转和实际学生/DINO输入像素指纹 |
| `technical/DINO_VIEW_AUDIT.json` | 官方DINO身份、原图64重放、翻转新前向及缓存来源 |
| `technical/original_probability_replay.csv` | 全15模型原图logits/任务概率重放误差及逐位一致性 |
| `technical/original_replay_logits.npz` | 本轮重放得到的完整原图logits，用于技术取证 |
| `technical/flipped64_technical_logits.npz` | 固定64张翻转技术输出；正式评价还要重放其对应位置 |
| `technical/TECHNICAL_AUDIT.json`、`TECHNICAL_CHECK_PASS.json` | 冻结状态、无GT干预及正式评价门槛 |
| `results/TTA_SUMMARY.md` | 15单模型及三组集成的原图/TTA指标，含1197敏感性 |
| `results/all_single_and_ensemble_metrics.csv` | 精确Overall、Macro_F1、Balanced、Worst；全部0–1比例 |
| `results/ensemble_metrics.csv` | 三组集成的原图与TTA指标 |
| `results/paired_deltas.csv` | 每个单模型/集成的TTA−原图，以及固定M−D/M−B/D−B集成比较；差值单位pp |
| `results/paired_image_changes.csv` | 全单模型/集成的逐图纠错、新增错误及1197包含标记 |
| `results/image_predictions.csv`、`all_200_class_metrics.csv` | 全逐图及200类结果 |
| `results/VAL_flipped_logits.npz` | 15个模型的全部新翻转logits，可结合冻结原图logits重建任意已预注册结果 |
| `results/ensemble_probabilities.npz` | 三组原图/双视图集成的完整200类概率 |
| `results/student_forward_audits.json` | 每模型原生路径、冻结状态、技术64复核及实际计时 |
| `results/single_model_inference_costs.csv`、`INFERENCE_COST_AUDIT.json` | 模型/视图/前向预算与实际成本口径 |
| `results/EVALUATION_AUDIT.json`、`COMPLETE.json` | 配置、源文件身份、结果哈希及限制 |

逐图表以原1198张为全集；`included_VAL1197=False`仅对应预先登记的3310。指标/配对表分别报告1198和1197，不能混用。

## 成本与结论限制

单模型TTA需要2路学生前向，五模型TTA每图10路；同一官方DINO可跨成员共享，但需两种真实视图的CLS。技术检查额外成本为15×1198张原图学生重放、15×64翻转学生技术前向、1198翻转DINO+64原图DINO。正式评价新增15×1198学生翻转前向；各组完全相同。

本程序分阶段复用缓存，记录的阶段耗时不是现场端到端TTA延迟。实际秒数与显存由本机运行记录，不预填。TTA/集成提高准确率属于增加推理视图/模型聚合的效果，不能归因于C3T损失。只有两个StageA初始化，VAL已被研发观察，主口径存在已知TRAIN/VAL重复内容。旧A1预测签名的历史限制仍披露；本轮重放不能补造历史签名。

缺文件、身份或数值检查失败即STOP，错误保存在本轮 `failures/`。不覆盖部分输出，不在失败后自动重试或修改方案；请回传STOP记录定位。技术失败前不得执行正式评价。完成后同一输入只复用结果，不搜索第二轮设置。

请回传新目录的报告、CSV、JSON及必要的翻转logits/集成概率；无需再次交付checkpoint、官方权重或原始图片。尚未运行时没有新的TTA结果，不能预先声称提升。
