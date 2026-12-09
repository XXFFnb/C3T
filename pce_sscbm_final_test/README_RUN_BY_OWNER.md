# 固定P1最终TEST复核：所有者执行

目录：`/home/ubuntu/PycharmProjects/SSCBM-D-CGFS/pce_sscbm_final_test/`

**先阅读PRE_TEST_AUDIT.md：历史Step4/Phase3A已使用同一CUB TEST，不能宣称全项目首次盲测或完全未接触的独立测试。** 当前clean F0/B/P1的审查记录未发现TEST训练/选择，但未记录人工决策的影响无法排除。本次只做固定checkpoint复核；这一限制无论结果正负都写入报告。

助手仅阅读源码/已有回执、编辑新增脚本和通过IDE删除已交付压缩包。未读取TEST数据、加载模型、执行shell/Python/检查/推理。当前没有新TEST结果或新TEST结果压缩包。

## 固定内容

候选P1，固定对照B与F0；P2不加载、不评价、不参与选择。权重均为既有epoch20、1500更新终点，完整路径/SHA见protocol.json和PRE_TEST_AUDIT.md。不重训，不追加微调，不选择最佳epoch，不修改旧源码/配置/结果。

P1保留：
```text
frozen ResNet pool512
+ 原训练好的CLS768→LN/Linear512残差
+ 0.1 × 原训练好的local_Linear768→512(mean(真实final Patch Tokens))
→ 原冻结FC512→1000
→ 112组原context/probability generators
→ native z112×32 → flatten3584 → 原c2y200
```

真实Patch来自认证官方DINOv2 ViT-B/14最后一层`x_norm_patchtokens`（256×768）；不复制CLS、不生成随机Token、不训练DINO、不使用probe logits、不走spatial prediction。B仍只用它自己的原CLS早期融合，F0使用它原有的native路径。

同一个RGB CenterCrop299内容分别作原学生Normalize(mean=.5,std=2)与DINO Resize224 BICUBIC/ImageNet Normalize；不翻转、不TTA、不随机裁剪。使用成功运行时同一.venv、CUDA和backend配置，eval/no_grad、冻结所有参数与BN。所有模型输出每批从native z重建c2y logits检查相等，最终权重/BN状态必须不变。

## 一次性命令

由你本人执行；`--execute-once`明确允许这一次TEST读取：

```bash
cd /home/ubuntu/PycharmProjects/SSCBM-D-CGFS && .venv/bin/python -B -m pce_sscbm_final_test.evaluate --execute-once --device cuda:0
```

完整结果打包（不重新读取TEST、不加载模型）：

```bash
cd /home/ubuntu/PycharmProjects/SSCBM-D-CGFS && .venv/bin/python -B -m pce_sscbm_final_test.package_results
```

也可一次顺序执行评价与完整打包：

```bash
cd /home/ubuntu/PycharmProjects/SSCBM-D-CGFS && .venv/bin/python -B -m pce_sscbm_final_test.evaluate --execute-once --device cuda:0 && .venv/bin/python -B -m pce_sscbm_final_test.package_results
```

没有模型/seed/epoch/LR/残差系数/输出run-tag搜索入口。输出固定，存在TEST访问标记就不允许自动重跑推理。完成后重复执行只复用已完成报告。

若仅预检查失败且没有TEST_ACCESS_STARTED.json，可在修复环境/文件问题后按原固定配置重试预检查；既有预检查元数据必须一致，不覆盖快照。TEST访问标记一旦写入，就不再允许重复推理。

若且仅若`PREDICTIONS_COMPLETE.json`已存在、完整预测已保存而导出失败，可进行纯导出修复：

```bash
cd /home/ubuntu/PycharmProjects/SSCBM-D-CGFS && .venv/bin/python -B -m pce_sscbm_final_test.evaluate --export-only --report-tag report_repair
```

这条命令只读取保存的预测/元数据，TEST数据及模型读取为0；随后运行同一个打包命令。不允许通过删访问标记、改权重或新增输出run来再次选择TEST结果。若推理本身中断，保留失败文件，不自动重试。

## 数据与权限审计

- 助手未提前打开test.pkl或官方注册表。仅所有者最终命令的TEST_FINAL阶段读取它们。
- 完整TEST成员需精确等于官方train_test_split.txt中split0，TRAIN4796+VAL1198身份需精确等于官方split1；路径及0-based任务标签需与images.txt/image_class_labels.txt对应。实际TEST规模由首次合法读取核实并报告，不伪造统计。
- TEST.pkl在首次获准访问时记录SHA；目前没有预先读取或独立认证的该文件SHA。图像逐张SHA、注册表SHA与split指纹一并保存。
- 现有TRAIN_manifest.csv与已认证VAL产物只读取身份字段，VAL概念与features数组不提取、不重新评价VAL。
- TEST概念只用于最终报告；验证112维、二值、每类属性一致及原native顺序，无GT intervention。指标明确是class-level属性准确率，不是image-level Oracle。
- 按字节SHA报告TEST对TRAIN/VAL重合以及TEST内部重复；主结果保留完整原TEST。两个敏感性mask在预测前固定：排除TRAIN/VAL同字节图；进一步排除TEST内同字节后续重复。所有模型共享mask。若子集丢失200类覆盖，明确标记该200类敏感性未计算，不伪造指标。
- 字节SHA不等于排除了感知近重复，不证明DINO外部预训练数据没有包含这些图片。历史TRAIN3340/VAL3310同字节事实也不被抹去。

## 预检查与成本

64张TRAIN只读预检查：对照认证B的CLS缓存，检查官方Patch真实接口、F0原forward一致性和三模型native路径，0更新。全部通过后才创建TEST访问标记。

正式TEST三个模型共用同一逐批图像流，每张仅一次DINO前向，同时给B提供CLS、P1提供CLS/Patch。TEST CLS/Patch不缓存到磁盘；只保存完整任务logits、native概率、评价真值及预先固定重复mask以支持不重跑的导出。此处保存的是评价预测，不是后续训练特征。

计时、峰值显存与全部身份在所有者运行时记录；未运行，不能给出真实秒数或新性能。冻结DINO及已有三个学生同时驻留；沿用已成功的CUDA环境，不自动安装升级或下载权重。缺资源、SHA/模型形状错误时停止，不替代权重。

## 输出与回传

固定结果目录：

`/home/ubuntu/PycharmProjects/SSCBM-D-CGFS/pce_sscbm_final_test/runs/seed0_test_once/`

主要报告位于其中的`report/`：

- TEST_SUMMARY.md、TEST_metrics.csv：F0/B/P1的Overall、Macro-F1、Balanced、Worst、ClassLevel_native_concept_accuracy；另有concept Macro-F1。
- TEST_paired_deltas.csv、TEST_paired_image_changes.csv：P1-B、P1-F0的corrected/added_errors/net及逐图配对变化。
- TEST_all_200_class_metrics.csv、TEST_all_200_class_deltas.csv、TEST_image_predictions.csv、TEST_class_level_112_concept_metrics.csv。
- TEST_duplicate_sensitivity.csv、TEST_duplicate_sensitivity_deltas.csv、TEST_confusion_matrices.npz、decision.json、report_audit.json。

运行根目录另有：

- FROZEN_BEFORE_TEST.json、TEST_ACCESS_STARTED.json、TRAIN_only_preflight.json、checkpoint_and_model_audit.json、environment.json、源码快照。
- TEST_first_read_fingerprint.json、TEST_manifest.csv、TEST_duplicate_pairs.csv、split_and_duplicate_audit.json。
- native_and_freeze_audit.json、access_audit.json、TEST_patch_vs_CLS.csv。
- 完整TEST_predictions.npz、PREDICTIONS_COMPLETE.json、COMPLETE.json。
- 打包后DELIVERY_INPUT_SHA256.json、DELIVERY_ARCHIVE.json。

**打包成功后，回传此完整结果包：**

`/home/ubuntu/PycharmProjects/SSCBM-D-CGFS/pce_sscbm_final_test/runs/seed0_test_once/PCE_P1_FINAL_TEST_RESULTS.zip`

该包包含所有预测、CSV/JSON/Markdown、固定协议和源码快照；排除原图、模型权重、DINO/Patch缓存及临时cache。权重按原路径/SHA留在项目中。当前该压缩包尚未生成。

原始指标按0–1保存，delta_pp是绝对百分点；Markdown显示百分比。P1必须在Overall和任务Macro-F1超过B/F0，才报告单Seed描述性优势；不把正差异冒充统计显著性或完全独立确认。若不支持P1优于B，明确停止，不在TEST上选择P2或其他模型，也不据此改算法。
