# C3T无DINO：所有者运行说明

先读根目录C3T_NO_DINO_ABLATION_PREFLIGHT.md。当前仅完成代码与人工静态审查，没有运行检查、模型加载、训练或评价；训练等待所有者审核。

A=新配对F0；B=F0+0.1额外普通L-BCE；C=F0+0.1原Top-1 C3T。共用clean StageA0、FT0、20epoch/1500更新每臂，无DINO、adapter或新增参数。历史F0不直接替代A；A训练结束对450个state张量做精确重放认证，失败即停，禁止用VAL选择修补。

## 本地依赖与输入

使用已有.venv的PyTorch/torchvision/Lightning/NumPy/Pillow/scikit-learn等；不下载或安装教师。

C0：
clean_baseline/runs/stagea_seed0_numeric_repair/clean_sscbm_seed0_final_epoch100.pt
SHA256=84241643d9765c529fff2eacbc64fa124aedb2211db6015f06fb9dedc5398b8c。

历史F0只供身份/训练流/端点对账：
concept_consistent_reweight/runs/seed0_fp32_audit_repair/F0/model_epoch20.pt
SHA256=95309d2eb33c14fa973184881f83c81f542aa96b5015e538e31a53b1f9b9b1d5。

该历史run的TRAIN兼容NPZ、训练收据、环境、配置也必须保留；具体hash在protocol.json。程序只复制两份原TRAIN兼容artifact，目标/样本权重仍全部为1，不使用CW/RW筛选。DINO缓存不需要也不允许读取。

## 分阶段命令

元数据与身份预检；没有模型/CUDA调用：

~~~bash
cd /home/ubuntu/PycharmProjects/SSCBM-D-CGFS && .venv/bin/python -B -m c3t_no_dino.run --stage preflight
~~~

审核后由所有者运行技术检查，0 optimizer updates，仅TRAIN：

~~~bash
cd /home/ubuntu/PycharmProjects/SSCBM-D-CGFS && .venv/bin/python -B -m c3t_no_dino.run --stage check --device cuda:0
~~~

必须出现NO_DINO_TECHNICAL_PASS。它不代表性能验证。之后由所有者决定是否正式训练：

~~~bash
cd /home/ubuntu/PycharmProjects/SSCBM-D-CGFS && .venv/bin/python -B -m c3t_no_dino.run --stage train --arm all --device cuda:0
~~~

顺序固定A、A历史端点精确重放、B、C；任何环节失败停止。需要分段时可使用--arm A、--arm B、--arm C；B/C均要求本次A认证完成。不重复执行已完整认证臂，不追加更新，不恢复部分失败臂。

所有臂完成后，只评价VAL末轮：

~~~bash
cd /home/ubuntu/PycharmProjects/SSCBM-D-CGFS && .venv/bin/python -B -m c3t_no_dino.evaluate --device cuda:0
~~~

无TEST入口。不串联预检到训练；不改权重、epoch、数据或超参数以追求结果。

## 输出和回传

根目录：
/home/ubuntu/PycharmProjects/SSCBM-D-CGFS/c3t_no_dino/runs/stagea0_ft0/

预检/技术检查后：
- RUN.json、resolved_protocol.json、NO_DINO_INPUTS.json；
- TRAIN_manifest.csv、TRAIN_identity.json、concept_order.json；
- TRAIN_ONLY_PREFLIGHT.json及TRAIN_L属性/覆盖CSV；
- TECHNICAL_PASS.json，失败时FAIL_*.json。

训练后：
- A/HISTORICAL_F0_REPLAY.json；
- A、B、C各自NO_DINO_COMPLETE.json、training_audit.json、epoch_curves.csv、batch_receipts.csv；
- 三臂PAIRED_INPUT_RECEIPTS.csv、AUXILIARY_GRADIENT_AUDIT.json；
- B/C的AUXILIARY_LOSSES_AND_COVERAGE.csv；
- ALL_TRAINING_COMPLETE.json。

评价后：
- evaluation/RESULTS.md、VAL_metrics.csv、VAL_paired_deltas.csv；
- VAL_paired_image_changes.csv、VAL_image_predictions.csv、VAL_manifest.csv；
- VAL_200_class_metrics.csv、VAL_112_ClassLevel_concept_metrics.csv；
- VAL1197_duplicate_sensitivity.csv、EVALUATION_AUDIT.json；
- FINAL_VAL_COMPLETE.json及source_snapshot/。

本地保留A/B/C/model_epoch20.pt、image_exposure_counts.npz、evaluation/VAL_predictions.npz和原始兼容artifact。不默认发送大权重。

所有新分数为NOT AVAILABLE，直到所有者执行。旧结果不删除、不改RUN/快照/FAIL，不把单FT0解释为独立全流程复现或统计显著结论。

