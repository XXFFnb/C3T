# 所有者本机执行：独立StageA1及配对B / Top-1 C3T

当前只完成代码编写和人工静态审查；**没有执行任何检查、训练、模型加载或VAL/TEST读取**。先读ROOT/BASELINE_COMPARISON_AUDIT.md及本目录STATIC_REVIEW.md。本README中的程序只由所有者本人执行；本轮不自动启动正式训练。

固定：StageA seed1，之后B/D都用微调seed0。原StageA0、B/C/D、范数、Top-3/S及所有TEST结果不变。新运行仅：
/home/ubuntu/PycharmProjects/SSCBM-D-CGFS/c3t_stagea1/runs/stagea1_ft0/

resolved_protocol.json中的original_B保留原协议模板及其历史Seed0路径供审计；实际初始化必须以新stagea/PROVENANCE.json及B/D/initialization_and_scope.json为准。代码不调用会加载旧来源的原config/runner；学生严格恢复的实际协议为clean-sscbm-stagea-seed1-v1。

## 1. 依赖、文件与成本

使用项目原.venv：PyTorch/torchvision、Lightning、NumPy、Pillow、PyYAML、scikit-learn等原训练依赖；不安装新包，不运行旧main.py，不下载教师。

必须仍有：
- 本地ImageNet文件：/home/ubuntu/.cache/torch/hub/checkpoints/resnet34-b627a593.pth、resnet50-0676ba61.pth。
- clean_baseline/runs/stagea_seed0_numeric_repair/knn_sources.json及knn_provenance.npz：只复用固定ImageNet50 KNN，不复用C0学习特征。
- clean_baseline/evidence/input_provenance.json、原StageA0 provenance：只认证原数据/L成员/源码，不恢复其研究权重。
- dino_sscbe/runs/seed0/TRAIN_DINO_views.npz及审计、TRAIN_manifest.csv、TRAIN_schedule.npz及审计、B训练收据。
- rced/runs/seed0/teacher/assets/official_identity.json。
- 既有官方DINO VAL CLS缓存及审计：只在最终统一VAL阶段打开，不进入训练。
- 原始CUB TRAIN/VAL数据；TEST禁止。

估算同RTX3090约1.8 GPU小时，预留2–3小时含检查/读盘/最终评价。StageA显存峰值尚无证据，不用B/D约2–3GB峰值代替。新endpoint约0.5GB量级，另留日志空间；不复制大缓存。

## 2. 分阶段单行命令

每行独立复制到本机终端。**上一阶段失败就停止，回传FAIL回执；不得修改方法、放宽门禁或靠结果重选seed。**

### A. StageA1元数据预检（不加载模型/不训练）

~~~bash
cd /home/ubuntu/PycharmProjects/SSCBM-D-CGFS && .venv/bin/python -B -m c3t_stagea1.stagea --stage preflight
~~~

预期完成提示STAGEA1_METADATA_READY；只说明输入可认证，不说明数值检查已通过。

### B. StageA1 TRAIN-only技术检查（GPU，0次参数更新）

~~~bash
cd /home/ubuntu/PycharmProjects/SSCBM-D-CGFS && .venv/bin/python -B -m c3t_stagea1.stagea --stage check --device cuda:0
~~~

必须生成STAGEA_TECHNICAL_PASS.json。真实TRAIN损失/梯度、U概念NaN毒化不变性、严格ImageNet/450-tensor布局、原生重放；临时模型丢弃。

### C. 仅检查通过、所有者决定正式执行后：独立StageA1

~~~bash
cd /home/ubuntu/PycharmProjects/SSCBM-D-CGFS && .venv/bin/python -B -m c3t_stagea1.stagea --stage train --device cuda:0
~~~

固定100epoch/7400SGD更新，无中间VAL。原runner曾每轮评价；本实现按新要求取消该监测，详见STATIC_REVIEW第3节，不声称仅替换seed后的逐位完全复现。

生成真实checkpoint后才允许下一步：
c3t_stagea1/runs/stagea1_ft0/stagea/clean_sscbm_seed1_final_epoch100.pt

### D. B/D元数据与TRAIN-only技术检查

~~~bash
cd /home/ubuntu/PycharmProjects/SSCBM-D-CGFS && .venv/bin/python -B -m c3t_stagea1.finetune --stage preflight
~~~

~~~bash
cd /home/ubuntu/PycharmProjects/SSCBM-D-CGFS && .venv/bin/python -B -m c3t_stagea1.finetune --stage check --device cuda:0
~~~

必须生成FINETUNE_TECHNICAL_PASS.json。仅TRAIN，0 optimizer updates；不访问VAL/TEST。

### E. 仅技术检查通过、所有者决定执行后：B/D配对微调

推荐一行顺序完成B再D，各20epoch/1500更新：

~~~bash
cd /home/ubuntu/PycharmProjects/SSCBM-D-CGFS && .venv/bin/python -B -m c3t_stagea1.finetune --stage train --arm all --device cuda:0
~~~

若需分开执行，使用以下两行替代上一行；D必须等B完整结束后运行：

~~~bash
cd /home/ubuntu/PycharmProjects/SSCBM-D-CGFS && .venv/bin/python -B -m c3t_stagea1.finetune --stage train --arm B --device cuda:0
~~~

~~~bash
cd /home/ubuntu/PycharmProjects/SSCBM-D-CGFS && .venv/bin/python -B -m c3t_stagea1.finetune --stage train --arm D --device cuda:0
~~~

若臂已有完整认证回执，只复用、不追加更新；部分失败臂不resume、不覆盖、不自动重训。正式StageA输出已存在也会停止。不要删除旧结果来搜索更好运行。

### F. 全部完成后，统一固定末轮VAL评价

~~~bash
cd /home/ubuntu/PycharmProjects/SSCBM-D-CGFS && .venv/bin/python -B -m c3t_stagea1.evaluate --device cuda:0
~~~

仅此阶段开放VAL1198。严格加载独立StageA1和B/D的epoch20；评价Overall、Macro-F1、Balanced、Worst、类级概念Acc/F1，200类、112概念、逐图和D−B配对。使用既有确定性DINO CLS缓存；GT不进入模型。输出固定1197重复剔除敏感性，不据此修改训练。

无TEST脚本、无TEST命令、无最佳epoch或最佳seed选择。已有evaluation目录则停止，不自动重算。

## 3. 需要回传的文件

首轮先回传：
- RUN.json、resolved_protocol.json、TRAIN_identity.json、concept_order.json、STAGEA_INPUTS.json；
- STAGEA_TECHNICAL_PASS.json；失败时回传FAIL_stagea_*.json。

正式完成后还需：
- stagea/PROVENANCE.json、epoch_curves.csv、batch_receipts.csv；
- FINETUNE_INPUTS.json、TRAIN_ONLY_PREFLIGHT.json；
- TRAIN_L_attribute_members.csv、TRAIN_L_class_attributes.csv、TRAIN_only_class_pair_coverage.csv、TRAIN_only_class_coverage.csv；
- FINETUNE_TECHNICAL_PASS.json；
- B和D各自initialization_and_scope.json、training_audit.json、epoch_curves.csv、batch_receipts.csv、q_derivative_and_gradient_routes.json、auxiliary_gradient_magnitudes.json；
- ALL_TRAINING_COMPLETE.json、FINAL_VAL_COMPLETE.json；
- evaluation/RESULTS.md、VAL_metrics.csv、VAL_paired_D_minus_B.csv、VAL_paired_image_changes.csv、VAL_all_200_class_metrics.csv、VAL_all_112_ClassLevel_concept_metrics.csv、VAL_image_predictions.csv、VAL1197_duplicate_sensitivity.csv、VAL_manifest.csv、EVALUATION_AUDIT.json；
- source_snapshot/原始源码快照。
- 失败回传对应FAIL_*.json，不掩盖失败或填入模板数值。

权重和NPZ保留本地，可按需另交；不要把不存在的StageA1路径当作已训练文件。

## 4. 结果解释

新StageA1对照只看同StageA1下的D−B。原StageA0的四FT seeds与新StageA1的一次FT0分开报告；不按5条端点计算“5个独立初始化均值”。

该实验只补初始化稳健性，不解决缺失第三方强CBM结果。固定损失权重.1、free-norm Top-1目标，不使用Top-3/S或范数投影，不根据新VAL表现修方法，不重读历史TEST。类级概念指标不是图片级忠实性；原TRAIN/VAL重复和开发VAL限制继续披露。
