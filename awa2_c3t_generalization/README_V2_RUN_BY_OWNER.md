# 已批准的 AwA2 v2：本机运行

更新：用户已完成全量`prepare_v2 verify`，数据PASS已核实，**无需重复扫描**。AwA2 StageA构造、权限CPU检查、TRAIN视觉KNN、GPU native零更新门和StageA100入口已实现，下一步见 [STAGEA_IMPLEMENTATION_REVIEW.md](STAGEA_IMPLEMENTATION_REVIEW.md)。以下数据准备命令保留作为重建说明。

定义见 [v2方法学审查](../AWa2_PROTOCOL_REVIEW_V2.md)。原 v1 保留失败状态。v2固定排除42组/84张跨类别完全重复的全部成员，保留磁盘原图；参与池37238张、50类、L150，原种子/模型/损失不变。

## 本次交付后的下一条命令

Codex 已用用户封存的哈希清单生成 `prepared/closedset_v2/` 的待复核计划。它没有 `MANIFEST_COMPLETE.json`，不能作为数据通过或训练入口。请由你本人完整复核一次原图：

```bash
cd /home/ubuntu/PycharmProjects/SSCBM-D-CGFS
CUDA_VISIBLE_DEVICES='' .venv/bin/python -B -m awa2_c3t_generalization.prepare_v2 verify
```

每500张输出进度。此步骤完整核验原37322张（含84张排除成员）、官方元数据、固定排除清单及已有视觉资源文件/源码哈希，重新比较计划。没有模型推理、GPU或下载，预计耗时与之前一次原图扫描相近。成功显示 `AWA2_V2_DATA_PREPARATION_PASS`，并创建数据复核 receipt；原生训练仍 NOT READY。

输出清单规模：TRAIN29773 / VAL3700 / TEST3765。唯一概念标签导出为 `TRAIN_L_concepts.csv`（150×85）；TRAIN-U概念目标为NaN。`EXCLUDED_IMAGES.csv` 绑定固定84张ID/类别/双哈希，文件不删除或移动。

## CPU 数学与轻量检查（可随时独立运行）

```bash
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python -B -m awa2_c3t_generalization.preflight_v2
```

覆盖批准内容继承、42组完整排除、篡改/漏项/新冲突 STOP、固定划分/L150、U权限、缓存计划不能打开TRAIN、原C3T公式与FP32/FP64梯度。只读封存记录和元数据，不重新扫描真实图像，不加载视觉权重；不能代替上面的 verify。

## 仅当需要新输出目录时

下列是重建计划的命令，不要覆盖本次已提供的目录：

```bash
CUDA_VISIBLE_DEVICES='' .venv/bin/python -B -m awa2_c3t_generalization.prepare_v2 plan --out awa2_c3t_generalization/prepared/closedset_v2_new && \
CUDA_VISIBLE_DEVICES='' .venv/bin/python -B -m awa2_c3t_generalization.prepare_v2 verify --out awa2_c3t_generalization/prepared/closedset_v2_new
```

或者 `prepare_v2 build --out <未存在的目录>` 一次完成全量复核和构建。计划和复核失败记录均保留，不自动删除、不自动恢复，不新增排除项。`plan` 本身无数据PASS；后续训练标签接口也会拒绝它。

## 准备材料 ZIP

```bash
CUDA_VISIBLE_DEVICES='' .venv/bin/python -B -m awa2_c3t_generalization.pack_v2 --out awa2_c3t_generalization/deliveries/AWA2_V2_PREPARATION_OWNER.zip
```

包内包含独立v2定义、授权、固定名单、封存诊断、计划、原v1失败证据及源码；不含原图、checkpoint或实验性能。如果已完成 verify，会附上真实数据复核 receipt；否则明确标记未包含。可用 `--cpu-report <当前源码对应的CPU_REPORT.json>` 附检查报告。ZIP不是正式实验结果包。

## 后续正式实验

StageA100：46,500次更新。各FT20：9,320次更新，四组四种子共149,120次；耗时和显存等待用户原生测速，当前没有实测。

StageA及其TRAIN视觉KNN/GPU native门已有独立入口，等待用户执行真实GPU预检和正式训练。DINO视图缓存/接入、FT GPU native门、四种子B/C/D/M训练及固定VAL评价仍待实现及审查，没有给出指向不存在模块的命令。不得根据后续表现改协议，不读TEST结果；Codex不执行任何GPU训练或推理。
