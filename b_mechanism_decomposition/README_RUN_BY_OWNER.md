# 冻结DINO-Adapter B的原生概念机制分解

本目录只提供一个固定模型的VAL离线机制审计。助手只做源码阅读、编写与人工核对，**没有执行任何shell/Python、数据统计、自动检查、模型加载、推理或训练**。新脚本未经运行测试；所有实际检查和数值结果由所有者执行以下命令后产生。

## 文件和位置

代码交付目录：

```text
/home/ubuntu/PycharmProjects/SSCBM-D-CGFS/b_mechanism_decomposition/
```

- `audit.py`：冻结权重、认证数据/缓存、四组原生前向、末轮B历史重放、输出整理。
- `decomposition.py`：对称分解、固定竞争类逐概念margin分解及类属性代理分析。
- `protocol.json`：固定模型身份、数据/缓存/SHA、四条件定义与分解规则。
- `REPORT_TEMPLATE.md`：未执行时的输出报告模板；不包含本轮测量结果。
- 本说明。

只依赖原B已有实现与原虚拟环境，不依赖已停止的CAVR代码。原B、F0、C0及历史模型/数据/结果均不改写。

## 所有者执行的完整单行命令

```bash
cd /home/ubuntu/PycharmProjects/SSCBM-D-CGFS && .venv/bin/python -B -m b_mechanism_decomposition.audit --device cuda:0
```

使用项目原PyTorch、torchvision、NumPy、Pillow及SSCBM依赖。不安装新库，不下载教师，不创建optimizer。batch固定64，沿用B的FP32推理与原CenterCrop299。设备/backend必须与原B评价记录匹配，不静默切换CPU或其他精度。

默认输出：

```text
/home/ubuntu/PycharmProjects/SSCBM-D-CGFS/b_mechanism_decomposition/runs/seed0_val/
```

查看其中`MECHANISM_REPORT.md`和`COMPLETE.json`。输出目录已存在会停止，避免覆盖；仅在失败修复后，可给同一命令增加输出命名参数`--run-tag export_repair1`，不改变模型、样本、分解规则或超参数。失败只解释`STOPPED.json`，不把部分结果当成有效实验。

## 固定资产与严格加载

已有B权重：

```text
dino_sscbe/runs/seed0/B/model_epoch20.pt
SHA256 = 39600ff064b927fce36dfdbac6cdbd7327794b8c584d8d31c50a072fa2062eb7
```

直接复用原`dino_sscbe.method.make_student(..., "B", ...)`工厂。工厂依赖原C0文件构建并认证原布局，随后**全部450个core张量及4个adapter张量均strict=True替换为B权重**，在任何前向之前全模型eval并requires_grad=False。不对C0或F0进行评价，也不混合它们的权重。

还需保留：

- `dino_sscbe/runs/seed0/B/training_audit.json`、`RUN.json`。
- `dino_sscbe/runs/seed0/evaluation/VAL_DINO_features.npz`、对应`VAL_DINO_cache_audit.json`、`VAL_predictions.npz`、`metrics.csv`、`evaluation_audit.json`。
- 原B协议和依赖源码、原C0 epoch100 checkpoint及原VAL数据/图片。
- `dino_sscbe/runs/seed0/TRAIN_manifest.csv`仅用于核对类别身份与已知重复内容；**不读取TRAIN pickle、TRAIN图像或TRAIN概念GT**。
- 原`knn_sources.json`仅核对VAL图片字节身份，不进行KNN或使用其邻居概念。

复用已认证、匹配同一CenterCrop299图像内容的冻结官方DINO CLS768 VAL缓存；不生成Patch、教师logits或新缓存。任何关键资产缺失、SHA不符、模型维度不符、历史B重放失败都会停止。协议内SHA来自既有记录，本次助手未重新计算；所有者运行时才实际重算并写入结果。

## 人工静态核对依据

- 原B融合路径：`dino_sscbe/method.py::FusionStudent.forward`，261–282行。ResNet pool512加原DINO残差，经原冻结FC512→1000、原112组context/probability模块、112×32原生embedding、同一个3584→200 c2y。新脚本不改该实现。
- 原SSCBM组合和任务头：`models/sscbm.py::compute_concept_embedding`，184–204行；`predict_task_from_concept_embedding`，206–214行。四组全部直接调用这两个原方法。
- 原SSCBM native p/context来源：`models/sscbm.py::_forward`，253–270行；概念embedding/task依赖为290–307行。新脚本不调用空间预测代替native p，也不传GT/intervention。
- 原数据推理变换：`concept_consistent_reweight/data.py::EvalImages`和`eval_transform`。新脚本继续使用`EvalImages`，同一图片的所有分支共享一次实际输入。
- `audit.py::R_parts`在同一个B core内直接将hR送入原FC后计算pR和正负contexts，**真正关闭残差**。给adapter输入零向量不等于关闭它，因为已训练Linear/LayerNorm可能有偏置。
- `audit.py::infer_four`仅使用torch.no_grad()；D逐批重放原B forward；A首批与B core的无适配器native_forward核对；所有条件用同一个被冻结的c2y。前后完整state bitwise核对；BN保持eval。
- `decomposition.py::symmetric`核对Phi_p+Phi_context=D-A；`fixed_rival_concept_terms`用固定A竞争类，核对解析逐概念margin与四组原生logits。源码内的运行时断言尚未执行，不能写成已通过实验。
- R不是F0，四组是同一个B模型内的条件A/B/C/D，其中条件D才是原始完整B。没有新训练臂和损失。

数学人工核对：四条件采用双线性原生概念公式，交互等于`(pF-pR)*[(eF+-eR+)-(eF--eR-)]`。对称份额各包含一半交互。线性logit与固定类别margin有直接计算分解；argmax准确率/Macro-F1的对应量仅为描述性指标对比。交叉p/context不一定对应模型自然产生的联合表示，不能当成独立语义因果效应。

## 输出及回传清单

请回传整个`runs/seed0_val/`中的以下文件；无需附大模型权重、原图、原DINO缓存或原始contexts：

- 主报告与完成/审计：`MECHANISM_REPORT.md`、`COMPLETE.json`、`audit.json`、`native_path_and_freeze_audit.json`、`full_B_replay.json`、`data_and_proxy_audit.json`、`frozen_DINO_cache_audit.json`、`interpretation_limits.json`。
- 协议/身份：`resolved_protocol.json`、`source_sha256.json`、`input_sha256.json`、`source_snapshot/`。
- 四组任务：`metrics.csv`、`image_predictions.csv`、`all_200_class_metrics.csv`、`paired_changes.csv`、`paired_image_changes.csv`、`predictions.npz`、`confusion_matrices.npz`。
- 对称分解：`metric_symmetric_contrasts.csv`、`fixed_rival_margin_by_image.csv`、`fixed_rival_margin_summary.csv`、`fixed_rival_margin_by_class.csv`、`fixed_rival_margin_by_concept.csv`、`fixed_rival_concept_contributions.npz`。
- 概念代理：`proxy_concept_summary.csv`、`proxy_concept_by_image.csv`、`proxy_concept_by_concept.csv`、`proxy_concept_by_class.csv`、`proxy_concept_by_task_change.csv`。
- 重复敏感性：`VAL1197_duplicate_sensitivity.csv`；1198张仍是主分析。
- 失败时：`STOPPED.json`，不得据不完整数值作机制结论。

脚本不自动输出“哪条路径是真实因果主因”的判断。先比较固定margin的两条对称分量及交互大小，再结合逐图纠错/新增错误和代理概念变化。不得将交互再次加到两个对称份额上，不以本审计结果调参或重开TEST。

## 所有者可选的结果打包命令

只在出现`COMPLETE.json`后，由所有者执行：

```bash
cd /home/ubuntu/PycharmProjects/SSCBM-D-CGFS && zip -r -9 b_mechanism_decomposition/B_NATIVE_MECHANISM_SEED0_VAL_RESULTS.zip b_mechanism_decomposition/runs/seed0_val -x '*/.cache/*'
```

助手没有执行此打包命令，也没有提前创建结果压缩包。
