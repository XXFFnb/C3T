# C3T Top-3 跨初始化五模型集成：静态预审

日期：2026-11-14。范围仅限已有冻结端点及保存的VAL结果；没有运行程序、加载模型、推理、训练或访问TEST。本轮没有新模型、损失、校准、温度搜索或成员搜索。

## 1. 裁决与待执行项

**PASS_STATIC：可以准备固定的保存输出集成程序；数组级、哈希及全量配对检查须由用户执行。**

已找到全部15个端点的checkpoint身份记录，以及4份包含全200类logits的预测档。保存的是完整logits而非概率；按固定T=1作一次确定性softmax即可得到本轮所需概率，无须重新推理。禁止用top1 CSV、one-hot、平均logits或多数投票替代。

本助手没有打开NPZ执行数组检查，因而实际shape/finite/ID一致性不预填PASS。提供的预检遇到缺档、身份不符或无法配对即停止，不自动更换成员、填补预测、启动推理或训练。

## 2. 唯一冻结成员表

三组均固定相同五个坐标：`(StageA0,FT0/1/2/3)`和`(StageA1,FT0)`。组B为DINO-Adapter；组D为原Top-1；组M为历史Top-3。S、P1和普通BCE组不参与。

| 坐标 | B checkpoint | D checkpoint | M checkpoint |
|---|---|---|---|
| A0/FT0 | `dino_sscbe/runs/seed0/B/model_epoch20.pt` | `c3t/runs/seed0/D/model_epoch20.pt` | `multi_competitor_c3t/runs/stagea0_ft0123/finetune_seed0/M/model_epoch20.pt` |
| A0/FT1 | `bp1_finetune_seeds/runs/stagea0_ft123/finetune_seed1/B/model_epoch20.pt` | `c3t_finetune_seeds/runs/stagea0_ft123/finetune_seed1/D/model_epoch20.pt` | `multi_competitor_c3t/runs/stagea0_ft0123/finetune_seed1/M/model_epoch20.pt` |
| A0/FT2 | 同上述各目录的 `finetune_seed2/` | 同左对应D | 同左对应M |
| A0/FT3 | 同上述各目录的 `finetune_seed3/` | 同左对应D | 同左对应M |
| A1/FT0 | `c3t_stagea1/runs/stagea1_ft0/B/model_epoch20.pt` | `c3t_stagea1/runs/stagea1_ft0/D/model_epoch20.pt` | `c3t_stagea1_top3/runs/stagea1_ft0/M/model_epoch20.pt` |

完整15个路径和已记录SHA256在新程序中固定，并在用户预检时流式核对checkpoint字节；不进行torch.load。所有端点为epoch20、1500 updates。

只有**两个StageA初始化**。每组5个模型等权意味着StageA0总权重80%、StageA1为20%；不是五个独立StageA，也不是两个初始化各50%。该比例不再调整。

## 3. 保存预测与端点对应关系

| 档案 | 使用的数组键 | 来源证据 |
|---|---|---|
| `c3t_finetune_seeds/runs/stagea0_ft123/evaluation/VAL_predictions.npz` | `seed0_B_logits`…`seed3_B_logits`；相应D键 | `evaluate.py:198–215,280–285`；`checkpoint_identities.json`及`FINAL_VAL_COMPLETE.json` |
| `multi_competitor_c3t/runs/stagea0_ft0123/evaluation/predictions_and_geometry.npz` | `seed0_M_logits`…`seed3_M_logits` | `evaluate.py:221–253`；`checkpoint_identities.json`、`VAL_COMPLETE.json` |
| `c3t_stagea1/runs/stagea1_ft0/evaluation/VAL_predictions.npz` | `B_logits`、`D_logits` | `c3t_stagea1/evaluate.py:86–122`及报告恢复记录 |
| `c3t_stagea1_top3/runs/stagea1_ft0/evaluation/VAL_predictions.npz` | `M_logits` | `evaluate.py::execute`，严格加载和保存数组路径；`EVALUATION_AUDIT.json`、`FINAL_VAL_COMPLETE.json` |

每份档案均保存 `image_ids` 和 `labels`。程序只取这些字段及预指定的logits，不读取档案中的概念GT、几何/attention或其他数组。StageA0的D在Top-3档案内有重放，StageA1的D也在新Top-3档案重放；用这些冗余数组核对既有D，不根据其结果挑选来源。

已登记预测档SHA：A0 B/D为 `cfb850a315cd8c8486088f527cad886055a32b402377b36efa1966bfe2e66607`；A0 Top-3为 `7fd0880248b89fefeab5aad92aa673f84a1dd19195f3f421c0d392883bc28a8a`；A1 B/D为 `b09939b9471632586bf6ba7c5badcd55c32e00eea9872f8a7c42cd15d858d364`。

A1 Top-3预测NPZ在原评价完成标记中**没有单独登记采集时哈希**；其评价审计SHA为 `e2b14c1d39767b2326243a51f4849c3a9e2c60bbb2ea8c2ff782c27effb39375`，其中M权重SHA为 `fda90896a69c8052b7d0db8644aec2ec4e607fe94a1b9271004ea72d0e3714d1`。本轮核对当前数组、保存逐图预测/指标、D重放及来源后冻结当前文件指纹；不能把新指纹冒充采集时签名。

A1旧报告曾在写报告时遇到NameError，由已有预测恢复。`REPORT_RECOVERY.json:23–61,379–390`说明恢复期指纹及未重新推理的限制。保留该事实，不修改历史RUN或报告。

## 4. 可比性与源码核对

- **结构/资源相同**：均为冻结ResNet34池化512、官方DINOv2 ViT-B/14 CLS768、LN→768/512残差、冻结FC1000、112个64维Contexts、原生112×32 embedding、3584→200线性头。`dino_sscbe/method.py::make_student:244–288`；原生logit不能混入DINO probe输出或spatial prediction。
- **B的FT1–3不是P1**：虽然目录名来自B/P1配对运行，`c3t_finetune_seeds/evaluate.py::load_final:36–44,63–72`明确检查B的patch_config为None、local/query state为空，并严格恢复原B factory。不能只按目录名称认定。
- **严格加载/末轮**：A0的B/D/M身份文件记录strict_loaded、epoch20/1500；A1旧/新评价的load_final/load_student使用strict=True，核对StageA1源。所有权重的初始source分别为A0 SHA `84241643…` 或A1 SHA `c5328b6e…`，不会把FT seed1误作StageA1。
- **输入协议**：相同CenterCrop299确定性主视图、学生Normalize(.5,2)，DINO是同裁剪Resize224/ImageNet归一化。无翻转TTA、GT干预或新增强。三组同坐标的训练审计应有相同data_receipts、scope、曝光/更新与L600权限；运行期逐项核对。
- **类别顺序**：同TRAIN manifest、同0-based 200类与共享原生头源码。核对四份运行的TRAIN manifest、冻结来源hash、VAL image manifest；按唯一image_id显式连接并逐项比较真实类。若存在真实类别映射冲突停止，不根据预测自动重排类别列。
- **VAL身份**：1198张覆盖200类；已有MC image_manifest与A1 VAL_manifest提供路径和image SHA交叉核对。A0 B/D档案本身没有逐图image SHA，依赖其已登记采集审计和D跨档重放。本轮不重读图片或原始划分，不能声称重新hash了当前原图。

关键来源：A0 B/D的 `evaluation/audit.json:18–27,258行起`；MC的 `evaluation/audit.json`、`inference_and_geometry_audit.json`；A1的 `evaluation/EVALUATION_AUDIT.json`；A1 Top-3的 `EVALUATION_AUDIT.json:18–44,82–87`。四份resolved配置的 `original_B`及关键factory/分类/数据源码哈希应一致；实际验证由预检完成。

## 5. 唯一集成公式

对组g∈{B,D,M}、第m个冻结成员、图片i及类别c：

\[
P^{(g,m)}_{ic}=\frac{\exp(s^{(g,m)}_{ic}-\max_j s^{(g,m)}_{ij})}
{\sum_{j=0}^{199}\exp(s^{(g,m)}_{ij}-\max_l s^{(g,m)}_{il})},\quad T=1,
\]
\[
\bar P^{(g)}_{ic}=\frac15\sum_{m=1}^5P^{(g,m)}_{ic},\quad
\hat y^{(g)}_i=\arg\max_c\bar P^{(g)}_{ic}.
\]

float64用于离线softmax/累加的数值稳定性，输入保留原生fp32 logits。完全并列取最小类别ID。没有标签进入概率转换或平均，标签只用于身份检查和指标；不调整温度、置信度、权重或成员。

同一集成概率矩阵剔除事先登记的ID3310，得到1197敏感性；不重新拟合，不改变1/5权重，不因敏感性结果换主口径。Overall=正确比例，Macro-F1=200类F1均值，Balanced=200类recall均值，Worst同时披露。

## 6. 已有单模型事实；集成结果尚未计算

下表是保存CSV的Overall%，不是新运行结果，也不能从均值推导集成准确率：

| 坐标 | B | Top-1 D | Top-3 M |
|---|---:|---:|---:|
| A0/FT0 | 75.5426 | 77.8798 | 78.2972 |
| A0/FT1 | 75.7930 | 77.9633 | 78.2137 |
| A0/FT2 | 75.4591 | 76.3773 | 77.0451 |
| A0/FT3 | 76.0434 | 77.4624 | 78.2972 |
| A1/FT0 | 75.7930 | 77.7129 | 78.1302 |

原表：C3T FT四种子 `evaluation/metrics.csv`；MC `summary/VAL_metrics.csv`；A1原/Top-3各自 `evaluation/VAL_metrics.csv`。运行时还要从完整logits重算并与上述原始未舍入Overall/Macro-F1/Balanced/Worst核对，不能只比较四位小数。

三组集成的指标、纠错、逐类变化目前均 **NOT AVAILABLE（等待用户运行）**。不能预先声称提升。

## 7. 成本与结论边界

每组5个学生预测器，三组共15个不同冻结checkpoint。每个FT可训练参数记录8,287,497，**不是完整推理模型参数总数**。运行时输出每个权重文件字节量及组内合计，不能把序列化文件大小当显存或FLOPs。

本轮只离线读数组并计算softmax/均值，新增模型前向=0、GPU需求=0。真实部署的朴素学生前向预算是每图5路；相同官方DINO与图像内容可共享一次特征提取。完整集成延迟、显存和FLOPs没有实测，均标NOT MEASURED，不能宣称端到端正好5倍时延。

B/D历史评价有每模型采集时间；A1 M也记录时间。A0 Top-3采集审计未记录时延，标NOT AVAILABLE；不能拿训练seconds顶替推理时间，也不把不同诊断范围/批处理的历史时间相加当实测集成延迟。输出区分这些历史参考、本次离线整理时长和未测的真实集成推理成本。

集成相对单模型的变化归于固定多模型聚合；不能归因于C3T损失。M-ensemble与同5端点D/B-ensemble可作等模型数量的描述比较，但不证明概念机制或新算法。所有成员和VAL都曾被研发观察，不是新盲测。只有2个StageA，没有新的独立种子置信区间；不选最佳单成员、子组合、权重或校准。

## 8. 交付与用户执行

新增隔离目录 `c3t_top3_ensemble/`，提供纯NumPy保存输出程序，无torch、下载、训练或推理入口。预检核对15个权重/日志、配置及预测身份，固定文件指纹；评价命令必须绑定同一预检指纹，缺失或变化即停止。

```bash
cd /home/ubuntu/PycharmProjects/SSCBM-D-CGFS && .venv/bin/python -B -m c3t_top3_ensemble.run --stage preflight
```

```bash
cd /home/ubuntu/PycharmProjects/SSCBM-D-CGFS && .venv/bin/python -B -m c3t_top3_ensemble.run --stage evaluate
```

输出目录：`c3t_top3_ensemble/runs/fixed_5_members_val/`。结果包含三组集成、全部15个单模型、1197敏感性、200类/逐图预测、固定组间配对差值、成员/权重身份、成本与来源审计。未保存的历史时延/数组签名明确标缺失，不编造。

本报告及代码均仅人工静态审查，程序没有执行或自动检查。冻结模型、旧代码、历史结果和论文保持原样。

## 9. 实现对应与人工复核

| 新文件/函数 | 已人工核对的实现 |
|---|---|
| `c3t_top3_ensemble/registry.py::members` | 固定15个真实权重路径、已有SHA、A0/A1与FT种子、四份NPZ及数组键；不接受成员选择参数 |
| `run.py::metadata_and_identities, check_training` | 对应旧严格加载身份、训练审计及同坐标数据/双视图收据；核对同一native factory、配置、更新预算及L权限 |
| `run.py::saved_arrays` | 仅加载指定logits和image_ids/labels；按ID对齐并核对manifest、200类顺序和原指标；检查五个D跨档重放及A1逐图CSV |
| `run.py::probabilities, evaluate` | 每个成员独立float64稳定softmax，再对固定五成员概率作均值；没有平均logits或从标签计算权重的路径 |
| `run.py::metrics` | 对照 `concept_consistent_reweight/evaluation.py::task_metrics:14–32`：200类Macro-F1及recall均值，缺类即停止 |
| `run.py::preflight, verify_preflight` | 先冻结新源码/协议及所有实际输入指纹，评价前复核；完整/部分历史输出不覆盖 |
| `run.py::Inputs` | 输入文件白名单；模型权重仅按字节核对；无模型或原始数据加载接口；所有新结果写入隔离目录 |

实现为标准库与NumPy，明确导入了CSV/JSON/哈希/时间模块。没有shell、torch、训练、推理、下载、TEST、阈值拟合或超参数搜索入口。数据级认证尚未执行；这里的PASS_STATIC不能替代用户预检的PASS。
