# C3T Seed0最终固定模型复核

仅准备本轮两项实验：固定C3T TEST复核、VAL Context d范数匹配。没有训练入口、优化器、超参数搜索、模型替换或新增损失。

## 2026-11-11：VAL身份清单权限修复

用户终端已显示TEST预测与报告完整完成，**不重跑TEST，不覆盖其结果**。VAL在读取StageA图片身份JSON时被权限检查拦截，尚未进入VAL推理。原失败目录及其开始标记、源码快照全部保留。

修复仅授权 `clean_baseline/runs/stagea_seed0_numeric_repair/knn_sources.json` 这一份只读身份清单，并按原StageA交付清单中的SHA256核验：`ca0bc4d4c7202424c36ec78f8f425e3970a6695c2214a3fbf2b9b93f3ad02d53`。只沿用其 `input_sha256` 图片身份映射，不读取KNN数组或概念监督数据。模型、数据、eps、匹配公式、分类头和TEST均不改变。

**当前仅需由本人执行这一行，写入新的VAL目录：**

```bash
cd /home/ubuntu/PycharmProjects/SSCBM-D-CGFS && .venv/bin/python -B -m c3t_final_audit.norm_match --device cuda:0 --run-tag guardfix1
```

新报告位置：`/home/ubuntu/PycharmProjects/SSCBM-D-CGFS/c3t_final_audit/runs/seed0/val_norm_match_guardfix1/report/VAL_NORM_MATCH_SUMMARY.md`。

`--run-tag`只允许用于VAL输出目录；它不参与任何随机数、模型、缩放或数据选择。不得删除旧 `val_norm_match/NORM_MATCH_STARTED.json` 来绕过原现场保护。

**助手没有执行任何程序、哈希检查、推理或训练，也没有读取TEST图片、标签或逐图预测容器。静态审查见 [STATIC_REVIEW.md](STATIC_REVIEW.md)；实际配对与数值检查须由本人执行。**

## 固定模型

- B：`dino_sscbe/runs/seed0/B/model_epoch20.pt`。
  SHA256：`39600ff064b927fce36dfdbac6cdbd7327794b8c584d8d31c50a072fa2062eb7`。
- C3T D：`c3t/runs/seed0/D/model_epoch20.pt`。
  SHA256：`c5bb2f07f7671db8d0e3be875a19f7ff9b2efa05b6ff22b4cec52ad335e535b7`。
- 同一clean StageA Seed0；两个权重均为固定微调Seed0 epoch20、1500更新的既有端点。全部权重及BN冻结。
- 直接复用原B架构和 `c3t.evaluate.load_final` 的严格加载，不使用F0/C/P1/P2作为新候选。
- 原生路径：ResNet pool512 + DINO CLS768→适配器512 → 原冻结FC1000 →112组正负contexts/native概率 →112×32 embedding →3584维原c2y→200类。
- C3T既有训练配置、0.1损失权重及全部历史文件不修改。

依赖沿用项目已有 `.venv`。TEST须存在此前认证的官方DINOv2本地源码与权重；禁止下载、替换或随机初始化。后端要求与原B认证环境一致；实际环境不一致会停止。VAL诊断直接使用原认证CLS缓存，不加载DINO、不重新提取特征。

## 用户本人运行命令

每条均为完整单行命令。建议按以下顺序执行；两项配置已同时冻结，不能根据第一项结果修改第二项。

1. TEST元数据准备：只读取代码、checkpoint哈希、既有审计与汇总；不打开TEST pickle、图片、官方全量注册表或逐图预测容器，不加载模型、不调用CUDA。实际5794行配对仍待执行阶段：

```bash
cd /home/ubuntu/PycharmProjects/SSCBM-D-CGFS && .venv/bin/python -B -m c3t_final_audit.evaluate_test --preflight
```

2. 原始TEST执行命令如下。本轮已经由用户完整执行，现保留作记录，**无需再次执行**：

```bash
cd /home/ubuntu/PycharmProjects/SSCBM-D-CGFS && .venv/bin/python -B -m c3t_final_audit.evaluate_test --execute-once --device cuda:0
```

程序先在合法TRAIN前64张上核对旧预处理/官方CLS，不训练、不读取TRAIN概念GT。随后写入新的 `TEST_ACCESS_STARTED.json`，才读取当前TEST及原B逐图预测；要求完全相同的5794个ID、原始顺序、标签、概念GT和图片字节清单。B冻结回放要求全部原任务top1和概念二值预测一致，且p/logits满足原有浮点容差。比较基准仍是原保存B，不用新回放值替换基准。

**不一致时停止，不取交集、不重排、不补接、不替换数据或权重。** 本项目已经访问过TEST，本次只能称“冻结模型的TEST复核”，不能称全新盲测。

3. 独立执行VAL1198范数匹配，完成后自动导出报告；入口拒绝TEST pickle、TEST图片和历史/本轮TEST预测：

```bash
cd /home/ubuntu/PycharmProjects/SSCBM-D-CGFS && .venv/bin/python -B -m c3t_final_audit.norm_match --device cuda:0 --run-tag guardfix1
```

仅使用VAL图片、原认证VAL CLS缓存以及TRAIN划分身份元数据作重复内容审计；不打开TRAIN图片、TRAIN pickle或TRAIN概念目标。B/D的原始VAL预测必须重现已有Seed0记录。四个条件为：

- `B_NATIVE`、`D_NATIVE`：未经干预的既有模型。
- `D_DNORM_TO_B`：任务二A，将D的每图每概念d范数匹配到B；保留D的m、p、方向和头。
- `B_DNORM_TO_D`：任务二B，反向匹配；保留B的m、p、方向和头。

`d=(e_positive-e_negative)/2`，不是此前报告的完整正负Context差。固定eps=1e-12，无可调缩放参数。原d为0时保留0并记录不可匹配；目标为0则置0；非零近零源仍按固定公式处理，报告epsilon衰减，不补方向、不排除样本。

只在最后把重构native embedding转换回原float32分类头输入。原始native logits、m/d公式、保持m与方向、零范数及原预测一致性均有运行时检查。真实类与竞争类margin使用**原始B最高非真实类**作为固定r，同一图片四组共用；每组仍使用自身原冻结分类头。margin仅作事后报告，不影响缩放。

## 结果整理命令

两个执行脚本会自动调用整理函数。如果预测已保存而CSV/Markdown导出失败，可单独导出，不重新加载模型或读取原始数据：

```bash
cd /home/ubuntu/PycharmProjects/SSCBM-D-CGFS && .venv/bin/python -B -m c3t_final_audit.report --task test
```

```bash
cd /home/ubuntu/PycharmProjects/SSCBM-D-CGFS && .venv/bin/python -B -m c3t_final_audit.report --task norm --run-tag guardfix1
```

也可用相应推理入口的 `--export-only`，VAL必须同时带相同的 `--run-tag guardfix1`。若上次只生成部分报告目录、尚无REPORT_COMPLETE，可加 `--report-tag report_repair` 保存同一组预测的修复导出。标签仅控制导出目录，不能改变模型或结果。成功完成的结果会验证并复用；已有开始标记的未完成推理不会自动重跑。此次新目录仅用于已确认的I/O缺陷修复，不得按性能重复挑选结果。

## 输出位置与回传清单

所有新结果根目录：

`/home/ubuntu/PycharmProjects/SSCBM-D-CGFS/c3t_final_audit/runs/seed0/`

TEST：`test_review/`。主要回传：

- `report/TEST_REVIEW_SUMMARY.md`。
- `report/TEST_metrics.csv`、`TEST_paired_deltas.csv`、`TEST_paired_image_changes.csv`。
- `report/TEST_all_200_class_metrics.csv`、`TEST_all_200_class_deltas.csv`（含逐类F1）。
- `report/TEST_class_level_112_concept_metrics.csv`、`TEST_interpretation.json`、`report_audit.json`。
- 根目录 `PAIRING_AUDIT.json`、`B_native_replay_audit.json`、`split_and_duplicate_audit.json`。
- 根目录 `FROZEN_PROTOCOL.json`、`checkpoint_and_model_audit.json`、`environment.json`、`access_audit.json`、`PREDICTIONS_COMPLETE.json`、`REPORT_COMPLETE.json`。

VAL本次修复运行：`val_norm_match_guardfix1/`；原 `val_norm_match/` 仅保留中断现场。主要回传：

- `report/VAL_NORM_MATCH_SUMMARY.md`。
- `report/VAL_metrics.csv`、`VAL_paired_deltas.csv`、`VAL_paired_image_changes.csv`。
- `report/VAL_context_norm_statistics.csv`、`VAL_all_112_concept_norm_statistics.csv`。
- `report/VAL_matching_zero_eps_statistics.csv`、`VAL_zero_or_near_zero_slots.csv`。
- `report/VAL_fixed_rival_margin_summary.csv`、`VAL_fixed_rival_margin_per_image.csv`。
- 根目录 `native_formula_reconstruction_audit.csv`、`norm_match_audit.json`、`split_and_duplicate_audit.json`。
- 根目录 `FROZEN_PROTOCOL.json`、`checkpoint_and_model_audit.json`、`environment.json`及两个完成标记。
- 其余逐图、全部200类、概念代理指标也在report中保存。

本机保留两项的 `*_predictions.npz` 和manifest，以及VAL的 `VAL_context_norm_blocks.npz`、`VAL_matching_blocks.npz`，供独立复核。无需回传模型权重、图片、DINO权重或特征缓存。

TEST指标中的概念准确率针对类级代理属性，仅用于最后报告，不参与推理。VAL范数匹配是训练后敏感性分析，不能单独证明因果贡献，也不能替代训练期公平范数控制；任何结果都不能用于修改已冻结算法或继续在TEST上选择模型。
