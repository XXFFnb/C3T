# 冻结B的Context极性审计：所有者运行说明

本次交付整个目录：

```text
/home/ubuntu/PycharmProjects/SSCBM-D-CGFS/b_context_polarity/
```

共5个文件：`audit.py`、`polarity.py`、`protocol.json`、`REPORT_TEMPLATE.md`、本说明。只新增此目录，不修改或删除此前任何源码、权重、配置或结果。

助手仅阅读、编辑和人工静态核对；没有执行shell、Python、自动检查、模型加载、推理或训练。以下命令全部由所有者执行。本轮尚无运行结果。

## 完整单行命令

```bash
cd /home/ubuntu/PycharmProjects/SSCBM-D-CGFS && .venv/bin/python -B -m b_context_polarity.audit --device cuda:0
```

默认结果目录：

```text
/home/ubuntu/PycharmProjects/SSCBM-D-CGFS/b_context_polarity/runs/seed0_val/
```

主报告为`CONTEXT_POLARITY_REPORT.md`，完成标记为`COMPLETE.json`。已有输出目录会停止，不覆盖或恢复。仅在修复执行/导出错误后，可增加`--run-tag export_repair1`写入新目录；不改变任何模型或阈值。

## 必需的既有资产与计算成本

直接复用`b_mechanism_decomposition.audit`中的只读保护、VAL身份认证、原DINO CLS缓存读取、strict B权重加载和R原生Context提取。请保留该目录及其依赖。

- 既有B Seed0 epoch20：`dino_sscbe/runs/seed0/B/model_epoch20.pt`，SHA256固定为`39600ff064b927fce36dfdbac6cdbd7327794b8c584d8d31c50a072fa2062eb7`。
- 原B官方冻结DINO VAL CLS缓存、原VAL1198图片与划分、原B评价记录及原SSCBM代码。
- 原C0 checkpoint仅被既有B模型工厂用于创建并认证原布局；450个core张量和4个adapter张量均在推理前strict替换为B权重。不会评价C0或F0。
- 旧完整审计：`b_mechanism_decomposition/runs/seed0_val/`中的`COMPLETE.json`、`audit.json`、`source_sha256.json`、`predictions.npz`、`fixed_rival_concept_contributions.npz`、`native_path_and_freeze_audit.json`、`full_B_replay.json`。只读核验协议列出的必需资产SHA，不改写旧结果。
- TRAIN manifest仅用于既有类别身份与重复内容核对，不读取TRAIN pickle、TRAIN图片或TRAIN概念GT。VAL概念属性由原加载器验证其类级定义，但不用于四项或饱和分层。

旧缓存没有原始正负Contexts，无法从其任务logits和概率无损恢复m/d。本轮由所有者对同一冻结B、同一VAL重新前向提取Contexts，R复用同一图像的ResNet池化特征并真正绕过适配器；不通过概率除法恢复Contexts，不重新提取DINO，不创建optimizer，更新次数为0。确切耗时和显存只在所有者运行后记录，本次不虚构成本数值。

## 人工静态核对

1. `polarity.py::decompose`直接从e_positive/e_negative计算m、d，四项严格为delta_m、(2pR-1)delta_d、2delta_p*dR、2delta_p*delta_d。只除以固定2，不除以p或1-p。
2. 先核对float64四项与中心化表示差的逐元素恒等式，再与实际原生FP32 zF-zR核对；前者容差1e-10，原生浮点容差在协议固定，不依据结果调整。
3. 同一个冻结线性c2y的W[y,k]-W[r,k]对每个概念块点积；四项margin和既与float64代数值核对，也与原生F-R四个logit差核对。bias在路径差中抵消，不对四项重复加bias。
4. r固定为此前`fixed_A_rival`，并要求仍是本次R最强非真实类。R/F逐图预测、概率、logits与旧结果重放；新四项映射回旧Contexts基准项、概率基准项、交互及对称份额后再次核对。
5. 同一个B、原512维早期残差/冻结FC/112×32原生embedding/3584→200分类头不变。所有模型eval、torch.no_grad，全参数无梯度，前后完整state及BN buffer bitwise核对。
6. 原路径依据：`dino_sscbe/method.py::FusionStudent.forward`，261–282行；`models/sscbm.py::compute_concept_embedding`，184–204行；`predict_task_from_concept_embedding`，206–214行。R复用`b_mechanism_decomposition/audit.py::R_parts`，234–244行，绕过适配器而非给DINO输入零向量。
7. 饱和阈值固定epsilon=0.05，R/F分别统计，分母是组内图片数×112；同时查看低/中/高九种转移。未设置可搜索阈值参数。
8. 报告全体、R错误、F纠错、F新增错误四个组的有符号均值、逐图绝对值、槽绝对值和，避免将抵消误认为“没有活动”。空组与恒定变量不生成假均值/相关系数。
9. m仅是同一概念正负分支的中点，并非跨112个概念的固定共享向量。所有分量都是固定模型代数效应，较大中点贡献不自动构成信息泄漏证据。

以上是人工源码核对结论，不是已经执行的测试通过记录。运行时才生成真实哈希、数值容差检查、饱和统计、梯度缺失及冻结状态记录。

## 输出与回传

请回传新结果目录中的以下文件，不需要附checkpoint、图片、原DINO缓存或完整Contexts：

- `CONTEXT_POLARITY_REPORT.md`、`COMPLETE.json`、`audit.json`、`algebra_and_native_path_checks.json`；
- `resolved_protocol.json`、`source_sha256.json`、`source_snapshot/`、`input_sha256.json`、`prior_result_identity.json`；
- `data_and_proxy_audit.json`、`frozen_DINO_cache_audit.json`；
- `metrics_RF.csv`、`term_group_summary.csv`、`polarity_by_image.csv`、`term_by_concept.csv`、`term_by_class.csv`；
- `saturation_summary.csv`、`saturation_stratified_contributions.csv`、`saturation_contribution_correlations.csv`；
- `polarity_predictions_and_contributions.npz`、`confusion_matrices_RF.npz`；
- `VAL1197_term_sensitivity.csv`、`VAL1197_saturation_sensitivity.csv`；
- 若失败：`STOPPED.json`；没有COMPLETE时不解释部分结果。

`polarity_dependent_total`是后三项的派生子和，不是第五个相加项。当前四项围绕R展开，和旧对称分解的关系写在报告模板中。共享/差异分量的相关性、饱和分层及绝对量均不能作为独立因果归因，也不用于启动新训练或重开TEST。

## 所有者可选结果打包命令

仅在COMPLETE生成后由所有者执行，排除运行缓存：

```bash
cd /home/ubuntu/PycharmProjects/SSCBM-D-CGFS && zip -r -9 b_context_polarity/B_CONTEXT_POLARITY_SEED0_VAL_RESULTS.zip b_context_polarity/runs/seed0_val -x '*/.cache/*'
```

助手未执行打包命令，当前交付的是5个源码/配置/模板文件。
