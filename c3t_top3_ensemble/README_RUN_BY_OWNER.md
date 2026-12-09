# 固定五成员VAL集成：由用户运行

本目录是保存输出的离线集成程序。助手只进行了源码阅读、文件编辑和人工静态审查，没有运行本程序、任何检查或实验。审查报告：项目根目录 `C3T_TOP3_ENSEMBLE_PREFLIGHT.md`。

## 固定设计

- B：DINO-Adapter；D：原始Top-1 C3T；M：历史Top-3 C3T。
- 每组均使用StageA0/FT0、FT1、FT2、FT3及StageA1/FT0，共5个epoch20冻结成员。路径、原有SHA256和预测数组键固定在 `registry.py`。
- T=1，每个成员先对200类logits做softmax，再作1/5等权平均。**不是平均logits**。float64仅用于离线数值计算；不校准，不搜索。
- 所有15个单模型及三组集成均报告。没有成员选择、权重、温度、子组合或随机seed选项。
- 主口径VAL1198；同时固定剔除已登记重复图片ID3310，报告VAL1197；两种口径都保留200类。
- 只有两个StageA初始化，等成员权重意味着StageA0总权重80%、StageA1为20%。不能描述为五个独立StageA。

## 依赖及输入

使用项目现有Python3.11环境和NumPy。无新增安装要求；本程序不导入torch、项目模型或数据加载器，不加载checkpoint张量，不读取原始图片、概念GT、VAL原始pickle或TEST。对权重文件只进行字节流SHA256核验。

已找到覆盖15个端点的四个完整logits档，故本轮不需要GPU或重新推理：

1. `c3t_finetune_seeds/runs/stagea0_ft123/evaluation/VAL_predictions.npz`：四个B、四个D。
2. `multi_competitor_c3t/runs/stagea0_ft0123/evaluation/predictions_and_geometry.npz`：四个M，以及D重放核验。
3. `c3t_stagea1/runs/stagea1_ft0/evaluation/VAL_predictions.npz`：StageA1的B、D。
4. `c3t_stagea1_top3/runs/stagea1_ft0/evaluation/VAL_predictions.npz`：StageA1的M，以及D重放核验。

还需保留15个末轮checkpoint、两份StageA初始化checkpoint及脚本明确列出的训练/评价审计、manifest、resolved配置和RUN。程序不重新执行已有代码。请勿删除这些源文件或改变新脚本；预检之后文件指纹必须保持一致。

重要来源限制：StageA1 Top-3 NPZ没有独立登记的采集时哈希，本轮通过已冻结评价审计、当前权重、逐图CSV、原始指标和D重放交叉核对，并登记当前指纹。**当前指纹不是采集时签名**。StageA1旧B/D报告的恢复期指纹也按原限制保留。

## 1. 预检

在本机执行：

```bash
cd /home/ubuntu/PycharmProjects/SSCBM-D-CGFS && .venv/bin/python -B -m c3t_top3_ensemble.run --stage preflight
```

预检读取已有文件，核对15个checkpoint哈希、历史严格加载记录、初始化、相同坐标的训练样本/视图收据、冻结范围、预算、L600权限、官方CLS缓存身份、共享模型源码身份、全200类logits及VAL逐图身份。只按唯一image_id连接，逐项比较真实类；不通过预测猜测或重排类别列。

预检从logits重算15个单模型指标，与历史未舍入指标严格核对，用于来源认证；**不计算或选择任何集成组合**。成功打印 `FIXED_15_ENDPOINTS_PREFLIGHT_PASS`，保存 `PREFLIGHT_COMPLETE.json`。首次运行需顺序读取权重字节，实际耗时由本机存储决定；不提供虚构秒数。

## 2. 固定集成及结果导出

仅在预检PASS后执行：

```bash
cd /home/ubuntu/PycharmProjects/SSCBM-D-CGFS && .venv/bin/python -B -m c3t_top3_ensemble.run --stage evaluate
```

评价再次核对预检绑定的源文件。所有模型前向和优化更新数均为0。成功打印 `FIXED_VAL_ENSEMBLE_COMPLETE`。不需要 `--device`，也没有训练入口。

输出目录：

```text
/home/ubuntu/PycharmProjects/SSCBM-D-CGFS/c3t_top3_ensemble/runs/fixed_5_members_val/
```

关键文件：

| 文件 | 内容 |
|---|---|
| `PREFLIGHT_AUDIT.json` | 单模型指标重放、预测对齐、D重放和来源限制 |
| `PREFLIGHT_COMPLETE.json` | 唯一配置、15成员与输入指纹；下一步必需 |
| `MEMBERS.json` | 权重、初始化坐标、来源与历史严格加载身份 |
| `single_model_costs.csv` | 15个模型数量、权重字节、已有采集时间及未测成本 |
| `results/ENSEMBLE_SUMMARY.md` | 三组集成的1198/1197核心结果表 |
| `results/ensemble_metrics.csv` | 三组集成精确指标，全部以0–1比例保存 |
| `results/all_single_and_ensemble_metrics.csv` | 全15单模型及三组集成，两个口径 |
| `results/all_200_class_metrics.csv` | 所有结果的200类accuracy、precision、recall、F1 |
| `results/image_predictions.csv` | 1198张全模型预测及1197包含标记 |
| `results/paired_deltas.csv` | M-D、M-B、D-B及集成相对每个固定成员的差值、纠错和恶化 |
| `results/paired_image_changes.csv` | 三组集成间逐图配对变化，两个口径 |
| `results/ensemble_probabilities.npz` | 三组1198×200概率、image_ids、labels和0-based class_ids |
| `results/INFERENCE_COST_AUDIT.json` | 五模型成本口径、共享DINO资源及本次离线整理耗时 |
| `results/EVALUATION_AUDIT.json` | 配置、来源、输入身份、对齐和限制 |
| `COMPLETE.json` | 完成标记及全部结果文件哈希 |

结果CSV的Overall、Macro_F1、Balanced、Worst是0–1比例；`*_delta_pp`是绝对百分点。Markdown表显示百分数。Macro-F1是200类F1均值，Balanced是200类recall均值，与原评价函数一致。

## 成本及解释

每组需五个冻结学生预测器。真实部署可共享同图像的官方DINO编码，但仍需五路学生；这里直接复用保存logits，新增推理为0。历史采集时间来自不同诊断范围，且使用缓存CLS，不能相加当作实测端到端集成延迟。A0 Top-3历史推理时间缺失，标NOT AVAILABLE。真实集成延迟、显存、FLOPs均NOT MEASURED。历史8,287,497是每学生FT可训练参数数，不是完整推理参数总数；checkpoint字节量也不是显存。

集成提升只能解释为固定多模型聚合效果，不能归因于C3T损失，也不是新的盲测或五个独立全流程重复。保留VAL曾用于研发及原TRAIN/VAL重复内容的限制。不访问TEST，不以此次结果重新选择成员、权重或温度。

## 停止与记录保留

缺文件、哈希变化、数据/类别错配、单模型指标不复现或D重放失败均立即STOP。不会用top1、one-hot、其他权重或新推理补齐。失败写入本目录新输出下的 `failures/failure_*.json`；旧实验文件不写入。

完成记录可在相同输入下复用。若输出不完整，程序保留并停止，不自动覆盖；回传失败记录定位问题，不删除历史审计或重登记已有结果来绕过检查。

请回传整个新输出目录中的JSON/CSV/Markdown及概率NPZ即可；无需再次交付15个checkpoint、DINO特征或原始图片。
