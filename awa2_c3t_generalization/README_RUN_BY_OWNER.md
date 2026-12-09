# AwA2 准备版本：本机命令

**当前采用用户批准的独立 v2，且全量原图复核已通过，入口见 [README_V2_RUN_BY_OWNER.md](README_V2_RUN_BY_OWNER.md)。** v2排除固定84张冲突成员并保留原图。下面的v1命令与失败说明保留作历史记录，原v1仍未通过。

最新状态：用户已完成v2全量数据复核，无需再扫描。StageA初始化/权限/KNN/native门及固定100epoch训练代码、CPU检查已交付，接下来执行 [StageA用户命令](STAGEA_IMPLEMENTATION_REVIEW.md)。DINO与四种子FT/评价入口仍待实现。

请先读 [方法学审查](../AWa2_PROTOCOL_REVIEW.md) 和 [缺失项](MISSING_ITEMS.md)。

当前按“缺少初始化组件时先交付审查、准备脚本和缺失项”的要求交付。**没有正式训练/推理入口**，不修改或调用旧 CUB 实验启动器。CPU 合成 PASS 不等于真实 StageA/特征/GPU 技术 PASS。

当前真实数据已触发跨类别完全重复 STOP（`antelope_10261.jpg` / `deer_10282.jpg`）。请先读 [停止原因及全量诊断命令](DUPLICATE_STOP_REVIEW.md)。保留失败目录，先运行 `CUDA_VISIBLE_DEVICES='' .venv/bin/python -B -m awa2_c3t_generalization.diagnose scan` 收集全部冲突；诊断不会解除 STOP，不要反复运行原 `build` 或删除失败记录。

## 1. 元数据检查与固定 manifest

下面使用项目现有 `.venv`。第一条只读取元数据并枚举文件名，不解码原图，不使用 GPU：

```bash
cd /home/ubuntu/PycharmProjects/SSCBM-D-CGFS
CUDA_VISIBLE_DEVICES='' .venv/bin/python -B -m awa2_c3t_generalization.prepare metadata
```

下面两条由你本人执行：CPU 完整读取 37,322 张原图以做字节/RGB 哈希、可解码性和重复检查，并核验已有视觉资源的文件/源码哈希。没有模型、下载或推理。可能耗时较长；每 500 张打印进度。第一次成功之后输出不可覆盖；第二条重新完整核验，不重划、不写新划分。

```bash
CUDA_VISIBLE_DEVICES='' .venv/bin/python -B -m awa2_c3t_generalization.prepare build --out awa2_c3t_generalization/prepared/closedset_v1 && \
CUDA_VISIBLE_DEVICES='' .venv/bin/python -B -m awa2_c3t_generalization.prepare verify --out awa2_c3t_generalization/prepared/closedset_v1
```

真实路径默认 `data/AwA2/Animals_with_Attributes2`；迁移数据时用 `--data-root` 明确指定同一份原始数据。CLI 不支持修改 split seed、比例、类别/概念数、标注数或图像总数。失败输出保留 `FAILED.json`，不能继续使用，也不自动删除重跑。成功文件 `MANIFEST_COMPLETE.json` 只代表数据准备，`formal_training_ready` 始终 false。

输出包括 TRAIN/VAL/TEST 的 ID、类别和两种哈希；`TRAIN_L_concepts.csv` 是唯一属性标签导出，共 150×85。`labels.load_train_only` 不打开 VAL、TEST 或原始属性矩阵；训练目标对所有 U 保持 NaN。`BUDGET.json` 按实际 Ntrain 给出 StageA 与每个 FT 的更新数，训练时间和显存填 null，等待实测。

## 2. CPU preflight

```bash
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python -B -m awa2_c3t_generalization.preflight
```

默认每次写入新的 `checks/cpu_<time_ns>/CPU_REPORT.json`。可用 `--out` 指定一个未存在的目录。检查仅使用合成张量和临时目录里的 601 张微小 JPEG；不读取真实原图、checkpoint，不构造视觉模型，不建立 optimizer。

覆盖 FP32/FP64、85×32/50 类几何、正负极性、合法掩码、空监督、解析梯度/autograd/有限差分、无辅助 p/z/logits/head/probability 直接梯度、基础 CE/KL/BCE 相同、基础头/概率梯度保留、CUB Top1/Top3 原公式等价、固定分层/L150/重复/篡改 STOP、四种子配对样本标准差。原生网络、真实 StageA 权限和特征一致性仍显示 PENDING。

## 3–6. 尚不能发布的正式命令

| 请求的步骤 | 当前状态 |
| --- | --- |
| GPU native preflight（0 次更新） | STOP：缺少 AwA2 原生技术门；未提供伪启动命令 |
| AwA2 StageA 正式训练 | STOP：缺少经过权限审查的 AwA2 StageA 组件；不加载历史 AwA2 或 CUB 初始化替代 |
| 四种子 B/C/D/M 微调 | STOP：依赖上述组件、共享初始化与新缓存；20 epochs 的更新数以 manifest 为准 |
| 固定 checkpoint VAL 评价、结果汇总 | STOP：原生 evaluator/审计接入未实现；不读取 TEST，不生成占位性能结果 |

`statistics.py` 提供四种子完整配对的统计纯函数及严格字段定义，`metrics_template.csv` 只有列名。其 CLI 会在当前版本明确 STOP，不能通过手写数字绕过缺失的真实评估审计。没有把合成检查数字写入结果表。

## 准备材料 ZIP（可运行，不是实验结果包）

```bash
CUDA_VISIBLE_DEVICES='' .venv/bin/python -B -m awa2_c3t_generalization.pack --out awa2_c3t_generalization/deliveries/awa2_preparation_v1.zip
```

只打包审查、代码、协议、缺失项、表头和文件哈希；不打包模型、数据集、旧结果。可加 `--prepared awa2_c3t_generalization/prepared/closedset_v1` 包含真实成功准备清单，或加 `--cpu-report` 指定某个当前源码对应的 CPU_REPORT.json。`--metadata-report` 可附上 `checks/METADATA_20261116.json`（只代表元数据，未解码/哈希全量原图）。打包会核验声明的文件哈希；不会运行模型或补做全量数据审计。ZIP 明确标记 `PREPARATION_ONLY_NOT_EXPERIMENT_RESULTS`。

固定设计：split1701 / L1702、150 张类别属性代理、StageA100、FT20、四组×四种子、原 C3T .1、不选 best epoch、不调验证权重、不按 FT0 性能选择后续种子。任何核心门失败均停止，不通过修改协议绕过。
