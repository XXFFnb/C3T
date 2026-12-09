# Multi-Rival Polarity Geometry Audit

## 冻结的研究条件

CUB 原始 StageA0，固定 VAL1198，FT0–FT3，每个端点固定 epoch 20、1,500 次更新。B 为 DINO-Adapter B，D 为 C3T Top-1，M 为 C3T Top-3。三者以原 SSCBM StageA0 权重为起点，SHA-256 为 `84241643d9765c529fff2eacbc64fa124aedb2211db6015f06fb9dedc5398b8c`。验证集沿用原图像顺序，包括历史完整性审计记录的 TRAIN–VAL 重复图像。四个 FT 在同一验证集上重复测量。[历史极性协议](CUB_HELDOUT_POLARITY_REPORT.md) · [划分审计](CUB_DATA_INTEGRITY_AUDIT.md)

B/D 使用 Top-1 实验的端点清单，M 使用多竞争实验的端点清单。预检核对 12 个 checkpoint、训练回执、两份历史验证完成回执，以及多竞争实验登记的同一 D。每个 FT 的三组训练记录须匹配初始状态、adapter 初始化、日程、训练缓存和各 epoch 的采样指纹。正式提取再核对 checkpoint 内的 arm、seed、epoch、更新数、StageA 指纹与冻结主干权重。[Top-1 清单](c3t_finetune_seeds/runs/stagea0_ft123/evaluation/checkpoint_identities.json) · [Top-3 清单](multi_competitor_c3t/runs/stagea0_ft0123/evaluation/checkpoint_identities.json)

## 数据来源与权限

- 属性代理直接使用原 TRAIN-L600 的 `states`、`reliable`。200 类各三张合法样本，原协议按概念检查三票有限、二元且一致。预检验证 TRAIN 清单、600 个标注行号、逐类计数及原始代理文件的 SHA-256。正式提取验证两个数组各自的形状和指纹。输入白名单不含原始 TRAIN、VAL、TEST 标签 pickle。[原始 TRAIN-only 回执](c3t/runs/seed0/TRAIN_ONLY_PREFLIGHT.json)
- 冻结主干缓存 `pool512.npy` 的全部 1,798 行已归属。将固定 VAL 清单与 TRAIN 清单中 `concept_L=True` 的行按原顺序拼接，逐行比对全部 image ID 和图像 SHA。前 1,198 行为 VAL，后 600 行为 TRAIN-L。运行时先验明全部行、NPY 头、形状、dtype、存储顺序和精确文件长度，再对全文件字节验 SHA-256。预检到此为止。正式运行在同一文件描述符上建立只读映射，形状限定为 `(1198,512)`，映射并复制的数值载荷字节范围为 `[128,2453632)`。记录中的字节范围指数组的逻辑访问边界。[历史生成代码](cub_heldout_polarity/evaluate.py) · [新版输入校验](geometry_audit/inputs.py)
- 原 VAL DINO 缓存须与 VAL1198 的 ID、任务标签和图像 SHA 对齐。历史预测归档只解码图像 ID、任务标签与 B/D/M 的 logits。审计分别保存全文件摘要和实际解码的 NPZ 成员。模型前向仅使用这批 VAL 特征，原始权重与决策均保持冻结。
- 每个端点提取 FP32 native logits、概念概率、positive、negative、分类头 W。12 个 NPZ 的图像轴使用 `config.json` 的顺序。CPU 与原 GPU 的浮点输出有已知差异，正式脚本要求每个端点逐图复现历史分类决定。[原生前向](cub_heldout_polarity/native.py)

## 竞争类、支持集与数值

1. 用同 FT 的历史 B logits 屏蔽真实类，稳定降序取前十，分数相等时类 ID 小者优先。K=3 为主，K=5、10 使用相同排序的前缀。B 的初始 margin 等于真实类分数减最高非真实类分数。
2. 对每个图像和概念，在固定前缀中保留双方属性可靠、属性差为 ±1、三个模型头差均非零的 rival。三模型使用完全相同的 rival 和概念位置。方向采用各自的 W，实际方向采用各自的 positive−negative。两个 context 和头端点分别转 FP64 再相减。
3. 共享 rival 数 n≥2 时计算全部两两余弦、最小值、负比例、rho 和证书。按每个端点、真实类、概念、共享 rival 的规范类 ID 集合缓存静态解。写 CSV 时以当前图像的 B 排名还原 pair_cos 的严格上三角顺序。每张图像独立计算实际 worst_signed 和 gap。
4. 某模型的 context 差为零时，该模型的实际值和 gap 留空，已定义的头几何仍逐位置写出。图像均值、分位数及阈值比例均使用 n≥2 且三个模型的 context 差均非零的共同位置。代理无效、可靠但属性相同、相反属性但本模型头差为零按 rival 槽计数。context 为零、共享 rival 不足按位置计数。求解失败或界校验失败保留失败坐标和累计计数，随即停止。[数学校验](GEOMETRY_AUDIT_MATH_CHECK.md)

## 聚合与分层

- 每图先对共同位置等权求均值、P05/P25/P50/P75/P95 及三个阈值的命中数／有效位置数。分位数对 rho、worst_signed、gap 分别算，采用 NumPy 的 linear 插值。阈值为 FP64 原值的包含边界比较，即 worst_signed≤0、rho≤0.1、rho≤0.2。阈值只描述分布，机制解释结合连续量、图像配对差和跨 FT 一致性。
- `per_image_geometry.csv` 的 `n=all` 覆盖全部图像。图像无有效位置时分母和命中数为 0，比率、分位数及均值留空。精确 n 的各行按该 rival 数下的有效位置计算，其分母和命中数可逐项加回 all 行。
- `per_seed_position_distribution.csv` 另对各 FT/K/模型的全部配对位置直接计算经验分位数、总命中数和位置比例。该表按位置加权。图像等权口径先分别算每图分位数或比例，再在有贡献的图像间等权取均值。两种口径分别呈现。原始位置量仅作描述，不据其数量计算独立样本标准误或检验。
- 根据原 B→D、B→M 决策各自形成纠正、恶化、持续错误、持续正确四组。每 FT 用所有 VAL 图像的 B margin 四分位切分，等于分位点时归右侧。输出总体、转移组、margin 四分位、精确 n 及其联合分层。同图像同支持集配对后在 FT 内取均值，跨可用 FT 等权取均值、样本 SD 和差值增减／持平次数。空分层显示零图像、空估计。描述性组间差异不能单独支持因果解释。

## 本机命令

在包含原始运行记录的本项目根目录执行。前两条 Python 命令分别运行合成回归测试、指纹与成员预检。后两条执行正式提取和汇总。

```bash
cd /home/ubuntu/PycharmProjects/SSCBM-D-CGFS
set -e
export CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
.venv/bin/python -B -m geometry_audit.checks
.venv/bin/python -B -m geometry_audit.run --check-inputs
.venv/bin/python -B -m geometry_audit.run
.venv/bin/python -B -m geometry_audit.summarize
```

本版输出目录为 `geometry_audit/runs/stagea0_ft0123_v2/`。预检单独在临时目录保留访问日志，并打印其路径。正式运行独占新目录，需预留数 GB 磁盘空间。

|产物|粒度与核验|
|---|---|
|per_concept_geometry.csv|4,830,336 行，包含全部位置、实际及共享 rival、排除原因和求解残差|
|per_image_geometry.csv|43,128 个图像／FT／K／模型总体行，加精确 n 分层|
|per_seed_position_distribution.csv|36 行，含经验分位数、命中数、位置分母和有效图像数|
|cross_seed_summary.csv|B→D 与 B→M 的图像级配对，含各 FT、跨 FT 样本 SD、有效图像数、方向一致性及空分层|
|GEOMETRY_AUDIT_REPORT.md|配对几何差、位置分位数、位置与图像两种阈值比例及数值审计|
|config.json、FT*_margin.json、FT*_*.npz|运行配置与输入指纹、四组分位点、12 份 native 提取|
|data_permission_audit.json、access_audits/|文件验签范围、数值行范围、解码成员、排除计数、缓存命中与实际求解次数|
|COMPLETE.json、SUMMARY_COMPLETE.json|前者封存 21 个提取产物。后者绑定前一回执、最终 CSV 与报告的 SHA-256|

缺少端点、协议不匹配、公式或数值证书失败即停止。汇总先校验提取产物清单及每个文件摘要，再核对图像键、共享分母、阈值命中数和各 FT 总数。
