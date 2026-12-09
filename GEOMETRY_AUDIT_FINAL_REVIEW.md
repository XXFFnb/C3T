# Multi-Rival Polarity Geometry Audit 正式运行前审查

2026-12-04。本版通过静态检查、真实输入的只读指纹预检和人工数据回归测试，可交由本机执行。预检核验了 12 个冻结端点。真实模型前向次数为 0，CUDA 未初始化。正式运行的逐图回放一致性、求解残差、缓存命中率、分布和跨 seed 结果由本机产物记录。

## pool512.npy 的全部行均有来源

历史生成器将固定 VAL 清单放在前面，再接原 TRAIN 清单中 `concept_L=True` 的行。本次按该顺序逐项比较缓存回执中的全部 1,798 个 ID 和图像 SHA-256，均一致，ID 互异。原始 TRAIN-L600 的行号与已封存属性审计相符，每类三张。覆盖全文件的归属是 **1,198 行 VAL、600 行 TRAIN-L、0 行 TEST**。整个核验只使用 VAL 和 TRAIN 清单，无需枚举历史 TEST。[生成代码](cub_heldout_polarity/evaluate.py) · [缓存回执](cub_heldout_polarity/runs/stagea0_ft0123/pool_cache.json) · [训练属性审计](cub_heldout_polarity/runs/stagea0_ft0123/ATTRIBUTE_AUDIT.json)

|检查项|实际核验或正式读取约束|
|---|---|
|文件身份|SHA-256 为 `f4d80c1d958e768f3e696715228cd2dec6361b8b17e75ca68318a0d6e442b276`，共 3,682,432 字节|
|NPY 布局|v1.0，128 字节头，C 连续，小端 float32，形状为 (1798,512)。行清单与文件长度精确匹配|
|完整性校验|顺序读取全文件字节计算摘要，含 TRAIN-L 后缀。此步解码特征行数为 0|
|正式数值访问|只读映射的行范围为 [0,1198)，数值字节范围为 [128,2453632)，共 2,453,504 字节。前向仅接收该映射的 VAL 副本|
|本次预检|VAL、TRAIN-L、TEST 数值特征分别读取 0、0、0 行，访问拒绝计数为 0|

旧实现先用 np.load 物化 1,798 行，再取前缀。新版先封闭校验全部成员和 NPY 边界，再建立仅覆盖 VAL 的数值映射。人工缓存测试监测映射调用的形状、偏移和只读模式，并确认成员错序、文件尾额外字节都会在映射前触发停止。[实现](geometry_audit/inputs.py) · [回归测试](geometry_audit/checks.py)

## 求解复用、实际方向与精度

旧实现对每个图像／K／概念／模型重复求 QP。新版为每个冻结 FT/模型建立独立 LRU，以真实类、概念、排序后的共享有效 rival 集合作键。命中时复用 rho、单位方向、两两余弦和数值证书。原 B 排名决定输出的 pair_cos 次序。每张图像仍从自身正负 context 计算实际 worst_signed 和 gap。人工样例验证了相同头几何可以得到相同 rho、不同 worst_signed 和不同 gap。[求解器](geometry_audit/math.py)

同向、反向、正交、近退化及近反向人工样例通过。另以独立 SciPy SLSQP 核对 n=2、3、5、10 的固定随机单位方向，rho 满足实现中的九位小数对照。每次正式接受 QP 解都需通过 simplex 残差 ≤1e−12、KKT 残差 ≤1e−11 及范数的原始／对偶界差 ≤1e−10。数据审计按端点给出缓存命中数和实际求解次数，按图像／K／概念／模型保留残差及排除原因。[推导与容限](GEOMETRY_AUDIT_MATH_CHECK.md)

## 统计口径与配对

三个新增比例是 worst_signed≤0、rho≤0.1 和 rho≤0.2，包含边界。rho、worst_signed、gap 均有 P05、P25、P50、P75、P95。共同分母要求至少两个共享有效 rival，且三个模型的 context 差都非零。每个图像和 FT 均保存命中数及分母。头几何可定义但 context 为零的位置仍写入逐概念 CSV。零分母的比率和分位数留空。

|输出|可回答的问题|
|---|---|
|per_seed_position_distribution.csv|每个 FT/K/模型的全部共同有效位置怎样分布。含位置加权的经验分位数、命中数和比例|
|per_image_geometry.csv|每张图像在总体和精确 rival 数分层下的分位数、命中数、分母和比例|
|cross_seed_summary.csv|以图像等权时，B→D、B→M 的配对差在不同转移组、margin 四分位和有效 rival 数分层中是否跨 FT 一致|
|GEOMETRY_AUDIT_REPORT.md|并列展示位置加权和图像等权的阈值比例，以及各 FT 位置分位数的等权平均|

阈值仅用于描述。图像等权的分位数均值、全部位置的经验分位数有不同的估计对象，报告分别标明。人工不等分母样例中，同一阈值的位置比例为 1/2，图像等权比例为 2/3，测试核对了两者。[分布实现](geometry_audit/distribution.py) · [配对汇总](geometry_audit/summarize.py)

## 权限与完整性复核

- 正式输入从访问守卫内核对，历史归档先验签，再按成员白名单解码。历史决策读取 B、D、M 的 native logits。代理只使用原始 TRAIN-L600 的 states、reliable。数据权限记录分别列出字节摘要、NPZ 成员和数值访问行。
- 12 个端点与训练日志哈希通过，FT0–FT3 在各自三种模型间匹配初始化、日程、训练缓存和逐 epoch 的采样回执。多竞争实验登记的 Top-1 端点与原始 D 一致。K=3/5/10 共用同图像、同 seed 的 B 排名。三种模型共享有效 rival、共同位置、B margin 和配对分母。
- 数值未定义、rival 不足、求解失败均有明确去向。汇总逐项核对精确 n 分层的命中数和分母能加回图像总体，图像计数能加回逐 FT 的位置分布，且模型间图像键与分层一致。
- 提取回执封存 21 个核心文件，含 12 个 native NPZ、四组 margin 切点、三份提取 CSV、配置和权限记录。最终回执再绑定提取回执、跨 FT 汇总和报告。人工测试验证了空清单、缺失图像、被改动端点产物均会被拒绝。
- 本机 Python 3.11.15、NumPy 1.26.4、SciPy 1.17.1、pandas 3.0.2、PyTorch 2.11.0。六个脚本编译通过，5 项合成回归测试以警告视为错误的模式通过。另在禁止读取项目数据的守卫内验证了 native 前向和端点加载函数可导入。

## 本机执行命令

```bash
cd /home/ubuntu/PycharmProjects/SSCBM-D-CGFS
set -e
export CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
.venv/bin/python -B -m geometry_audit.checks
.venv/bin/python -B -m geometry_audit.run --check-inputs
.venv/bin/python -B -m geometry_audit.run
.venv/bin/python -B -m geometry_audit.summarize
```

后两条由实验负责人执行。正式结果写入 `geometry_audit/runs/stagea0_ft0123_v2/`，与已有旧版运行区分。报告入口为该目录下的 `GEOMETRY_AUDIT_REPORT.md`，核对完成状态使用 `SUMMARY_COMPLETE.json`。[完整协议与产物说明](GEOMETRY_AUDIT_PROTOCOL.md)
