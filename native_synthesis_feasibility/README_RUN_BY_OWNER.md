# 仅由项目所有者运行

交付目录（本次新增，五份文件）：

/home/ubuntu/PycharmProjects/SSCBM-D-CGFS/native_synthesis_feasibility/

- NATIVE_SYNTHESIS_DESIGN.md
- HISTORICAL_OVERLAP_AUDIT.md
- NATIVE_SYNTHESIS_FEASIBILITY.py
- FEASIBILITY_PROTOCOL.json
- README_RUN_BY_OWNER.md

助手未执行shell、Python、GPU/CPU程序、脚本测试、AST检查、模型加载或自检。只做IDE源码阅读、编写和人工核对；没有新数值结果。FM/FI后续实验停止，旧文件未改。

## 本机单行命令

沿用已运行F0的项目.venv及PyTorch、torchvision、NumPy、Pillow、Lightning等现有依赖；无新增安装、下载和预训练权重获取。

~~~bash
cd /home/ubuntu/PycharmProjects/SSCBM-D-CGFS && .venv/bin/python -B native_synthesis_feasibility/NATIVE_SYNTHESIS_FEASIBILITY.py --device cuda:0
~~~

默认结果目录：

/home/ubuntu/PycharmProjects/SSCBM-D-CGFS/native_synthesis_feasibility/runs/seed0/

结束后打印RETURN_FILE，需回传：

**/home/ubuntu/PycharmProjects/SSCBM-D-CGFS/native_synthesis_feasibility/runs/seed0/REPORT_BUNDLE.zip**

ZIP由你本人启动的诊断程序生成。失败时也会尝试打包现有记录及failure.json；ZIP存在不等于成功，必须看protocol_audit.json的COMPLETE和feasibility_decision.json。本次不提前创建结果或压缩包。

若目录已经存在，保留原记录，用新名字完整重跑相同固定诊断；不能调整alpha/K、seed或筛查值来搜索：

~~~bash
cd /home/ubuntu/PycharmProjects/SSCBM-D-CGFS && .venv/bin/python -B native_synthesis_feasibility/NATIVE_SYNTHESIS_FEASIBILITY.py --device cuda:0 --run-tag retry1
~~~

此时结果及REPORT_BUNDLE.zip位于runs/seed0_retry1/，不覆盖seed0。

## 模型与实际预算

唯一允许checkpoint：

clean_baseline/runs/stagea_seed0_numeric_repair/clean_sscbm_seed0_final_epoch100.pt

SHA256：84241643d9765c529fff2eacbc64fa124aedb2211db6015f06fb9dedc5398b8c

严格加载clean Seed0 epoch100/7400步，450个state tensor和原线性头；没有strict=False降级或其他模型替代。只加载这一个C0，不加载历史F0权重，不读取legacy合成缓存/旧pair/D。

只处理原TRAIN4796张，all200类；每类4张源图组成4对循环配对，800候选/臂，两个各800张、与源图物理隔离的TRAIN锚点面板。A/B0..B4/C使用相同配对；B实际槽数逐样本匹配A，C插值全部112槽。alpha=.25、Top-K=10，所有设置在任何VAL评价之前固定；本程序根本没有VAL评价入口。

标准64张批次提取TRAIN需要75批；首批另调用原_forward核对，后者包含native及空间骨干路径，计额外64图×2骨干通过。其余反向/方向导数只复用同C0本次生成的冻结1000维输出，不重复图像骨干前向。7个臂/随机mask实例共有175批合成CE求导、175批锚点方向导数，以及14次固定锚点autograd内积核对。全部参数更新数为0。

head收缩计算量按7×800×1600×3584个乘加估计；不构造800×7892233的逐样本完整参数梯度。cost_plan.json由你的运行写出预算，protocol_audit.json记录实际耗时/显存。当前没有实测秒数或峰值内存；fp64 head矩阵、200×200类别CSV及独立源码快照会占用空间，不能假称零成本。

## 成功运行后回传文件

REPORT_BUNDLE.zip包含整个新run中的以下文件（排除.cache）：

~~~text
FEASIBILITY_SUMMARY.md
feasibility_decision.json
protocol_audit.json
resolved_protocol.json
source_sha256.json
artifact_sha256.json
cost_plan.json
source_snapshot/**
TRAIN_partition_manifest.csv
physical_partition_plan.npz
fresh_C0_TRAIN_native.npz
candidate_masks_and_contributions.npz
candidate_image_metrics.csv
candidate_200_class_metrics.csv
difficulty_coverage.csv
all_199_competitor_margin_deltas.npz
matched_A_vs_B_and_C_candidate_changes.csv
head_influence_distributions.csv
head_source_to_anchor_class.csv.gz
head_raw_gradient_dots.npz
head_margin_gradient_cosines.npz
A_head_non_source_200_class_protection.csv
native_pooled_200_class_effects.csv
native_gradient_scope_and_numeric_audit.json
native_pooled_all_competitor_derivatives.npz
A_vs_random_independent_comparisons.csv
~~~

无需单独收集旧模型或旧实验。未完成的文件不会被伪造；失败回传failure.json所在ZIP即可。

## 读结果的限制

先检查完整state/BN未变、optimizer_steps=0、无VAL/TEST访问、native原路径一致、梯度及方向导数核对。然后比较A和五个随机B的标签保持、距离、200类/难度覆盖、head其他类冲突及完整native合并梯度方向。C提供完整表示插值参照，它不匹配A/B的改变槽数。

head_raw_gradient_dots.npz：dot<0为局部改善方向，dot>0为局部损害方向；其他effect字段直接写−dot或相应方向导数，正值为预测改善。不是准确率、百分点或真实训练后的变化。

固定竞争类的margin增量是线性构造恒等式，不计入独立支持证据。两组anchors都被StageA见过，不是未见泛化；完整native结果是平衡候选池的合并方向，逐源类别矩阵仅测head，不能混称。模型标签保持、类内距离、描述性bootstrap都不是独立语义真值或创新证据。

任一预设筛查失败即NO_GO_CURRENT_FIXED_CANDIDATES，不搜索后续参数。全部通过也只输出REVIEW_ONLY_NO_TRAINING_AUTHORIZED，不自动训练。正式训练模块没有交付；本次命令无法运行F0或合成训练。

native正向及A−B差异还须超过预先固定的数值分辨率规则：10×已观测求导核对误差，并对两臂差异使用两倍下限。见feasibility_decision.json中的observed_derivative_numeric_error和native_effect_resolution_floor。该规则不允许把数值极小的正号当成训练依据。
