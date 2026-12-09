# C3T PREFLIGHT_REVIEW

**总裁决：PASS_STATIC_WITH_RUNTIME_GATES。** 这是对指定公式、梯度依赖和代码权限的人工静态结论；不是运行通过或性能有效的结论。实际TRAIN-L一致性数量、有效槽覆盖、数值偏导/VJP、冻结状态、数据流匹配和训练结果均为**PENDING_OWNER_EXECUTION**。助手未执行shell、Python、模型加载、自动检查或实验。

若所有者运行时出现核心数据/数学/梯度检查失败，脚本返回`FAIL_STOPPED`，不自动修补损失；失败的首批检查发生在对应optimizer.step之前。不将缺少有效监督、零梯度或Context范数扩大解释为方法成功。

## 1. q确为固定Contexts下的原生margin偏导：PASS_STATIC

原生头是一个Linear(3584,200)。对固定图片、真实类y、已选定且停止梯度的竞争类r：

```text
M = b[y]-b[r]
    + sum_k (W[y,k]-W[r,k]) dot [p_k*e_positive_k+(1-p_k)*e_negative_k]

∂M/∂p_k | e_positive,e_negative,r,W固定
  = (W[y,k]-W[r,k]) dot (e_positive_k-e_negative_k)
  = q_k
```

来源：`models/sscbm.py:184–204 compute_concept_embedding`和206–214 `predict_task_from_concept_embedding`；原`concept_consistent_reweight/native.py:24–37 restore_clean`验证112×32及单层线性头；原`dino_sscbe/method.py:269–280 FusionStudent.forward`使用同一原生函数。

C3T的`method.py:199–218 direction`用原生primary logits的最高非真实类，detach后argmax；随后`weight.detach().reshape(200,112,32)`，与正负Context差点积。没有spatial probability、DINO分类logits或新分类头。

这里的p被视为在固定Contexts下可独立改变的原生概率输入。**这不是对产生p的整套图像网络求总导数**。r在argmax边界可能不连续，因此偏导结论明确限定为已固定r的margin。

已准备但未执行的数值检查：`method.py:299–334 derivative_and_route_gate`克隆独立p，detach两组Contexts与头参数，重建原生margin，比较autograd偏导与q；容差预先固定atol=1e-5/rtol=1e-5。首批更新前执行；首个有效监督批次再次确认真实选择位置的梯度。

## 2. 新增梯度的实际去向：PASS_STATIC

对N个有效槽，记`a_k=-t_k*sigmoid(-t_k*q_k)/N`：

```text
∂L_C3T/∂e_positive_k = a_k * detach(W[y,k]-W[r,k])
∂L_C3T/∂e_negative_k = -a_k * detach(W[y,k]-W[r,k])
```

最终新增项还乘固定0.1。

| 对象 | C3T直接梯度 | 仍受原B损失更新 |
|---|---|---|
| 正/负Contexts输出 | 有，逐有效槽等量反向 | 有 |
| Context generators | 有 | 有 |
| 原768→512 DINO适配器及其LayerNorm | 有，经冻结FC的输入梯度回传 | 有 |
| native概率p输出 | **无直接梯度** | 有 |
| concept probability generator参数 | **无C3T梯度** | 有 |
| 原c2y分类头W、bias | **无C3T梯度** | CE/原Teacher KL正常更新 |
| ResNet34、原FC参数、空间模块、BN | 冻结 | 冻结 |
| 官方DINO | 缓存只读，无反传/新前向 | 冻结 |

概率发生后续变化并不矛盾：共享上游Context参数更新后，未来p可能改变。但不能把原B损失对p/probability generator/head的梯度算作C3T贡献。`W.detach()`只屏蔽这个损失的头梯度，**没有冻结整个训练过程的分类头**。

在Context输出坐标下，损失只依赖e_positive-e_negative，故对中点m的直接偏导为0；由于m/d共享网络参数，**不能声称真实参数更新会保持m不变**。

实现：`method.py:220–236 extra_loss`、299–334梯度检查。检查包括：p/z/logits对新增C3T不可达、head和probability-generator新增梯度为None、正负Context梯度符合解析式、primary以外和未选槽梯度为0。unused或数值0只记录为无有效贡献。`magnitude_probe`（337–351）分别记录base、新增项及0.1缩放后的各模块范数/比值，不积累参数.grad。原适配器Linear零初始化使其LayerNorm第一步梯度为0属于预期，不伪称为有效非零贡献。

## 3. TRAIN-L权限与属性定义：PASS_STATIC，实际一致性统计待运行

复用`concept_consistent_reweight/data.py:46–64 provenance_membership`，按clean StageA Seed0 provenance的600个真实global indices认证，核对原permission reference；87–118 `load_train`只提取合法L属性，U保留NaN。不是根据类别ID临时猜L名单。

`c3t/method.py:133–196 attributes`对每类恰好3个合法L样本逐槽检查：

- 三个值都有效且为0/1，并完全一致，才有可靠class state。
- 不一致/不确定槽保留state=-1、reliable=False，不作多数投票、不用类级标签补齐其他来源、不读取U/VAL/TEST概念GT。
- y、r两类均可靠且状态相反，才允许选择；锚点还必须是合法L、该槽二值有效且等于y类可靠状态。
- t=state[y]-state[r]，选中槽只能为+1或-1；不存在“找不到就换一个竞争类”的规则。

`extra_loss`的关键权限表达式：

```python
mask = legal[:,None] & valid_target & bundle["class_opposite"] & (
    targets == attribute["states"][y])
```

属性身份绑定TRAIN manifest、112维concept order、合法L目标SHA、C0初始化SHA，并在C/D及评价时复核；TRAIN-U目标必须仍为NaN。

**标注限制**：沿用原B的预处理类级属性。三个L标注可能只是同一类属性的重复，因此“三个一致”是本实验的操作性可靠条件，**不是三份独立图片级高置信证据**。不能宣称选中的概念在每张图上可见或具有因果忠实性。本轮不重新定义此前已接受的B概念监督。

## 4. 有效数量、类别覆盖和选择偏差：运行PENDING，已有检查/导出

助手没有执行数据统计，**尚无本轮有效槽数、正负方向比例或类别覆盖率**。每轮600×112=67200只是合法BCE槽上限，不能全部记为C3T有效位置。

所有者的TRAIN-only preflight会输出：

- `TRAIN_L_attribute_members.csv`：600个贡献者实际ID/索引/类别。
- `TRAIN_L_class_attributes.csv`：200×112可靠性、状态、0/1票数和无效数。
- `TRAIN_only_class_pair_coverage.csv`：全部39800个有向异类对的潜在相反槽数量及正/负方向数。
- `TRAIN_only_class_coverage.csv`：每类潜在覆盖、无相反属性的竞争类数量等。
- `TRAIN_ONLY_PREFLIGHT.json`：身份、来源及总体覆盖。全局不存在任何潜在有效相反槽则FAIL，尚不创建模型/optimizer。

这些只是**潜在覆盖**，训练仍只用当前模型最强竞争类。实际选择会偏向特定竞争类、概念及容易取得可靠对立属性的图片；部分合法L可以始终无新增监督。这不是额外采样、尾类定义或方法筛选。

训练逐批和逐轮记录实际mask、t方向、类/竞争类/概念/图片槽暴露。见`train.py::train_arm`的174–216行（选择及计数）、289–299行（逐类）、331–347行（导出）。C的C3T数量明确标作**潜在诊断**，不是C实际用了C3T。没有有效槽时D是图连接零损失，原CE/BCE/KL继续；不伪造标签或改r。D全程无有效监督或未观测到非零C3T Context参数梯度时，结果不能支持C3T。

## 5. 范数退化风险：RISK_CONFIRMED，未改变原式

这是必须保留的限制。若某槽方向已正确，固定W且取`e_positive-e_negative = s*t*(W[y,k]-W[r,k])`，则：

```text
t*q = s*||W[y,k]-W[r,k]||^2
s -> infinity  时 softplus(-t*q) -> 0
```

因此**单独的辅助项没有Context尺度上界**，可通过放大有利方向而降低损失；并不要求方向余弦继续改善。共享参数、多槽冲突及原CE/BCE/KL可能限制这种趋势，但没有形式保证。不能据此保证整个联合目标一定发散，也不能假装已排除退化。

遵照指定算法，没有加归一化、温度、margin常数、clipping、范数正则或新loss。原Adam weight_decay=0保持不变。

诊断（仅记录，不参与loss）：每批primary全部TRAIN槽的e_positive/e_negative/差/中点/native z范数均值与最大值；有效槽的signed q、|q|、对齐比例、Context差范数、W差范数及signed cosine。逐批在`batch_receipts.csv`，逐轮在`epoch_curves.csv`。有定义槽数和空值分开记录。

固定末轮VAL另外报告所有槽范数，以及自身r和**统一固定B竞争类**两种方向诊断。后者让B/C/D使用相同类别对/属性mask，减少“竞争类换了”造成的统计错位。见`evaluate.py:64–137 infer/norm_summary`和末尾`norm_tradeoff_diagnostics.json`导出。若仅q变大/softplus变小，Norm明显增大而cosine及任务指标无改善，不能解释为概念判别方向或泛化有效。

这不是一个被偷偷“修好”的风险；本次PASS仅允许对原式作有完整诊断的固定第一轮比较。

## 6. C/D公平性与完整B协议：PASS_STATIC；有效梯度量不相等需披露

| 项目 | 固定实现及源码依据 |
|---|---|
| 结构、参数量、视觉信息 | 两组都直接`make_student(c,source,"B")`，不改原B源文件。原`dino_sscbe/method.py:244–288`；新`train.py:46–76`核对C0 state、scope、adapter初始化与B/F0 fixture。 |
| 初始化 | 同一clean StageA0 epoch100，SHA `84241643d9765c529fff2eacbc64fa124aedb2211db6015f06fb9dedc5398b8c`。不读取已训B作C/D训练初始化。 |
| 模型路径 | 原768→512早期残差，经原冻结FC512→1000，原112×64 contexts，112×32 embedding、3584→200 head。无分类捷径。 |
| 基础loss | 直接调用原`concept_consistent_reweight/native.py:97–124 base_objective`；两视图CE均值、同视图C0 Teacher KL(T=1,权重0.05)、primary合法L**无额外类权重**BCE(0.1)。不是调用StageA保留下来的加权loss模块。 |
| C | 原B+0.1普通BCE，全部primary合法L×112；等效该BCE系数0.2。 |
| D | 原B+0.1 mean softplus(-tq)，仅primary可靠对立且合法槽。 |
| lr/optimizer | 原Adam；native 1e-5、head/adapter 1e-4，betas(.9,.999)、eps1e-8、weight_decay0。原20轮×75步=1500，无AMP/scheduler/clipping。 |
| 冻结 | 原ResNet/FC/空间分支、所有BN和独立C0教师冻结；context/probability/head/原adapter按B范围训练。FC保留输入梯度。 |
| 输入/随机流 | 原CenterCrop299主视图，次视图同裁剪水平翻转0.5；4796张TRAIN顺序、两视图像素、view seeds、实际翻转DINO缓存与RNG收据逐批匹配原B。 |
| 类别属性/数据 | C/D同一冻结属性计划、同一L名单，D未获得更多标注、图片、步骤或预训练资源。 |

**必要的不匹配披露**：C均值分母是全部合法L槽，D均值分母是有效对立槽；两个0.1不是等梯度尺度。C/D梯度作用模块也不同（C会更新probability generator，D额外项不会）。这是指定对照可比较的差异，但不能唯一排除监督选择、归一化或作用模块的解释。

没有暗中将C也mask到D、按覆盖率补偿权重或增设新训练臂。每轮首批单独测base/extra的模块梯度范数、0.1缩放值和比值，见`auxiliary_gradient_magnitudes.json`。VJP不积累参数.grad、不增加optimizer update；有额外审计计算开销，不声称墙钟完全相等。分类头真实梯度仍来自原B训练项。

## 7. VAL与TEST、失败策略：PASS_STATIC

`train.py::finish_gate`核对C/D的epoch20、1500更新、B相同base预算、属性与checkpoint身份。只有两组都完成，`evaluate.py:180–211 execute`才进入EVALUATION_ONLY、读取原VAL1198及已认证B CLS缓存。没有best epoch或中途VAL评价。

`method.py:87–108 Guard`继承原B访问保护，并显式拒绝TEST数据及既有最终TEST目录；训练过程不导入评价模块。所有写入仅在c3t运行目录。已有B只在末轮只读重放，并与保存的1198张预测对齐；不重新训练B。四微调Seed均值不用于本轮单Seed差值。

保留已知TRAIN3340/VAL3310同类同字节重复，完整1198为主结果、1197敏感性另报。不能声称新的独立TEST或内容完全独立的VAL验证。评价中的类属性方向来自TRAIN-L，VAL概念GT只用于独立命名的类级概念指标。

身份/数学/权限/冻结/有限数值检查失败就停止，无自动降级strict=False、无梯度伪连接、无伪标签补齐、无自动换teacher/cache、无自动延长训练或改loss。部分运行不能恢复覆盖；如需代码修复，使用新的输出目录并从同一C0重新开始。

## 8. 当前交付与仍缺证据

交付：本报告、`method.py`、`train.py`、`evaluate.py`、`protocol.json`、`README_RUN_BY_OWNER.md`。仅新增c3t目录，旧B及所有诊断结果保留。

当前没有C3T运行数据、实际覆盖率、范数增长曲线或新性能结果。此前极性分解只支持“这些分量在冻结B内可代数区分”，**不直接支持C3T损失能泛化**。C3T数值有效性、方向质量及任务收益需要这一轮固定C/D与B比较才能判断。

可执行范围：所有者先运行TRAIN-only preflight；仅其PASS后再启动带首批硬性检查的固定训练，最后统一VAL评价。运行命令见README。若运行时出现核心FAIL，不越过检查直接训练，不根据VAL修正规则。
