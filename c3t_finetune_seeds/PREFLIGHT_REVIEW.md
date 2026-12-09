# C3T 配对微调Seed1–3人工静态审查

结论：**PASS_MANUAL_STATIC_WITH_OWNER_RUNTIME_GATES**。

该结论仅表示人工阅读的实现保持冻结算法与配对设计；不表示脚本已经执行、实际哈希已重算或1500批输入已经回放通过。本次助手仅通过IDE读取/编辑文件，未执行shell、Python、检查脚本、模型加载或任何训练/评价，未读取TEST。下面SHA均来自已有实际审计记录，运行时才由用户重新核验。

## 1. 已找到的真实B参照

根目录：`bp1_finetune_seeds/runs/stagea0_ft123/`。

| 微调Seed | 已有B epoch20 checkpoint项目内路径 | 历史checkpoint SHA256 | 已保存schedule有效种子 |
| --- | --- | --- | --- |
| 1 | `bp1_finetune_seeds/runs/stagea0_ft123/finetune_seed1/B/model_epoch20.pt` | `aaacdbfba44ebf277ae0345306e1129672d86c4efbd6bfab33a2e085fe05b515` | 120032 |
| 2 | `bp1_finetune_seeds/runs/stagea0_ft123/finetune_seed2/B/model_epoch20.pt` | `d42315b16ddce5c40b82c96e19fb532c2dd0c9fcbc62cc8cddb08d6378ab91ba` | 120033 |
| 3 | `bp1_finetune_seeds/runs/stagea0_ft123/finetune_seed3/B/model_epoch20.pt` | `ea88c0b3013c842d0021a41e8d8759f942e5f247f48877131eaa3090666a1cf8` | 120034 |

每个Seed都找到 `B/training_audit.json`、`B/batch_receipts.csv`、`TRAIN_schedule.npz`、`schedule_audit.json`。历史审计记录均为StageA0、对应微调Seed、epoch20、1500更新、相同C0初始化。哈希来源还包括父目录 `summary/bundle_input_sha256.json` 及 `FINAL_VAL_COMPLETE.json`；新 `protocol.json` 固定这些历史身份。

共有同一clean C0 SHA：
`84241643d9765c529fff2eacbc64fa124aedb2211db6015f06fb9dedc5398b8c`。
其路径为 `clean_baseline/runs/stagea_seed0_numeric_repair/clean_sscbm_seed0_final_epoch100.pt`。本轮独立StageA数量仍为1。

## 2. 静态检查与依据

| 审查项 | 源码依据 | 静态判定／运行时边界 |
| --- | --- | --- |
| C3T核心公式冻结 | `c3t/method.py:199 direction`、`:220 extra_loss`；新 `method.py:7` 直接导入 | PASS：沿用detach的W、非真实最大logit竞争类、合法相反属性mask及softplus；未重新编写损失 |
| C额外普通BCE与D权重不变 | 新 `train.py:157 train_arm` 保留base_objective；`:165` 调原extra_loss；`:179` 加固定0.1 | PASS：C普通BCE总权重0.2；D原B BCE0.1另加C3T0.1 |
| 同一C0而不是旧B续训 | 新 `train.py:33 train_arm`、`:415 execute`；原 `dino_sscbe/method.py:244 make_student` 调restore_clean(...,0) | PASS：微调Seed只控制RNG，StageA参数始终0；旧B仅参照 |
| B原结构与可训练范围 | 新 `train.py:34` 调原B工厂；`:39`、`:46` 核对native/full scope；原 `dino_sscbe/method.py:244 make_student` | PASS：零CLS早期适配器→原冻结FC→112组contexts/probabilities→原3584分类头；与同Seed B核对scope和适配器初始state |
| 历史B训练驱动的配置细节 | `bp1_finetune_seeds/train.py:336 main` 把P1配置c传入训练；`bp1_finetune_seeds/method.py:154 make_student` 对B另取原B架构配置 | 已发现并显式处理，见下文；不能用整个配置文件不相同来掩盖或假定训练字段不同 |
| B所用损失/视图/学习率与新实现一致 | 新 `method.py:35 config`，逐个核对历史resolved_protocol中original_B/original_P1及当前认证B的实际训练字段 | 静态所见字段一致；用户运行后才能确认当前磁盘哈希及字段校验通过 |
| 同Seed真实数据顺序 | 新 `method.py:142 seed_inputs` 读取已有B schedule并校验历史SHA；新 `train.py:99` 用原training_loader | PASS设计：不重新生成shuffle，保留原末批及75步；实际数组验证待用户运行 |
| 视图与DINO配对 | 新 `train.py:64` 用TrainViews(...,seed)；`:116` 核对view_seed；`:131` 按实际翻转选CLS | PASS设计：同一原始/翻转缓存，未引入Patch、probe或新DINO；实际像素/特征匹配待运行 |
| 全局随机流 | 新 `train.py:33` 每臂configure_numeric(seed)；`:87` 与`:249` 按同Seed B逐批比较 | 1500批实际匹配为PENDING，任一不符停止；保留历史cuDNN deterministic=False，不承诺权重逐位重现 |
| TRAIN-L权限及112维顺序 | 原 `rced/method.py:219 load_train` 始终原StageA0 L；原 `c3t/method.py:133 attributes`；新 `method.py:176 attributes` | PASS：仅600合法L、三样本一致规则；与Seed0属性数组逐元素一致及合法目标/顺序身份校验；U保持NaN |
| C3T新增梯度路径 | 原 `c3t/method.py:299 derivative_and_route_gate`、`:337 magnitude_probe`；新 `train.py:170` 与`:174` 复用 | 直接梯度进正负contexts、上游context生成器及适配器；新增项不直接训练p输出、prob生成器或W。原CE/BCE/KL仍训练对应模块；运行时VJP审计待执行 |
| 骨干/FC/BN与teacher | 新 `train.py:137`、`:215`、`:275`、`:316` | 保留冻结模式、梯度缺失及state逐位核对；没有改BN模式 |
| 固定预算及评价隔离 | 新 `train.py:95`、`:266`、`:313`；新 `method.py:218 finish_all`；新 `evaluate.py:169 execute` | 六个新C/D epoch20端点全部完成后才能进入VAL；不选epoch，不训练B/Seed0 |
| 权重身份与严格加载 | 新 `evaluate.py:15 load_final` | 区分原B0、原C3T0、历史B1–3、新C/D1–3的真实checkpoint schema；450个core tensors+4个adapter tensors，strict=True，无静默兼容 |
| 旧结果完整性与公平Context诊断 | 新 `evaluate.py:110 replay_historical`、`:198 execute`；原 `c3t/evaluate.py:60 infer`、`:110 norm_summary` | 固定权重只读回放；原B123与Seed0 B/C/D任务/概念指标及预测要求复现，Seed0范数/余弦也回放；不改旧结果 |
| TEST及VAL用途 | 新 `method.py:102 Guard`；`evaluate.py:187 execute` 才置EVALUATION_ONLY | TEST继续拒绝；训练不打开VAL标签/图片/预测缓存。VAL类别属性仅用于末轮指标，模型输入不含GT |
| 汇总及不选种子 | 新 `summarize.py:60 execute`、`:69` | 12个端点必须齐全，新增1–3和全部0–3分开；均值、样本标准差ddof1及逐Seed配对差值，不选最佳Seed |

## 3. 配对确认的准确边界

历史B1–3驱动同时服务B/P1，因此训练配置对象带有P1专属fusion描述及Patch元数据。实际B工厂重新读取原B配置，B训练分支令tokens=None，VAL B分支使用已认证CLS；依据 `bp1_finetune_seeds/train.py:132 train_arm`、`bp1_finetune_seeds/evaluate.py:99 infer_all`。新代码不加载P1、不读Patch缓存，也不把P1路径用于C/D。

人工对照历史resolved_protocol的两个配置，B消费的训练字段一致。配置中protocol、arms、arm_names、fusion描述、decision及P1独有Patch字段不同，属于架构/报告元数据，未拿来作为新B结构。本轮以原B配置训练，另对实际消费字段逐项硬核对；不声称两份完整JSON完全相同。

实际1500批的匹配依赖用户执行后每行收据。审计同时比对indices、view_seeds、主/次像素、flip mask、实际主/次DINO特征、前后RNG和预算；三个Seed各自的C/D都必须与对应B一致，因此也彼此一致。中途失败保留目录，不静默降级为“不配对”实验，不覆盖或自动续训。

## 4. Context尺度诊断及解释限制

固定每个Seed的B竞争类，B/C/D使用同一TRAIN-L可靠相反类别属性mask。Context差异使用完整 `e+−e−`，不是极性分析中的一半。输出：

- 全部112组及选中位置的差异范数，正/负、中点、native z的范数。
- `t*q`、`abs(q)`、正方向比例、诊断softplus。
- `t*(W_y−W_r)·(e+−e−)/(||W_y−W_r||*||e+−e−||)` 的有符号归一化方向余弦。
- 分类头差向量范数、类级概念准确率和概念Macro-F1。
- 每个训练末轮的同类诊断及梯度范围；训练动态竞争类与VAL固定B竞争类分开命名。

既有Seed0文件 `c3t/runs/seed0/evaluation/VAL_context_direction_norm_summary.csv` 的fixed_B_rival记录：

| 模型 | 全部槽位平均差异范数 | 有效槽位signed cosine |
| --- | --- | --- |
| B | 7.6097204478153095 | 0.1905449064780334 |
| C | 7.672838701624787 | 0.18971197058317302 |
| D | 10.652394664890776 | 0.28412267781977363 |

这支持“Seed0范数和归一化方向指标同时变化”的描述，不能完全排除尺度贡献，更不是新Seed结论。对同一块的纯正比例放大不会改变余弦，但实际W受原CE训练、不同块可非均匀放大，归一化指标不是独立因果证据。不通过增加范数限制、修改loss或调整0.1来解决解释争议。

`context_scale_direction_comparisons.csv` 标记“诊断损失下降、选中范数上升但平均余弦与方向比例未改善”的兼容模式；该标记只作描述。若运行结果显示尺度风险，原样报告，不据此改方法。

## 5. 保留的局限及待运行项目

- C和D有效辅助监督位置及梯度尺度不同，这是成功Seed0冻结算法的既有差异；没有为了表面公平改变mask或归一化。每轮梯度量级、实际槽位和类别覆盖继续保存。
- 同Seed样本/视图匹配不等于C/D训练期间竞争类或实际相反概念mask相同；竞争类依赖各自当前模型。这是方法的动态组成，实际监督覆盖单独导出。
- TRAIN-L标签是预处理类级属性；三张一致不构成三次独立图片级标注。类级概念准确率不代表图片级忠实性。
- 原1198张VAL主结果不改；已知重复内容的VAL3310单独剔除为1197张敏感性，不能据此选择主结果。
- Seed0是开发种子。新增1–3及整体0–3必须同时完整报告；不能称为四个独立StageA或未经开发的独立测试。
- 当前环境一致性、实际文件SHA、像素/特征/RNG逐批一致、严格权重回放、梯度数值及全部新VAL结果均为**待用户执行确认**。没有伪造已通过的运行记录，也没有新Seed的性能值。

完整用户命令与回传清单见 [README_RUN_BY_OWNER.md](README_RUN_BY_OWNER.md)。本次没有修改核心算法、旧代码、旧权重或旧结果。
