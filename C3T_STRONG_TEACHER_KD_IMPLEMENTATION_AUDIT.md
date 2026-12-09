# C3T Strong Teacher KD：固定实现审查

**人工静态审查：PASS_STATIC。运行时技术认证：PENDING_OWNER_EXECUTION。当前没有新训练成绩，也没有生成TECHNICAL_PASS。**

唯一新增实验目录为`c3t_strong_teacher_kd/`。本次只通过IDE阅读和编辑文件；未运行shell、Python、编译、lint、自动检查、模型加载、推理或训练，未访问TEST数据/预测。旧源码、checkpoint、RUN、失败记录及结果均未修改。

## 1. 已批准方案的落实

前一预审中的HOLD已由所有者明确批准的方案解决：**基础KL教师使用同一冻结StageA1 epoch100**；外部KD固定T=2、系数1.0、包含T²，两个实际视图取均值。本报告记录这一批准，不重写原预审报告或历史协议。

| 项目 | 实现 | 人工审查 |
|---|---|---|
| 新端点 | 仅`B_KD`、`C3T_KD` | PASS |
| 初始化 | 同一个StageA1 epoch100，FT0；不是StageA0或已微调B/M | PASS，运行时严格身份认证待执行 |
| 基础教师 | `restore_clean(..., seed=1)`，全冻结，双视图同输入 | PASS |
| 外部教师 | 固定官方ViT-B/14缓存CLS + 原epoch100 `Linear(768,200)` | PASS，当前字节/数值认证待执行 |
| 外部KD | `rced.method.kd_loss`原函数，T2/T²/类别求和/2n均值，权重1 | PASS |
| C3T | 原`multi_competitor_c3t.objective` Top-3全批有效三元组均值，权重0.1 | PASS |
| 网络及基础损失 | 调用原工厂和原函数，不重实现模型或base loss | PASS |
| 数据/预算 | 原L600、原TRAIN4796、原FT0顺序及两视图，20epoch/1500updates | PASS，逐批receipt认证待执行 |
| VAL/TEST | 两新端点完成后才开放VAL；无TEST入口 | PASS，Guard运行记录待生成 |
| 原结果保护 | 原文件只读；新文件独立目录、排他写入及FAIL锁 | PASS |

## 2. 文件和真实复用关系

| 新文件/函数 | 负责内容 | 直接复用的原始实现 |
|---|---|---|
| `run.py::main` | 四阶段固定入口；仅train支持两个固定arm | 调度层，没有新模型 |
| `common.py::prepare` | TRAIN身份、合法权限、缓存/顺序及原B/M合同核对 | `c3t_stagea1.common::train_inputs/source1`；`c3t_stagea1.finetune::inputs` |
| `common.py::register` | 核对历史RUN+source_snapshot；注册新源码快照，拒绝覆盖 | 原SHA/排他写入工具 |
| `teacher.py::metadata/frozen_probe/make_targets` | 教师来源、严格probe加载、RNG隔离、真实双视图TRAIN logits | 原官方身份/feature/probe审计和冻结缓存 |
| `method.py::forward` | 只改变最终总损失，加入固定双视图KD | `c3t_stagea1_top3.common::forward`及`rced.method::kd_loss` |
| `method.py::gradient_audit` | 分项VJP、模块范数、梯度冲突、C3T梯度路由 | `c3t.method::grad_groups`、原Top-3 `route_gate` |
| `check.py::algebra/execute` | KD数学检查及TRAIN-only真实初始技术检查 | 原Top-3代数fixture、K1一致性、原生路径检查 |
| `train.py::execute` | 新arm输出及记录、原有epoch/batch/Adam顺序、固定末轮保存 | 原TrainViews、training_loader、make_student1、scope_and_optimizer、Top-3 diagnostics |
| `evaluate.py::load_model/execute` | 四个冻结端点单独推理、旧B/M重放、配对整理 | 原`dino_sscbe.evaluate::infer_adapter`、原task/concept metrics及compare |
| `guard.py::Guard` | TRAIN/VAL分阶段读取、禁止外部写入/TEST/子进程/网络 | 已审查的SDK可选探测验证纯函数；不运行TTA实验 |
| `protocol.json`、`README_RUN_BY_OWNER.md` | 固定配置、依赖、运行顺序和回传清单 | 历史StageA1/B合同只读 |

训练循环需要独立写出新arm身份、KD审计及checkpoint字段，因此没有直接调用会固定写`M/`的原`c3t_stagea1_top3.train::train`。其epoch/batch/optimizer顺序逐项沿用，并逐批对照历史B/M receipt；网络、数据变换、优化器构造及基础损失直接调用原函数。

原始证据位置：

- `c3t_stagea1/common.py::make_student1:344–353`：原B工厂定向严格恢复Seed1，未改权重含义。
- `dino_sscbe/method.py::make_student:244–288`：768→512零初始化残差、冻结512→1000 FC、112组64维context、32维正负embedding和3584→200 head。
- `c3t_stagea1/finetune.py::forward_loss:59–87`：同视图StageA1教师、原F0 base及合法GT权限。
- `concept_consistent_reweight/native.py::base_objective:97–124`：原CE/基础KL/主视图L概念BCE。
- `multi_competitor_c3t/objective.py::select_rivals:8–19; evidence:62–83; reduce_terms:22–59; route_gate:103–137`：原竞争类、mask、损失和梯度。
- `c3t_stagea1_top3/common.py::scope_and_optimizer:188–205; forward:208–215`：原参数组、Adam及Top-3总损失构造。

为匹配历史输入身份，复制生成的`FINETUNE_INPUTS.json`保留原合同的`protocol`与`arms=[B,D]`字段；它是历史数据合同，不表示训练原B/D。本次实验身份始终使用新RUN协议和`B_KD/C3T_KD` checkpoint字段。

## 3. 固定计算路径、损失和梯度

学生路径完整保留：冻结ResNet34 avgpool512 → 加原DINO adapter残差 → 冻结原FC1000 → 112组context64 → 原共享概率生成器p112 → 正负context各32 → `z=e−+p(e+−e−)` → flatten3584 → 原线性c2y200。

两个实际视图拼成2n行。`method.py::forward:6–21`调用原Top-3 forward取得原生输出及base；再调用原稳定KL：

\[
L_{KD}=\frac{4}{2n}\sum_{i,v,c}q^T_{ivc}(\log q^T_{ivc}-\log q^S_{ivc}),\quad
q^T=\mathrm{softmax}(\mathrm{sg}(t)/2),\quad q^S=\mathrm{softmax}(s/2).
\]

\[
L_{B\_KD}=L_{base}+L_{KD},\quad
L_{C3T\_KD}=L_{base}+L_{KD}+0.1L_{Top3},\quad
L_{base}=\tfrac12(CE_a+CE_b)+0.05KL_{init,T1}+0.1BCE_{primary,L}.
\]

实现为`reduction='batchmean'`、类别维求和和`log_target=True`。没有第二次乘4、没有额外除200、没有把两视图loss直接相加，也没有先平均学生预测再计算KD。外部教师覆盖全部TRAIN任务样本，不按教师正确率筛选。

KD的logit梯度为`2(qS−qT)/(2n)`，通过head、z、p/正负contexts及冻结FC输入回到adapter。head在KD分支保持可训练；外部teacher及target停止梯度。原基础KL教师由`no_grad()`产生同视图目标。

Top-3仍从学生**主视图**取最高3个非真实类，rival停止梯度，head的W在辅助分支detach。q=`(W_yk−W_rk)·(e+−e−)`，合法mask、符号和全批三元组分母均调用原实现。它不直接更新p、probability generator或head；CE/KL/KD维持这些模块的正常训练。新增分支没有重复叠加旧Top-1损失。

`B_KD`也计算Top-3潜在量，供公平审计，但其系数在训练总损失中为0；日志明确写`potential_only`。不得把这些诊断梯度称为B_KD实际收到的C3T更新。

`method.py::gradient_audit`在技术检查及每epoch首批记录base、KD(权重1)、C3T(权重0.1)的模块范数、相对base比例及两两内积/余弦。这里只观察，不投影、不裁剪、不重标定梯度。范数为0时余弦记null。后续训练允许合法零梯度，技术检查则要求初始代表批次的KD context/probability/head/adapter Linear路径有效。零初始化Linear导致adapter前置LayerNorm初始梯度为0是允许的。

## 4. 教师身份、双视图与RNG

`teacher.py::metadata:7–56`核对固定官方commit、官方权重SHA、官方源码逐项SHA、TRAIN特征/manifest/logits及probe审计。`frozen_probe:59–94`还核对epoch100/1900、768→200结构、state keys、FP32/finite、训练配置、源特征摘要，并`strict=True`加载；不允许随机初始化后继续、不替换教师或重新训练。

本轮固定身份：

- StageA1初始化与基础KL教师：`c5328b6edef10b7dadfcdab0051dc0a6e03d70e8eab10b4a99e08ce072c3f626`。
- 官方DINO权重：`0b8b82f85de91b424aded121c7e1dcc2b7bc6d0adeea651bf73a13307fad8c73`。
- 外部probe epoch100：`728ab0caadaa62d953a9ed3bbb026f2b19fc3df64fd85a4a82dd212e5bf538d9`。
- 现有TRAIN双视图CLS缓存：`93d55e1b53acfbd6c7396a2e18c80574eede90b152c5fd7a1ed38b242c110ecd`。
- 冻结原StageA1 Top-3 M：`fda90896a69c8052b7d0db8644aec2ec4e607fe94a1b9271004ea72d0e3714d1`。

上述为历史记录中的预注册身份，不是本次助手运行重新计算的摘要。

`teacher.py::make_targets:97–141`仅在技术检查中用现有真实原图/翻转CLS生成两套TRAIN logits。先验证原图features、image_id、label与历史缓存完全对应，再重放原图TRAIN logits及其argmax；翻转CLS独立送同一probe。正式训练的`method.py:12–16`与学生采用相同flip_mask选择第二视图目标。技术检查同时用live probe作用于学生实际hD验证目标一致性。不能复制原图logits冒充翻转目标，不能把学生adapter LayerNorm输出送入probe。

probe构造在CPU及选定CUDA设备的`torch.random.fork_rng`内进行，同时保存/恢复Python及NumPy状态；记录构造内的前后摘要和退出后的完整RNG摘要，要求退出后严格恢复。整个目标生成过程也检查RNG不变、probe参数/梯度不变。正式训练只读取已认证目标缓存，**不再构造外部probe**，因此不会额外消耗学生随机流。

这只认证当前缓存和固定probe，不把官方本地SHA称为官方签名，也不声称外部预训练LVD142M与CUB完全无重叠。教师原图TRAIN100%为样本内拟合；翻转准确率、T2分布熵及最大概率由所有者技术检查产生并如实记录，不用这些统计再筛选数据或修改配置。

## 5. 初始化、数据权限、预算及隔离

- `common.py::prepare:174–200`复用原L600成员认证、112维顺序、数据变换、TRAIN任务标签和FT0 schedule；新输入合同与已完成B/M严格相同。三个合法L成员构造属性的原实现保留，TRAIN-U概念目标保持NaN。
- `train.py::execute:27–181`分别恢复同一StageA1，configure_numeric(0)，调用原make_student1/scope_and_optimizer。8287497个学生可训练参数，其中原adapter395264；新增学生参数0。probe153800参数全冻结，且只用于目标生成。
- 每臂20epoch×75步、batch64/drop_last=false，共1500次Adam更新；native1e-5、head1e-4、adapter1e-4、betas(0.9,0.999)、eps1e-8、weight_decay0。无AMP、scheduler、gradient clipping、norm projection或自适应loss权重。
- 每臂95920次物理图片曝光、191840次视图曝光；L BCE曝光12000张次、1344000个概念元素；只作用于主视图。冻结原backbone/FC/BN及未参与native的分支，保持原B推理路径。
- 每批核对历史B和M的indices、view_seeds、主次像素、flip_mask、实际DINO特征、RNG摘要；新C3T_KD还逐批核对B_KD的同一组字段及外部teacher目标摘要。不是仅声称“设置同seed”。
- 技术检查不调用optimizer.step，不保留`.grad`，要求optimizer.state为空及学生、基础教师、probe参数/BN前后不变。技术检查的模型不用于正式训练初始化。

`guard.py`在数值依赖导入前生效，精确授权TRAIN/认证元数据，输出写入仅限新run目录。VAL相关pickle、缓存及旧预测只在两端点完成后由evaluate切换权限。网络、Popen、system及TEST数据入口始终禁止；未全局放开子进程或关闭Guard。

已知NumPy `lscpu`、Matplotlib `fc-list --help`仅按已审查的SDK路径/函数/参数及AST fallback验证，在Popen之前触发原库OSError回退并留日志；复用`c3t_fixed_tta/import_boundary.py`的纯验证函数，不加载TTA实验或修改任何历史模型。其他调用仍被阻止。入口在Guard前只读取固定配置/解析目录和导入标准库调度工具，不预导入数值/模型依赖。

## 6. 四阶段门槛

1. **Preflight**：核对当前源码与多个历史RUN/source_snapshot、权重文件SHA、TRAIN成员/图片摘要、教师来源及输入合同；生成本run快照和`PREFLIGHT_PASS.json`。此时不构建模型。源码/协议变更后禁止复写RUN。
2. **Check**：调用原Top-3代数fixture（仅更换其源码记录供应器，不改变数值fixture），再验证KD方向/T²/双视图均值/重复不变性/极端logit有限性；真实TRAIN检查严格初始化、原生logits、同视图teacher目标、原B/M首批loss及梯度重放、Top-3/K1一致性、detached head/teacher、U目标0/1/NaN污染的基础loss/梯度不变性、合法mask及冻结状态。
3. **Train**：必须有与当前RUN、preflight、teacher目标缓存及审计摘要完全匹配的`TECHNICAL_PASS.json`；两臂单独初始化，固定末轮，逐批输入对照。
4. **Evaluate**：必须先有两个完整epoch20/1500端点及completion gate；严格恢复四个模型，重放原B/M全部1198×200预测及指标，才输出新比较。无TEST路径和best epoch接口。

FAIL均保留并建立`FAIL_LOCK.json`，没有自动重试、清理、续训、换run-tag或修改容差的路径。已完整且身份不变的端点可只读复用，新增优化步数为0；部分输出不能冒充完成。

## 7. 评价与结论边界

主要参考为独立StageA1 FT0 Top-3 M：已冻结Overall78.1302%，Macro-F1原值`0.771593549097961`。它不是StageA0四种子Top-3均值或StageA1 Top-1。新结果一律NOT AVAILABLE，直到所有者真实运行。

输出四组Overall、Macro-F1、Balanced、Worst、ClassLevel ConceptAcc/ConceptMacroF1；比较C3T_KD−M、B_KD−B、C3T_KD−B_KD及固定M−B；包含逐图纠错/恶化/净变化、200类及112概念明细、1197重复敏感性。原B/M checkpoint与保存预测无法严格对应时停止，不拼接结果。

目标至少+1.0pp只用于预注册裁决，不用于搜索。若KD设置下C3T_KD不超过B_KD，不能把KD收益归因于C3T附加机制。若任务提高但概念指标下降，结果JSON和表格完整披露。干预能力为**NOT AVAILABLE**，未额外注册Oracle实验，不能宣称概念忠实性或干预能力提高。

保留TRAIN3340/VAL3310同内容重复限制，1197敏感性固定剔除3310；不声称主VAL完全内容独立。项目历史访问过TEST，本轮不读取。单个StageA1 FT0的差值及2×2描述性交互不等于因果机制或统计显著性。

## 8. 执行和回传位置

四阶段完整本机单行命令及可选分臂命令见`c3t_strong_teacher_kd/README_RUN_BY_OWNER.md`。本次未执行任何命令。

全部新结果：`/home/ubuntu/PycharmProjects/SSCBM-D-CGFS/c3t_strong_teacher_kd/runs/stagea1_ft0/`；主表和报告在其`evaluation/`。README列出了完整回传文件清单，模型和视觉特征等大文件可保留本机。

技术检查会加载学生/基础教师/probe，生成TRAIN-only目标；不运行官方DINO编码器的新特征提取或训练probe。正式训练只新增两个1500updates端点。诊断VJP会增加训练期审计开销，现阶段时间/显存数值未实测，运行后记录。末轮对四端点分别推理，部署仍为单模型原视图；计时明确排除已缓存DINO提取，不把它当端到端延迟。
