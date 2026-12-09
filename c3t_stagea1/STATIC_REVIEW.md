# 独立StageA1 → B / 原Top-1 C3T：人工静态审查

状态：**PASS_STATIC_WITH_OWNER_RUNTIME_GATES**。只表示源码/协议人工核对后可交付所有者；语法检查、技术检查、模型加载和任何实验 **NOT RUN**，没有新的Seed1成绩。不得把本文件当作运行PASS回执。

## 1. 研究范围与独立性

- 固定StageA训练seed=1；其后B/D各一次微调seed=0。这样相对原StageA0/FT0配对主要改变StageA初始化/训练随机流，而不是同时换FT种子。
- 真正重新构造112×64 Context、共享probability generator、3584→200 head及原空间模块；只加载同一官方ImageNet ResNet34预训练，不恢复任何SSCBM研究checkpoint。
- StageA1全部参数训练100epoch/7400SGD更新；训练BN更新。B/D从其同一个完整endpoint各自初始化，不从旧B/D接着训练。
- 同ImageNet预训练、固定数据划分及同一L600集合仍共享。因此仅补“另一个独立StageA训练随机初始化”，不是独立预训练、独立数据集/划分、独立L抽样，也不自动成为四个独立全流程seed。
- 当前盘点仍只有StageA0真实clean checkpoint。路径/SHA先由新运行产生，不能预填为已存在。

依据：clean_baseline/stagea_seed0.py fresh_model:173–185、train_stage_a:529–622原先固定0；新stagea.py fresh_model/train；common.py source1，强制seed1协议、7400更新、不同原始/最终tensor digest与不同checkpoint SHA。SHA不是单独的独立训练证明，还需保留源快照、全部批收据、SGD更新和BN轨迹。

## 2. 源码复用与最小适配

| 部分 | 原始依据 | 新入口的处理 | 静态结论 |
| --- | --- | --- | --- |
| StageA模型 | clean_baseline/construction.py construct_clean_model；models/construction.py construct_model | 复用构造器，仅用本地严格ImageNet加载替代隐式下载；结构不变 | PASS；需所有者核验权重SHA及450-tensor layout |
| StageA训练损失 | clean_baseline/sscbm.py:79–118 _run_step | 直接调用；CE + 1×合法L BCE + .1×U空间KNN pseudo BCE | PASS；未另写loss |
| StageA随机干预 | clean_baseline/sscbm.py:59–77 _forward | 保留.25与L-only mask；TRAIN-U清零，NaN毒化检查验证不会进入图 | PASS_STATIC；数值待执行 |
| StageA采样/增强 | clean_baseline/cub.py:66–86 load_clean_data | 原ColorJitter、RandomResizedCrop299、水平翻转、Normalize；shuffle/drop_last，4workers | PASS |
| KNN | CleanCUBDataset.nearest_neighbors_resnet:28–41；原verified_knn_cache.py | 使用当前numeric_repair的认证frozen ImageNet50缓存；同local→global映射和原权重；不调用依赖已清理旧目录的cache loader | PASS；不混入StageA0学习特征；owner rehash/array-check |
| SGD/scheduler | stagea_seed0.py:529–584；原configure_optimizers | 原SGD(.01,.9,5e-6)和ReduceLROnPlateau；仍监控最后TRAIN batch loss | PASS；无VAL scheduler/best epoch |
| B模型 | dino_sscbe/method.py:244–288 make_student | 直接调用同一factory；仅在调用范围内将其写死0的恢复依赖转到原generic restore_clean(...,seed=1) | PASS；没有修改旧factory或伪装protocol |
| 严格恢复 | concept_consistent_reweight/native.py:9–39 restore_clean | 仍要求seed1 clean协议、epoch100/step7400、450tensor、strict=True及200×3584头 | PASS；不使用silent strict=False |
| B基础loss | native.py:97–124 base_objective | 直接调用，样本权重恒1 | PASS |
| C3T属性/目标/梯度 | c3t/method.py:133–236 attributes/direction/extra_loss | 原函数复用；只把属性输出记录protocol名字改为新任务名，不改变状态/掩码 | PASS |
| C3T目标/导数检查 | c3t/method.py:299–351 derivative_and_route_gate/magnitude_probe | 原q偏导、Context正负反向梯度、head/p/probability直接梯度缺失检查 | PASS_STATIC；owner TRAIN-only检查尚未运行 |
| 输入流 | concept_consistent_reweight/data.py TrainViews/training_loader；dino method.flip_mask | 复用原FT0 schedule、原0/.5翻转流和对应DINO双视图；逐批核对历史B与当前B/D的图/像素/缓存/RNG收据 | PASS_STATIC；遇不匹配停止，不改种子放宽检查 |
| 评价 | 原evaluation.task_metrics/concept_metrics/compare/infer；dino evaluate.infer_adapter | 同1198末轮native推理与类级概念指标；同112×32 embedding和3584分类头 | PASS；仅both-done后开放VAL |

两处process-local dependency injection：generic strict restore的seed参数；attributes输出记录的protocol常量。只为绕过旧runner写死0的接线限制；不会把seed1权重送入seed0 strict gate，也不会更改损失、模型、GT权限或旧文件。作用域退出即恢复函数绑定。

resolved_protocol.original_B中的Seed0路径是冻结配置模板的原始记录，不是执行时的初始化选择。实际source从新StageA1完成回执绑定，见common.source1和B/D/initialization_and_scope.json；原始config()/runner不会被调用。

原runner还包含依赖历史失败目录和旧报告inventory的专用门禁，不能原样作为Seed1 CLI。新代码不调用其main/fresh_model/train_stage_a，不复制原结果报告；复用ObservedSSCBM、device_batch、finite_gradients、bn_state、state_digest等真实检查辅助函数。

## 3. 必须披露的一项监测差异

原StageA0在每轮末评价VAL和TRAIN-L，再创建相应DataLoader iterator；新任务要求固定末轮且不让VAL进入训练阶段，因此：

- 新StageA1不在中间epoch评价VAL或TRAIN-L；训练完100轮即保存固定权重。
- B/D也全部完成后才统一读取VAL，评价StageA1与两个epoch20端点。
- 优化目标、SGD/scheduler训练loss依据、7400更新预算不变；但删除原评价iterator会改变原来消耗全局RNG的位置。**不能声称新入口与旧StageA脚本仅替换一个seed后逐位完全相同。**
- 没有为了模仿旧RNG而读VAL或虚构评价；无额外采样随机数补偿。这是透明、预先固定的执行协议变化。B和D共用同一StageA1，所以其配对仍不受该差异混杂。
- 与原StageA0跨初始化比较需随结果披露该限制；本实验也不保证跨硬件逐位复现，原cuDNN deterministic=false保持不变。

## 4. 完整固定协议

| 项目 | StageA1 | B / D微调 |
| --- | --- | --- |
| 初始化 | ImageNet ResNet34；其余模块seed1重新初始化 | 同一StageA1 epoch100；adapter零初始化；FT0 |
| 输入/数据 | 原TRAIN4796；任务标签全量合法；认证L600每类3 | 同原TRAIN、L权限；主CenterCrop299、次.5水平翻转 |
| 概念GT | 仅L；U只有来自L的原KNN空间pseudo | 仅primary L BCE；D类属性只用相同L；U targets=NaN |
| 视觉资源 | 原ResNet34；固定ImageNet50 KNN | 冻结ResNet34/FC；复用官方DINOv2 CLS缓存 |
| 模型/表示 | 原SSCBM 112concept×32、head3584→200 | 原B 768→512 adapter，在冻结FC512→1000之前融合；112 native Context模块 |
| loss | TaskCE+1×L BCE+.1×U空间pseudo BCE | F0两视图CE+.05同StageA1 Teacher KL(T1)+.1主视图L BCE；仅D加.1原Top-1 C3T |
| optimizer | SGD lr.01 momentum.9 wd5e-6 | Adam native1e-5/head1e-4/adapter1e-4，betas(.9,.999)、eps1e-8、wd0 |
| 更新 | 100epoch，74步/轮，7400；drop_last=true | 各20epoch，75步/轮，1500；drop_last=false |
| batch/workers | 64/4 | 64/0 |
| 参数/BN | 全部可训练，BN training | 8,287,497 trainable，BN/backbone/fc/spatial frozen；Teacher全冻结 |
| 精度/限制 | FP32，无AMP/新裁剪/新正则 | 原FP32，无scheduler/AMP/裁剪/样本重加权 |
| 评价 | 固定epoch100，不挑最佳；延后统一VAL | 固定epoch20，不挑种子；统一VAL1198及固定1197重复敏感性 |
| TEST | 无入口、无读取 | 无入口、无读取 |

C3T为free-norm Top-1；不引入训练期范数投影、Top-3、S、Patch或新的基础损失。

## 5. 数学与权限一致性

对真实主视图y，r=argmax非y的detach logits；q=sg(W_y−W_r)·(e+−e−)。
可靠状态由同类原3张合法L的一致有效二值属性给出；真实类与r相反、样本本身合法且与真实类状态一致时才进入mean softplus(−tq)。空集保持Context-connected零。其系数固定.1。

条件于固定Contexts，q等于native margin对p_k的偏导。直接辅助梯度进入正负Contexts及其上游adapter；W detach，辅助项不直接更新head、p或probability generator；基础CE/KL/BCE正常更新原训练参数。冻结FC仍允许输入Jacobian回传。未改变范数定义或添加epsilon。

B与D具有相同GT**权限预算**，不是相同有效辅助槽数。D利用合法L构造竞争证据，B不训练该辅助项；B日志中的potential C3T只是只读诊断。真实B更新仅base loss，不含零乘C3T分支。

## 6. 技术验证与正式性能验证分离

所有命令由所有者执行，顺序见README。

技术验证：
- StageA metadata：源码/数据/预训练/KNN SHA、合法L名单、映射/权重，未加载模型。
- StageA check：一次真实TRAIN批、正常/仅U毒化两条图，损失/输出/梯度一致；全部梯度有限；原生重放与BN；SGD配置；**0 optimizer updates**，临时模型不用来初始化正式训练。
- B/D metadata：只有真实StageA1 COMPLETE后可过；同缓存、同FT0 schedule、可靠类属性。
- B/D check：零adapter初始化等价、strict load、原q导数及梯度、合法mask、参数数目；0 optimizer updates。
- 任一失败停止；不自动改容差、补标签、调整loss或增加更新。

正式性能验证：
- 只在所有技术门禁通过、所有者决定运行时进行。
- 新StageA1完整训练；B/D各自重新从该endpoint开始；训练收据验证真实样本/像素/特征/RNG配对与冻结状态。
- 仅末轮评价，报告两者真实值及D−B；正/负结果均保留，不以结果选择重跑。
- 技术PASS不是性能收益保证；本次代码未经执行，所有runtime gate现为NOT RUN。

## 7. GPU/时间/存储估计及风险

| 项目 | 历史依据 | 预估/限制 |
| --- | --- | --- |
| StageA1 | 原StageA epoch_001.json elapsed39.7297秒；epoch_100.json39.6716秒，RTX3090 | 100轮规模约66分钟；旧时间包含每轮报告/评价，新执行可能不同，非新seed实测 |
| B | dino_sscbe/runs/seed0/B/training_audit.json seconds1100.1610 | 约18分钟/1500步，加载/审计开销另计 |
| D | c3t/runs/seed0/D/training_audit.json seconds1275.1199 | 约21分钟/1500步；方向检查开销与设备状态会影响 |
| 合计 | 上述同机规模推算 | 约1.8 GPU小时，建议预留2–3小时含门禁/读盘/评价；不是运行承诺 |
| 显存 | B/D历史peak allocated分别2127707648/2127752704 bytes，reserved约2.66–2.67GB | StageA全网络峰值NOT AVAILABLE，不能用微调数值代替；优先同RTX3090 24GB |
| 新权重 | 原StageA约238MB；B/D各约120MB量级 | 三个endpoint约0.5GB量级，另留日志/快照空间；建议至少1–2GB空闲，既有缓存不复制 |
| DINO成本 | 重用认证双视图缓存与末轮已有VAL缓存 | 不下载、不新训probe、不提取新的TRAIN/TEST特征 |

实施风险：
1. 新runner仅人工静态核对，未编译/自动检查/加载任何模型；必须先由所有者执行门禁，失败保留FAIL回执再修工程问题，不能借机改核心方法。
2. 固定依赖SHA包括旧记录；若源文件或认证缓存被清理/修改，预检会停止，不静默选其它旧模型或重建标签。
3. 官方ImageNet ResNet34/50本地文件必须仍在原缓存路径；没有下载回退。
4. StageA4workers的本机IPC、软件版本、硬件/TF32、cuDNN非确定性可能影响复现；微调环境严格与已认证B缓存环境核对，差异停止。
5. StageA评价调度差异已经披露；一个新增StageA仍不足以给稳定的跨StageA方差/显著性。
6. 已知TRAIN/VAL同字节重复与VAL开发暴露不被新seed消除；1197仅固定敏感性，不改训练集合。
7. 没有承诺StageA1、B或D的新准确率；源数据/模型/旧配置/旧结果保持只读。

## 8. 最终状态

**可交付审计与隔离实现；所有者技术检查未通过前，不进入正式训练。** 主方法、权重.1、冻结规范和预算均未更改。该工作不解决BASELINE_COMPARISON_AUDIT.md标明的外部第三方强基线缺口。

新增目录仅c3t_stagea1/；另新增根目录BASELINE_COMPARISON_AUDIT.md。没有运行shell/Python/CPU-GPU程序、检查、模型、训练、评价或打包。没有创建或声称已有新StageA1 checkpoint。
