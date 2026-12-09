# C3T固定强教师KD：跨初始化配对复现预审

**结论：PASS_MANUAL_STATIC；仅允许进入所有者执行的技术检查。数值认证及正式训练尚未执行，StageA0 KD结果NOT AVAILABLE。**

新增目录`c3t_kd_cross_initialization/`；所有结果写入`c3t_kd_cross_initialization/runs/stagea0_ft0/`。本轮助手只使用IDE阅读/编辑和人工数学核对，没有执行shell、Python、检查、模型加载、训练或推理；没有读取TEST或改写历史checkpoint、结果和论文。

## 1. 问题与现有真实依据

本轮唯一新增实验：StageA0 epoch100、FT0，A=成功DINO-Adapter B+固定强教师KD，B=相同模型/KD+原Top-3 C3T。A不是旧DINO Self-Adapter A。主要终点是B−A的配对任务收益，继而比较StageA1同一差值；不追加其他组或参数搜索。

已有StageA1数据取自`c3t_strong_teacher_kd/runs/stagea1_ft0/evaluation/VAL_metrics.csv:4–5`，不是按实验名称猜测协议：

| 固定端点 | Overall原值 | 正确数 | Macro-F1原值 | Balanced原值 | ClassLevel ConceptAcc原值 | ConceptMacroF1原值 |
|---|---:|---:|---:|---:|---:|---:|
| B_KD | 0.8171953255425709 | 979/1198 | 0.8101946194500375 | 0.8275256132756132 | 0.9279677438588123 | 0.7790222822242231 |
| C3T_KD | 0.8180300500834724 | 980/1198 | 0.811022063591723 | 0.8282061688311688 | 0.9279006677796328 | 0.7812468625024364 |

这是净多1张正确，约+0.0835pp；不能说仅1张图片的预测改变。其来源由`ALL_TRAINING_COMPLETE.json`、`evaluation/EVALUATION_AUDIT.json:68–78,152–160`和`FINAL_VAL_COMPLETE.json`绑定。当前缺少StageA0新结果，不能预称C3T在KD下具有稳定独立收益。

## 2. 初始化、教师与历史端点身份

| 对象 | 实际项目路径 | 历史SHA256 |
|---|---|---|
| 新学生及基础KL教师 | `clean_baseline/runs/stagea_seed0_numeric_repair/clean_sscbm_seed0_final_epoch100.pt` | `84241643d9765c529fff2eacbc64fa124aedb2211db6015f06fb9dedc5398b8c` |
| 原StageA0 B epoch20 | `dino_sscbe/runs/seed0/B/model_epoch20.pt` | `39600ff064b927fce36dfdbac6cdbd7327794b8c584d8d31c50a072fa2062eb7` |
| 原StageA0 FT0 Top-3 M | `multi_competitor_c3t/runs/stagea0_ft0123/finetune_seed0/M/model_epoch20.pt` | `94ebf0fb2aefd52068b599f18b724a7d35454336d5ac8cb026fe76e5d03c87d4` |
| 固定外部probe epoch100 | `rced/runs/seed0/teacher/probe_epoch100.pt` | `728ab0caadaa62d953a9ed3bbb026f2b19fc3df64fd85a4a82dd212e5bf538d9` |
| 两组共用的外部TRAIN双视图目标 | `c3t_strong_teacher_kd/runs/stagea1_ft0/TRAIN_TEACHER_logits_two_views.npz` | `f8b8da6f610b99e78126096999d4f3488d03c855254aab0d09d902e6b32bf55f` |
| 已完成StageA1 B_KD | `c3t_strong_teacher_kd/runs/stagea1_ft0/B_KD/model_epoch20.pt` | `14f23fcf5b0a30a64fd1aba24bb4f9f5570f7719aae24e5eb875f50231a3c62d` |
| 已完成StageA1 C3T_KD | 同运行目录`C3T_KD/model_epoch20.pt` | `b7ea77bef55115ba14a85250453f436a5e5e360fcab1d8804c49ee82d03943a3` |

这些是读取的历史记录，当前文件字节摘要仍由所有者preflight核对。StageA0来源`SSCBM_CLEAN_STAGEA_SEED0_NUMERIC_REPAIR_PROVENANCE.json:1–12`记录Seed0、100epoch、7400updates、无历史checkpoint加载/TEST访问、固定末轮。StageA1的独立初始化为不同的`c5328b6e…`权重，本轮不加载它初始化新学生或基础教师。

原B完成记录见`dino_sscbe/runs/seed0/ALL_TRAINING_COMPLETE.json:4–16`；原M见`multi_competitor_c3t/runs/stagea0_ft0123/ALL_TRAINING_COMPLETE.json:12–21`及FT0 M的`training_audit.json:1–33`。两者的初始化state摘要为`219612b5…`、scope摘要为`57daf8c0…`、adapter初始摘要为`f7aa1a87…`，缓存和schedule分别为`93d55e1b…`及`3f02120b…`。新代码逐项验证，不从这些epoch20权重追加训练。

## 3. 真正复用的源码与唯一变化

- `c3t_kd_cross_initialization/method.py::forward/gradient_audit`仅做A→B_KD、B→C3T_KD名称映射，调用**已执行成功**的`c3t_strong_teacher_kd/method.py`原函数。
- 该原函数调用`c3t_stagea1_top3/common.py::forward:208–215`和`c3t_stagea1/finetune.py::forward_loss:59–87`。这些forward只消费传入的学生/教师，不加载StageA1权重；新入口传入的两者都严格来自StageA0。
- 新`common.py::make_student`直接调用`dino_sscbe/method.py::make_student:244–288`的DINO模式B；不调用make_student1，不把Seed0元数据改名成Seed1。
- 新check/train显式使用`restore_clean(c, source, 0, device)`作为基础KL教师；`concept_consistent_reweight/native.py::restore_clean:9–39`核对Seed0协议、epoch100/7400、450项完整state、112×32和200×3584 head并strict加载。
- 原`c3t_stagea1_top3/common.py::scope_and_optimizer:188–205`是参数/Adam构造工具，无StageA权重加载；本轮复用它并传入原StageA0 B的scope/adapter证据。
- 新训练循环只负责StageA0 A/B身份、独立输出与配对receipt；模型、损失、数据变换、梯度诊断及优化器数学直接复用。旧文件不编辑，不动态改写旧训练函数或伪造checkpoint标签。
- `common.py::register`对成功StageA1 KD RUN的全部来源逐个验证当前文件/冻结快照SHA；另验证历史StageA0训练入口，保存新的源码快照和RUN。

## 4. 固定数学与梯度

学生仍为冻结ResNet34 pool512 + 原768→512 DINO残差 → 冻结FC1000 → 112个context生成器(各64维) → 原共享概率p112 → 正负context各32维 → `z=e−+p(e+−e−)` → flatten3584 → 原c2y200。外部probe只给训练目标，不进入学生推理。

\[
L_{base}^{(0)}=\tfrac12(CE_a+CE_b)+0.05KL_{StageA0,T1}+0.1BCE_{primary,L},
\quad L_{KD}=\frac{4}{2n}\sum_{i,v,c}q^T_{ivc}(\log q^T_{ivc}-\log q^S_{ivc}),
\]
\[
q^T=\mathrm{softmax}(\mathrm{sg}(t)/2),\quad q^S=\mathrm{softmax}(s/2),
\qquad L_A=L_{base}^{(0)}+L_{KD},\quad L_B=L_{base}^{(0)}+L_{KD}+0.1L_{Top3}.
\]

KD逐类求和、2n个实际视图平均、T²只乘一次；`rced/method.py::kd_loss:301–304`的稳定log_softmax/log_target实现不变。logit梯度是`2(qS−qT)/(2n)`；教师目标detach，学生p/z/contexts/head不断图。新增KD经head和native概念模块回传到原adapter；原ResNet、FC权重及BN冻结，但FC保留输入梯度。

Top-3来自当前学生主视图非真实类稳定排序；rival与辅助W停止梯度。q=`(W_yk−W_rk)·(e+−e−)`，t为合法可靠相反属性符号；仅原TRAIN-L、有效且匹配真实类状态的位置监督，按**全批有效三元组均值**计算softplus(−tq)。空集安全零，不填伪标签。

直接源码：`multi_competitor_c3t/objective.py::select_rivals:8–19; reduce_terms:22–59; evidence:62–83; route_gate:103–137`。C3T不直接更新p/probability generator或head；这些由CE/KL/KD更新。C3T经正负context及上游adapter回传，头仍在原CE/KD中正常训练。A虽计算潜在C3T诊断量，但实际系数为0，不是第三个训练臂。

## 5. 监督、视图、随机性和资源公平性

- 原TRAIN4796张全部任务标签；仅原认证L600、每类3名的112维概念标签。新`prepare`调用原`rced.method.load_train`和`c3t.method.attributes`，保持U目标NaN、原概念顺序及可靠一致属性规则，不按新类别编号猜L成员、不读VAL/TEST GT构建目标。
- 属性为预处理class-level代理标注，不是三次独立图片证据。原StageA0与StageA1的属性矩阵SHA相同。概念顺序JSON元数据格式不同不影响槽位语义：新StageA0按历史StageA0版本严格匹配，跨初始化匹配源映射和属性矩阵，不谎称不同JSON文件字节相同。
- 两臂及两次初始化使用同一FT0 schedule和CenterCrop299主视图/同crop随机水平翻转次视图；原学生归一化mean0.5/std2。原图/翻转DINO CLS缓存同一份，目标也同一份。教师CLS不经过学生adapter LayerNorm，不把原图目标用于实际翻转视图。
- 新`check`用同一冻结probe重放真实首批2n视图目标，检查原始/翻转选择；复用原frozen_probe的CPU/CUDA fork及Python/NumPy恢复，记录构造消耗及恢复后的RNG摘要。正式训练不构造外部probe。
- 两臂各20epoch×75updates、batch64、Adam；native1e-5/head1e-4/adapter1e-4，betas(0.9,0.999)、eps1e-8、weight_decay0；无AMP、scheduler、额外参数、norm控制或梯度重标定。
- 学生可训练参数8287497，adapter395264。每臂95920次物理图片曝光、191840次视图曝光、L BCE12000张次/1344000元素；预算不因C3T有效槽数变化而增加。
- 每批匹配原StageA0 B/M的样本、视图种子、两视图像素、flip、DINO特征及RNG；preflight还匹配StageA1 B_KD同一FT0输入流。新B另逐批匹配新A的teacher目标摘要。具体字段沿用原MATCH_FIELDS。
- 分项梯度每epoch首批记录；全部批次记录总梯度、Context范数、监督覆盖及原Top-3冲突诊断。这些仅诊断，不调整loss。真实零范数/无定义余弦按原规则报告，不据此调参。

外部目标缓存可合法跨初始化复用，是因为它仅依赖同一官方DINO/probe与同一TRAIN视图，**不依赖学生StageA权重**。其SHA、教师身份、source cache、ID/label/图片SHA全部匹配才复用；这不意味着旧学生native特征或D-CGFS合成缓存也兼容。没有新DINO提取、probe训练、集成或TTA。

## 6. 技术门槛与权限审查

人工源码结论PASS，以下数值事实仍须所有者运行，不能从旧PASS推定新PASS：

1. 原StageA0 B/M的初始state、零adapter输出、首批不含新KD的loss及模块梯度重放。
2. 原Top-3/K1一致性、重复不变性、mask/empty set、detached W/rival及正负context梯度。
3. KD方向、T²、两视图平均、极端logit稳定性、解析logit梯度与实际native参数梯度。
4. 原图/真实翻转teacher目标、teacher权重冻结、RNG恢复、U目标0/1/NaN污染时基础loss及梯度不变。
5. 两臂初始化相同；optimizer state为空、更新数0、参数/BN不变。技术检查模型不带入正式训练。

新TECHNICAL_PASS绑定新RUN/preflight/StageA0标记和同一teacher目标SHA。旧StageA1技术记录只认证共用的teacher目标来源，绝不复制成新学生技术PASS。

直接复用成功KD的Guard与可选SDK探测隔离；写入仅新目录，网络/子进程/TEST禁止，VAL在两端点完成前不可读。入口在Guard前只读固定配置和注册元数据，无数值/模型预导入。模型/缓存/source不符时记录FAIL并上锁，无自动重试、续训、改容差或换参数。

## 7. 评价和可得结论

固定epoch20，两个端点均完成后仅对新A/B运行原视图VAL推理；每批从native z重建head核对，无probe预测旁路。StageA1仅认证、复用既有保存数组，不重新选择模型或推理。

核对旧StageA1 EVALUATION_AUDIT、预测NPZ及checkpoint摘要；严格匹配1198个image_id、label、图片SHA/顺序，再用同一函数重算旧指标并要求与原CSV一致。不能严格配对则停止，不拼接。

输出四组Overall、Macro-F1、Balanced、Worst、ClassLevel ConceptAcc/MacroF1；两次B−A的corrected/worsened/net、200类、112概念、逐图预测；以及1197固定剔除VAL3310的敏感性。`CROSS_INITIALIZATION_GAIN_COMPARISON.csv`给出两次配对增益之差，不用四舍五入后的81.72/81.80相减。

当前关注C3T在**相同KD条件**下的附加收益。上一轮“相对无KD Top-3提升1pp”不作为本轮标准。新StageA0 B−A为0或负时明确报告无额外任务收益并停止；不改KD/Top-K。若只有Overall正向而Macro-F1不改善，则报告指标不一致；概念指标代价单独披露。

即便两个初始化均为正，也只证明这两对FT0的方向结果；不能把净多1张等小差值称为稳定、显著或实际有意义的增益。只有两套独立StageA、每套一个FT0，不能称四个独立全流程种子。跨初始化同时改变学生和基础KL教师，收益差异不能独立因果归因于某一项。

保留已知TRAIN3340/VAL3310同内容重复，不声称主VAL内容独立；1197口径预先固定。ClassLevel指标不等于图片级概念忠实性，干预能力NOT AVAILABLE。本轮不访问TEST，也不声称项目历史从未使用TEST。

## 8. 交付、命令与成本

完整命令及回传清单见`c3t_kd_cross_initialization/README_RUN_BY_OWNER.md`：依次preflight → check → train(A/B) → evaluate。技术检查失败不得正式训练。本次未执行其中任何命令。

仅新增两个1500updates训练端点，不训练StageA或教师、不重新提取DINO；技术检查增加一次冻结probe首批验证及VJP审计。运行时间/显存未实测，训练后保存实际值，不虚报预计秒数。已有完整StageA1运行目录须保留本机，轻量ZIP不能替代其中的目标数组和身份文件。

新主结果目录为`/home/ubuntu/PycharmProjects/SSCBM-D-CGFS/c3t_kd_cross_initialization/runs/stagea0_ft0/evaluation/`。旧论文、方法、权重及结果不覆盖。
