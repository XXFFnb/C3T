# C3T极性监督必要性消融：方法预审

日期：2026-11-16。静态结论：**PASS_WITH_OWNER_NATIVE_GATE_PENDING**。CPU实际检查状态以 `runs/stagea0_ft0123/ALGEBRA_PASS.json` 为准；尚未执行原生模型或正式实验。

CPU数学检查已由配置的 `.venv/bin/python` 真实执行并返回exit0/PASS：合成fixture中D/FLIP/SHUFFLE均330个有效位置，FLIP改变330个符号、SHUFFLE改变168个；原D损失和参数梯度严格相等，解析梯度、私有RNG、空集和权限检查通过。该fixture的RANDOM_RIVAL有效位置为0，已如实保留，仅证明这次重算及空集处理；不能说CPU已证明该组在真实TRAIN上的有效梯度或覆盖。原生固定L/U面板另检查非空合法证据，仍为PENDING。

修复前版本的CPU语法、导入与绑定smoke已实际通过，原记录为 `runs/stagea0_ft0123/CPU_IMPORT_SMOKE.json`：9个Python文件可解析，3组×4种子的12个入口均绑定到原训练函数同一个代码对象，原模块globals未被修改；没有调用训练函数、加载真实模型、执行optimizer update或读取TRAIN/VAL/TEST。下述访问登记修复后，该旧smoke与旧RUN一起归档，不作为新runtime的执行证明；这个PASS也不替代原生技术检查或性能验证。

首轮CPU执行未通过：测试夹具把样本权重设成float64，原F0 `base_objective` 的归一化检查使用默认float32，产生dtype不匹配。未修改原函数、数学公式、实验超参或容差；只将CPU夹具的样本权重改为原F0使用的默认float32，Context/梯度代数仍用float64。原FAIL、FAIL_LOCK、访问记录及修复前源码完整保存在 `runs/CPU_ALGEBRA_ATTEMPT1_DTYPE_FAIL_20261116/`，随后新执行通过，没有伪造或覆盖旧FAIL。

## 原生预检F0访问登记修复（2026-11-16）

所有者运行在 `runtime.py::prepare -> multi_competitor_c3t.method.config -> c3t_finetune_seeds.method.config -> c3t.method.config -> dino_sscbe.method.config` 处停止。最后一层 `dino_sscbe/method.py::config` L70–74固定了F0身份，L87–88调用 `rced/method.py::sha` 对C0/F0读取字节核验SHA256。原 `runtime.py::context` 已登记C0，却漏掉这个F0文件。现有DENIALS与EXIT记录显示：只有一次F0文件open拒绝，原生入口停在 `native.py::execute` L10的prepare调用，尚未进入该入口的模型构造或TRAIN读取；不是数值检查已通过，也不是checkpoint损坏。

最小运行修复仅在 `runtime.py::context` 加入该**单一精确路径**，先核对历史协议中的路径及固定SHA256。没有放行F0目录、其他checkpoint、VAL、TEST或外部进程；F0仅由原配置函数读取以核验身份，不作为本实验初始化、教师或训练输入。原Guard、历史源码、模型、损失、数据权限、预算及全部容差保持不变。

旧RUN已经登记旧runtime，不能直接删FAIL_LOCK后重跑，也不能修改旧RUN的源码哈希。新增 `runtime.py::archive_failed_native_preflight` 仅供所有者显式调用：只识别本次精确的F0访问失败及其完整退出审计，核对旧源码快照和未改变的CPU数学源码，拒绝存在技术PASS、TRAIN预检产物、模型张量或正式端点的目录；然后将整个失败目录原样改名归档，逐文件复核哈希，额外写入ARCHIVE_RECEIPT。旧RUN、FAIL、FAIL_LOCK、SDK访问记录和CPU记录均保留。该入口不导入数值库、不加载模型，不生成任何PASS，也不自动开始检查或训练。

归档之后由所有者重新执行algebra及完整native检查；新RUN登记修复后的真实源码。当前新runtime仅完成了人工静态复核，大模型未执行此次修复的归档、CPU检查、原生检查或训练。原生0更新门禁仍为**PENDING**，只有其真实通过才能正式训练。具体恢复命令见README。

研究对象是无外部KD、原DINO-Adapter结构上的正确极性Top-1 C3T。原四个D端点保持冻结，不重训。新分支只有FLIP、SHUFFLE、RANDOM_RIVAL，全部从同一StageA0 epoch100、各FT0–3独立开始。

源码依据：`c3t/method.py::direction/extra_loss` L199–236；`derivative_and_route_gate/magnitude_probe` L299–351；`c3t/train.py::train_arm`；`c3t_finetune_seeds/train.py::train_arm` L21–377及其protocol；`multi_competitor_c3t/objective.py::evidence/reduce_terms`、`method.py::seed_inputs/data_bundle`、train/check/evaluate。后者仅复用四种子数据认证/配对经验，**不使用Top-3损失、S权重或其模型作为本次D**。

## 固定公式与梯度

`r=argmax_{r!=y} stopgrad(logits_primary[r])`，`v=stopgrad(W_y-W_r)`，`q=v·(e_positive-e_negative)`。可靠属性仅由合法TRAIN-L600、每类原3张一致二值属性构建；mask同时要求primary-L、有效目标、两类可靠相反状态、目标与真实类属性一致。原实现的向量名是`w`，本分支另提供`v`别名。

对有效位置E，`L=mean_E softplus(-t*q)`；输出Context梯度为 `-(t/|E|)*sigmoid(-t*q)*v`，负Context梯度与之相反；W和r停止梯度，独立probability generator/head不接受该辅助分支的直接梯度。上游Context generators和原DINO adapter保留原梯度连接。空E返回原连图零，不制造标签。

FLIP仅改有效位置`t -> -t`；其q梯度与D之差为`t/|E|`，Context梯度之差为`t*v/|E|`。一般不是等幅反向梯度，不能宣称梯度范数已匹配。

SHUFFLE只将同批全部有效位置的符号按row-major展平后进行一次随机置换，保留正负总数；私有CPU生成器由FT seed、epoch、step及固定purpose确定。不强制改变、不重试。全同号、空集或碰巧不变时，必须记录未改变。数学测试使用预先构造的混合符号fixture验证改变符号会改变梯度，不以实际训练batch的结果反复抽样。

RANDOM_RIVAL均匀抽取0..198，再将大于等于y的值加1，得到非y的199类均匀分布；不据VAL或覆盖量重抽。按新r重新计算mask/t/v/q，分母仍是该组真实有效位置数。覆盖差异属于该消融的混杂因素，须完整报告。

**D/FLIP/SHUFFLE的mask/q/r相等是同一模型状态下的恒等性**。训练后参数/当前rival会分化，不能声称跨端点每一步mask仍相等，也不能冻结历史D的rival去强行匹配覆盖。损失系数都为0.1；不引入梯度归一化、投影或范数限制。

## 协议与复用

原B结构：冻结ResNet34 pool512，与官方冻结DINO CLS768经原LN+Linear768→512的残差融合，经冻结原FC512→1000、112组原Context/p、112×32 native embedding和c2y200类。没有新增参数、分类捷径、KD或合成样本。

原CE双视图均值、StageA0冻结教师KL(T=1、0.05)、主视图L600概念BCE(0.1)、原Adam与学习率、20epoch/1500更新、冻结骨干/FC/BN均不变。TRAIN4796和原CenterCrop299/实际随机flip CLS缓存、原seed对应schedule全部复用。不得读取U concept GT、VAL训练目标或TEST。

实施方式将直接复用原 `c3t_finetune_seeds.train.train_arm` 的代码对象，使用独立全局字典绑定新objective和记录回调，不改原模块全局变量或源码。循环内部保留arm=`D`用于原Context路由；新路径/protocol/auxiliary_loss/外层variant身份严格区分FLIP等新端点，绝不能把它们当作正确D。每步与同seed原D和原B的输入/像素/特征/RNG凭据核对。

交付实现：`runtime.py::prepare/register` 负责来源和数据；`method.py::objective`仅变更符号/竞争类别；`train.py::bind_loop`绑定原循环且在optimizer前核对D/B输入；`native.py::execute`四seed、两个预注册TRAIN面板、0更新；`evaluate.py`只在12端点都完成后评价并打包。辅助方向诊断是每轮首批参数VJP，不把稀疏probe解释为全部batch的梯度统计。

## 检查与停止

先CPU纯合成Tensor/head/小型Context模块数学检查，不加载SSCBM/ResNet/DINO或checkpoint，不读数据集；通过后才实现/开放原生技术检查。原生检查由所有者执行，固定TRAIN批次、4个FT seed、全部分支、0次optimizer update。检查原目标/梯度严格等价、FLIP/SHUFFLE mask一致、解析梯度、符号变化、detached路径、空集、U权限、相同基础损失/初始化/输入和冻结/RNG。

任一关键检查失败即保留FAIL和锁，停止正式训练。不修改公式、权重、容差、样本或设置来追求PASS。新增12端点按FLIP四种子→SHUFFLE四种子→RANDOM_RIVAL四种子执行，全部末轮完成后才统一VAL，禁止中途评价或挑种子。

主报告：4种方法逐种子Overall、Macro-F1、Balanced、类级概念Accuracy和112个概念正类F1均值；相对D逐图纠错/新增错误/净变化；200类；四种子均值和样本标准差(ddof=1)；实际监督覆盖、符号变化和辅助梯度范数/与同状态D方向的比较。增加1197重复敏感性，保留TRAIN3340/VAL3310内容重复、类级属性代理和同StageA不同微调seed的限制。

预先使用“D相对FLIP及SHUFFLE的四种子Overall差均为正，均值Macro-F1差亦为正”作为描述性稳定优势标记，并完整输出其他情况；不是统计显著性或因果概念证明。RANDOM_RIVAL差异须同时报告覆盖，不能独立归因为竞争语义。无正向支持直接报告，不扩展方法或调参。
