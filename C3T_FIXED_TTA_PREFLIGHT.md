# C3T固定双视图TTA：源码与协议预审

## 裁决

**PASS_STATIC；GPU技术检查尚未执行，正式评价必须等待其PASS。** 本助手没有执行shell、Python、模型加载、推理、训练或自动检查。只新增 `c3t_fixed_tta/` 及本报告；原模型、实验、checkpoint、论文及此前集成结果不写入。

唯一设计是原图CenterCrop299与其水平翻转，T=1、视图0.5/0.5；固定五成员再各1/5。不接受视图、成员、温度、权重、最佳组合或epoch搜索。

## 1. 冻结端点与模型身份

复用 `c3t_top3_ensemble/registry.py::members` 中15个真实checkpoint及已登记SHA：三组B、原Top-1 D、历史Top-3 M，各自的坐标严格为StageA0/FT0、FT1、FT2、FT3及StageA1/FT0。完整路径、哈希、历史NPZ及数组键保持原样。

`c3t_top3_ensemble/run.py::metadata_and_identities, saved_arrays` 已实现权重字节、训练审计、全1198保存logits、类别/图像身份、原单模型指标和D跨档重放检查。新预检复用这些只读函数，不调用原实验的setup、训练、评价或文件注册入口。

StageA0权重SHA为 `84241643d9765c529fff2eacbc64fa124aedb2211db6015f06fb9dedc5398b8c`；StageA1为 `c5328b6edef10b7dadfcdab0051dc0a6e03d70e8eab10b4a99e08ce072c3f626`。不是五个独立StageA；等成员平均意味着两个初始化总权重分别为80%和20%。

新严格加载需核对epoch20/1500、StageA/FT坐标、原adapter配置、450个core张量及4个adapter张量、200×3584线性头。B的FT1–3虽在B/P1目录，必须验证 `original_patch_config is None` 且local/query state为空；依据 `c3t_finetune_seeds/evaluate.py::load_final:36–44,63–74`，不得加载成P1。

StageA1继续调用现有 `c3t_stagea1/common.py::make_student1:344–353`，其作用仅是给原B factory传入真实Seed1 strict restore，不重标Seed0权重，不修改旧代码。

## 2. 两个视图及DINO资源

原生B路径保持：ResNet34池化512 + LN768/Linear768→512 DINO残差 → 冻结FC512→1000 → 112个context generators1000→64 → 原probability generators → 112×32原生embedding → 3584→200头。

依据 `dino_sscbe/method.py::make_student:244–288`，positive/negative各32维，native logits完全经过concept embedding。不存在DINO probe logits、spatial prediction或概念之后的新分类捷径。

学生原图直接复用 `dino_sscbe/evaluate.py::infer_adapter:39–69` 及 `concept_consistent_reweight/data.py::EvalImages:182–192`。主变换为CenterCrop299→ToTensor→Normalize(mean=.5,std=2)，没有预先Resize、随机crop、随机flip或TTA外的新增强。

翻转的定义是**同一299裁剪后水平翻转**。学生张量可以对原图归一化张量 `flip(-1)`；技术检查逐图验证它与PIL裁剪后翻转再归一化逐元素相等。DINO必须从对应的翻转PIL裁剪重新Resize224×224（BICUBIC、antialias=True）并ImageNet归一化。不能对旧CLS做变换、复制旧CLS或将原图CLS配给翻转学生图。

官方DINO加载复用 `rced/method.py::load_encoder:351–379`：本地认证repo、`pretrained=False` 构造后strict加载已认证官方ViT-B/14权重，`x_norm_clstoken` 768维，无分类头。权重SHA为 `0b8b82f85de91b424aded121c7e1dcc2b7bc6d0adeea651bf73a13307fad8c73`，编码器state SHA为 `c170efa1bc6b5c5bb270258fcf710c2a2c91f38d107afb87793d7c08bfe57561`。不下载、不换模型、不调用R-CED训练或probe。

原图CLS复用 `dino_sscbe/runs/seed0/evaluation/VAL_DINO_features.npz`，SHA `5880a7c9391277eca11c882b5d94191b7c4ed4a627223e220ac361670929cdc1`。其1198个ID、类标签和图片SHA须与固定VAL manifest一致。翻转CLS新生成于本实验隔离目录，对B/D/M及全部成员共享同一份，避免资源不匹配。

## 3. 正式评价之前的强制重放

`preflight` 只登记源码/权重/保存输出/官方资源身份，不启动模型。`check` 才由用户本机加载模型，并完成：

1. 核对1198张VAL原图字节SHA、原始划分顺序和类别映射；不打开原始split pickle、TRAIN/VAL概念GT或TEST。
2. 原图DINO前64张走原 `rced.method.teacher_features`，与认证缓存核对，固定atol=3e-5、rtol=1e-5。全1198张翻转CLS必须新提取，记录真实DINO输入、裁剪/翻转学生像素和ID关联。
3. 全15个学生、全1198张原图，复用原 `infer_adapter` 重放历史200类logits及T=1概率；top1必须完全相同。native z重新送入同一头的logits必须逐元素一致。
4. 各模型前64张翻转视图仅作冻结/维度/原生路径技术检查，不计算TTA性能或据其挑选样本。
5. 参数、buffers、BN及官方编码器state检查不变；`.eval()`、`requires_grad_(False)`、`torch.no_grad()`，无optimizer/backward/训练干预。

**“重放”分开记录预测精确相等、logits逐位相等和概率逐位相等。** 数值门槛预先固定：沿用历史logits atol=3e-4/rtol=1e-5，并额外要求全部1198×200任务概率绝对误差≤1e-6、rtol=0。该概率是任务softmax，不能误写成112维native concept p。这是明确的浮点容差内数值重放，不能将非逐位相等标为bitwise相等。任一模型失败，停止正式评价，不自动放宽容差或换成员。

正式TTA使用**历史原图logits的固定softmax**与新翻转概率平均，使原图单视图对照逐位保留。新全量原图重放用于证明当前权重/路径与这些缓存相匹配，保存完整重放logits及逐模型误差。

StageA1 Top-3旧NPZ没有独立登记的采集时哈希，旧A1 B/D报告也有恢复期签名限制，仍如实保留。本轮全量原图重放可提供当前权重与当前保存概率的一致性认证，但不能补造历史采集时签名。

## 4. 唯一计算公式与评价

对模型m、图像i、视图v∈{original,flip}，P_miv=softmax(s_miv/T)，T=1：

\[
P^{TTA}_{mi}=\tfrac12(P_{mi,original}+P_{mi,flip}),\qquad
P^{TTA}_{gi}=\tfrac15\sum_{m\in g}P^{TTA}_{mi}.
\]

单视图集成为同五成员的 `mean(P_original)`。先softmax后平均；不平均logits，不投票，不做校准。离线转换和平均用float64；原始网络输出保持fp32，推理batch64且原/翻转分开送入，不拼成128导致历史原图数值路径改变。完全并列取最低0-based类别ID。

固定输出15单模型及3集成的原图/TTA Overall、200类Macro-F1、Balanced、Worst、逐图corrected/worsened/net、200类结果，以及固定组间比较。主口径VAL1198，附原先预注册的排除VAL ID3310后的1197敏感性；不以敏感性结果改主口径。

所有组共享VAL ID、两视图、DINO权重/缓存、batch、模型数量与推理预算。标签只进入指标及身份检查，不进入forward、概率平均、权重或视图选择。无概念GT干预。

## 5. 成本与解释边界

每个单模型部署为2路学生前向，五模型集成为10路；共享DINO需要2个实际视图的编码，不能声称与单视图成本相同。共享CLS不等于少用一个视图。此次原图已缓存，正式阶段只新增每成员1198张翻转学生前向，DINO翻转在技术阶段统一生成。

预注册技术成本：15×1198张原图学生重放、15×64张翻转学生技术前向；DINO为1198翻转+64原图复核。正式评价新增15×1198学生翻转前向。没有新增优化更新。所有组相同；实际秒数/显存由用户运行记录，不预填估算，不把不同历史计时相加冒充端到端延迟。

TTA或集成的任何收益属于额外推理视图/模型聚合，不能归因于C3T损失。只有两个StageA初始化、VAL已用于研发、主VAL保留已知TRAIN/VAL字节重复等限制仍适用。不访问TEST、不写论文、不修改既有方法。若无收益，完整报告，不进行第二轮权重、温度或视图搜索。

## 6. 所有者执行

以下命令均仅提供，助手未执行。先预检，再技术检查，技术PASS后才正式评价：

```bash
cd /home/ubuntu/PycharmProjects/SSCBM-D-CGFS && .venv/bin/python -B -m c3t_fixed_tta.run --stage preflight
```

```bash
cd /home/ubuntu/PycharmProjects/SSCBM-D-CGFS && .venv/bin/python -B -m c3t_fixed_tta.run --stage check --device cuda:0
```

```bash
cd /home/ubuntu/PycharmProjects/SSCBM-D-CGFS && .venv/bin/python -B -m c3t_fixed_tta.run --stage evaluate --device cuda:0
```

输出：`/home/ubuntu/PycharmProjects/SSCBM-D-CGFS/c3t_fixed_tta/runs/fixed_5_members_val/`。成功前不填写新的准确率。技术失败保留记录并停止，正式结果固定完成后只复用，不追加搜索。

## 7. 交付代码的人工核对索引

| 新文件/函数 | 实现与检查 |
|---|---|
| `common.py::collect, Inputs` | 复用上一轮15端点只读身份认证；核对现有native依赖源码、官方DINO资源/环境、原图CLS及VAL manifest；新源码/协议全部登记 |
| `common.py::strict_student` | 复用原B factory及已认证Seed1 wrapper；strict加载core/adapter；核对真实StageA/FT字段、原生头及冻结骨干；识别B/P1包结构差异。Top-3通过显式StageA/FT字段认证，不强求其没有保存的legacy `seed` 字段 |
| `common.py::Guard` | 仅实际VAL图片路径进入图像读取白名单，非源码数据读取须登记；写入仅新目录；阻止网络/子进程及TEST文件入口 |
| `views.py::build_flipped_cache` | 真正翻转299裁剪后重新提取1198个DINO CLS；独立原图64特征重放；逐图像素/SHA和冻结encoder审计 |
| `views.py::infer_flipped` | 复用原 `EvalImages` 后确定性tensor flip；实际学生像素匹配DINO视图收据；每批native3584头重构完全相等 |
| `check.py::check, load_technical` | 所有15模型全1198原图概率重放、翻转64技术前向、原参数/BN不变；PASS才允许正式评价，不输出TTA成绩 |
| `evaluate.py::execute` | 全部15模型翻转推理结束后才计算指标；0.5视图均值、1/5成员均值；全量单模型/集成/配对/1197敏感性及成本记录 |
| `run.py`、`protocol.json` | 只有preflight/check/evaluate及device入口；没有训练、成员组合、视图、权重或温度选择参数 |

此索引是人工源码审查；没有执行语法检查、单元测试或技术检查。数值与数据级PASS须由用户命令建立，不提前声称成功。
