# AwA2 / C3T 方法学与可行性审查

审查日期：2026-11-16。协议名：`awa2-closedset-contentgroup-l150-v1`。

**当前结论：可以开展数据准备与 CPU 数学检查；正式训练 STOP。** 本机有 AwA2 数据目录、官方二值表以及视觉预训练文件，但尚无经过本协议权限审计的 AwA2 StageA 初始化组件、初始化 checkpoint、AwA2 特征缓存和原生技术检查。此次按请求中的“缺少初始化组件时先交付准备材料”条款交付；不能把下面的训练设计解释成已经实现或通过的训练程序。

## 1. 已核实与未核实的本机资源

| 项目 | 审查证据 | 状态与用途 |
| --- | --- | --- |
| 原始 AwA2 | `data/AwA2/Animals_with_Attributes2/`，含 `JPEGImages/`、类别、属性、连续/二值矩阵、两个 README | 轻量 CPU 枚举确认 50 类、37,322 个 JPEG 文件名；完整解码、重复和跨划分哈希审计尚未执行 |
| 官方属性 | 同目录 `predicate-matrix-binary.txt`、`predicate-matrix-continuous.txt`、`README-attributes.txt` | 优先使用已提供的二值表；不自行对连续表阈值化 |
| 历史 AwA2 | `data/awa2_loader.py`、`configs/AwA2.yaml`、`checkpoints/awa2_seed0/` | 有旧实现和 checkpoint，但不是本协议的干净 StageA |
| ResNet-34 | `/home/ubuntu/.cache/torch/hub/checkpoints/resnet34-b627a593.pth`，87,319,819 bytes | 文件存在；准备脚本重新计算 SHA256，与 CUB 同源核验；此次未加载模型 |
| DINOv2 ViT-B/14 | `rced/runs/seed0/teacher/assets/dinov2_vitb14_pretrain.pth`，346,378,731 bytes | 文件及 `official_identity.json`、源码目录存在；准备脚本核验，不运行编码器 |
| StageA 邻居视觉资源 | `/home/ubuntu/.cache/torch/hub/checkpoints/resnet50-0676ba61.pth`，102,530,333 bytes | CUB 干净 StageA 已使用的冻结 ImageNet ResNet-50；若保留视觉 KNN，必须额外披露并核验 |
| 新 AwA2 初始化 / 缓存 | 原 CUB 干净初始化和缓存均为 200 类 / 112 概念 | 不适用；不存在可直接复用的本协议认证产物 |

文件存在不等于来源和内容已验证。准备脚本只读取文件并做哈希；不下载、不解压大档案、不 `torch.load`、不访问 GPU。已有压缩包和旧 checkpoint 不进入新模型初始化。轻量 CPU 元数据检查已确认二值矩阵为 50×85，85 个属性都有正类支持；已把本次审查的八个元数据文件哈希固定在协议中（本地内容身份，非发布者签名认证）。

## 2. 官方数据与属性格式

[AwA2 官方页面](https://cvml.ista.ac.at/AwA2/)说明数据规模为 37,322 张图像、50 类动物、每类 85 个数值属性；提供基础属性包及 JPEG 图像包。类别与属性维度均依官方文本文件顺序，不依目录枚举顺序。

本地官方 `README-attributes.txt` 第 10–14 行说明：原始连续属性可能包含 `-1` 缺失值，数据发布者已经提供二值化表。使用该**发布者提供的** `predicate-matrix-binary.txt`，核验恰好 `50×85`，只允许 0/1。保存二值表、类别表、属性表和 README 的 SHA256。连续表仅登记来源，不用于监督，不另选阈值。

这些是**类别级属性代理**。TRAIN-L150 指 150 张获准附上所属类别属性向量的训练图像，并非 150 份独立人工验证的图像级属性真值。在所有类均见且每类已标注三张的闭集任务中，类别属性参考已经覆盖全部 50 类；已知类别标签会使这种概念预算比 CUB 图像级标注容易。必须承认这一限制，不能将结果当作真实图像概念忠实性证据。

## 3. 原实现审查与闭集划分选择

已阅读 `clean_baseline/` 的干净构造、权限模型、CUB 数据和 StageA 路径；`dino_sscbe/` 的协议、冻结视觉融合和缓存；`c3t/` 的方向、掩码及梯度门；`c3t_finetune_seeds/` 的配对训练；`multi_competitor_c3t/` 的 Top-3 归约及解析梯度；`c3t_polarity_ablation/` 的访问守卫及原生检查；`models/sscbm.py`、`data/awa2_loader.py`、`data/split_manifest.py` 与原有评估接口。

本地与[作者发布的 AwA2 loader](https://github.com/Skyyyy0920/SSCBM/blob/main/data/awa2_loader.py)有共同的复现局限：先按类收集图像，再全局随机分成 80/10/10；图像名枚举未排序，没有固定每张图像 ID 清单。该文件体现闭集意图，但不足以恢复论文实验的精确成员。项目另一个 `data/split_manifest.py` 排序文件名，不能证明它生成的清单就是历史 loader 实际使用的划分。没有恢复到可核验的论文原始图像划分，本实验**明确使用单独命名的自定义协议**，不声称复现 SSCBM 原文的精确 AwA2 协议。论文入口：[ICCV 2025 官方页面所列 PDF](https://openaccess.thecvf.com/content/ICCV2025/papers/Hu_Semi-supervised_Concept_Bottleneck_Models_ICCV_2025_paper.pdf)；本次未取得可审计的补充材料原始划分清单。

本地旧 loader 还存在下列不可直接继承的问题：

- `__getitem__` 给 TRAIN-U 也返回类别属性；本协议训练入口必须只装载 L150 标签，U 目标为 NaN，先验证权限再计算。
- 本地默认同类别邻居转移会利用任务标签直接传播类别属性；本协议保留 CUB 干净 StageA 的视觉 KNN，不采用类别标签邻居捷径。
- 历史 ResNet-50 KNN 的邻居索引需要从 L 子集映射回 TRAIN 全局 ID；新实现必须审计映射，不能直接用子集局部索引。
- 旧 RawAwA 预处理及其 `.transpose()` 不等价于当前 CUB 的 PIL/CHW 路径；需重建一致的预处理。
- `generate_data` 会构造 TRAIN/VAL/TEST，可能在 loader 构造中执行视觉模型；新准备脚本不调用它。
- 旧 AwA2 配置使用 16 维上下文、10% 概念比例、50 epoch、验证集相关训练设置，与本协议不符。

官方 `trainclasses.txt` / `testclasses.txt` 是未见类别研究使用的类别划分，**不能作为本闭集任务的 TRAIN/VAL/TEST**。所有 50 个目标类别都须分别出现在本协议三个图像划分中。

### 固定划分算法（查看任何新结果前登记）

1. 固定 split seed = 1701；L150 seed = 1702。用 SHA256 对固定字符串与 ID 排序，不依 Python 随机版本或文件枚举顺序。
2. 每张图像 ID 是相对 `JPEGImages/` 的 POSIX 路径。核验全部类别、文件类型、可解码性、文件字节 SHA256、规范 RGB 像素 SHA256（包含宽高，不做 resize、EXIF 转向或增强）。
3. 字节或解码后 RGB 相同的图像形成内容组。同内容跨类别：STOP，报告冲突，不自动删样本。同类重复保留，但全组放入同一划分。
4. **按类别、按内容组**分层，哈希顺序前 `floor(0.8G)` 组 TRAIN、接着 `floor(0.1G)` 组 VAL，其余 TEST。每类每个划分非空，TRAIN 至少三个不同内容组。重复组不拆分，所以图像比例可能略偏离 80/10/10；实际计数完整报告。
5. 每类在 TRAIN 内容组中依独立固定哈希排序选三个组，每组取 ID 字典序最前一张，恰好 3×50=150 张 TRAIN-L。其余 TRAIN 为 U；不增加重复图像的标注资格。
6. 持久化三个 manifest、L150 单独标签文件、类别/属性顺序、重复报告、来源哈希、实际预算。已有成功目录不可覆盖；失败目录保留。核验程序重新构造相同清单，发现变动立即停止。

本检查只排除文件完全相同和解码像素完全相同的重复；**不能排除裁剪、重编码、近重复或同一拍摄序列**。不得称已排除所有语义相似内容。

准备阶段为按要求审计跨划分重合，可以读取所有原图以算哈希和解码验证；这不产生 TEST 推理或性能结果。训练阶段只允许 TRAIN 图像、L150 标签和由 L150 构建的参考；VAL 仅在所有固定模型训练完毕后评价；本交付不开放 TEST 推理。

## 4. 视觉资源、预处理与来源风险

ResNet-34 使用当前 CUB 已有 ImageNet 权重；DINOv2 使用当前已有 ViT-B/14、CLS768、commit `7764ea0f912e53c92e82eb78a2a1631e92725fc8` 和已记录权重 SHA256 `0b8b82f85de91b424aded121c7e1dcc2b7bc6d0adeea651bf73a13307fad8c73`。ResNet-34 预期 SHA256 是 `b627a593bcbe140c234610266fe4f8ae95ea42fc881d091c9b6052e6b1d0590f`。DINO 官方来源：[代码与模型](https://github.com/facebookresearch/dinov2)。本地来源记录中的哈希不是声称由发布者另行发布的校验和。

官方 AwA2 页面已指出 ImageNet/ILSVRC 与部分 AwA2 类别重叠。冻结编码器不能消除预训练泄漏风险；DINO 广泛预训练数据的潜在重合也不能由本实验排除。该实验检验的是**同预训练资源下的配对方法差异**，不能宣称无预训练重叠的泛化。现成 ResNet101 AwA2 特征不替代本项目 ResNet34/DINO 特征。

新 AwA2 FT 视图固定为 CUB B 的主视图 `RGB → CenterCrop299 → ToTensor → Normalize(mean=.5,std=2)`，次视图同一 crop 的 p=.5 水平翻转；DINO 必须对同一实际 crop/翻转 `Resize224×224 BICUBIC → ImageNet normalize`。提取 AwA2 TRAIN 主视图和翻转 CLS，保存 ID、图像哈希、像素哈希、预处理哈希、权重/源码哈希及 dtype；缓存不能复用 CUB。冻结 ResNet34 视图特征也须绑定同样 ID 和视图身份。必须逐批核验实际学生视图与缓存索引；特征一致性目前尚未通过。

## 5. 新 AwA2 StageA 设计（固定，但实现尚缺）

`models/sscbm.py` 支持动态类数和概念数，但 `clean_baseline` 的正式入口和 `c3t_stagea1/stagea.py` 仍绑定 CUB：112 个概念、200 类、4796 个 TRAIN 和硬编码状态检查。不能改旧协议 JSON 后跳过校验，也不能从 CUB checkpoint 截取头或概念。

新 StageA seed0 从同源官方 ResNet34 + 新的 SSCBM 随机参数构造，50 类、85 概念、每个正/负上下文 32 维，拼接特征 2720，线性头 `50×2720`；保留共享 `64→1` 概率网络、原 `512→1000` FC 和原生梯度接口。

本 AwA2 设计按请求将 **ResNet34（包括 FC、BN 状态）从 StageA 起冻结**，DINO 始终冻结；StageA 仅训练上下文、概率网络、空间分支及任务头。已有 CUB 干净 StageA 曾更新 ResNet34，这个差异必须披露，不能声称两数据集 StageA 逐项相同。FT 阶段所有组继续共享同一个新 StageA，冻结视觉与空间分支。

StageA 固定 100 epochs、batch64、shuffle、drop_last=True；SGD lr=.01、momentum=.9、weight_decay=5e-6。保留干净损失 `CE + 1×BCE_L + .1×spatial_BCE_U(pseudo_from_L)`；类别权重为空，概念权重按原干净 CUB 的 `nL/positive_count-1` 公式仅由 L150 计算，零正样本概念 STOP，不加 epsilon 绕过。TRAIN-L 上 .25 的原训练干预；U 不允许访问真实属性，含干预、指标、日志、空间目标和类别参考路径均须通过 U 标签毒化不变性审计。

StageA 增强固定 `ColorJitter(brightness=32/255,saturation=(.5,1.5)) → RandomResizedCrop299 → RandomHorizontalFlip → ToTensor → Normalize(.5,2)`。空间伪标签沿用冻结 ImageNet ResNet50 视觉 KNN，K=3，只在 L150 中找邻居，正确映射到 TRAIN ID，逆余弦距离+1e-6 权重归一，伪标签为加权和，不能再除以 K。不使用类别标签查表为 U 产生直接监督。额外 ResNet50 资源必须与 CUB 同源且各组相同。

ReduceLROnPlateau 按 CUB 原参数 factor=.1、patience=10、只监控每 epoch 最后一个 TRAIN batch loss，不读 VAL，不早停，最终固定 epoch100。冻结视觉的控制必须在每次 `model.train()` 后仍保持 BN eval 和视觉参数不可训练；这是新 StageA 组件的核心待实现检查。

## 6. B/C/D/M 与数学、梯度定义

每个 FT seed∈{0,1,2,3} 都从同一 AwA2 StageA100 状态开始，零残差 adapter（LN768→Linear512）、同源冻结 DINO 和 ResNet34。四组参数量与优化范围必须相同。FT 保留原 B：两视图 CE 的平均、同视图冻结 StageA/C0 的 KL 平均（T=1，权重 .05）、主视图 L-only 原 BCE（无不平衡权重，权重 .1）。Adam native lr=1e-5、head/adapter lr=1e-4、betas=(.9,.999)、eps=1e-8、weight_decay=0；FP32，无 AMP、裁剪、额外调度。

| 组 | 额外项（共同系数 .1） |
| --- | --- |
| B | 无 |
| C | 主视图 L-only 的额外 Concept BCE；监督强度对照 |
| D | 正确极性 Top-1 C3T |
| M | 正确极性 Top-3 C3T，按所有合法 image-rival-concept 三元组统一均值 |

在自身模型状态下，排除真类后按 logits 取最高的一个/三个类别；并列按类别 ID 升序。设正负上下文 `e+_ik,e-_ik ∈ R32`，detached 分类头概念块 `W_yk,W_rk`，`v=(W_yk-W_rk).detach()`，`q=v·(e+-e-)`。由 **仅 L150** 的逐类一致属性参考构造状态 s、可靠标志；`t=s_yk-s_rk`。合法 mask 是 TRAIN-L、有限二值目标、真/竞争属性可靠且相反、目标等于真类参考的交集。损失 `mean_valid softplus(-t*q)`；无有效位置为连接上下文的零。D 与 M 分母分别为自己的有效位置/三元组数，不能偷偷改为逐图均值、除固定 85 或 Top3 再除 3。

令 `a=-t*sigmoid(-t*q)/Nvalid`，解析梯度为 `∂L/∂e+ = Σ_r a*v`，`∂L/∂e- = -Σ_r a*v`。类别选择、属性和 W 不参与辅助反传；辅助图不含 p、z、logits，因此分类头、概率网络无**直接**辅助梯度。原 CE/KL 仍通过可训练分类头和概率网络反传；共享上游改变会间接改变后续 p，不能称概率永远不受影响。

Top3 与 Top1 不保证相同覆盖或相同梯度范数；各训练轨迹的掩码也可能不同。必须报告合法三元组覆盖和唯一 image-concept 覆盖、正负极性、无效批次、原始及乘 .1 后辅助梯度范数/与基础梯度之比，不做结果驱动的梯度归一化。

## 7. 实际预算、配对和评价

固定 StageA100 与 FT20 **完整 epoch**。准备后从 manifest 的 `Ntrain` 计算实际更新数：StageA=`100×floor(Ntrain/64)`；每个 FT 组=`20×ceil(Ntrain/64)`；四组四种子共 16 个 FT 终点。AwA2 **不能宣称 20 epochs = 1500 updates**。保存尾批大小、图像/视图暴露数与 drop_last 影响。实际秒数和显存待用户原生检查/训练计时，当前没有可信 ETA。

每个 FT 的训练顺序和视图 RNG 单独预存，种子偏移沿用 B 的 schedule=120031+seed、augmentation=240037+seed，同 seed 四组逐批匹配 ID、视图种子、像素/特征哈希和初始化参数。不得根据 FT0 结果停掉不利组或挑种子。若算力仅支持 FT0，必须完整 B/C/D/M，标 preliminary；四种子稳定性结论等待全部完成。

固定最终 epoch20，在全部预定模型完成后只评价 VAL。不选择 best epoch，不通过 VAL 调参；本准备版本不实现 TEST 推理。报告 Overall Accuracy、Task Macro-F1（固定 50 类、zero_division=0）、Balanced Accuracy（50 类召回均值）、Concept Accuracy（85 属性全部元素）、Concept Macro-F1（85 个属性正类 F1 的均值，阈值固定 .5，zero_division=0）。概念指标注明类别级代理。每种子完整结果、四种子均值±**样本**标准差（ddof=1）、D-B / M-B / D-C / M-C 的逐 seed 差和差值均值±样本标准差，统一用百分点。

记录实际参数量/可训练范围、StageA/权重/缓存/manifest/schedule 哈希、梯度门、更新数、耗时、显存与软件环境。结果为负或不稳定也完整报告。当前没有任何新 AwA2 实验性能结果。

## 8. 强制门与 STOP 条件

当前交付的 CPU gate 只验证合成张量上的公式、解析/autograd、权限数据结构、确定性划分和统计；**不能替代真实原生技术检查**。

- 数据不完整、类/属性错位、非二值/非法输入、损坏图像、跨类别完全重复、跨划分哈希重合、每类不足三个不同 TRAIN 内容组：STOP。
- 固定 manifest/协议/源码/资源内容变动、旧成功目录覆盖、L 超过或不足 150、U 目标被当作监督、VAL/TEST 进入 StageA/KNN/训练：STOP。
- 误用 CUB/历史 AwA2 初始化，维度不是 85×32 / 50 类，视觉冻结/BN 状态异常，KNN 索引或归一化错误：STOP。
- B/C/D/M 任一基础损失、同状态视图特征、初始权重/参数量/优化器/预算不一致，或正确极性/合法掩码/解析梯度/直接梯度隔离失败：STOP。
- 真实 StageA 初始化及权限组件尚未实现、AwA2 缓存未认证、GPU 原生 TRAIN-only 技术门未由用户通过（optimizer_updates=0）：STOP 正式训练。
- 非有限损失/梯度、没有有效 C3T 监督、任一需要的数据权限无法核验：停止并报告；不自动改公式/权重/种子/划分，不临时筛选指标。

## 9. 本次交付边界与后续缺失项

隔离目录 `awa2_c3t_generalization/` 提供固定协议、数据 metadata/hash/manifest 准备与验证、L-only 标签接口、CPU 数学/轻量 fixture 检查、严格配对统计与准备包打包。原 CUB 文件及历史结果不修改。

仍须实现并审查：AwA2 干净 dataset + StageA 构造/训练/来源审计；同视图 AwA2 ResNet/DINO 缓存和接入；AwA2 原生梯度/初始化/零更新门；四种子配对训练与固定 VAL 推理入口。`MISSING_ITEMS.md` 跟踪这些项目。没有声称它们已存在，也不提供指向不存在训练模块的伪命令。
