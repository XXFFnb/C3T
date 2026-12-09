# AwA2 自定义闭集协议 v2：固定排除跨类别完全重复

用户在收到完整方案与 84 张排除清单后回复“继续”，已批准独立 v2。此记录承接 [原方法学审查](AWa2_PROTOCOL_REVIEW.md)，不覆盖 v1 协议、原始图像、官方标签、历史诊断或失败证据。批准范围是数据参与池修订，Codex 仍只做代码、静态和轻量 CPU 检查；不执行 GPU 训练/推理。

## 固定的数据定义

协议：`awa2-closedset-contentgroup-l150-conflict-excluded-v2`。定义文件为 `awa2_c3t_generalization/protocol_v2.json`；会话授权记录为 `APPROVAL_V2.json`。

用户完整扫描 37,322 张原图，封存清单显示 42 个跨类别完全重复组，每组两张，共 84 张；全部为字节完全相同的图像对，没有额外同类别完全重复。固定排除清单 `proposals/conflict_exclusion_v2/PROPOSED_EXCLUSIONS.csv` 的 SHA256 为 `26c7d249d4f3f30afb368f33279e166b99fe532f8304c4976f4048364ff6258d`。不是选择性保留某个类别，而是排除所有冲突成员。

原图仍保留全部 37,322 张，数据准备要核验全部原图，包括排除成员的身份。参与池为 37,238 张，50 类，最小类 100 张。排除占原图约 0.2251%；逐类计数和组/图像哈希在原审查草案中完整保留。若原图字节/RGB 哈希改变、出现新的跨类冲突、名单不完整或额外加入其他排除项：STOP，不自动更新名单。

在这个已批准的参与池上，沿用 split1701 / L1702、按类按内容组分层的 80/10/10 floor 规则。固定规模为 TRAIN=29,773、VAL=3,700、TEST=3,765；每类 TRAIN 至少 80 张。TRAIN-L 仍从每类三个不同 TRAIN 内容组中各选一个代表，共150张。TRAIN-U 保留类别标签，概念目标为 NaN；类别属性参考只从 L150 构建。

全量哈希审计只涉及原图身份和数据准备，不产生 TEST 预测或性能。该检查不排除裁剪、改变像素的重编码和其他近重复。数据划分仍是本研究自定义闭集协议，不声称等同 SSCBM 论文原始 AwA2 图像划分。属性仍为官方二值类别级代理，不是图像级概念真值。

## 科学设计保持原定义

模型 50 类 / 85 概念 / 每个正负上下文32维 / 2720维 native 线性头。ResNet34、DINOv2、StageA KNN ResNet50、权重与预处理来源风险不变；ImageNet 等预训练重合风险不作排除保证。

同一个 AwA2 StageA seed0、100 epochs、batch64、drop_last=True，共465×100=46,500更新；StageA 起冻结 ResNet34（含FC和BN）、只训练原上下文/概率/空间/任务头，原 SGD、TRAIN-only 调度和 L-only 干预策略不变。每 epoch 尾13张 drop_last，记录实际暴露；不使用 VAL 或 TEST 监督 StageA。

FT0–FT3 × B/C/D/M 共16个终点，各20完整 epochs、batch64、drop_last=False，466×20=9,320更新/模型，共149,120次FT更新。尾批13张；不是1500更新。原 CE/KL/BCE、额外 .1 权重、C3T 极性/掩码/全局合法项均值、辅助分支仅 detach 分类头、冻结视觉和配对顺序/视图规则完全沿用。程序会检查这些字段与 v1 定义一致，不允许在 v2 修改损失权重或种子。

固定最终 StageA100 / FT20，不按 VAL 选择 epoch，不根据 FT0 性能筛组/种子。所有原指标、样本标准差及逐种子配对差保持预注册定义；无任何新性能结果。

## 两级数据准备门

1. `prepare_v2 plan`：从用户封存的全量哈希清单重算全部冲突，核对固定84张身份，生成确定性 manifest、L150 标签及审计。它只读元数据、文件名和已保存的哈希记录，不重新解码原图；**只创建 PLAN_SEAL.json，不创建 MANIFEST_COMPLETE.json**。
2. `prepare_v2 verify`：由用户完整读取/解码/重新计算37322张原图字节与RGB哈希，与封存原清单逐行对照；核验已有视觉资源文件/源码哈希、所有计划产物、源码、协议、排除清单和逐类/L150权限。通过后独立创建 `MANIFEST_COMPLETE.json`，状态为 `PASS_V2_REAL_DATA_HASH_REVERIFIED`。这只放行数据准备，不放行尚未实现的原生训练。

已封存清单不能冒充本次原图复核。未来 TRAIN 标签入口 `verified_train_contract` 必须有真实复核 receipt，拒绝单独缓存计划和失败目录；只读取 TRAIN 标签和小型身份凭证，不读取 VAL/TEST 属性。

若需全新目录一次完成原图扫描和计划构建，用户可运行 `prepare_v2 build --out <未存在的目录>`；已经有本次计划时直接 verify 即可，避免重复扫描。不得删除 v1 FAILED.json、覆盖已有计划或放松 STOP 条件。

## 当前交付状态

独立 v2 数据准备、CPU 数学/权限/排除完整性测试和准备 ZIP 入口已实现。Codex 用缓存元数据生成的 manifest 明确标为待原图复核；真实原图复核由用户执行。原 v1 源码/协议和失败记录保持原样。

仍缺原生 AwA2 StageA 构造/训练审计、同视图视觉缓存及接入、GPU零更新门、四种子训练与固定VAL评估入口；不能用旧 CUB/历史AwA2 checkpoint替代。数据 PASS 与合成 CPU PASS 均不能解除这些门。所有 GPU 实验仍由用户执行。
