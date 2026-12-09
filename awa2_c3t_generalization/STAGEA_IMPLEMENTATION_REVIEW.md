# AwA2 v2 StageA 实现审查与用户命令

数据前提：用户已运行 `prepare_v2 verify`，`prepared/closedset_v2/MANIFEST_COMPLETE.json` 为 `PASS_V2_REAL_DATA_HASH_REVERIFIED`。本次新增代码不改 v2 的数据生产源码/名单/协议，所以无需再次扫描原图以更新数据凭证。此前独立数据准备和失败证据保留。

## 已实现范围

`stagea_model.py` 复用真实 `CleanSSCBM` 构造、原上下文/概率/空间/分类接口及原干净损失；AwA2 为85概念、正/负各32维、50类线性头，保留ResNet34的512-pool→1000-fc。StageA从官方同源ImageNet ResNet34加全新seed0原生参数构造，不读取CUB、历史AwA2或StageB checkpoint。

按已批准的AwA2定义，从StageA开始冻结ResNet34全部参数、FC和BN；每次 `model.train()` 后强制视觉eval。上下文、共享概率网络、空间512→32和任务头可训练，共5,597,971参数。真实ResNet34总参数量及396个state tensors在用户native检查时核验；CPU使用微型替代视觉模块，不冒充真实编码器检查。

StageA目标严格沿用原干净 `CE + 1×weighted_BCE_L + .1×weighted_spatial_BCE_U`；权重只由L150计算，伪目标为合法L邻居的归一化加权和，无额外除K。U目标从数据接口始终为NaN，干预、指标和损失不读U概念真值。原 `CleanSSCBM` 的数值边界容差保持1e-6，没有新增截断、梯度裁剪或损失修复。

空间伪标签资源沿用已披露的冻结ImageNet ResNet50，Resize256→CenterCrop224→ImageNet normalize，fc1000，TRAIN29773作为查询，合法L150作为K=3参考；局部邻居索引明确映射回TRAIN全局ID。距离使用cosine，逆距离+1e-6后归一；并列固定按合法TRAIN索引升序，不用任务标签选邻居。此操作是用户GPU特征抽取，0次优化器更新。

StageA100、batch64、drop_last=True、465步/epoch、46,500次更新；每epoch输入29,760张，最后13张丢弃，总暴露2,976,000。原SGD=.01/momentum=.9/weight_decay=5e-6，原ReduceLROnPlateau默认factor=.1/patience10，仅最后TRAIN batch loss驱动；固定epoch100，不读VAL、不早停。无AMP/TF32、裁剪。训练顺序为seed0私有torch Generator的100次randperm；每图增强种子是固定StageA0/epoch/TRAIN索引哈希。CPU增强在私有CPU RNG作用域中执行，不改变CUDA RNG或模型干预RNG；num_workers=0。增强类型与已批准协议相同，以上操作细节在任何性能结果前固定。

## 权限与检查

`stagea_runtime.py` 在导入数值/模型依赖前安装已有经过审查的访问边界，保留其NumPy/Matplotlib可选SDK探测隔离。仅允许TRAIN CSV、L150标签、数据身份小凭证、当前源码、注册官方权重及隔离输出。TRAIN原图逐次验证字节哈希，图像白名单仅含参与池TRAIN。VAL/TEST、官方完整属性矩阵、其他checkpoint、网络和任意子进程被阻止。无旧AwA2 loader调用。

CPU smoke使用真实SSCBM原生模块和微型冻结视觉替代、4张8×8合成张量：检查seed0初始化、5597971可训练参数、frozen BN、U NaN/任意毒值的输出/损失/梯度不变性、仅L干预、原生task路径、GT-free评估、Top1/Top3辅助解析梯度与无直接head/probability梯度，以及模拟禁止访问事件。没有真实图像/视觉权重、GPU或参数更新。

首轮CPU检查因SDK的临时目录探测试写`/tmp`触发访问边界而停止，失败证据保留在`checks/stagea_cpu_delivery/`。修复只把SDK临时文件和Matplotlib缓存定向到本次隔离输出的`runtime_cache/`，没有放宽守卫或改变公式、参数和数据。当前固定CPU报告路径为`checks/stagea_cpu_delivery_v3/CPU_REPORT.json`，同时验证实际SGD/调度配置及未产生优化器状态。

用户GPU native门在真实ResNet34和TRAIN32L+32U上重做权限及梯度/输出检查，要求整个模型state和冻结BN在0更新后逐位不变；技术模型随后丢弃。正式训练重新seed0初始化，必须与native记录初始state hash相同。所有阶段绑定原图清单、L150、KNN、环境和独立StageA源码hash，失败保留FAILED并停止，无部分恢复。

## 用户运行命令

Codex只执行CPU smoke。正式GPU动作均由用户本人运行。默认输出 `runs/v2_stagea0/`；失败不得删除记录后继续，代码改变也不能复用旧门。

```bash
cd /home/ubuntu/PycharmProjects/SSCBM-D-CGFS
CUDA_VISIBLE_DEVICES='' .venv/bin/python -B -m awa2_c3t_generalization.stagea_cpu
```

若CPU报告已由Codex交付，可直接进行下列GPU步骤，不要覆盖同名CPU检查目录。

```bash
.venv/bin/python -B -m awa2_c3t_generalization.stagea --stage knn --device cuda:0 && \
.venv/bin/python -B -m awa2_c3t_generalization.stagea --stage native --device cuda:0
```

必须看到 `AWA2_STAGEA_NATIVE_PASS optimizer_updates=0` 才可训练：

```bash
.venv/bin/python -B -m awa2_c3t_generalization.stagea --stage train --device cuda:0
```

仅保存最终 `stagea/AwA2_stagea0_epoch100.pt`；写出完整batch/epoch收据、每张TRAIN暴露次数、源/参数/梯度路由、初末state、资源耗时及显存审计。更新数46,500，不能用CUB的7,400或FT的1,500替代。

## 状态边界

原 `protocol_v2.json` 的 implemented字段描述当时数据准备交付状态，保持不可变以保留已通过的数据凭证；本文件记录新增StageA实现。代码实现和CPU通过不能替代用户GPU native PASS。StageA尚未由Codex运行，也没有任何AwA2性能结果。

当前新增入口覆盖StageA和其TRAIN视觉KNN。DINO实际视图缓存、四种子B/C/D/M微调native门/训练与固定VAL评价仍需后续实现和审查；不会把StageA门冒称完整FT技术门，也不提供不存在的FT模块命令。TEST性能不开放。
