# 当前缺失项与放行条件

当前阶段：**v2数据PASS，StageA代码及CPU检查已交付；GPU native PASS等待用户执行。** 新增实现及命令见 [STAGEA_IMPLEMENTATION_REVIEW.md](STAGEA_IMPLEMENTATION_REVIEW.md)。DINO/FT训练及评价入口仍待实现。

| 项目 | 已有证据 | 当前缺口 / 必须完成的门 |
| --- | --- | --- |
| 官方 AwA2 原图和属性 | 用户完成37322张原图重新解码/双哈希核验 | v2数据PASS已核实；原v1冲突失败记录保留 |
| 二值属性 | 已核验官方50×85二值表与来源哈希 | 禁止新阈值搜索，类别级代理限制保持 |
| 自定义闭集 manifest / L150 | v2固定排除84张，37238参与图像、50类、L150 | 完成；不得按结果重划或另增排除项 |
| 官方视觉资源 | ResNet34、DINOv2、StageA KNN ResNet50的文件/源码哈希通过 | 真实编码器装载和特征认证待用户GPU步骤 |
| 干净 AwA2 dataset / StageA 构造 | `stagea_model.py`/`stagea_runtime.py`已实现，CPU权限/梯度/维度通过 | 真实ResNet34的GPU零更新native门待用户运行 |
| AwA2 StageA100 | 固定seed0/100epochs/46500更新入口已实现，禁用旧checkpoint | 用户native PASS后运行；此前不产生正式StageA结果 |
| AwA2 同视图缓存 | 原 CUB 缓存不可复用 | 用户 GPU 编码入口尚缺；需要 ResNet34 和 DINO TRAIN 两视图、ID/像素/预处理/资源身份、固定视图匹配 |
| CPU 公式 | `objective.py` + `preflight.py` 已实现 | 合成数学通过只覆盖公式，不能证明真实网络/缓存/StageA 权限已通过 |
| GPU native gate | StageA门已实现，不由Codex执行 | StageA真实GPU检查待用户；完整FT技术门仍待实现，不能相互替代 |
| FT0–FT3 B/C/D/M | 固定设计/预算公式已登记 | 尚缺 AwA2 训练入口、共享初始化、逐批配对收据、固定终点与所有 16 模型完成凭证；绝不改原 CUB 模块绕过硬编码 |
| 固定 VAL 推理 | 评价定义、配对统计纯函数已实现 | 尚缺新 AwA2 checkpoint/VAL-only evaluator、访问守卫与真实审计验证；统计 CLI 明确 STOP，不能用手写 CSV 冒充审计结果 |
| TEST 推理 | 未开放 | 当前交付不实现，不读取 TEST 性能；原图仅在 manifest 哈希审计中读取 |

旧协议的implemented字段描述数据准备交付时状态，保持不可变；新增StageA代码状态由当前审查和独立CPU/native审计记录。手改标志不会实现组件或构成通过。原生技术门通过以后才可由用户进入正式训练。

准备脚本只针对当前固定协议。若真实数据发现跨类重复、损坏图像或缺失图像，保留失败记录并报告；本版本不提供自动删除、换 seed、替换矩阵、继续训练或恢复部分失败实验的选项。

所有结果未知：这里没有 AwA2 新 Accuracy、F1、显存或训练耗时。旧 checkpoint 及 CUB 的性能不作新数据集方法有效性的证据。
