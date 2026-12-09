# StageA1 / FT0 Top-3 C3T：实施前审查

日期：2026-11-14。唯一新增训练端点为 **M：历史Top-3 C3T**；固定对照为已完成的StageA1 Top-1 D。没有新损失、S分支、Top-K搜索、StageA重训或TEST计划。

## 1. 审查裁决

**PASS_STATIC，允许准备隔离入口；运行期预检和技术检查均 NOT EXECUTED。正式训练必须等用户运行检查并通过。**

数学目标可直接复用，已有StageA1初始化和D的完整输入收据可用于配对。没有发现需要修改历史算法的静态障碍。本次只编写新目录代码；没有执行shell、Python、自动检查、模型加载或任何实验。技术通过不等于性能通过。

实现边界：直接调用历史 `multi_competitor_c3t/objective.py` 的M目标及诊断；调用StageA1原 `make_student1`、原 `forward_loss("B")` 得到完全原样的基础CE/BCE/KL，再加唯一 `.1 * M`。`forward_loss("B")`内部计算的Top-1 potential不加入优化目标。新编排负责唯一M端点、配对D收据和隔离结果；不调用旧训练main、initialize或settings，不写旧RUN/缓存/报告。

## 2. 已找到的真实身份

以下哈希来自既有记录，本助手未重新计算权重哈希。用户预检将重新核对文件字节，不能只信名称。

| 角色 | 项目内真实路径 | 已记录SHA256 |
|---|---|---|
| 独立StageA1 epoch100 | `c3t_stagea1/runs/stagea1_ft0/stagea/clean_sscbm_seed1_final_epoch100.pt` | `c5328b6edef10b7dadfcdab0051dc0a6e03d70e8eab10b4a99e08ce072c3f626` |
| 既有Top-1 D epoch20 | `c3t_stagea1/runs/stagea1_ft0/D/model_epoch20.pt` | `3b657dec0018203bd6b09fe674f80946931d84c789047c81daff8ad35930bae3` |
| D训练审计 | 上述D目录 `training_audit.json` | `d0c1871427b11d34251154ed9c09c7caf9cfe9689e9c122e41ca13da96f1d658` |
| D的1500批收据 | 上述D目录 `batch_receipts.csv` | `a7eb98b6cf9b04b03f89d3c2908cab99d9246af8b9a84a24be3b2b347f4e3cdd` |
| 历史Top-3目标源码 | `multi_competitor_c3t/objective.py` | `4d54a7c4d8e44905d52ba516d7a3b05dd5cfc15c2b36dd33f318edca3a8ce839` |
| 历史Top-3技术检查 | `multi_competitor_c3t/check.py` | `e688da362fbeb46f62f1e8ee09be0ccd7474f7a0e4158c424a866d2fd5cec972` |

原始依据：StageA1 `stagea/PROVENANCE.json:2–13,710–750`，`ALL_TRAINING_COMPLETE.json:6–16`，`D/training_audit.json:2–50,353–362`；历史Top-3 `runs/stagea0_ft0123/RUN.json:51–59`、`finetune_seed0/M/training_audit.json:10–31,340–351`。不是复制StageA0再改seed：StageA1记录独立初始化、100轮7400步、不载入历史checkpoint、初始状态与StageA0不同。

D的共同原生初始化状态SHA为 `0f377bbd11744ab6354fe91ee69fa847917712dfe0e2f358d2e5d86f7e87ac5d`；scope SHA为 `57daf8c0ab7f8a611bd866c613eec765c84dff9c7de98ca80c253f01ae27b4ed`；零适配器初态SHA为 `f7aa1a87935b5a8fd0289341547940edf5c507494cc1301c2364d0ae82b0d339`。新M必须逐项匹配。

注意：PROVENANCE的 `final_state_hash` 与上述 `state_sha`采用不同历史哈希接口，不能直接按字符串互判不一致。两者各自按原认证函数核对。

## 3. 唯一数学目标：不重新定义历史Top-3

主视图i，真实类y，112概念k，三名不同竞争类j：

\[
(r_{i1},r_{i2},r_{i3})=\operatorname{Top3}_{r\ne y_i}\operatorname{stopgrad}(s_i).
\]

稳定降序，分数并列时类别ID升序；第一名等于原argmax。不使用教师rival，不补第4名，不对选取反传。

\[
E_{ijk}=L_i\land\mathrm{validBinary}(c_{ik})\land H_{y_i k}\land H_{r_{ij}k}
\land(S_{y_i k}\ne S_{r_{ij}k})\land(c_{ik}=S_{y_i k}),
\]
\[
t_{ijk}=S_{y_i k}-S_{r_{ij}k},\quad
w_{ijk}=\operatorname{stopgrad}(W_{y_i k}-W_{r_{ij}k}),\quad
q_{ijk}=w_{ijk}^{T}(e^+_{ik}-e^-_{ik}).
\]
\[
L_M=\frac{1}{N_3}\sum_{E_{ijk}=1}\operatorname{softplus}(-t_{ijk}q_{ijk}),\quad
N_3=\sum E_{ijk},\quad L=L_B+0.1L_M.
\]

N3=0时返回连接Contexts的零，保留基础loss。先索引合法项再计算监督；不以0乘NaN屏蔽。不同rival有效槽数不同，仍对全批有效三元组取均值；不是先每类/每图平均，不再除3，不叠加另一份Top-1损失。

源码逐项依据：`objective.py::select_rivals:8–19`、`reduce_terms:22–59`、`evidence:62–83`、`extra_loss:86–89`；历史执行配置 `protocol.json:112–143`。新入口直接导入上述函数，运行前比对当前源码、历史RUN哈希和执行时快照，避免重实现误差。

## 4. 梯度与容量

选择和mask固定时，令 `a_ijk=−E_ijk*t_ijk*sigmoid(−t_ijk*q_ijk)/N3`：

\[
\partial L_M/\partial e^+_{ik}=\sum_j a_{ijk}w_{ijk},\qquad
\partial L_M/\partial e^-_{ik}=-\sum_j a_{ijk}w_{ijk}.
\]

辅助梯度进入Contexts、其生成器和DINO早期适配器；不直接到p、概率生成器、head或TopK索引。基础CE/BCE/KL照常更新原native模块及head。Frozen FC的运算保留对融合输入的梯度。q是Contexts固定时native margin对独立p的条件偏导，不是全网络因果贡献。

保留CLS768→LayerNorm→Linear512残差，加至冻结ResNet池化512，经过原冻结FC1000，再进入112×64 Contexts、p、正负32维embedding、3584→200原分类头。没有新参数、spatial替代或概念后捷径。trainable=8,287,497，其中原native=7,892,233、adapter=395,264。

依据：`c3t_stagea1/common.py::make_student1:344–353`；`dino_sscbe/method.py::make_student:244–288`；Top-3 `objective.py::analytical_context_gradient:92–100`、`route_gate:103–137`。自由范数保持不变，不继承fixed-norm投影，不加梯度重标定。

同一(i,k)多个合法t相同，但head差向量仍可能冲突；真实抵消不能为通过检查而“修掉”。相同0.1并不保证与Top-1等梯度范数；损失均值只排除简单的三倍项数放大。

## 5. 与现有StageA1 D的逐项匹配

| 项目 | 原D及新M固定协议 / 审计措施 |
|---|---|
| 初始化 | 同一已完成StageA1 epoch100；FT0；不从D权重追加训练。D只作冻结参考。 |
| 数据 | 原TRAIN4796，全任务标签；同一原授权L600、每类3张；U概念target保持NaN。`common.py::train_inputs:227–277`只在授权名单内取概念值。 |
| 类属性 | 原 `c3t.method.attributes`，三张L全部有效二值且一致才可靠；不使用U/VAL/TEST属性。新旧属性NPZ、L成员、112维顺序与TRAIN manifest全部核对。类级代理属性不等于图片级因果真值。 |
| 输入 | 同CenterCrop299主视图、同裁剪水平翻转次视图、同Normalize；逐批对照D的14个MATCH_FIELDS，包含ID、view seed、像素、翻转、实际两视图DINO和RNG。 |
| 视觉资源 | 同官方冻结DINOv2 ViT-B/14 CLS，TRAIN cache SHA `93d55e1b…`，FT0 schedule SHA `3f02120b…`；按实际flip选择feature；无下载/重新提取/替换教师。 |
| 基础目标 | 原StageA1 `finetune.py::forward_loss:59–87`；两视图task CE，.05同视图冻结StageA1教师KL(T=1)，.1主视图合法L BCE；M不额外叠Top-1。 |
| 可训练/冻结 | 原adapter、Context/probability generators、c2y训练；ResNet含FC、BN、spatial与StageA1教师冻结。初始化scope及adapter SHA匹配D，逐轮验证冻结状态。 |
| 优化器 | 原Adam三参数组，native1e-5、head/adapter1e-4，betas(.9,.999)、eps1e-8、wd0，无scheduler/AMP/clipping。`finetune.py:193–198`。 |
| 曝光/更新 | batch64末批60，20轮×75=1500更新，95,920物理图片、191,840视图、12,000合法L主视图曝光；原D不重训。每参数Adam step核对1500。 |
| 评价 | M epoch20完成后，D/M同原native确定性VAL1198口径；重放D与既有预测核对，不改变D；TEST始终禁止。 |

现有D评价的历史限制：`evaluation/REPORT_RECOVERY.json`记录原报告写入NameError后从已保存预测恢复，未重新推理，未修改训练RUN/快照。该恢复记录不是原推理时的前瞻签名。本轮保留FAIL及恢复记录，最终重新严格加载D并核对已保存的ID、p/logits/top1与指标；不把历史尾部审计失败隐去，也不改旧哈希。

## 6. 预注册评价与结论边界

主要指标固定为 **100×(Overall_M−Overall_D)，原VAL1198**。大于0记录本次配对Overall提升；小于或等于0记录未提升，停止本轮，不调整后重跑。Macro-F1、Balanced、Worst、class-level Concept Accuracy/Macro-F1、全部200类、逐图纠错/新增错误以及剔除既知重复ID3310的1197敏感性全部同时报告。

若Overall正而Macro-F1不改善，只能报告Overall口径的局部正结果，不声称所有指标或类别平衡收益。本轮不引入新“显著提升”阈值，不选epoch/seed/子集。没有新的S端点，因此M-D差异包含监督覆盖与边际权重变化，不能独立归因于多方向机制；不重复宣称Top-3已验证独立创新。

StageA0历史77.4207/77.9633和已有StageA1 D77.7129只是已知背景，不保证M的结果。既有同TRAIN3340/VAL3310内容重复保留在主口径并报告敏感性。仅一个StageA1 FT0配对，不称多StageA×多FT完整统计。

## 7. 运行期技术门槛与失败策略

1. `preflight`：文件身份、独立StageA1、D末轮与1500收据、同L权限/属性/缓存/schedule、历史Top-3源码一致。没有模型加载或VAL读取。
2. `check --stage algebra`：复用历史纯张量检查，包括mask、空集、稳定softplus、重复不变性、并列选择及预期方向抵消；不启动真实模型。
3. `check --stage native`：固定TRAIN检查批，检查零适配器等价、与D相同初态/scope、K=1原Top-1的loss/mask/参数梯度一致、Top-3解析路由、有效新增rank、基础BCE权限、有限梯度和参数/BN不变。另用D保存的首批loss/梯度检查新编排的Top-1重放；optimizer updates=0。
4. 技术失败写FAIL锁；正式训练拒绝启动。不得放宽容差、添加epsilon、替换检查样本、改loss或预算。没有自动重试或按VAL决定重训的入口。

旧Top-3数值容差原样继承：K1前向atol/rtol=0；fp32梯度1e-6/1e-5；重复loss1e-7/1e-6；double algebra1e-10/1e-10。模型初始化/原生重放沿原B容差，不改数学运算。

## 8. 新交付与执行顺序

新增目录：`c3t_stagea1_top3/`。配置、预检、技术检查、训练和评价均写入独立 `runs/stagea1_ft0/`，不覆盖历史目录。

完整命令见 `c3t_stagea1_top3/README_RUN_BY_OWNER.md`：依次为metadata preflight → algebra → native → train → evaluate。不能跳过技术门槛。所有命令由用户本人执行；本报告不宣称已运行通过或已有M结果。

必要保留文件：新RUN/冻结配置与源码快照、PRECHECK、零更新技术检查、M的epoch20权重、1500批输入收据、梯度/监督诊断、统一VAL主表、逐图逐类配对表、1197敏感性、D重放和完整评价审计。失败同样保留，不清理/重登记旧实验。

## 9. 新接入代码的人工静态核对

| 接入点 | 实际实现与结论 |
|---|---|
| `c3t_stagea1_top3/common.py::setup/registered_sources/register` | 读取已冻结StageA1 resolved配置，与原配置源码比较；核对原D依赖和历史Top-3执行时快照。只注册新RUN，没有旧initialize/settings调用。PASS_STATIC。 |
| `common.py::prepare` | 原 `source1` 检查独立StageA1；认证D末轮/1500收据/权重SHA；复用原TRAIN权限与输入构建，再与D逐字核对。预检只读元数据、TRAIN及文件哈希，不读取VAL预测。PASS_STATIC，实际数据检查待用户执行。 |
| `common.py::forward` | 先调用原StageA1 `forward_loss("B")` 获取base，再调用未修改的Top-3 `extra_loss("M")`；唯一优化目标 `base+.1*extra`。没有把原Top-1 potential加进去。PASS_STATIC。 |
| `common.py::scope_and_optimizer` | 原三组Adam及原学习率不变；新model初态scope和adapter SHA必须与D一致。无新增参数。PASS_STATIC。 |
| `check.py::algebra/native` | 复用历史数值fixtures和K1等价检查；仅替换algebra返回收据中的source-map供应函数，不改损失或梯度。真实模型检查固定D首批，不按结果换批次。仅VJP、没有optimizer.step。PASS_STATIC，数值结果NOT EXECUTED。 |
| `train.py::train` | 唯一M、1500步；每批在Adam前比较D的14项输入/RNG收据；20轮曝光及Adam步数审计；原生教师/骨干/FC/BN逐轮不变；只存epoch20端点。PASS_STATIC。 |
| `evaluate.py::load_student/execute` | D/M分别严格加载既有/新增端点；D重放保存预测和指标；同一1198数据与CLS，GT仅用于指标；固定3310剔除敏感性；失败不重新选择模型。PASS_STATIC。 |
| `common.py::Guard` | 仅新目录可写；FT不允许读取StageA0模型或KNN数组；D的VAL资料及CLS只在训练完成后开放，TEST拦截。PASS_STATIC。 |

核心行为已人工阅读核对。没有执行语法检查、单元测试、技术检查或模型重放，因此本报告不将任何运行期门槛标成已通过。全部本机命令仅交给用户执行。
