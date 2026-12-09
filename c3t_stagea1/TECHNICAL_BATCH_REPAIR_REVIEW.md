# StageA1混合技术批次最小修复与重新认证

状态：**PASS_MANUAL_STATIC_ONLY；修复后的preflight/check尚未执行**。
本轮只用IDE阅读/编辑；没有执行shell、Python、CPU/GPU程序、模型、检查、归档或训练。本报告不宣称新技术检查已PASS。

## 1. 失败事实与未训练状态

原检查由我准备的technical_check()直接读取未shuffle的前64个TRAIN位置，未保证L/U组成；这是检查批次构造错误。

现有实际证据：
- runs/stagea1_ft0/FAIL_stagea_1794535600150916049.json:3–4：错误为technical TRAIN batch needs both L/U，traceback位于旧stagea.py:103的technical_check()。
- 原RUN.json:36登记旧stagea.py SHA：
  5bf4d39002fd299212affc89b1d037e828a3d93336bda5123361a3012cf8446d。
  这是**已有登记值**，不是本轮计算的新hash；旧source_snapshot仍保存原始实现。
- IDE当前目录树未见该run的stagea/、B/、D/或evaluation/。
- IDE含excluded的独立*.pt、*.pth、*.ckpt、*.safetensors搜索在c3t_stagea1/内均为空；项目内精确文件名clean_sscbm_seed1_final_epoch100.pt搜索也为空。

源码控制流确认：失败断言在正常_run_step、backward、configure_optimizers之前。正式train()只有显式--stage train才进入，且先建立run/stagea/，最后才写checkpoint。现有FAIL及目录/文件证据与“仅技术检查失败、没有StageA1正式训练产物”一致；**本轮未加载任何权重来核验**。

归档工具还会由所有者在真正重新注册之前再次检查整个c3t_stagea1/runs命名空间。有checkpoint、部分训练目录、完成/PASS记录、未知产物或来源变化即停止，不以旧FAIL掩盖新训练事实。

## 2. 唯一既有代码改动

文件：c3t_stagea1/stagea.py。
只修改technical_check()的批次构造，现位于:94–114；其它训练/检查函数未改。

1. 在函数局部导入Subset。
2. 从ds.l_choice构造bool legal mask，并核对其L位置与ds.labeled_global_indices完全相等。
3. 按**原始global index升序**取前32个L及前32个U；不足任一数量即停止，不补样、不猜标签。
4. 拼接L32、U32，使用Subset(IndexedDataset(ds), indices)及原DataLoader(batch64, shuffle=False, workers0)。
5. 核对raw[6]仍是原TRAIN全局索引，raw[3]仍等于认证legal mask。
6. 原“同时存在L/U”断言逐字保留，未取消或放宽。

权限依据：
- common.py train_inputs:193–243读取认证L600名单及TRAIN hash，仅为L提取概念GT；
- stagea.py dataset_and_config:29–44绑定同一数据集的L名单、GT/U清零、KNN映射；
- clean_baseline/stagea_seed0.py IndexedDataset:144–147保持原全局索引。

形式上，I_L=first32{ i : legal_i=1 }，I_U=first32{ i : legal_i=0 }，
I_check=concat(I_L,I_U)。选择不使用任务表现、类别难度、VAL/TEST或额外随机抽样。

Subset包在IndexedDataset**外面**，故输出索引不是0–63的子集编号。图像仍由同一个ds.__getitem__产生，原ColorJitter/RandomResizedCrop/flip/Normalize全部保留；没有换成eval transform。

fresh_model()的位置和实现不变。新索引选择不调用RNG。技术批次的像素随固定Seed1和原增强产生，污染分支复用已取得的同一批像素，不再取一次随机增强。

这32/32只用于将被丢弃的技术检查模型；不调整正式训练的L/U比例。

## 3. 明确保留不变的内容

| 项目 | 依据/状态 |
| --- | --- |
| 正式训练DataLoader | stagea.py train()，当前:190；仍IndexedDataset(ds)、batch64、shuffle=True、drop_last=True、workers4 |
| StageA1初始化/模型 | 原fresh_model；同ImageNet文件、seed1、450tensor、原native head |
| StageA训练loss/预算 | 原CleanSSCBM._run_step；100epoch/7400更新、原SGD及scheduler |
| 其它技术断言/容差 | 污染不变性、梯度有限性/比较、BN、native replay、optimizer配置均未改 |
| B/D、F0、C3T | common.py、finetune.py、evaluate.py、protocol.json及旧方法文件均未改 |
| 旧运行证据 | RUN.json、FAIL、resolved_protocol、source_snapshot全部未编辑 |
| 新hash | 没有预填；所有者新preflight真实计算并登记 |

## 4. U概念GT NaN污染不变性：人工复审

现stagea.py technical_check:115–165保留原逻辑：

- 正常批：32个L用于合法概念BCE，32个U使空间KNN pseudo BCE路径实际生效。U原始GT仍为ds中的清零占位。
- 保存正常前向前的全部state_dict及CPU/CUDA RNG；计算正常loss、三类observed输出、干预mask和全部参数梯度。
- 清空梯度，strict恢复原状态及RNG；只将batch[2]的U概念占位置为NaN。图片、任务标签、L mask、合法L概念、邻居概念及权重不变。
- clean_baseline/sscbm.py:68–73仅把c[l]复制到全零permitted_c；NaN U不经乘零进入图，干预mask也被l限定。
- 其:91–103的概念L BCE只读取c[l]，U pseudo来自原合法L邻居nc/nw，**不读取c[~l]**。不对合法邻居概念注入NaN，因为那不是本次要隔离的U原始GT。
- 严格比较两次loss、native/spatial/task输出和干预mask；随后保留原全部参数梯度比较atol=1e-7、rtol=1e-5。
- 两次前向之间恢复BN running buffers/counters，且复用同一图像张量；因此不把BN历史或增强差异误当GT影响。
- 最后再次strict恢复模型，eval native replay，创建原optimizer核对配置但不step；PASS回执仅在所有原检查通过后写入。

**没有放宽断言、添加epsilon、改变loss或跳过U路径。** 这是有限TRAIN批次上的技术验证，不是全部训练数据权限的独立穷尽证明或性能验证。实际数值PASS仍待所有者运行。

## 5. 旧记录归档方案

新增独立文件archive_failed_preflight.py，只用Python标准库，无项目/NumPy/Torch导入，不加载模型、图片、pkl或概念GT，不注册RUN。

归档前必须确保相关实验进程已经退出，没有其它终端同时写这个run。

工具按以下顺序执行，任一步失败即停止：
1. 检查整个c3t_stagea1/runs下没有模型/部分checkpoint文件（含.pt/.pth/.ckpt/.safetensors/.bin及其临时后缀），所有端点均无stagea/B/D/evaluation目录。
2. 当前run根目录只接收已知失败预检文件、FAIL_stagea_*.json、.cache与source_snapshot；若有技术PASS、完成记录或未知产物即停止。
3. 核对确实存在本次L/U失败及旧RUN协议/旧stagea哈希；逐项验证**旧snapshot与旧RUN登记hash一致**。
4. 除stagea.py外，所有已登记当前源码必须仍等于旧hash；修复后的stagea.py只记录其真实新hash，不写入旧RUN。
5. 对整个旧run的文件bytes/SHA和目录结构建归档清单；拒绝symlink或特殊文件。
6. 在archives/下创建唯一时间戳目录，先写ARCHIVE_INTENT.json，重新检查，然后同文件系统rename整个旧run为old_run/；不合并、不覆盖、不删除。
7. 对归档后每个文件重新核对bytes/SHA及目录结构；再次确认canonical run未被并发重建、没有正式训练产物，才写ARCHIVE_COMPLETE.json。

归档位置（运行时打印准确路径）：
/home/ubuntu/PycharmProjects/SSCBM-D-CGFS/c3t_stagea1/archives/stagea1_failed_lu_batch_<UTC时间戳>_<唯一后缀>/old_run/

其中原RUN、原FAIL和原source_snapshot保留原始内容。归档回执在old_run/外，不向旧证据内部补写字段。

之后原canonical路径为空，才用原common.initialize()做全新preflight：它自动计算修复源码真实SHA、写新RUN及新snapshot。**不修改旧RUN、不手工更换hash、不把旧PASS搬回新目录。**

若归档中断或出现不一致，保留原目录/ARCHIVE_INTENT与已移动的old_run；停止，不自动回滚、删除或继续注册。先检查实际归档状态。运行期间不支持并行写入，不把这个工具描述成文件系统不可变锁。

## 6. 所有者单行命令

本轮只重新建立技术认证，**没有正式训练命令**。以下均由所有者本人执行。

依次执行，每步成功后再进行下一步：

~~~bash
cd /home/ubuntu/PycharmProjects/SSCBM-D-CGFS && .venv/bin/python -B c3t_stagea1/archive_failed_preflight.py --archive
~~~

~~~bash
cd /home/ubuntu/PycharmProjects/SSCBM-D-CGFS && .venv/bin/python -B -m c3t_stagea1.stagea --stage preflight
~~~

~~~bash
cd /home/ubuntu/PycharmProjects/SSCBM-D-CGFS && .venv/bin/python -B -m c3t_stagea1.stagea --stage check --device cuda:0
~~~

也可使用这一条串联单行；&&使任何失败都阻止后续步骤：

~~~bash
cd /home/ubuntu/PycharmProjects/SSCBM-D-CGFS && .venv/bin/python -B c3t_stagea1/archive_failed_preflight.py --archive && .venv/bin/python -B -m c3t_stagea1.stagea --stage preflight && .venv/bin/python -B -m c3t_stagea1.stagea --stage check --device cuda:0
~~~

预期顺序：
- FAILED_CHECK_ARCHIVED_NO_TRAINING_ARTIFACTS及ARCHIVE_RECEIPT绝对路径；
- STAGEA1_METADATA_READY；
- 只有实际全部检查通过才有STAGEA1_TECHNICAL_PASS optimizer_updates=0。

归档本身不创建新RUN。preflight成功只认证元数据，不替代GPU数值check。再次失败就保留新FAIL，不自行改方法或放宽比较。

## 7. 回传与交付

本轮代码交付：
- stagea.py：仅技术批次构造修改；
- archive_failed_preflight.py：所有者执行的旧失败run归档工具；
- 本TECHNICAL_BATCH_REPAIR_REVIEW.md。

所有者执行后回传：
- archives/<本次目录>/ARCHIVE_INTENT.json与ARCHIVE_COMPLETE.json；
- 保留old_run/RUN.json、FAIL_stagea_1794535600150916049.json及source_snapshot；
- 新runs/stagea1_ft0/RUN.json、resolved_protocol.json、TRAIN_identity.json、STAGEA_INPUTS.json；
- 新STAGEA_TECHNICAL_PASS.json，或新的FAIL_stagea_*.json。

**当前归档尚未执行，旧run仍在原处；修复后的preflight/check也尚未执行。没有生成或改写正式checkpoint，没有访问VAL/TEST。**
