# StageA1 AF_UNIX临时路径修复与冷启动重新认证

状态：**人工静态审查完成；归档、CPU IPC检查、GPU检查及新训练均未执行**。
本轮只阅读IDE源码/记录、编辑工程代码，未执行shell/Python/CPU-GPU程序，未打开VAL/TEST数据。

## 1. 先结束卡住的进程

当前队列线程异常可能让主进程仍阻塞在next(DataLoader)。在原终端按Ctrl+C，直到返回shell提示符；不要并行重跑，也不要删除stagea目录、旧RUN或PASS。

没有使用pkill等批量终止命令，也没有由助手处理任何进程。归档工具假定相关实验进程已退出；不支持并行写入。

## 2. 根因与本次实际修复

原common.settings()把TMPDIR固定为很长的
c3t_stagea1/runs/stagea1_ft0/.cache/tmp。

本机CPython真实路径：
- /usr/lib/python3.11/multiprocessing/util.py，get_temp_dir:144–156：
  在tempfile默认目录下创建pymp-*并缓存；
- /usr/lib/python3.11/multiprocessing/connection.py，arbitrary_address:70–77：
  再拼接listener-*；
- 同文件SocketListener:600–608：使用该字符串socket.bind(address)；
- /usr/lib/python3.11/tempfile.py，mkdtemp:500–535：返回拼接的路径，没有在此把symlink别名替换成长realpath。

用户终端已经实际报AF_UNIX path too long。技术检查原来使用workers0，所以它未覆盖4-worker FD传输。

**既有训练实现仅改common.py的临时路径设置及同一物理run内的socket连接核验：**
1. 新prepare_short_ipc_tmp(out)建立私有0700目录：
   /tmp/c3t1-<uid>-<输出路径hash12>/
2. 其中t是指向原out/.cache/tmp的短symlink。它只缩短socket使用的路径字符串；真正临时文件仍在原隔离run内。
3. 同步设置TMPDIR/TEMP/TMP及tempfile.tempdir，避免stdlib先前缓存的长路径继续生效。
4. 核对multiprocessing实际缓存保留短别名且指向当前run；若缓存不合格则停止，要求新进程，不静默修改内部缓存字段。
5. Guard的socket.connect对地址先resolve再核验仍在同一out。原文件读写Guard原本就先resolve，因此无需开放额外写目录。
6. TCP连接/域名解析仍拒绝；不开放任意/tmp，不切换tensor sharing strategy。

直接在命令前设置TMPDIR=/tmp不足以修复原实现，因为settings()会覆盖它。也不使用num_workers=0绕开错误。

不变：4个正式worker、shuffle=True、drop_last=True、batch64、原增强、seed、模型、初始化、SGD/loss/BN/scheduler、100epoch7400步；B/D的原协议不变。上一轮32L/32U技术批次修复保留，本轮stagea.py未再修改。protocol.json及其它既有训练文件未修改。

## 3. 当前运行证据及认证限制

IDE可读材料：
- STAGEA_TECHNICAL_PASS.json记录历史0 optimizer updates、U污染最大梯度差1.4901161193847656e-08及native replay误差0。
- 这只是一份历史技术检查回执，不证明4-worker传输已通过，也不能复用为修复后源码的PASS。
- 当前run出现stagea/batch_receipts.csv，IDE读出的内容为空，未见最终StageA1 checkpoint/epoch结果。
- 但错误来自后台queue feeder：**不能仅据报错或空收据断言实际SGD步数为0**。进程尚未退出时还可能有缓冲/并发写入。
- 当前IDE可读RUN/source_snapshot仍展示旧的首64检查批次实现，而工作区已有32L/32U；本轮不替它补写hash或断言其认证链一致。归档时按所有者实际文件重新核对并记录差异。

恢复只接受：所有进程退出后，无checkpoint、无epoch/provenance结果，stagea至多含一个严格0 bytes的batch_receipts.csv。任何非空收据或其它正式产物均停止并保留现场，不能删除它们来强行通过。

## 4. 冷归档方案：不用上一轮的archive_failed_preflight命令

新增archive_ipc_attempt.py，复用上一轮纯文件归档工具的标准库函数，不导入模型/Torch或新训练runner。

它会：
- 扫描c3t_stagea1/runs整个命名空间，拒绝模型/临时checkpoint文件；
- 允许当前stagea目录仅为空或含0 bytes收据；不允许B/D/evaluation或其它训练结果；
- 保留旧RUN、旧PASS、全部FAIL、stagea目录、cache及source_snapshot；
- 核对旧snapshot与旧RUN登记hash；除本次common.py和已知上一轮stagea.py修复外，当前其它登记源码必须未改；
- 记录真实live/registered hash差异及旧PASS的RUN绑定状态，但**不修改旧RUN或旧PASS**；
- 对完整旧目录建立文件hash/bytes清单，写ARCHIVE_INTENT，再原子rename到唯一archive/old_run；
- 归档后复核每个文件和目录结构，成功才写ARCHIVE_COMPLETE；
- 不创建新RUN、不伪造新的PASS、不加载/续用旧模型。

归档位置由工具打印：
c3t_stagea1/archives/stagea1_failed_ipc_<时间戳>_<唯一后缀>/old_run/

旧记录即使有认证疑点也完整保留，不能“修复成”新成功记录。若snapshot/登记本身不符，或出现非空收据/正式产物，工具停止，回传具体错误再审查；不自动放宽。

## 5. 新增独立CPU传输检查

check_ipc.py只做TRAIN传输检查：
- 使用真实原TRAIN Dataset、IndexedDataset、原图像增强、同认证L/U/KNN；
- DataLoader为batch64、shuffle=True、drop_last=True、**4 workers**；
- 新进程固定CPU RNG，读取连续4个批次；不构造模型/optimizer，不前向/反向，不调用CUDA算子；
- 记录4个worker PID及实际AF_UNIX连接地址，核对至少4个FD-sharing端点、短路径、物理临时目录、样本ID/权限、有限CPU张量；
- 固定30秒取数超时，只用于技术检查；不改变正式训练DataLoader的timeout；
- 正常/失败均使用本机已阅读的PyTorch DataLoader shutdown路径关闭worker；
- 通过后写IPC_TRANSPORT_PASS.json，绑定新RUN、检查脚本hash和实际路径。
- 这不是正式训练样本序列的逐位重放或性能实验；正式训练仍在另一个新进程由fresh_model(seed1)重置随机流。

原GPU check仍验证32L/32U的模型/损失/NaN污染/梯度，不能用CPU IPC PASS替代；反过来也不能用旧workers0 GPU PASS替代IPC检查。

## 6. 所有者执行顺序

先确认原终端已退出，无并发实验进程。**以下命令均未由助手执行。**

1. 归档失败启动现场；任何非空收据/正式结果均阻止继续：

~~~bash
cd /home/ubuntu/PycharmProjects/SSCBM-D-CGFS && .venv/bin/python -B -m c3t_stagea1.archive_ipc_attempt --archive
~~~

2. 全新源码登记与数据预检：

~~~bash
cd /home/ubuntu/PycharmProjects/SSCBM-D-CGFS && .venv/bin/python -B -m c3t_stagea1.stagea --stage preflight
~~~

3. CPU四worker真实传输检查（0更新、无模型）：

~~~bash
cd /home/ubuntu/PycharmProjects/SSCBM-D-CGFS && .venv/bin/python -B -m c3t_stagea1.check_ipc
~~~

4. GPU模型技术检查（仍0 optimizer updates）：

~~~bash
cd /home/ubuntu/PycharmProjects/SSCBM-D-CGFS && .venv/bin/python -B -m c3t_stagea1.stagea --stage check --device cuda:0
~~~

可复制这一条完成“归档→重新登记→IPC→模型检查”；其中**不含正式训练**：

~~~bash
cd /home/ubuntu/PycharmProjects/SSCBM-D-CGFS && .venv/bin/python -B -m c3t_stagea1.archive_ipc_attempt --archive && .venv/bin/python -B -m c3t_stagea1.stagea --stage preflight && .venv/bin/python -B -m c3t_stagea1.check_ipc && .venv/bin/python -B -m c3t_stagea1.stagea --stage check --device cuda:0
~~~

只有以上全部成功后，使用原正式训练命令：

~~~bash
cd /home/ubuntu/PycharmProjects/SSCBM-D-CGFS && .venv/bin/python -B -m c3t_stagea1.stagea --stage train --device cuda:0
~~~

预期启动会先打印SHORT_IPC_TMPDIR；这是运行时实际别名，不是本轮伪造的预先测量值。任何步骤失败立即停止，不继续formal train，不手工修改RUN/FAIL/PASS或epoch预算。

## 7. 交付与回传

代码/说明：
- common.py：短临时别名及alias-aware Guard；
- archive_ipc_attempt.py：专用于本次空收据启动失败的冷归档；
- check_ipc.py：四worker TRAIN transport检查；
- 本IPC_TMP_REPAIR.md。

归档脚本依赖现有archive_failed_preflight.py的纯文件函数；上一轮脚本本身保持不变，不直接用其旧归档入口处理本次stagea目录。

回传：
- 本次archive的ARCHIVE_INTENT.json / ARCHIVE_COMPLETE.json；
- 新RUN.json / resolved_protocol.json；
- IPC_TRANSPORT_PASS.json；
- 新STAGEA_TECHNICAL_PASS.json，或新的FAIL_*.json；
- 若正式训练启动，再按原协议保留完整stagea/记录。

当前仅完成代码和人工静态审查。没有执行技术检查、训练、文件归档、临时目录创建、自动测试或数据统计；没有修改旧RUN、旧PASS、权重或历史结果。新检查结果为NOT RUN。
