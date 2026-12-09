# 技术检查尾部访问审计失败：最小定位交付

## 已确认

- 用户终端显示15个模型的1198图/200类原图重放和翻转64技术前向全部走到了PASS打印；随后在 `check.py:94` 的 `guard.clean()` 停止。没有正式TTA成绩，也没有整体技术PASS。
- `runs/fixed_5_members_val/failures/STOP_check_1794632938542980169.json:3–9` 只保存总错误，没有保存被拒绝的路径、子进程参数或 `guard.events`。目前不能确认具体访问对象，不能把未知事件直接放行。
- `common.py::Guard.deny:218–220` 先记录到内存再抛PermissionError；`Guard.clean:248–249` 只输出总提示。依赖库可以捕获该异常继续运行，直到末尾才整体失败。当前失败日志不足是本次可确认的实现缺陷。
- `technical/DINO_VIEW_AUDIT.json:13–29` 已留下真实翻转CLS缓存、视图身份和DINO复核记录。但原图重放NPZ和逐模型重放CSV在 `guard.clean()` 后才保存，当前并未落盘，不能仅凭终端打印补造认证记录。

## 静态发现的一条可能触发路径

`models/sscbm.py:13` → `utils.py:11` → `matplotlib.pyplot`。

当前SDK `.venv/lib/python3.11/site-packages/matplotlib/font_manager.py::_get_fontconfig_fonts:250–260` 调用 `subprocess.check_output(['fc-list', '--help'])`，并捕获 `OSError`。原Guard禁止 `subprocess.Popen`；PermissionError属于OSError，因此这类字体探测可能被拦截但不终止导入。**这解释了可能的“运行继续、末尾失败”机制；旧事件列表丢失，尚不能证明实际仅由此项触发。**

不修改或跳过 `guard.clean()`，不清空事件列表，不放宽数据权限，不把旧FAIL改为PASS。

## 新增CPU诊断

仅新增 `diagnose_guard.py` 和本说明，不修改已经登记的common/check/run、协议、预检JSON、旧失败或缓存。因此原源码SHA256没有被改写。

诊断保留原Guard拒绝策略，在拒绝发生前追加保存事件、路径/子进程argv、阶段及调用栈；不导出子进程环境变量。仅导入本来会用到的依赖/模型类定义，不构造模型、不加载checkpoint或数组、不调用runtime/CUDA初始化/forward，不读VAL或TEST图片。使用独立的新缓存目录复现首次导入，不改旧Matplotlib缓存。

由用户本人执行：

```bash
cd /home/ubuntu/PycharmProjects/SSCBM-D-CGFS && .venv/bin/python -B -m c3t_fixed_tta.diagnose_guard
```

输出在原结果目录下新增：

```text
c3t_fixed_tta/runs/fixed_5_members_val/guard_diagnostics/cpu_import_<时间戳>/
```

请回传 `GUARD_DIAGNOSTIC.json`；若存在，也回传 `denied_requests.jsonl`。终端会直接打印被拦截请求。诊断成功保存不代表技术检查PASS；若导入阶段未复现，则如实标记该范围未捕获，不能推断审计已通过。

## 后续处理边界

先根据真实请求区分依赖探测与实际数据/网络越权，再给出针对该对象的最小修复及保留旧FAIL的新认证流程。现在不直接建议重跑15模型检查或正式评价，避免再次完成GPU前向后丢失诊断。原失败记录、已生成翻转特征和全部冻结模型继续保留。

助手仅进行了源码阅读、文件编辑和人工静态核对，没有执行本诊断或其他程序。
