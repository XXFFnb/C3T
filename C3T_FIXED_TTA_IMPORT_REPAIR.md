# C3T固定TTA：导入阻塞修复说明与静态审查

## 裁决与范围

**PASS_STATIC_IMPLEMENTATION；尚未由助手执行任何程序，新的预检及完整技术检查等待所有者运行。** 不提前签发TECHNICAL_PASS。

只修改隔离实验 `c3t_fixed_tta/` 的入口、导入审计和记录。历史SSCBM、B/Top-1/Top-3实现、SDK源码、模型权重和实验结果均不修改。原TTA的T=1、0.5/0.5两视图、五成员1/5、15个checkpoint、预处理、VAL身份、1197敏感性及数值容差不变。

## 1. 已有实际证据

原技术检查尾部FAIL保留在 `c3t_fixed_tta/runs/fixed_5_members_val/failures/STOP_check_1794632938542980169.json`。原检查没有完整TECHNICAL_PASS；不能从终端的15条数值打印补造认证。

用户执行的CPU取证文件：

`c3t_fixed_tta/runs/fixed_5_members_val/guard_diagnostics/cpu_import_1794634059385492614/GUARD_DIAGNOSTIC.json`。

- 第43–54行：`subprocess.Popen`，argv=`["lscpu"]`，原Guard拒绝。
- 第222–234行：`subprocess.Popen`，argv=`["fc-list","--help"]`，原Guard拒绝。
- 第405–413行：未加载checkpoint、未构造模型、未前向、未调用CUDA初始化或访问TEST。
- 两项都发生在 `CLEAN_SSCBM_DEFINITIONS_ONLY` 导入阶段；该CPU记录不是新模型结果。

## 2. lscpu的完整触发结构

历史模型定义包含真实Lightning及sklearn依赖：`models/sscbm.py:5,11–14`、`models/cbm.py:3–9`、`cem/cem/metrics/accs.py:1–3`。一条静态可达的完整导入链为：

```text
clean_baseline/sscbm.py:5 导入SSCBM
  -> models/sscbm.py:11 导入CBM_SSL
  -> models/cbm.py:3 导入sklearn.metrics
  -> sklearn/metrics/__init__.py:7 导入_classification
  -> sklearn/metrics/_classification.py:19–20 导入scipy.sparse/scipy.special
  -> scipy/special/__init__.py:793 导入_support_alternative_backends
  -> scipy/special/_support_alternative_backends.py:8 导入scipy._lib._array_api
  -> scipy/_lib/_array_api.py:24–34 导入array_api_compat.numpy
  -> scipy/_lib/array_api_compat/numpy/__init__.py:9 clone_module("numpy", globals())
  -> scipy/_lib/array_api_compat/_internal.py::clone_module:64–68 遍历dir(numpy)、hasattr/getattr
  -> numpy/__init__.py::__dir__:336–337 暴露testing
  -> numpy/__init__.py::__getattr__:326–328 导入numpy.testing
  -> numpy/testing/__init__.py:11 导入_private.utils
  -> numpy/testing/_private/utils.py:1253 在模块导入时调用check_support_sve()
  -> check_support_sve:1244–1249 subprocess.run('lscpu', capture_output=True, text=True)
  -> subprocess.Popen -> 原Guard拒绝 -> 该函数捕获OSError并返回False
```

上述SDK路径均相对 `.venv/lib/python3.11/site-packages/`。CPU诊断第67–184行直接保存了从SciPy `_array_api` 到NumPy探测的实际栈；上游Lightning/sklearn有共享的导入入口，旧32帧记录不保证上述某一分支是首次触发者。这里将静态可达路径和已保存的实际栈分开陈述。修复版记录128帧以保留更完整上游。

另外，本实验本身需要真实 `np.testing.assert_allclose/assert_array_equal`。即使删去一个sklearn导入，数值检查也仍需要NumPy testing。该SVE值位于testing模块，不是ResNet/DINO/SSCBM的计算或CPU指令分派设置；当前SDK源码中，该变量只在testing文件第41和1253行引用。

## 3. fc-list的完整触发结构

```text
clean_baseline/sscbm.py:5 -> models/sscbm.py:13
  -> utils.py:11 import matplotlib.pyplot
  -> matplotlib/pyplot.py:69,73 导入Figure/Axes
  -> matplotlib/axes/_base.py:14 导入offsetbox
  -> matplotlib/offsetbox.py:33 导入matplotlib.text
  -> matplotlib/text.py:16 导入font_manager
  -> matplotlib/font_manager.py:1643 _load_fontmanager()
  -> _load_fontmanager:1637 构造FontManager
  -> FontManager.__init__:1101 findSystemFonts()
  -> findSystemFonts:291 _get_fontconfig_fonts()
  -> _get_fontconfig_fonts:254 subprocess.check_output(['fc-list','--help'])
  -> subprocess.run -> subprocess.Popen -> 原Guard拒绝
  -> _get_fontconfig_fonts:259–260 捕获OSError并返回[]
```

CPU诊断第237–394行保存了Axes/offsetbox/text/font_manager到Popen的实际栈。Lightning等依赖也可能引用Matplotlib，原项目的可视化函数则明确从 `utils.py` 引入；这些导入都不用于本次native推理的像素、特征或logits计算。

两库捕获PermissionError（OSError子类），因此旧程序能继续完成数值重放，而Guard在尾部仍保存了违规标记。故障是导入附带探测与严格审计边界冲突，不是TTA概率或模型权重错误。

## 4. 最小修复方式

新增 `c3t_fixed_tta/import_boundary.py`，只依赖标准库；`run.py` 在NumPy、SciPy、Matplotlib和模型依赖导入之前启动该审计作用域。

隔离范围仅有：

1. NumPy testing真实 `check_support_sve`、真实SDK文件路径、确切 `run('lscpu', capture_output=True, text=True)`。
2. Matplotlib真实 `_get_fontconfig_fonts`、真实SDK文件路径、确切 `check_output(['fc-list','--help'])`。

作用域先人工对应并在用户运行时验证SDK函数AST中的原有回退结构，登记完整源码SHA；每次命中检查调用者module、函数名、源路径及参数。随后在进入Popen之前抛出明确的OSError，使各库自己的既有处理分别返回False或空列表。**不执行子进程，不制造成功输出，不替换NumPy断言，不修改SDK文件或模型类。** 这与旧Guard拒绝后这两库实际采取的回退相同。

`subprocess.Popen` 对象始终保持原样并由审计无条件阻止；`os.system`、网络和任何未知请求仍被阻止。`run/check_output` 的作用域适配器对其他调用委托原函数，实际子进程仍必然经过Guard。退出时恢复这两个适配器；审计hook从不移除或停用。

使用探测叶节点的隔离，保留真实Lightning、sklearn、SciPy、Matplotlib和历史模型定义，避免为了删除可视化/训练依赖而重写模型继承或用假模块代替旧实现。所有导入及预检的真实NumPy断言都在审计内执行，没有无审计预加载。

原Input白名单确认路径后才登记为可读。原图只有在固定VAL身份校验完成、进入check/evaluate阶段后才登记；TEST入口继续禁止，输出只能写修复目录。未知拒绝即时保存参数、阶段和128帧栈，导入后、模型加载后及每个端点结束都检查审计，避免再次跑完15个端点才丢失原因。

## 5. 源码与结果完整性

旧目录完全保留：

```text
/home/ubuntu/PycharmProjects/SSCBM-D-CGFS/c3t_fixed_tta/runs/fixed_5_members_val/
```

修复版新目录：

```text
/home/ubuntu/PycharmProjects/SSCBM-D-CGFS/c3t_fixed_tta/runs/fixed_5_members_val_import_repair1/
```

没有修改旧 `PREFLIGHT_COMPLETE.json`、STOP、CPU诊断、DINO视图审计或缓存，没有删除/覆盖历史文件。修改的现有实验文件仅common/check/run/evaluate、protocol和README；新增导入边界及本说明。`protocol.json` 的数值/模型/数据字段保持原样，只有输出路径改为修复目录。

新预检将原预注册协议除output外逐字段比较，并核对15个成员完全相同。旧输入指纹中只有明确列出的六个TTA执行文件允许记录新旧SHA差异；全部checkpoint、数据、缓存、历史模型源码及旧依赖必须与原指纹完全一致。新源码和SDK指纹重新注册，新记录同时指向旧预检SHA，不把旧签名改成新签名。

## 6. 完整重检与真正的PASS

新预检进行CPU依赖导入和文件身份检查，不构造模型、不反序列化checkpoint、不读取原图、不初始化CUDA。它的导入收据只认证受审计作用域，明确不能认证模型数值性能。

随后用户必须重新执行原完整check：DINO原图64复核、全1198翻转特征重新提取、全15学生的1198原图/200类概率重放及各64张翻转技术前向；参数/BN状态和native3584重构检查全部保留。所有数值阈值不变，不从旧FAIL或旧缓存跳过这些前向。

只有上述全量检查和审计都实际通过，才由程序生成新目录的 `TECHNICAL_CHECK_PASS.json`。标记还绑定SDK指纹、受审计导入收据和所有技术文件哈希。正式evaluate拒绝缺少这些真实新认证的运行。

## 7. 所有者本机命令

先运行新预检（包括CPU依赖导入）：

```bash
cd /home/ubuntu/PycharmProjects/SSCBM-D-CGFS && .venv/bin/python -B -m c3t_fixed_tta.run --stage preflight
```

预检通过后，完整重跑技术检查：

```bash
cd /home/ubuntu/PycharmProjects/SSCBM-D-CGFS && .venv/bin/python -B -m c3t_fixed_tta.run --stage check --device cuda:0
```

只有出现 `FIXED_TTA_TECHNICAL_PASS` 后才执行正式评价：

```bash
cd /home/ubuntu/PycharmProjects/SSCBM-D-CGFS && .venv/bin/python -B -m c3t_fixed_tta.run --stage evaluate --device cuda:0
```

无需删除旧目录、改写旧哈希或执行归档shell命令。新 `import_audits/<阶段_时间戳>/` 保存 `IMPORT_BOUNDARY_START.json`、被隔离探测的JSONL、导入收据；未知访问记录到 `access_denials.jsonl` 和STOP。若失败，回传新目录对应日志，不改变探测规则或数值阈值。

## 8. 人工静态审查结论

| 检查 | 结论 |
|---|---|
| 两条触发链与原OSError回退 | 源码及用户CPU记录支持 |
| 历史模型、SDK及checkpoint未修改 | 本次编辑范围确认；新预检逐文件再认证 |
| Popen/网络仍禁止，Guard始终开启 | 源码确认，原Popen身份也在运行时检查 |
| 无无审计依赖预导入 | 入口顺序确认；发现testing/font_manager提前加载即STOP |
| 真正的NumPy断言、完整15端点重检 | 保留，未更改阈值或改为伪结果 |
| 科学协议变化 | 仅新输出目录；数值和数据协议无变化 |
| 新TECHNICAL_PASS | 尚无，由用户真实运行产生 |

助手没有执行shell、Python、CPU/GPU程序、模型加载、静态测试或检查脚本；本说明没有虚构运行成功或新的性能结果。
