# AwA2 跨类别完全重复：数据准备 STOP 审查

用户运行的 `prepare build` 已扫描全部 37,322 张原图，随后在第一个跨类别重复内容组停止。`prepared/closedset_v1/` 只有失败记录，没有成功 manifest。当前不能进入 StageA 或任何正式训练。

## 已独立核实的这一组

| 图像 ID | 文件字节数 | 文件 SHA256 |
| --- | --- | --- |
| `antelope/antelope_10261.jpg` | 547135 | `283e41b6739d24ac0f334ad6399098ffaced62eee77f5611da1f8ad20ad80966` |
| `deer/deer_10282.jpg` | 547135 | `283e41b6739d24ac0f334ad6399098ffaced62eee77f5611da1f8ad20ad80966` |

这两张文件字节哈希相同，属于不同任务类别下的完全重复内容。这里没有判定哪一个类别标签正确，也没有进行模型推理。当前只核实了报告中的这一组，**不能声称只有这一组冲突**。

原失败记录 SHA256：`307f509aab1a89c76bb1c676b84374072c0b6d54f14d215d24526706c08f823c`。诊断补充前的 `prepare.py` SHA256：`4c813d7d213fbc1b9a9e6079ebe584b65816ae518f09c48488d9739217db2eda`；协议 SHA256：`a39ee9bab106492d1b22bfe306b7e50cd418ab661c06aa515c0a6ca8d6b08aa0`。本次保留三者内容，不放松生产检查。

## 三段输出的含义

1. `Cross-class duplicate content STOP`：真实数据核心检查失败，按预先固定的 v1 规则停止。
2. `Failed preparation directory cannot be used`：`verify` 正确拒绝失败目录，不能删除 `FAILED.json` 或创建假 PASS 来继续。
3. `CPU_SYNTHETIC_PASS`：数学与临时合成数据自测通过，**不代表真实 AwA2 数据通过**。你粘贴的命令按换行独立执行，前一条返回失败不会阻止交互 shell 运行后面的命令，所以它仍然会出现。

## 现在可执行的独立诊断

```bash
cd /home/ubuntu/PycharmProjects/SSCBM-D-CGFS
CUDA_VISIBLE_DEVICES='' .venv/bin/python -B -m awa2_c3t_generalization.diagnose scan
```

由用户本人执行全量 CPU 哈希/解码，预计与一次原 `build` 扫描相近。此次需要重新读取原图，因为原失败发生在 `assemble()` 返回之前，内存中的图像哈希清单没有保存。新诊断会保存清单和全部冲突，以便后续审查；不会重复计算视觉模型特征，也不使用 GPU。

默认独立输出目录：`diagnostics/exact_duplicates_v1/`。输出：

- `IMAGE_INVENTORY.csv`：全部原图 ID、类别、尺寸、字节与 RGB 哈希；没有概念标签、没有 TRAIN/VAL/TEST 分配。
- `DUPLICATE_MEMBERS.csv`：同类重复及跨类冲突的全部成员。
- `CROSS_CLASS_CONFLICTS.json`：所有跨类别内容组及成员；包括不同 JPEG 编码但 RGB 完全相同的情况。
- `DUPLICATE_SUMMARY.json`：总量和 `formal_training_ready=false`。
- `DIAGNOSTIC_SEAL.json`：诊断产物哈希；明确不是数据准备 PASS。

发现跨类冲突时，诊断报告仍会完整写出，**进程返回码为 2**，这是维持数据 STOP 的预期行为。现有失败目录不修改。无跨类冲突的诊断报告同样不能代替正式 manifest 验证。该检查不涵盖裁剪、重编码后像素变化等近重复。

## 处理方案须在完整清单之后固定

现有 v1 规则要求跨类重复 STOP。直接忽略冲突、仅删第一对、随意选一个类别保留，或换一个划分种子均不能解决协议问题。

可供后续审查的一种新协议方案是：保留磁盘原图，把**全部跨类冲突内容组的所有成员**列入固定排除清单，再在剩余参与池按原固定种子分层，重新审计每类支持和 L150。这样不需要猜测哪个类别正确，但会减少参与图像并改变数据定义，必须单独命名并明确披露；不能声称原 v1 已通过。

**这个方案尚未实施。** 当前只补充诊断工具，不删除、不筛选、不重标注、不构建新划分，不变更 C3T 公式、超参数或种子。没有查看任何 AwA2 模型性能或 TEST 结果。
