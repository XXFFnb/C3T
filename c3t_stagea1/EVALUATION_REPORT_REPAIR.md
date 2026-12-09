# StageA1 最终评价报告恢复：缺少 json 导入

状态：仅完成代码编写与人工静态审查；**所有者命令尚未执行，未声称恢复检查已通过**。

## 已确认的故障位置与现存输出

- `evaluate.py:execute` 第149行调用 `json.dumps(paired)`，文件顶部没有 `import json`。
- 同函数第109–131行已写出各指标CSV、逐图预测、配对结果、预测NPZ及重复剔除敏感性；第132–140行已写出 `EVALUATION_AUDIT.json`。
- 因此该异常发生在所有模型推理、指标保存之后；`RESULTS.md` 与最后的 `FINAL_VAL_COMPLETE.json` 尚未生成。
- IDE已读到本次 `FAIL_evaluation_1794549210354621640.json`，错误为上述 NameError；不能删除或把它改写为PASS。
- `RUN.json:source_sha256` 已登记 `c3t_stagea1/evaluate.py`。`evaluate.py:load_final` 还核对checkpoint中的整个训练源码映射。因此本次**不修改登记的evaluate.py、不补写RUN哈希、不重训、不删除evaluation目录重跑推理**。

## 最小科学范围的恢复方式

新增 `finish_evaluation.py`，只补全已保存评价的文本报告和独立恢复回执。它仅使用Python标准库，由所有者运行。

人工静态核对依据：

- `execute`：验证原RUN、所有登记源码与原snapshot、已保存评价审计与训练完成门禁的哈希绑定；验证StageA1和B/D checkpoint文件SHA256及各训练审计SHA256。checkpoint只按字节计算哈希，不反序列化。
- `task_scores` / `match`：从原逐图CSV核对Overall、Macro-F1、Balanced、Worst、200类统计、D−B逐图纠错/恶化/净变化；公式对应 `concept_consistent_reweight/evaluation.py:task_metrics,compare`。
- `execute`：从原112概念的TP/TN/FP/FN核对概念指标和各模型监督统计一致性；公式对应同文件 `concept_metrics`。保留类级代理属性含义。
- 对1197张重复剔除结果，仅核对已保存预测能确认的任务指标；该子集的概念指标保持原文件，不重读概念GT。
- `VAL_predictions.npz`只记录现有文件哈希，不重新打开数组；不访问原TRAIN/VAL/TEST数据、DINO特征缓存，不导入Torch、不加载模型、不推理。
- `write_once`：只创建缺失输出，已有同名输出必须内容完全相同，否则停止；不覆盖旧CSV、NPZ、审计、FAIL、RUN、snapshot或权重。
- `FINAL_VAL_COMPLETE.json`明确标记 `completion_mode=SAVED_OUTPUT_REPORT_RECOVERY`；不冒称原评价入口无异常完成。

恢复时生成的哈希是**当前文件指纹**，不是原推理时的追溯签名。原 `EVALUATION_AUDIT.json` 的COMPLETE字段先于报错写出，不能单独等同于最终报告完成。新入口不会补称原函数最后的 `initialize` / `guard.clean` 已执行。

## 所有者执行的一行命令

无需device参数，无需GPU，不重新执行 `c3t_stagea1.evaluate`：

```bash
cd /home/ubuntu/PycharmProjects/SSCBM-D-CGFS && .venv/bin/python -B -m c3t_stagea1.finish_evaluation
```

成功提示：`FIXED_FINAL_VAL_REPORT_RECOVERED`。任一身份/统计核对失败即停止，回传终端错误；不要重训、删除原输出或修改RUN绕过。

新增输出：

- `c3t_stagea1/runs/stagea1_ft0/evaluation/RESULTS.md`
- `c3t_stagea1/runs/stagea1_ft0/evaluation/REPORT_RECOVERY.json`
- `c3t_stagea1/runs/stagea1_ft0/FINAL_VAL_COMPLETE.json`

回传以上三份文件，以及原 `VAL_metrics.csv`、`VAL_paired_D_minus_B.csv`、`EVALUATION_AUDIT.json`。原FAIL记录继续保留。

## 已有结果的读取边界

原 `evaluation/VAL_metrics.csv` 已保存StageA1、B、D三行真实结果；原 `VAL_paired_D_minus_B.csv` 已保存D−B Overall差1.9198664440734592pp、Macro-F1差1.6320313017698318pp、纠错53、新增错误30、净增正确23。这里仅引用现有文件，未自行运行统计。

这是一个额外独立StageA1下的配对FT0结果，不把它与StageA0的四个微调种子合称五个独立StageA。完整VAL1198保留已知TRAIN3340/VAL3310重复内容，1197敏感性单列。所有指标均须保留，包括未改善的Worst和概念Macro-F1，不据此修改方法。
