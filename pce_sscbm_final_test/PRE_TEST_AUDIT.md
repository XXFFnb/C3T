# TEST预访问静态审查与P1冻结

本文件只基于源码、已存在的运行回执与元数据。助手未读取test.pkl、TEST图片、官方split注册表内容，未加载模型或执行程序。TEST数据的首个新读取只发生在所有者运行最终命令后。

## 结论

1. **当前候选固定为P1 epoch20**，不再比较或选择P2。F0/B只作固定对照；三份权重路径和SHA在protocol.json中预先登记。
2. 当前clean C0/F0/B/P1链条的已审查源码和回执，**未发现TEST用于当前训练、调参或P1选择的证据**。这不是完整人工决策日志的证明。
3. **不能称该项目的TEST为从未接触的全新独立测试**。历史Step4使用TEST的源码路径与历史执行元数据相互支持，之前科研审计也已记录旧TEST与新VAL的区别。是否存在早期TEST知识对本轮选择的间接影响，缺少完整决策记录，无法排除。
4. 因此本交付命名为“固定checkpoint的最终TEST复核”，结果必须披露历史暴露，不输出“首次盲测/完全独立确认成功”的结论。没有将历史暴露洗成一个新的holdout。

## 直接证据

| 事实 | 源码/既有记录 | 支持边界 |
|---|---|---|
| 旧Step4使用测试loader | step4_final_evaluation.py，get_test_loader，第119–136行；核心代码为 `_, _, test_dl, _, _ = spec.data_module.generate_data(...)`，随后return test_dl；main调用该loader评价模型 | 不是因为函数名含test而推断；追踪到了第三个返回值 |
| CUB第三个loader读取test.pkl | data/cub_loader.py，generate_data，第1124行 `test_data_path = ...'test.pkl'`；第1233行 `pkl_paths=[test_data_path]`；末尾返回train_dl,val_dl,test_dl | 明确是实际TEST路径，不是误命名的VAL |
| 历史Step4确有执行元数据 | final_evaluation_results/phase3a1_cub_seed0_generic_mix/evaluation_metadata.json：script=step4_final_evaluation.py、dataset=CUB-200-2011、class_attr_data_dir=class_attr_data_10，记录旧baseline与candidate checkpoint哈希 | 旧权重不是当前clean C0/F0/B/P1；元数据不是完整系统访问日志，但与loader及已有结果/历史审计一致 |
| 历史科研审计已经提示此问题 | scientific_forensic_audit_20261104/DCGFS_EXPERIMENT_EVIDENCE_MATRIX.md，第4节“旧TEST vs clean VAL” | 二级证据，已回查以上源码/元数据，未仅照抄旧报告 |
| clean StageA阻止TEST读取 | clean_baseline/stagea_seed0.py，checked_open第86–95行、checked_io_open第98–101行，对test.pkl报错；SSCBM_CLEAN_STAGEA_SEED0_NUMERIC_REPAIR_PROVENANCE.json第2–9行记录clean seed0、epoch100、未加载历史checkpoint、test_accessed=false | 支持该clean训练运行，不覆盖此前所有项目实验 |
| F0运行访问屏障 | concept_consistent_reweight/audit.py，Guard.audit第200–216行，test.pkl为TEST_access违例，训练期VAL亦被阻止 | 源码屏障与其已认证训练回执共同支持本轮权限 |
| B/PCE只注册TRAIN及末轮VAL | rced/method.py:Guard.audit、dino_sscbe/method.py:Guard、pce_sscbm/method.py:Guard；未注册TEST，未注册的数据/图片读取会报错 | 不把布尔字段单独当作全项目未暴露证明 |
| P1实际末轮已完成且未访问TEST | pce_sscbm/runs/seed0/P1/training_audit.json：epoch20、1500更新、checkpoint SHA=2ac7…bf55、VAL_opened=false、TEST_opened=false；evaluation/evaluation_audit.json：TEST_opened=false、access_violations=[] | 当前PCE TRAIN/VAL流程的既有记录 |
| 没有已有当前分支TEST命名产物 | 本次IDE对PCE/B/CCFR/CR-FI目录的文件名搜索未找到此前TEST产物 | 只是有范围的辅助搜索，不证明外部文件、删除产物或未记录操作不存在 |

历史Step4源码与例示元数据在所有者运行时随预TEST快照保存；当前训练/evaluation源文件按原PCE运行记录中的SHA严格核对。

## 冻结身份

| 对象 | 真实checkpoint | SHA256 |
|---|---|---|
| F0 | concept_consistent_reweight/runs/seed0_fp32_audit_repair/F0/model_epoch20.pt | 95309d2eb33c14fa973184881f83c81f542aa96b5015e538e31a53b1f9b9b1d5 |
| B | dino_sscbe/runs/seed0/B/model_epoch20.pt | 39600ff064b927fce36dfdbac6cdbd7327794b8c584d8d31c50a072fa2062eb7 |
| P1 | pce_sscbm/runs/seed0/P1/model_epoch20.pt | 2ac7b4de8196dfe43c06cf5ba54f390f77917971b21f08c85fb3dd9f8882bf55 |

SHA来自已有运行回执，助手未重新执行哈希程序。所有者运行时将重新核对实际文件并strict=True加载。P1的local映射恢复已有非零权重，不会被零初始化替代；原B早期CLS分支和0.1幅度保持原样。

## 执行边界

- 先完成源文件/权重/架构认证与64张TRAIN只读重放，再写FROZEN_BEFORE_TEST.json和TEST_ACCESS_STARTED.json，最后才允许TEST读取。
- 不运行训练，不增加模型，不选择epoch，不改变推理协议，不计算中途TEST性能用于停止或筛选。
- F0/B/P1共用固定CenterCrop299图像内容。B/P1的CLS与P1真实Patch Tokens由同一个官方冻结DINO前向取得；P1走原512维融合→冻结FC→112组native concepts→3584维head。
- TEST.pkl预先SHA未读取，protocol中为null；首次获准读取时记录SHA，并以官方ID/路径/标签/划分注册表核对完整成员资格。该新SHA是本次身份指纹，不冒充此前已认证的公开校验和。
- 逐图字节SHA检查TRAIN/VAL/TEST相交及TEST内部重复；主结果保留原完整TEST，另给预先固定的排除敏感性。SHA不覆盖近重复或外部预训练重叠。
- TEST预处理概念标签只用于评价，不能进入模型输入、训练或规则。仅在112维、二值、顺序一致、每类属性一致的协议下明确命名class-level概念准确率；不作为逐图Oracle。
- 一次推理完成后保存完整预测与SHA。重复命令只复用完成状态；中断后不自动再次读取TEST。若预测已保存而导出失败，仅可export-only，不重新推理。
- 无论结果正负，P1不再被替换为另一个候选；若不优于B则明确报告未支持P1优势并停止。

归档清理：本次只删除已确认交付的PCE/CR-FI结果压缩包。权重、原始结果、源码与审计材料保留以支持本复核，见cleanup/20261109_delivered_result_archives.json。
