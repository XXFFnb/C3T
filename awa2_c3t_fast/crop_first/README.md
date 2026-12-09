# 当前加速续训入口（2026-11-17）

本轮用户明确要求直接调整终端实验。已正常中断旧任务，保留其原目录和完整
checkpoint，迁移到 `awa2_c3t_fast/runs/stagea_crop_first_v10` 并实际续训。
该目录是当前有效的 StageA；后续 FT 统一选择这里的最终 epoch100。

切换后的两个完整训练轮平均92.66秒，原4-worker第59–63轮平均215.82秒，
实际吞吐约为原来的2.33倍。最近交付快照见当前run的 `ACCELERATION_STATUS.json`：
已到第76轮、35,000/46,500次更新，剩余StageA约38分钟；不包含后续FT、缓存和评价。

采用三项执行优化：

- 8/12/16 worker 实测后使用16 worker，保留 persistent workers、pin memory 和预取。
- 将85个独立的概念 Linear 调用合成一次 Linear，将64个空间矩阵乘法合成一次 bmm。
  所有原参数名、尺寸、可训练范围和 optimizer 状态布局均保留。
- ColorJitter 仍先抽取原随机参数，再抽取原随机裁剪参数。将逐像素的 PIL 亮度、
  饱和度运算移至裁剪后，resize仍位于颜色增强之后。只处理会被保留的像素，
  不改变原始随机视图、整数舍入、翻转、归一化或随机数消耗。

CUDA 提交线程与数据解码线程的CPU亲和性已分开：主进程0–1，子进程2–23。
这是当前主机上的运行调度设置；重启后需在所有worker建立后重新设置。

StageA仍使用原始 seed0、batch64、FP32、100轮、46,500次SGD更新，原损失、
学习率、权重衰减、动量和scheduler不变，AMP/TF32继续关闭。没有读取VAL/TEST。
GPU合批可能改变FP32的最低有效位，因此并不宣称后续轨迹逐位一致。

验证与证据：

- `checks/CPU_REPORT.json`：75组不同尺寸、RGB/L/RGBA来源的合成图像，输出像素
  和增强后的CPU随机状态完全一致。
- 当前run的 `PIXEL_PARITY.json`：128张实际TRAIN视图逐字段、逐像素一致，
  包含合法L与U以及固定随机排列中的样本。
- `STAGEA_NATIVE_PASS.json`：真实GPU上的原生损失、梯度、冻结参数和BN检查通过。
  本次 loss差为0，最大梯度绝对差约1.34e-7。
- `BATCHED_PROOF.json`：原路径/合批路径各在可丢弃副本上做16次实际SGD更新，
  最终所有参数在原技术容差 atol=3e-6、rtol=3e-5 内一致。32次副本更新
  未计入、也未写入正式训练状态。
- 从33,500次已保存更新恢复；迁移后整个payload除执行identity外逐字段比较通过，
  包括模型、SGD动量、scheduler、RNG、DataLoader generator、sampler位置、曝光计数、
  轮内损失累计和历史曲线。
- 原有25个核心Python文件、loader_switch源码及原协议保护文件的SHA全部保持一致。

实际训练速度看当前run的 `stagea/epoch_curves.json`，只比较完整新epoch。
启动所在epoch包含恢复与worker预热，不能直接当完整轮速度。
纯GPU副本测速、短时DataLoader测速与正式训练轮耗时分别保留，不相互替代。
不宣称GPU持续100%或全局最优；以真实训练吞吐验证收益。

当前任务已在运行。查看日志：

```bash
tail -f awa2_c3t_fast/runs/stagea_crop_first_v10/console.log
```

今后仅在当前进程确实退出后，使用同一目录恢复：

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  .venv/bin/python -B -m awa2_c3t_fast.crop_first.run --stage train \
  --device cuda:0 --run-dir awa2_c3t_fast/runs/stagea_crop_first_v10
```

`run.sh` 是本次迁移入口，不是已有目录的恢复入口。
所有测速、失败诊断和旧run均保留。最终StageA来源使用
`--stagea-run awa2_c3t_fast/runs/stagea_crop_first_v10`，原FT prepare/cache/train/evaluate
仍可核验该最终checkpoint的完整预算与来源。
