# D-CGFS_Auxiliary

存放 D-CGFS 合成前需要的辅助 CSV 文件。

典型文件：

```text
target_base_pairs.csv       自动选择的弱势目标类、基座类和判别概念集合
concept_region_mapping.csv  目标类样本的判别概念区域映射
base_sample_regions.csv     基座类样本的可融合区域映射
```

这些文件由 `find_weak_classes.py` 和 `step1_generate_mapping.py` 生成，并被 `step2_synthesize_data.py` 读取。

