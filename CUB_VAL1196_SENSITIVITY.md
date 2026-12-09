# CUB VAL1196 Sensitivity Analysis

**仅离线重算：没有重训、推理、GPU 或新的 TEST 性能评估。原始 VAL 分区、既有预测和封存 P0 极性文件均保持不变。**

## Fixed exclusion and pairing

The VAL1196 mask was fixed by image identity before calculating any metric: remove image IDs 3310 and 10474 from the same original VAL1198 order. ID 3310 is the byte-identical TRAIN:3340 duplicate; ID 10474 is the previously reviewed resized same-capture duplicate of TRAIN:10428. No score, class error, checkpoint, seed, threshold, or concept annotation was used to choose these exclusions. The mask CSV contains all 1,198 VAL IDs and explicit inclusion bits for VAL1198, VAL1197, and VAL1196; VAL1196 contains 1196 images (mask SHA256 `daaab316a8eddcbf87103933017e06a7bb34527a49efda388481c6a9d90399a1`).

All four methods and all four FT seeds use the same VAL ID order, labels, and mask within each partition. Task scores use saved historical GPU logits only. P0 polarity reaggregation filters the sealed per-slot arrays; for each FT seed, all methods share that seed’s fixed B Top-1 or Top-3 rivals, concept sign, and reliability mask. R_align retains valid zero-norm slots as zero exactly as in the sealed P0 protocol. SD is sample SD (ddof=1) over four seed-level values; the four seeds share one StageA0 and are not four independent validation datasets.

D denotes C3T Top-1; M denotes C3T Top-3 in the paired tables and CSVs. All endpoint identity records match the sealed P0 identities: StageA0, FT0–FT3, fixed epoch20, 1500 CUB updates. No checkpoint was opened. The semantic reference remains the sealed TRAIN-L600-only reference (3 records per class; finite, binary and unanimous), with the same reliability and nonzero semantic-difference mask. No concept reference was rebuilt from VAL.

Task definitions are unchanged: Overall Accuracy = sum(TP) / N; Task Macro-F1 = mean over all 200 classes of 2TP / (true support + predicted support); Balanced Accuracy = mean over all 200 classes of TP / true support. Every class retains nonzero true support under all three masks. Scores are percentages, paired task differences are percentage points, and each SD uses the four seed-level values with denominator 4−1. Polarity metrics pool the same valid triples within each seed, then summarize seeds; they do not pool the four seeds as independent images.

## Task metrics: mean ± sample SD (%)

| Partition | Method | Overall Accuracy | Task Macro-F1 | Balanced Accuracy |
| --- | --- | --- | --- | --- |
| VAL1196 | B | 75.6689 ± 0.2644 | 74.7177 ± 0.2657 | 76.6290 ± 0.3360 |
| VAL1196 | C | 75.7107 ± 0.3892 | 74.8563 ± 0.4043 | 76.7025 ± 0.4605 |
| VAL1196 | C3T Top-1 | 77.3829 ± 0.7305 | 76.1694 ± 0.8899 | 77.9831 ± 0.8055 |
| VAL1196 | C3T Top-3 | 77.9264 ± 0.6144 | 76.2145 ± 0.7084 | 78.3036 ± 0.6652 |
| VAL1197 | B | 75.6892 ± 0.2642 | 74.7913 ± 0.2561 | 76.7019 ± 0.3275 |
| VAL1197 | C | 75.7310 ± 0.3889 | 74.9051 ± 0.3903 | 76.7546 ± 0.4459 |
| VAL1197 | C3T Top-1 | 77.4018 ± 0.7299 | 76.2160 ± 0.9067 | 78.0352 ± 0.8167 |
| VAL1197 | C3T Top-3 | 77.9449 ± 0.6139 | 76.2568 ± 0.7240 | 78.3557 ± 0.6762 |
| VAL1198 | B | 75.7095 ± 0.2640 | 74.8079 ± 0.2561 | 76.7257 ± 0.3275 |
| VAL1198 | C | 75.7513 ± 0.3885 | 74.9217 ± 0.3903 | 76.7784 ± 0.4459 |
| VAL1198 | C3T Top-1 | 77.4207 ± 0.7293 | 76.2276 ± 0.9041 | 78.0471 ± 0.8167 |
| VAL1198 | C3T Top-3 | 77.9633 ± 0.6134 | 76.2687 ± 0.7240 | 78.3676 ± 0.6762 |

Full 48 method × seed × partition entries, class-support ranges, and correct counts are in `task_per_seed.csv`. All VAL1198 and VAL1197 task values were recomputed from the saved logits and matched the prior integrity audit to 1e-12.

## Paired task differences (percentage points; mean ± sample SD)

| Partition | Comparison | Δ Overall | Δ Macro-F1 | Δ Balanced | Positive seeds (Overall/F1/Balanced) |
| --- | --- | --- | --- | --- | --- |
| VAL1196 | D-B | 1.7140 ± 0.6636 | 1.4516 ± 0.7548 | 1.3541 ± 0.6814 | 4/4 / 4/4 / 4/4 |
| VAL1196 | D-C | 1.6722 ± 1.0642 | 1.3131 ± 1.2241 | 1.2806 ± 1.2099 | 4/4 / 3/4 / 3/4 |
| VAL1196 | M-B | 2.2575 ± 0.4923 | 1.4968 ± 0.5662 | 1.6746 ± 0.5525 | 4/4 / 4/4 / 4/4 |
| VAL1196 | M-C | 2.2157 ± 0.9881 | 1.3583 ± 1.0974 | 1.6011 ± 1.1110 | 4/4 / 3/4 / 4/4 |
| VAL1197 | D-B | 1.7126 ± 0.6631 | 1.4247 ± 0.7808 | 1.3333 ± 0.6995 | 4/4 / 4/4 / 4/4 |
| VAL1197 | D-C | 1.6708 ± 1.0633 | 1.3109 ± 1.2340 | 1.2806 ± 1.2108 | 4/4 / 3/4 / 3/4 |
| VAL1197 | M-B | 2.2556 ± 0.4919 | 1.4655 ± 0.5730 | 1.6538 ± 0.5542 | 4/4 / 4/4 / 4/4 |
| VAL1197 | M-C | 2.2139 ± 0.9873 | 1.3517 ± 1.1020 | 1.6011 ± 1.1110 | 4/4 / 3/4 / 4/4 |
| VAL1198 | D-B | 1.7112 ± 0.6625 | 1.4196 ± 0.7779 | 1.3214 ± 0.6995 | 4/4 / 4/4 / 4/4 |
| VAL1198 | D-C | 1.6694 ± 1.0624 | 1.3058 ± 1.2316 | 1.2687 ± 1.2108 | 4/4 / 3/4 / 3/4 |
| VAL1198 | M-B | 2.2538 ± 0.4915 | 1.4608 ± 0.5730 | 1.6419 ± 0.5542 | 4/4 / 4/4 / 4/4 |
| VAL1198 | M-C | 2.2120 ± 0.9865 | 1.3470 ± 1.1020 | 1.5892 ± 1.1110 | 4/4 / 3/4 / 4/4 |

Per-seed differences for all four prespecified contrasts are in `task_paired_per_seed.csv`; negative seeds are retained.

## Held-out polarity: VAL1198 / VAL1197 / VAL1196, mean ± sample SD over FT0–FT3

R_sign is the strict fraction with t·q > 0. R_align is mean t·cos(v,Δ); valid zero-norm slots remain in its denominator with alignment 0. The primary context norm is mean ||Δ|| over valid image–rival–concept triples. We also show the mean over all included image × 112 concept contexts, which does not depend on the rival mask.

| Partition | Fixed same-seed B rivals | Method | R_sign (%) | R_align | \|\|Δ\|\| valid triples | \|\|Δ\|\| all contexts | Valid / zero-norm triples (min–max) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| VAL1196 | B Top1 | B | 80.868 ± 0.096 | 0.1909 ± 0.0010 | 6.1606 ± 0.0288 | 7.6069 ± 0.0376 | 21521–21925 / 0–0 |
| VAL1196 | B Top1 | C | 80.758 ± 0.031 | 0.1905 ± 0.0011 | 6.2274 ± 0.0110 | 7.6983 ± 0.0251 | 21521–21925 / 0–0 |
| VAL1196 | B Top1 | C3T Top-1 | 89.927 ± 0.106 | 0.2848 ± 0.0019 | 9.6019 ± 0.2388 | 10.6180 ± 0.2059 | 21521–21925 / 0–0 |
| VAL1196 | B Top1 | C3T Top-3 | 90.488 ± 0.237 | 0.2874 ± 0.0031 | 9.7194 ± 0.2229 | 10.7550 ± 0.1709 | 21521–21925 / 0–0 |
| VAL1196 | B Top3 | B | 79.732 ± 0.138 | 0.1806 ± 0.0013 | 6.2203 ± 0.0298 | 7.6069 ± 0.0376 | 68862–69270 / 0–0 |
| VAL1196 | B Top3 | C | 79.657 ± 0.122 | 0.1801 ± 0.0011 | 6.2912 ± 0.0195 | 7.6983 ± 0.0251 | 68862–69270 / 0–0 |
| VAL1196 | B Top3 | C3T Top-1 | 87.909 ± 0.244 | 0.2594 ± 0.0028 | 9.5845 ± 0.2225 | 10.6180 ± 0.2059 | 68862–69270 / 0–0 |
| VAL1196 | B Top3 | C3T Top-3 | 89.080 ± 0.200 | 0.2688 ± 0.0019 | 9.7351 ± 0.2209 | 10.7550 ± 0.1709 | 68862–69270 / 0–0 |
| VAL1197 | B Top1 | B | 80.870 ± 0.095 | 0.1909 ± 0.0010 | 6.1615 ± 0.0290 | 7.6071 ± 0.0376 | 21552–21956 / 0–0 |
| VAL1197 | B Top1 | C | 80.759 ± 0.033 | 0.1906 ± 0.0011 | 6.2280 ± 0.0110 | 7.6982 ± 0.0250 | 21552–21956 / 0–0 |
| VAL1197 | B Top1 | C3T Top-1 | 89.912 ± 0.105 | 0.2847 ± 0.0018 | 9.6039 ± 0.2388 | 10.6191 ± 0.2058 | 21552–21956 / 0–0 |
| VAL1197 | B Top1 | C3T Top-3 | 90.474 ± 0.239 | 0.2874 ± 0.0031 | 9.7211 ± 0.2226 | 10.7560 ± 0.1708 | 21552–21956 / 0–0 |
| VAL1197 | B Top3 | B | 79.736 ± 0.138 | 0.1806 ± 0.0013 | 6.2209 ± 0.0299 | 7.6071 ± 0.0376 | 68934–69342 / 0–0 |
| VAL1197 | B Top3 | C | 79.662 ± 0.121 | 0.1801 ± 0.0011 | 6.2915 ± 0.0194 | 7.6982 ± 0.0250 | 68934–69342 / 0–0 |
| VAL1197 | B Top3 | C3T Top-1 | 87.905 ± 0.244 | 0.2594 ± 0.0028 | 9.5861 ± 0.2227 | 10.6191 ± 0.2058 | 68934–69342 / 0–0 |
| VAL1197 | B Top3 | C3T Top-3 | 89.078 ± 0.202 | 0.2687 ± 0.0019 | 9.7365 ± 0.2206 | 10.7560 ± 0.1708 | 68934–69342 / 0–0 |
| VAL1198 | B Top1 | B | 80.877 ± 0.094 | 0.1909 ± 0.0010 | 6.1615 ± 0.0290 | 7.6086 ± 0.0376 | 21571–21975 / 0–0 |
| VAL1198 | B Top1 | C | 80.764 ± 0.032 | 0.1906 ± 0.0011 | 6.2280 ± 0.0110 | 7.6996 ± 0.0251 | 21571–21975 / 0–0 |
| VAL1198 | B Top1 | C3T Top-1 | 89.916 ± 0.105 | 0.2847 ± 0.0018 | 9.6035 ± 0.2386 | 10.6203 ± 0.2057 | 21571–21975 / 0–0 |
| VAL1198 | B Top1 | C3T Top-3 | 90.478 ± 0.239 | 0.2874 ± 0.0031 | 9.7208 ± 0.2226 | 10.7572 ± 0.1707 | 21571–21975 / 0–0 |
| VAL1198 | B Top3 | B | 79.747 ± 0.135 | 0.1807 ± 0.0013 | 6.2224 ± 0.0297 | 7.6086 ± 0.0376 | 68998–69433 / 0–0 |
| VAL1198 | B Top3 | C | 79.673 ± 0.119 | 0.1801 ± 0.0011 | 6.2931 ± 0.0196 | 7.6996 ± 0.0251 | 68998–69433 / 0–0 |
| VAL1198 | B Top3 | C3T Top-1 | 87.909 ± 0.244 | 0.2594 ± 0.0028 | 9.5871 ± 0.2223 | 10.6203 ± 0.2057 | 68998–69433 / 0–0 |
| VAL1198 | B Top3 | C3T Top-3 | 89.081 ± 0.202 | 0.2687 ± 0.0019 | 9.7376 ± 0.2205 | 10.7572 ± 0.1707 | 68998–69433 / 0–0 |

## Paired held-out polarity differences on all three masks

Differences are calculated within the same FT seed, same image IDs, same fixed B-rival coordinate, and same reliability mask. Values are mean ± sample SD across the four seed-level differences; positive-seed counts are descriptive, not an image-level test.

| Partition | Fixed B rivals | Contrast | Δ R_sign (pp) | Δ R_align | Δ \|\|Δ\|\| valid | Δ \|\|Δ\|\| all contexts | Positive seeds (sign/alignment/norm) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| VAL1196 | B Top1 | D-B | 9.059 ± 0.049 | 0.0939 ± 0.0014 | 3.4413 ± 0.2320 | 3.0111 ± 0.1905 | 4/4 / 4/4 / 4/4 |
| VAL1196 | B Top1 | D-C | 9.170 ± 0.123 | 0.0943 ± 0.0017 | 3.3745 ± 0.2485 | 2.9197 ± 0.2249 | 4/4 / 4/4 / 4/4 |
| VAL1196 | B Top1 | M-B | 9.620 ± 0.282 | 0.0965 ± 0.0034 | 3.5588 ± 0.2366 | 3.1481 ± 0.1950 | 4/4 / 4/4 / 4/4 |
| VAL1196 | B Top1 | M-C | 9.730 ± 0.254 | 0.0969 ± 0.0030 | 3.4919 ± 0.2126 | 3.0568 ± 0.1464 | 4/4 / 4/4 / 4/4 |
| VAL1196 | B Top3 | D-B | 8.178 ± 0.215 | 0.0788 ± 0.0025 | 3.3642 ± 0.2213 | 3.0111 ± 0.1905 | 4/4 / 4/4 / 4/4 |
| VAL1196 | B Top3 | D-C | 8.252 ± 0.213 | 0.0793 ± 0.0027 | 3.2934 ± 0.2419 | 2.9197 ± 0.2249 | 4/4 / 4/4 / 4/4 |
| VAL1196 | B Top3 | M-B | 9.349 ± 0.260 | 0.0882 ± 0.0024 | 3.5148 ± 0.2296 | 3.1481 ± 0.1950 | 4/4 / 4/4 / 4/4 |
| VAL1196 | B Top3 | M-C | 9.424 ± 0.255 | 0.0887 ± 0.0022 | 3.4440 ± 0.2014 | 3.0568 ± 0.1464 | 4/4 / 4/4 / 4/4 |
| VAL1197 | B Top1 | D-B | 9.041 ± 0.050 | 0.0938 ± 0.0014 | 3.4424 ± 0.2320 | 3.0119 ± 0.1905 | 4/4 / 4/4 / 4/4 |
| VAL1197 | B Top1 | D-C | 9.153 ± 0.121 | 0.0942 ± 0.0017 | 3.3759 ± 0.2486 | 2.9209 ± 0.2249 | 4/4 / 4/4 / 4/4 |
| VAL1197 | B Top1 | M-B | 9.604 ± 0.282 | 0.0964 ± 0.0034 | 3.5596 ± 0.2364 | 3.1488 ± 0.1949 | 4/4 / 4/4 / 4/4 |
| VAL1197 | B Top1 | M-C | 9.715 ± 0.258 | 0.0968 ± 0.0030 | 3.4931 ± 0.2124 | 3.0578 ± 0.1463 | 4/4 / 4/4 / 4/4 |
| VAL1197 | B Top3 | D-B | 8.169 ± 0.215 | 0.0788 ± 0.0025 | 3.3652 ± 0.2214 | 3.0119 ± 0.1905 | 4/4 / 4/4 / 4/4 |
| VAL1197 | B Top3 | D-C | 8.243 ± 0.212 | 0.0793 ± 0.0027 | 3.2946 ± 0.2420 | 2.9209 ± 0.2249 | 4/4 / 4/4 / 4/4 |
| VAL1197 | B Top3 | M-B | 9.343 ± 0.261 | 0.0881 ± 0.0024 | 3.5156 ± 0.2294 | 3.1488 ± 0.1949 | 4/4 / 4/4 / 4/4 |
| VAL1197 | B Top3 | M-C | 9.416 ± 0.255 | 0.0886 ± 0.0022 | 3.4449 ± 0.2011 | 3.0578 ± 0.1463 | 4/4 / 4/4 / 4/4 |
| VAL1198 | B Top1 | D-B | 9.039 ± 0.052 | 0.0938 ± 0.0013 | 3.4420 ± 0.2318 | 3.0117 ± 0.1905 | 4/4 / 4/4 / 4/4 |
| VAL1198 | B Top1 | D-C | 9.152 ± 0.122 | 0.0942 ± 0.0017 | 3.3755 ± 0.2484 | 2.9206 ± 0.2248 | 4/4 / 4/4 / 4/4 |
| VAL1198 | B Top1 | M-B | 9.601 ± 0.280 | 0.0965 ± 0.0034 | 3.5592 ± 0.2363 | 3.1486 ± 0.1947 | 4/4 / 4/4 / 4/4 |
| VAL1198 | B Top1 | M-C | 9.714 ± 0.255 | 0.0968 ± 0.0030 | 3.4927 ± 0.2123 | 3.0576 ± 0.1461 | 4/4 / 4/4 / 4/4 |
| VAL1198 | B Top3 | D-B | 8.163 ± 0.213 | 0.0787 ± 0.0025 | 3.3647 ± 0.2212 | 3.0117 ± 0.1905 | 4/4 / 4/4 / 4/4 |
| VAL1198 | B Top3 | D-C | 8.236 ± 0.210 | 0.0792 ± 0.0027 | 3.2941 ± 0.2418 | 2.9206 ± 0.2248 | 4/4 / 4/4 / 4/4 |
| VAL1198 | B Top3 | M-B | 9.334 ± 0.258 | 0.0881 ± 0.0024 | 3.5152 ± 0.2291 | 3.1486 ± 0.1947 | 4/4 / 4/4 / 4/4 |
| VAL1198 | B Top3 | M-C | 9.408 ± 0.253 | 0.0886 ± 0.0022 | 3.4446 ± 0.2009 | 3.0576 ± 0.1461 | 4/4 / 4/4 / 4/4 |

Per-seed polarity rows for all three partitions (including every negative difference), zero-norm counts, and valid triple counts are in `polarity_per_seed.csv` and `polarity_paired_per_seed.csv`. The complete VAL1198/VAL1197/VAL1196 polarity summaries are preserved in the CSV files.

## Previously confirmed proxy-source review

Repository review did not find the generator or provenance record for `class_attr_data_10`. The clean README points to an external vanilla-CBM CodaLab bundle; the repository copy has no recorded source version, aggregation member list, conversion code, or threshold. The official CUB continuous class annotations are documented as 200 class rows × 312 continuous human prevalence values, while the model consumes an inherited binary 112-column proxy. The available generic data-preparation script handles image-level annotations and splits but does not establish that it generated this bundle. Therefore use of VAL/TEST-derived information in upstream proxy generation cannot be verified or excluded. No TEST attributes were opened and no threshold was inferred.

| Repository evidence | What it establishes |
| --- | --- |
| clean_baseline/reference/official/README.md | Documents the CodaLab download for class_attr_data_10 and attributes it to vanilla CBM; no generator source or split-member receipt is included. |
| data/CUB_200_2011/README | Documents the official 200 x 312 class-level attribute file as human-rated continuous prevalence percentages; it does not state how the vanilla-CBM binary proxy bundle was made. |
| cem/cem/data/CUB200/data_processing.py | Reads the image-level attribute source before partitioning and returns official train/validation/test image-level metadata; it does not generate class_attr_data_10 or document class-proxy aggregation/thresholds. |
| data/cub_loader.py | Selects class_attr_data_10 as an input directory and loads its train/val/test pickle paths; no class-proxy conversion writer is present in this loader. |
| clean_baseline/cub.py | The clean overlay consumes the inherited pickle records and limits training access; it does not generate the inherited class-level proxy source. |
| clean_baseline/audit_inputs.py | The audit source documents and implements a train/validation-only metadata audit; it does not create class_attr_data_10. This audit script itself was not executed here. |
| paper_submission/D-CGFS_Code_and_Data_Supplement/eval/local_parts.py | Static source loads supplied train.pkl and test.pkl and indexes their class-level attribute_label for an auxiliary analysis. It is not a proxy generator; execution history is unavailable, so this is a possible historical TEST-attribute access path, not proof of execution or proxy provenance. |
| prepare_imbalance_splits.py | Resamples the already supplied class_attr_data_10 train pickle and copies validation/test pickles; it changes sample membership only, not proxy-generation provenance. |

The repository’s CUB loader reads the supplied `class_attr_data_10` split files; the documented download points to an external vanilla-CBM CodaLab bundle. The available generic CUB preprocessing source reads the image-level attribute annotation file before partitioning, then returns official train/validation/test image-level metadata; it does not generate `class_attr_data_10` or record any class-proxy aggregation or threshold. This source layout cannot establish that upstream proxies were generated from train alone. The official CUB README describes the 200×312 class attributes as continuous human prevalence percentages. A separate archived supplementary `eval/local_parts.py` source statically loads supplied train and test pickles and indexes their class-level attributes for an auxiliary analysis; this audit did not execute it, and no receipt establishes whether it ran. It is not evidence that the proxies were generated from TEST, but it prevents ruling out historical TEST-attribute access in that auxiliary path. No generator receipt in this workspace identifies the proxy input members, binary threshold, or whether upstream VAL/TEST-derived attributes were used. No TEST attribute values were read to reverse-engineer this process; upstream split provenance remains unresolved.

## Sensitivity conclusion and remaining risks

VAL1198: Top-1−B +1.7112 pp, Top-3−B +2.2538 pp, Top-1−C +1.6694 pp, Top-3−C +2.2120 pp (all four mean Overall Accuracy contrasts remain positive).
VAL1197: Top-1−B +1.7126 pp, Top-3−B +2.2556 pp, Top-1−C +1.6708 pp, Top-3−C +2.2139 pp (all four mean Overall Accuracy contrasts remain positive).
VAL1196: Top-1−B +1.7140 pp, Top-3−B +2.2575 pp, Top-1−C +1.6722 pp, Top-3−C +2.2157 pp (all four mean Overall Accuracy contrasts remain positive).

The fixed-mask task direction check is:

| Contrast | Mean Δ Overall on VAL1198 / VAL1197 / VAL1196 (pp) | VAL1196 sensitivity |
| --- | --- | --- |
| D-B | 1198 +1.7112 pp; 1197 +1.7126 pp; 1196 +1.7140 pp | same positive direction on all masks |
| M-B | 1198 +2.2538 pp; 1197 +2.2556 pp; 1196 +2.2575 pp | same positive direction on all masks |
| D-C | 1198 +1.6694 pp; 1197 +1.6708 pp; 1196 +1.6722 pp | same positive direction on all masks |
| M-C | 1198 +2.2120 pp; 1197 +2.2139 pp; 1196 +2.2157 pp | same positive direction on all masks |

The VAL1196 polarity comparison is:

| Fixed B rivals | Contrast | Mean Δ R_sign (pp) / Δ R_align | Interpretation |
| --- | --- | --- | --- |
| B Top1 | D-B | +9.059 pp / +0.09394 | mean R_sign and R_align both increase |
| B Top1 | M-B | +9.620 pp / +0.09654 | mean R_sign and R_align both increase |
| B Top1 | D-C | +9.170 pp / +0.09429 | mean R_sign and R_align both increase |
| B Top1 | M-C | +9.730 pp / +0.09689 | mean R_sign and R_align both increase |
| B Top3 | D-B | +8.178 pp / +0.07882 | mean R_sign and R_align both increase |
| B Top3 | M-B | +9.349 pp / +0.08817 | mean R_sign and R_align both increase |
| B Top3 | D-C | +8.252 pp / +0.07933 | mean R_sign and R_align both increase |
| B Top3 | M-C | +9.424 pp / +0.08868 | mean R_sign and R_align both increase |

For Macro-F1 and Balanced Accuracy, consult the complete paired table above; no Overall-only finding is generalized to those metrics. Polarity is a separate mechanism outcome and is reported for both fixed rival settings; task accuracy gains do not imply polarity improvement. The original directional claim is considered sensitivity-robust only for a metric whose same-seed contrast keeps its direction on VAL1196 relative to VAL1198 and VAL1197. This is a sensitivity analysis of the already observed validation result, not a new independent generalization test.

The previously confirmed TRAIN–VAL byte duplicate and same-capture pair are removed together here. The earlier audit also recorded image-only cross-split visual overlap candidates involving historical TEST; no new TEST performance data were accessed. Historical TEST remains exposed, and influence on earlier research choices cannot be excluded. The external class-proxy generation chain remains unresolved; external pretraining overlap and hash-screen misses also remain risks. VAL1196 does not establish that all leakage has been removed.

The sealed P0 numerical limitation also remains: CPU geometry did not pass the original historical GPU replay tolerances. Its report records maximum logit/probability differences of 0.01267815 / 0.00281769 and three changed image–checkpoint decisions (seed1_C:9937, seed2_C:431, seed3_C:5286). Task metrics here use the original GPU logits, not those CPU decisions. Polarity uses the common sealed CPU geometry; no backend tolerance was changed and no GPU geometry was regenerated.

## Reproducibility and generated files

All new outputs are in `cub_val1196/runs/sensitivity_v1/` (or the explicit `--run-dir`), with a published copy of this report at the repository root. The copyable English tables and analysis are `CUB_VAL1196_SUPPLEMENT.tex` and `CUB_VAL1196_ANALYSIS.tex`. The offline identity mask is `VAL1196_mask.csv`; absolute and paired CSVs include all three partitions and FT0–FT3.

| Existing evidence (read only) | Use |
| --- | --- |
| c3t_finetune_seeds/runs/stagea0_ft123/evaluation/VAL_predictions.npz | Historical B/C/Top-1 task logits and VAL IDs/labels only |
| multi_competitor_c3t/runs/stagea0_ft0123/evaluation/predictions_and_geometry.npz | Historical Top-3 task logits and VAL IDs/labels only |
| cub_heldout_polarity/runs/stagea0_ft0123/seed{0..3}_{B,C,D,M}.npz | Sealed per-slot geometry, fixed rivals, valid masks and TRAIN-L600 semantic signs |
| cub_heldout_polarity/runs/stagea0_ft0123/PROTOCOL.json and COMPLETE.json | Frozen protocol and endpoint identities; per-slot archive SHA256 seals |
| cub_data_integrity/runs/audit_v1/reviewed_duplicate_pairs.csv | Previously reviewed fixed exclusion evidence |
| cub_data_integrity/runs/audit_v1/val_per_seed.csv and val_paired_per_seed.csv | Prior VAL1198/1197 task cross-checks |
| cub_data_integrity/runs/audit_v1/FROZEN_POLARITY_PROTECTION.json | Unchanged sealed P0 inventory and small-file hashes |

`RUN_COMPLETE.json` records every input/output SHA256; `PREDICTION_AND_MASK_AUDIT.json` and `P0_REAGGREGATION_AUDIT.json` record pairing and boundary checks. All 96 prior task metric cells and 64 prior P0 per-seed rows reproduce to 1e-12.

Re-run from the repository root with `CUDA_VISIBLE_DEVICES='' .venv/bin/python -B -m cub_val1196.run`. Then validate with `CUDA_VISIBLE_DEVICES='' .venv/bin/python -B -m cub_val1196.validate`. The scripts do not load model checkpoints, images, raw split pickles, or TEST prediction/attribute files.

## Quantified conclusion

Exclusions were fixed from the preceding identity review: VAL:3310 is byte-identical to TRAIN:3340; VAL:10474 is a reviewed resized same-capture duplicate of TRAIN:10428. The same image mask is used for every method and seed. We retain every prespecified contrast, including negative seed-level changes.
On VAL1196, Top-1 minus B gives Overall / Macro-F1 / Balanced changes of 1.7140 ± 0.6636 pp / 1.4516 ± 0.7548 pp / 1.3541 ± 0.6814 pp. Positive-seed counts (out of four) are 4/4/4; negative-seed counts are 0/0/0.
On VAL1196, Top-3 minus B gives Overall / Macro-F1 / Balanced changes of 2.2575 ± 0.4923 pp / 1.4968 ± 0.5662 pp / 1.6746 ± 0.5525 pp. Positive-seed counts (out of four) are 4/4/4; negative-seed counts are 0/0/0.
On VAL1196, Top-1 minus C gives Overall / Macro-F1 / Balanced changes of 1.6722 ± 1.0642 pp / 1.3131 ± 1.2241 pp / 1.2806 ± 1.2099 pp. Positive-seed counts (out of four) are 4/3/3; negative-seed counts are 0/1/1.
On VAL1196, Top-3 minus C gives Overall / Macro-F1 / Balanced changes of 2.2157 ± 0.9881 pp / 1.3583 ± 1.0974 pp / 1.6011 ± 1.1110 pp. Positive-seed counts (out of four) are 4/3/4; negative-seed counts are 0/1/0.
Excluding both duplicates changes the direction of 0/12 prespecified four-seed mean task contrasts (VAL1196 versus VAL1198; four method contrasts times three metrics).
Under fixed B Top1, Top-1 minus B changes R_sign by 9.059 ± 0.049 pp, R_align by 0.09394 ± 0.00138, and valid-triple context norm by 3.4413 ± 0.2320. Positive-seed counts are 4/4 and 4/4 for sign and alignment.
Under fixed B Top1, Top-3 minus B changes R_sign by 9.620 ± 0.282 pp, R_align by 0.09654 ± 0.00337, and valid-triple context norm by 3.5588 ± 0.2366. Positive-seed counts are 4/4 and 4/4 for sign and alignment.
Under fixed B Top1, Top-1 minus C changes R_sign by 9.170 ± 0.123 pp, R_align by 0.09429 ± 0.00172, and valid-triple context norm by 3.3745 ± 0.2485. Positive-seed counts are 4/4 and 4/4 for sign and alignment.
Under fixed B Top1, Top-3 minus C changes R_sign by 9.730 ± 0.254 pp, R_align by 0.09689 ± 0.00299, and valid-triple context norm by 3.4919 ± 0.2126. Positive-seed counts are 4/4 and 4/4 for sign and alignment.
Under fixed B Top3, Top-1 minus B changes R_sign by 8.178 ± 0.215 pp, R_align by 0.07882 ± 0.00250, and valid-triple context norm by 3.3642 ± 0.2213. Positive-seed counts are 4/4 and 4/4 for sign and alignment.
Under fixed B Top3, Top-3 minus B changes R_sign by 9.349 ± 0.260 pp, R_align by 0.08817 ± 0.00243, and valid-triple context norm by 3.5148 ± 0.2296. Positive-seed counts are 4/4 and 4/4 for sign and alignment.
Under fixed B Top3, Top-1 minus C changes R_sign by 8.252 ± 0.213 pp, R_align by 0.07933 ± 0.00269, and valid-triple context norm by 3.2934 ± 0.2419. Positive-seed counts are 4/4 and 4/4 for sign and alignment.
Under fixed B Top3, Top-3 minus C changes R_sign by 9.424 ± 0.255 pp, R_align by 0.08868 ± 0.00220, and valid-triple context norm by 3.4440 ± 0.2014. Positive-seed counts are 4/4 and 4/4 for sign and alignment.
The direction changes in 0/16 prespecified mean polarity contrasts after both exclusions. Both normalized alignment and sign agreement remain higher for Top-1 and Top-3 relative to B and C under both fixed B-rival references. This supports the held-out directional mechanism on this validation set; context-norm growth alone cannot account for an increase in normalized alignment.
These results are descriptive sensitivity checks, not a new independent validation experiment or evidence of causation. Four FT seeds share one StageA0 and the same validation images. Class-proxy upstream provenance remains unresolved; historical TEST is already exposed. Polarity reuses the sealed common CPU geometry, whose historical GPU replay tolerances were not met; classification uses saved historical GPU logits. No model, checkpoint, threshold, concept subset, seed or rival protocol was selected from this audit.

### Per-seed task metrics (%)

| Partition | FT seed | Method | Overall | Macro-F1 | Balanced |
| --- | --- | --- | --- | --- | --- |
| VAL1198 | 0 | B | 75.5426 | 74.6472 | 76.4413 |
| VAL1198 | 0 | C | 75.7095 | 74.9038 | 76.7470 |
| VAL1198 | 0 | C3T Top-1 | 77.8798 | 76.7091 | 78.3655 |
| VAL1198 | 0 | C3T Top-3 | 78.2972 | 76.6321 | 78.6992 |
| VAL1198 | 1 | B | 75.7930 | 74.9625 | 76.9133 |
| VAL1198 | 1 | C | 75.6260 | 74.8231 | 76.6649 |
| VAL1198 | 1 | C3T Top-1 | 77.9633 | 76.9274 | 78.7163 |
| VAL1198 | 1 | C3T Top-3 | 78.2137 | 76.2936 | 78.4607 |
| VAL1198 | 2 | B | 75.4591 | 74.5398 | 76.4571 |
| VAL1198 | 2 | C | 76.2938 | 75.4492 | 77.3857 |
| VAL1198 | 2 | C3T Top-1 | 76.3773 | 74.9183 | 76.8590 |
| VAL1198 | 2 | C3T Top-3 | 77.0451 | 75.2485 | 77.3927 |
| VAL1198 | 3 | B | 76.0434 | 75.0822 | 77.0913 |
| VAL1198 | 3 | C | 75.3756 | 74.5108 | 76.3161 |
| VAL1198 | 3 | C3T Top-1 | 77.4624 | 76.3553 | 78.2477 |
| VAL1198 | 3 | C3T Top-3 | 78.2972 | 76.9005 | 78.9179 |
| VAL1197 | 0 | B | 75.5221 | 74.6306 | 76.4175 |
| VAL1197 | 0 | C | 75.6892 | 74.8872 | 76.7232 |
| VAL1197 | 0 | C3T Top-1 | 77.8613 | 76.7021 | 78.3536 |
| VAL1197 | 0 | C3T Top-3 | 78.2790 | 76.6202 | 78.6873 |
| VAL1197 | 1 | B | 75.7728 | 74.9458 | 76.8895 |
| VAL1197 | 1 | C | 75.6057 | 74.8064 | 76.6411 |
| VAL1197 | 1 | C3T Top-1 | 77.9449 | 76.9155 | 78.7044 |
| VAL1197 | 1 | C3T Top-3 | 78.1955 | 76.2817 | 78.4488 |
| VAL1197 | 2 | B | 75.4386 | 74.5231 | 76.4333 |
| VAL1197 | 2 | C | 76.2740 | 75.4325 | 77.3619 |
| VAL1197 | 2 | C3T Top-1 | 76.3576 | 74.9029 | 76.8471 |
| VAL1197 | 2 | C3T Top-3 | 77.0259 | 75.2366 | 77.3808 |
| VAL1197 | 3 | B | 76.0234 | 75.0655 | 77.0675 |
| VAL1197 | 3 | C | 75.3551 | 74.4941 | 76.2923 |
| VAL1197 | 3 | C3T Top-1 | 77.4436 | 76.3434 | 78.2358 |
| VAL1197 | 3 | C3T Top-3 | 78.2790 | 76.8886 | 78.9060 |
| VAL1196 | 0 | B | 75.5017 | 74.5448 | 76.3341 |
| VAL1196 | 0 | C | 75.6689 | 74.8455 | 76.6816 |
| VAL1196 | 0 | C3T Top-1 | 77.8428 | 76.6521 | 78.3119 |
| VAL1196 | 0 | C3T Top-3 | 78.2609 | 76.5916 | 78.6457 |
| VAL1196 | 1 | B | 75.7525 | 74.9042 | 76.8478 |
| VAL1196 | 1 | C | 75.5853 | 74.7779 | 76.5994 |
| VAL1196 | 1 | C3T Top-1 | 77.9264 | 76.8362 | 78.6211 |
| VAL1196 | 1 | C3T Top-3 | 78.1773 | 76.2531 | 78.4071 |
| VAL1196 | 2 | B | 75.4181 | 74.4398 | 76.3500 |
| VAL1196 | 2 | C | 76.2542 | 75.3909 | 77.3203 |
| VAL1196 | 2 | C3T Top-1 | 76.3378 | 74.8744 | 76.8055 |
| VAL1196 | 2 | C3T Top-3 | 77.0067 | 75.2081 | 77.3391 |
| VAL1196 | 3 | B | 76.0033 | 74.9822 | 76.9841 |
| VAL1196 | 3 | C | 75.3344 | 74.4108 | 76.2089 |
| VAL1196 | 3 | C3T Top-1 | 77.4247 | 76.3149 | 78.1941 |
| VAL1196 | 3 | C3T Top-3 | 78.2609 | 76.8053 | 78.8226 |

### Paired task differences by FT seed (pp)

| Partition | FT seed | Comparison | Δ Overall | Δ Macro-F1 | Δ Balanced |
| --- | --- | --- | --- | --- | --- |
| VAL1198 | 0 | D-B | +2.3372 | +2.0619 | +1.9242 |
| VAL1198 | 0 | M-B | +2.7546 | +1.9849 | +2.2580 |
| VAL1198 | 0 | D-C | +2.1703 | +1.8053 | +1.6185 |
| VAL1198 | 0 | M-C | +2.5876 | +1.7283 | +1.9522 |
| VAL1198 | 1 | D-B | +2.1703 | +1.9649 | +1.8030 |
| VAL1198 | 1 | M-B | +2.4207 | +1.3311 | +1.5474 |
| VAL1198 | 1 | D-C | +2.3372 | +2.1043 | +2.0514 |
| VAL1198 | 1 | M-C | +2.5876 | +1.4705 | +1.7958 |
| VAL1198 | 2 | D-B | +0.9182 | +0.3785 | +0.4019 |
| VAL1198 | 2 | M-B | +1.5860 | +0.7087 | +0.9356 |
| VAL1198 | 2 | D-C | +0.0835 | -0.5309 | -0.5267 |
| VAL1198 | 2 | M-C | +0.7513 | -0.2006 | +0.0070 |
| VAL1198 | 3 | D-B | +1.4190 | +1.2732 | +1.1564 |
| VAL1198 | 3 | M-B | +2.2538 | +1.8183 | +1.8266 |
| VAL1198 | 3 | D-C | +2.0868 | +1.8445 | +1.9316 |
| VAL1198 | 3 | M-C | +2.9215 | +2.3897 | +2.6018 |
| VAL1197 | 0 | D-B | +2.3392 | +2.0716 | +1.9361 |
| VAL1197 | 0 | M-B | +2.7569 | +1.9896 | +2.2699 |
| VAL1197 | 0 | D-C | +2.1721 | +1.8150 | +1.6304 |
| VAL1197 | 0 | M-C | +2.5898 | +1.7330 | +1.9641 |
| VAL1197 | 1 | D-B | +2.1721 | +1.9697 | +1.8149 |
| VAL1197 | 1 | M-B | +2.4227 | +1.3359 | +1.5593 |
| VAL1197 | 1 | D-C | +2.3392 | +2.1091 | +2.0633 |
| VAL1197 | 1 | M-C | +2.5898 | +1.4753 | +1.8077 |
| VAL1197 | 2 | D-B | +0.9190 | +0.3798 | +0.4138 |
| VAL1197 | 2 | M-B | +1.5873 | +0.7135 | +0.9475 |
| VAL1197 | 2 | D-C | +0.0835 | -0.5296 | -0.5148 |
| VAL1197 | 2 | M-C | +0.7519 | -0.1959 | +0.0189 |
| VAL1197 | 3 | D-B | +1.4202 | +1.2779 | +1.1683 |
| VAL1197 | 3 | M-B | +2.2556 | +1.8231 | +1.8385 |
| VAL1197 | 3 | D-C | +2.0886 | +1.8493 | +1.9435 |
| VAL1197 | 3 | M-C | +2.9240 | +2.3945 | +2.6137 |
| VAL1196 | 0 | D-B | +2.3411 | +2.1073 | +1.9778 |
| VAL1196 | 0 | M-B | +2.7592 | +2.0468 | +2.3115 |
| VAL1196 | 0 | D-C | +2.1739 | +1.8067 | +1.6304 |
| VAL1196 | 0 | M-C | +2.5920 | +1.7461 | +1.9641 |
| VAL1196 | 1 | D-B | +2.1739 | +1.9320 | +1.7733 |
| VAL1196 | 1 | M-B | +2.4247 | +1.3490 | +1.5593 |
| VAL1196 | 1 | D-C | +2.3411 | +2.0583 | +2.0217 |
| VAL1196 | 1 | M-C | +2.5920 | +1.4753 | +1.8077 |
| VAL1196 | 2 | D-B | +0.9197 | +0.4345 | +0.4555 |
| VAL1196 | 2 | M-B | +1.5886 | +0.7683 | +0.9891 |
| VAL1196 | 2 | D-C | +0.0836 | -0.5165 | -0.5148 |
| VAL1196 | 2 | M-C | +0.7525 | -0.1828 | +0.0189 |
| VAL1196 | 3 | D-B | +1.4214 | +1.3327 | +1.2100 |
| VAL1196 | 3 | M-B | +2.2575 | +1.8231 | +1.8385 |
| VAL1196 | 3 | D-C | +2.0903 | +1.9040 | +1.9852 |
| VAL1196 | 3 | M-C | +2.9264 | +2.3945 | +2.6137 |

### Paired polarity differences by FT seed (VAL1196)

| Fixed B rivals | FT seed | Comparison | Δ R_sign (pp) | Δ R_align | Δ \|\|Δ\|\| valid | Δ \|\|Δ\|\| all contexts |
| --- | --- | --- | --- | --- | --- | --- |
| B Top1 | 0 | D-B | +9.044 | +0.093696 | +3.623727 | +3.042373 |
| B Top1 | 0 | M-B | +9.396 | +0.093858 | +3.385637 | +3.002961 |
| B Top1 | 0 | D-C | +9.090 | +0.094509 | +3.565897 | +2.978574 |
| B Top1 | 0 | M-C | +9.441 | +0.094671 | +3.327807 | +2.939162 |
| B Top1 | 1 | D-B | +9.001 | +0.092251 | +3.108234 | +2.734202 |
| B Top1 | 1 | M-B | +9.753 | +0.099590 | +3.847955 | +3.380864 |
| B Top1 | 1 | D-C | +9.191 | +0.091987 | +3.031731 | +2.600924 |
| B Top1 | 1 | M-C | +9.944 | +0.099326 | +3.771452 | +3.247585 |
| B Top1 | 2 | D-B | +9.072 | +0.094248 | +3.462456 | +3.110404 |
| B Top1 | 2 | M-B | +9.954 | +0.099310 | +3.654914 | +3.236458 |
| B Top1 | 2 | D-C | +9.063 | +0.094542 | +3.350904 | +2.969611 |
| B Top1 | 2 | M-C | +9.945 | +0.099605 | +3.543361 | +3.095666 |
| B Top1 | 3 | D-B | +9.117 | +0.095580 | +3.570822 | +3.157237 |
| B Top1 | 3 | M-B | +9.375 | +0.093401 | +3.346544 | +2.972111 |
| B Top1 | 3 | D-C | +9.334 | +0.096137 | +3.549389 | +3.129790 |
| B Top1 | 3 | M-C | +9.592 | +0.093958 | +3.325110 | +2.944664 |
| B Top3 | 0 | D-B | +8.419 | +0.080451 | +3.527842 | +3.042373 |
| B Top3 | 0 | M-B | +9.192 | +0.086742 | +3.351498 | +3.002961 |
| B Top3 | 0 | D-C | +8.507 | +0.081292 | +3.468511 | +2.978574 |
| B Top3 | 0 | M-C | +9.280 | +0.087584 | +3.292167 | +2.939162 |
| B Top3 | 1 | D-B | +7.898 | +0.075286 | +3.044153 | +2.734202 |
| B Top3 | 1 | M-B | +9.528 | +0.090086 | +3.793729 | +3.380864 |
| B Top3 | 1 | D-C | +7.990 | +0.075616 | +2.957478 | +2.600924 |
| B Top3 | 1 | M-C | +9.621 | +0.090416 | +3.707054 | +3.247585 |
| B Top3 | 2 | D-B | +8.177 | +0.078826 | +3.390129 | +3.110404 |
| B Top3 | 2 | M-B | +9.607 | +0.090361 | +3.610345 | +3.236458 |
| B Top3 | 2 | D-C | +8.224 | +0.079081 | +3.275957 | +2.969611 |
| B Top3 | 2 | M-C | +9.655 | +0.090616 | +3.496173 | +3.095666 |
| B Top3 | 3 | D-B | +8.216 | +0.080719 | +3.494843 | +3.157237 |
| B Top3 | 3 | M-B | +9.067 | +0.085484 | +3.303823 | +2.972111 |
| B Top3 | 3 | D-C | +8.288 | +0.081346 | +3.471532 | +3.129790 |
| B Top3 | 3 | M-C | +9.139 | +0.086111 | +3.280512 | +2.944664 |

