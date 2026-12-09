# NR-DCS fixed seed0 validation results

Natural full-200 argmax; fixed epoch20. Single-seed exploratory evidence only.

|Arm|Overall|Macro-F1|Balanced|Worst|Target|Base|
|---|---:|---:|---:|---:|---:|---:|
|c0|72.3706|71.1962|73.4323|0.0000|63.3333|59.0909|
|h0|72.7045|71.4775|73.8829|0.0000|63.3333|63.6364|
|hr|72.6210|71.3468|73.6329|0.0000|63.3333|63.6364|
|hn|72.6210|71.3903|73.7282|0.0000|63.3333|63.6364|

Decision: NO_EXPANSION_SIGNAL

The >=2 pp Macro-F1 signal is assessed against BOTH H0 and HR; all generalization guards also apply.
No automatic next experiment, parameter change, test evaluation or statistical-success claim.

DATA LIMITATION: Original TRAIN/VAL contain the verified same-byte pair ID3340/3310.
Primary results keep the original 1198-image protocol. See metrics_excluding_duplicate.csv
and contrasts_excluding_duplicate.csv for the identical 1197-image sensitivity subset across all arms.
The original VAL is not content-independent held-out data; sensitivity is not used to tune settings.
