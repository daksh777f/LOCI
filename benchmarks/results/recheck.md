# Where should a robot look again? Exploratory tables

Written by `python -m benchmarks.recheck.evaluate` from `recheck.json`. Real room scans
(ARKitScenes, recorded by hand, not by a robot); all rooms were used before, nothing here
was registered. Intervals are 95 %, from resampling rooms.

Mean recovered: share of the missed objects found again, averaged over every number of
places checked from none to all. Learned rules: mean of 10 random splits into
5 folds.

## All missed objects that the second half of the recording reports

| What the memory stores | dfine: 155 objects | | owlvit: 190 objects | |
|---|---:|---|---:|---|
| | mean recovered | minus least seen | mean recovered | minus least seen |
| Nothing: arbitrary order | 0.500 | -0.223 [-0.262, -0.181] | 0.500 | -0.202 [-0.240, -0.163] |
| Best detector score and class | 0.413 | -0.309 [-0.390, -0.229] | 0.480 | -0.222 [-0.293, -0.147] |
| Robot position: fewest frames within 2 m | 0.634 | -0.089 [-0.155, -0.033] | 0.614 | -0.088 [-0.165, -0.020] |
| Robot position: farthest from the path | 0.680 | -0.043 [-0.099, +0.001] | 0.659 | -0.043 [-0.111, +0.014] |
| Share of the place seen: least first | 0.723 |  | 0.702 |  |
| Share seen and best score (ECROM's term), class | 0.733 | +0.010 [-0.006, +0.029] | 0.719 | +0.017 [+0.001, +0.040] |
| Everything about viewing, class (learned) | 0.731 | +0.008 [-0.003, +0.022] | 0.720 | +0.017 [-0.001, +0.039] |
| The same plus best score (learned) | 0.735 | +0.012 [-0.006, +0.030] | 0.701 | -0.001 [-0.027, +0.029] |
| Chance of a miss, frames independent | 0.748 | +0.025 [+0.005, +0.045] | 0.715 | +0.013 [-0.012, +0.034] |
| Chance of a miss, frames linked | 0.748 | +0.025 [+0.004, +0.046] | 0.715 | +0.013 [-0.014, +0.035] |
| Best possible order | 0.890 | +0.167 [+0.134, +0.203] | 0.881 | +0.179 [+0.144, +0.217] |

## Only objects that were in view in at least 4 frames

| What the memory stores | dfine: 9 objects | | owlvit: 39 objects | |
|---|---:|---|---:|---|
| | mean recovered | minus least seen | mean recovered | minus least seen |
| Nothing: arbitrary order | 0.500 | -0.009 [-0.179, +0.152] | 0.500 | -0.069 [-0.165, +0.019] |
| Best detector score and class | 0.619 | +0.110 [-0.149, +0.321] | 0.705 | +0.136 [-0.018, +0.268] |
| Robot position: fewest frames within 2 m | 0.501 | -0.008 [-0.110, +0.091] | 0.588 | +0.020 [-0.071, +0.111] |
| Robot position: farthest from the path | 0.474 | -0.035 [-0.115, +0.050] | 0.606 | +0.037 [-0.036, +0.121] |
| Share of the place seen: least first | 0.509 |  | 0.569 |  |
| Share seen and best score (ECROM's term), class | 0.554 | +0.045 [-0.022, +0.112] | 0.623 | +0.054 [-0.021, +0.130] |
| Everything about viewing, class (learned) | 0.533 | +0.024 [-0.032, +0.098] | 0.606 | +0.037 [-0.027, +0.094] |
| The same plus best score (learned) | 0.581 | +0.071 [+0.002, +0.144] | 0.631 | +0.062 [-0.003, +0.119] |
| Chance of a miss, frames independent | 0.505 | -0.004 [-0.120, +0.100] | 0.540 | -0.029 [-0.122, +0.044] |
| Chance of a miss, frames linked | 0.531 | +0.021 [-0.060, +0.111] | 0.548 | -0.021 [-0.121, +0.060] |
| Best possible order | 0.954 | +0.444 [+0.275, +0.606] | 0.924 | +0.355 [+0.259, +0.441] |

## A budget of objects that may be missed

Each rule skips places until its own numbers add up to the budget. Lost: annotated
objects in skipped places that the detector never reported.
70 rooms.

| Budget per room | Rule | dfine: skipped | lost | owlvit: skipped | lost |
|---|---|---:|---|---:|---|
| 0.1 | Chance of a miss, frames independent | 76 % | 0.071 [0.014, 0.129] | 60 % | 0.157 [0.057, 0.271] |
| 0.1 | Chance of a miss, frames linked | 62 % | 0.029 [0.000, 0.071] | 32 % | 0.043 [0.000, 0.100] |
| 0.1 | Everything about viewing, class (learned) | 59 % | 0.043 [0.000, 0.100] | 38 % | 0.086 [0.029, 0.157] |
| 0.1 | The same plus best score (learned) | 60 % | 0.043 [0.000, 0.100] | 38 % | 0.029 [0.000, 0.071] |
| 0.1 | Share seen and best score (ECROM's term), class | 25 % | 0.000 [0.000, 0.000] | 15 % | 0.014 [0.000, 0.043] |
| 0.25 | Chance of a miss, frames independent | 83 % | 0.114 [0.029, 0.214] | 73 % | 0.300 [0.157, 0.457] |
| 0.25 | Chance of a miss, frames linked | 76 % | 0.057 [0.014, 0.114] | 55 % | 0.086 [0.014, 0.200] |
| 0.25 | Everything about viewing, class (learned) | 81 % | 0.114 [0.029, 0.214] | 61 % | 0.143 [0.071, 0.229] |
| 0.25 | The same plus best score (learned) | 80 % | 0.100 [0.029, 0.186] | 60 % | 0.114 [0.043, 0.200] |
| 0.25 | Share seen and best score (ECROM's term), class | 45 % | 0.000 [0.000, 0.000] | 31 % | 0.029 [0.000, 0.071] |
| 0.5 | Chance of a miss, frames independent | 87 % | 0.200 [0.071, 0.343] | 81 % | 0.371 [0.186, 0.571] |
| 0.5 | Chance of a miss, frames linked | 84 % | 0.114 [0.029, 0.214] | 70 % | 0.200 [0.086, 0.343] |
| 0.5 | Everything about viewing, class (learned) | 88 % | 0.271 [0.129, 0.429] | 74 % | 0.314 [0.157, 0.500] |
| 0.5 | The same plus best score (learned) | 88 % | 0.271 [0.129, 0.429] | 73 % | 0.286 [0.129, 0.471] |
| 0.5 | Share seen and best score (ECROM's term), class | 63 % | 0.029 [0.000, 0.071] | 49 % | 0.071 [0.000, 0.186] |
