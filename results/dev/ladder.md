# Dev ladder (Protocol A)

Generated 2026-11-17T17:34:39Z by `uv run esci ladder --split dev` (git cec1b11127c6, agent-run). Split: dev, n = 4,068 queries (4,068 normalized-query clusters), 82,360 judged pairs. Gain table: linear_corrected (E 1, S 0.1, C 0.01, I 0). Every metric is tie-aware (evaluator.evaluate_frame); Irrelevant@4 is the probability that the top 4 holds an Irrelevant item (lower is better).

CIs: 95%, cluster bootstrap over query_norm, B = 10,000, seed 0; one-sample CIs are percentile intervals (stats.cluster_bootstrap_mean); paired differences use stats.cluster_paired_bootstrap. These are dev numbers: tuned systems carry selection optimism, and nothing here is a test result or a gate.

L0-random is closed-form random: an in-memory all-tied run over the judged candidates, which the tie-aware evaluator scores at exactly the closed-form expectation.

## Systems

| System | Rung | Seed | nDCG [95% CI] | nDCG@10 [95% CI] | Irrelevant@4 [95% CI] | Exact-P@4 [95% CI] (queries excluded) | Dev configs |
|---|---|---|---|---|---|---|---|
| L0-expected-random | L0 |  | 0.7432 [0.7390, 0.7474] | 0.5732 [0.5684, 0.5779] | 0.3540 [0.3426, 0.3658] | 0.4279 [0.4207, 0.4354] (0 excl.) | n/a |
| L0-random | L0 |  | 0.7432 [0.7390, 0.7474] | 0.5732 [0.5684, 0.5779] | 0.3540 [0.3426, 0.3658] | 0.4279 [0.4207, 0.4354] (0 excl.) | 1 |
| L1-bm25-tuned | L1 |  | 0.8318 [0.8270, 0.8365] | 0.7142 [0.7075, 0.7206] | 0.2505 [0.2374, 0.2639] | 0.5807 [0.5709, 0.5903] (0 excl.) | n/a |
| L1-bm25-untuned | L1 |  | 0.8201 [0.8152, 0.8249] | 0.6975 [0.6907, 0.7041] | 0.2620 [0.2488, 0.2756] | 0.5626 [0.5530, 0.5724] (0 excl.) | n/a |
| L2-bge-small-zs | L2 |  | 0.8364 [0.8318, 0.8409] | 0.7227 [0.7165, 0.7289] | 0.2381 [0.2251, 0.2513] | 0.5861 [0.5767, 0.5955] (0 excl.) | 1 |
| L2-minilm-l12-zs | L2 |  | 0.8244 [0.8197, 0.8290] | 0.7039 [0.6974, 0.7101] | 0.2478 [0.2351, 0.2613] | 0.5616 [0.5522, 0.5711] (0 excl.) | 1 |
| L3-bge-reranker-v2-m3 | L3 |  | 0.8558 [0.8513, 0.8602] | 0.7522 [0.7460, 0.7583] | 0.2320 [0.2193, 0.2452] | 0.6244 [0.6148, 0.6338] (0 excl.) | 1 |
| L3-minilm-l6-tbc-l128-onnx-fp32 | L3 |  | 0.8329 [0.8283, 0.8375] | 0.7152 [0.7089, 0.7214] | 0.2519 [0.2386, 0.2655] | 0.5780 [0.5686, 0.5875] (0 excl.) | 1 |
| L3-minilm-l6-tbc-l128-onnx-int8 | L3 |  | 0.8322 [0.8277, 0.8369] | 0.7142 [0.7079, 0.7204] | 0.2528 [0.2394, 0.2664] | 0.5782 [0.5690, 0.5877] (0 excl.) | 1 |
| L3-minilm-l6-tbc-l32-onnx-fp32 | L3 |  | 0.8315 [0.8270, 0.8361] | 0.7118 [0.7054, 0.7181] | 0.2489 [0.2357, 0.2625] | 0.5740 [0.5647, 0.5835] (0 excl.) | 1 |
| L3-minilm-l6-tbc-l32-onnx-int8 | L3 |  | 0.8316 [0.8270, 0.8363] | 0.7119 [0.7056, 0.7182] | 0.2491 [0.2358, 0.2628] | 0.5746 [0.5653, 0.5841] (0 excl.) | 1 |
| L3-minilm-l6-tbc-l64-onnx-fp32 | L3 |  | 0.8329 [0.8283, 0.8375] | 0.7151 [0.7088, 0.7213] | 0.2514 [0.2383, 0.2650] | 0.5781 [0.5687, 0.5876] (0 excl.) | 1 |
| L3-minilm-l6-tbc-l64-onnx-int8 | L3 |  | 0.8321 [0.8275, 0.8367] | 0.7141 [0.7078, 0.7203] | 0.2516 [0.2384, 0.2652] | 0.5770 [0.5677, 0.5865] (0 excl.) | 1 |
| L3-msmarco-minilm-l12 | L3 |  | 0.8310 [0.8264, 0.8356] | 0.7130 [0.7067, 0.7190] | 0.2525 [0.2393, 0.2660] | 0.5741 [0.5647, 0.5832] (0 excl.) | 1 |
| L3-msmarco-minilm-l6 | L3 |  | 0.8329 [0.8283, 0.8375] | 0.7152 [0.7089, 0.7214] | 0.2519 [0.2386, 0.2655] | 0.5780 [0.5686, 0.5875] (0 excl.) | 1 |
| L4-readme-h400-s1 | L4 | 1 | 0.8514 [0.8470, 0.8559] | 0.7480 [0.7419, 0.7541] | 0.2293 [0.2165, 0.2424] | 0.6171 [0.6077, 0.6266] (0 excl.) | 1 |
| L4-readme-h400-s2 | L4 | 2 | 0.8516 [0.8471, 0.8561] | 0.7473 [0.7412, 0.7534] | 0.2277 [0.2150, 0.2406] | 0.6186 [0.6092, 0.6282] (0 excl.) | 1 |
| L4-readme-h400-s3 | L4 | 3 | 0.8514 [0.8470, 0.8559] | 0.7480 [0.7419, 0.7541] | 0.2304 [0.2175, 0.2436] | 0.6160 [0.6065, 0.6254] (0 excl.) | 1 |
| L4-readme-s1 | L4 | 1 | 0.8519 [0.8474, 0.8563] | 0.7490 [0.7430, 0.7552] | 0.2292 [0.2165, 0.2421] | 0.6193 [0.6097, 0.6290] (0 excl.) | 1 |
| L4-readme-s2 | L4 | 2 | 0.8528 [0.8483, 0.8573] | 0.7498 [0.7437, 0.7559] | 0.2264 [0.2136, 0.2393] | 0.6180 [0.6086, 0.6274] (0 excl.) | 1 |
| L4-readme-s3 | L4 | 3 | 0.8529 [0.8485, 0.8574] | 0.7500 [0.7439, 0.7561] | 0.2287 [0.2158, 0.2416] | 0.6200 [0.6107, 0.6296] (0 excl.) | 1 |
| L5-fused-lambdamart-s1 | L5 | 1 | 0.8269 [0.8220, 0.8319] | 0.7026 [0.6957, 0.7093] | 0.2749 [0.2612, 0.2885] | 0.5771 [0.5675, 0.5866] (0 excl.) | n/a |
| L5-fused-lambdamart-s2 | L5 | 2 | 0.8265 [0.8215, 0.8314] | 0.7014 [0.6945, 0.7081] | 0.2750 [0.2614, 0.2887] | 0.5733 [0.5634, 0.5828] (0 excl.) | n/a |
| L5-fused-lambdamart-s3 | L5 | 3 | 0.8263 [0.8213, 0.8312] | 0.7008 [0.6939, 0.7076] | 0.2767 [0.2632, 0.2904] | 0.5745 [0.5647, 0.5839] (0 excl.) | n/a |
| L5-lambdamart-cosine-s1 | L5 | 1 | 0.8534 [0.8488, 0.8579] | 0.7516 [0.7455, 0.7576] | 0.2236 [0.2111, 0.2363] | 0.6192 [0.6099, 0.6287] (0 excl.) | n/a |
| L5-lambdamart-cosine-s2 | L5 | 2 | 0.8544 [0.8498, 0.8588] | 0.7528 [0.7468, 0.7588] | 0.2243 [0.2116, 0.2370] | 0.6188 [0.6094, 0.6282] (0 excl.) | n/a |
| L5-lambdamart-cosine-s3 | L5 | 3 | 0.8538 [0.8492, 0.8582] | 0.7522 [0.7462, 0.7581] | 0.2227 [0.2100, 0.2353] | 0.6185 [0.6091, 0.6279] (0 excl.) | n/a |
| L5-lambdamart-noneg-s1 | L5 | 1 | 0.8374 [0.8327, 0.8420] | 0.7243 [0.7177, 0.7307] | 0.2535 [0.2404, 0.2670] | 0.5914 [0.5819, 0.6009] (0 excl.) | n/a |
| L5-lambdamart-noneg-s2 | L5 | 2 | 0.8371 [0.8324, 0.8417] | 0.7249 [0.7184, 0.7312] | 0.2550 [0.2419, 0.2687] | 0.5920 [0.5824, 0.6016] (0 excl.) | n/a |
| L5-lambdamart-noneg-s3 | L5 | 3 | 0.8373 [0.8326, 0.8419] | 0.7249 [0.7184, 0.7312] | 0.2553 [0.2420, 0.2688] | 0.5905 [0.5809, 0.6000] (0 excl.) | n/a |
| L5-lambdamart-s1 | L5 | 1 | 0.8421 [0.8374, 0.8468] | 0.7333 [0.7268, 0.7395] | 0.2465 [0.2336, 0.2600] | 0.6037 [0.5941, 0.6134] (0 excl.) | n/a |
| L5-lambdamart-s2 | L5 | 2 | 0.8424 [0.8377, 0.8469] | 0.7331 [0.7268, 0.7394] | 0.2465 [0.2335, 0.2598] | 0.6030 [0.5935, 0.6125] (0 excl.) | n/a |
| L5-lambdamart-s3 | L5 | 3 | 0.8417 [0.8370, 0.8463] | 0.7330 [0.7266, 0.7392] | 0.2478 [0.2348, 0.2610] | 0.6022 [0.5927, 0.6118] (0 excl.) | n/a |
| L5-train-b-ltr-ce343cba2671764dda2b-s1 | L5-train-B | 1 | 0.8251 [0.8201, 0.8300] | 0.6981 [0.6912, 0.7049] | 0.2857 [0.2720, 0.2996] | 0.5716 [0.5619, 0.5812] (0 excl.) | n/a |
| L5-train-b-ltr-ce343cba2671764dda2b-s2 | L5-train-B | 2 | 0.8256 [0.8206, 0.8306] | 0.6985 [0.6915, 0.7054] | 0.2850 [0.2713, 0.2990] | 0.5728 [0.5631, 0.5823] (0 excl.) | n/a |
| L5-train-b-ltr-ce343cba2671764dda2b-s3 | L5-train-B | 3 | 0.8253 [0.8203, 0.8303] | 0.6980 [0.6910, 0.7049] | 0.2820 [0.2683, 0.2959] | 0.5718 [0.5621, 0.5813] (0 excl.) | n/a |
| L6-teacher | L6 |  | 0.8807 [0.8764, 0.8849] | 0.7980 [0.7920, 0.8039] | 0.1983 [0.1863, 0.2109] | 0.6721 [0.6626, 0.6815] (0 excl.) | n/a |
| L6-teacher-f0 | L6-fold |  | 0.8786 [0.8743, 0.8828] | 0.7955 [0.7897, 0.8014] | 0.1973 [0.1852, 0.2097] | 0.6719 [0.6623, 0.6813] (0 excl.) | n/a |
| L6-teacher-f1 | L6-fold |  | 0.8779 [0.8737, 0.8821] | 0.7929 [0.7869, 0.7988] | 0.2048 [0.1926, 0.2176] | 0.6673 [0.6577, 0.6767] (0 excl.) | n/a |
| L7-distilled-s1-original-hybrid-aug-cuda-fp32 | L7 | 1 | 0.8634 [0.8590, 0.8678] | 0.7688 [0.7627, 0.7748] | 0.2069 [0.1949, 0.2193] | 0.6433 [0.6338, 0.6531] (0 excl.) | n/a |
| L7-distilled-s1-original-hybrid-tbcb-cuda-fp32 | L7 | 1 | 0.8657 [0.8612, 0.8701] | 0.7731 [0.7669, 0.7792] | 0.2097 [0.1973, 0.2225] | 0.6476 [0.6380, 0.6573] (0 excl.) | n/a |
| L7-distilled-s1-original-hybrid-tbcd-cuda-fp32 | L7 | 1 | 0.8643 [0.8599, 0.8687] | 0.7702 [0.7641, 0.7762] | 0.2071 [0.1948, 0.2199] | 0.6446 [0.6349, 0.6543] (0 excl.) | n/a |
| L7-distilled-s1-original-judged-cuda-fp32 | L7 | 1 | 0.8622 [0.8578, 0.8667] | 0.7673 [0.7612, 0.7734] | 0.2181 [0.2055, 0.2310] | 0.6401 [0.6305, 0.6499] (0 excl.) | n/a |
| L7-distilled-s2-original-hybrid-aug-cuda-fp32 | L7 | 2 | 0.8624 [0.8579, 0.8669] | 0.7679 [0.7619, 0.7741] | 0.2113 [0.1989, 0.2240] | 0.6413 [0.6315, 0.6513] (0 excl.) | n/a |
| L7-distilled-s2-original-hybrid-tbcb-cuda-fp32 | L7 | 2 | 0.8653 [0.8609, 0.8698] | 0.7732 [0.7670, 0.7793] | 0.2061 [0.1940, 0.2187] | 0.6473 [0.6378, 0.6570] (0 excl.) | n/a |
| L7-distilled-s2-original-hybrid-tbcd-cuda-fp32 | L7 | 2 | 0.8640 [0.8595, 0.8684] | 0.7701 [0.7640, 0.7761] | 0.2048 [0.1925, 0.2176] | 0.6446 [0.6350, 0.6543] (0 excl.) | n/a |
| L7-distilled-s2-original-judged-cuda-fp32 | L7 | 2 | 0.8634 [0.8589, 0.8678] | 0.7685 [0.7624, 0.7746] | 0.2173 [0.2047, 0.2305] | 0.6400 [0.6304, 0.6499] (0 excl.) | n/a |
| L7-distilled-s3-original-hybrid-aug-cuda-fp32 | L7 | 3 | 0.8629 [0.8585, 0.8674] | 0.7690 [0.7630, 0.7751] | 0.2074 [0.1951, 0.2198] | 0.6432 [0.6334, 0.6530] (0 excl.) | n/a |
| L7-distilled-s3-original-hybrid-aug-onnx-l128-b10-fp32-operating-grid-x7b47b796c60af9e0eb18 | L7 | 3 | 0.8630 [0.8585, 0.8675] | 0.7690 [0.7630, 0.7751] | 0.2074 [0.1951, 0.2199] | 0.6435 [0.6338, 0.6532] (0 excl.) | n/a |
| L7-distilled-s3-original-hybrid-aug-onnx-l128-b10-int8-operating-grid-x7b47b796c60af9e0eb18 | L7 | 3 | 0.8627 [0.8583, 0.8672] | 0.7682 [0.7621, 0.7742] | 0.2128 [0.2005, 0.2255] | 0.6411 [0.6313, 0.6508] (0 excl.) | n/a |
| L7-distilled-s3-original-hybrid-aug-onnx-l128-b20-fp32-operating-grid-x7b47b796c60af9e0eb18 | L7 | 3 | 0.8630 [0.8585, 0.8675] | 0.7690 [0.7630, 0.7751] | 0.2074 [0.1951, 0.2199] | 0.6435 [0.6338, 0.6532] (0 excl.) | n/a |
| L7-distilled-s3-original-hybrid-aug-onnx-l128-b20-int8-operating-grid-x7b47b796c60af9e0eb18 | L7 | 3 | 0.8624 [0.8580, 0.8669] | 0.7679 [0.7619, 0.7739] | 0.2093 [0.1969, 0.2221] | 0.6402 [0.6302, 0.6499] (0 excl.) | n/a |
| L7-distilled-s3-original-hybrid-aug-onnx-l128-b50-fp32-operating-grid-x7b47b796c60af9e0eb18 | L7 | 3 | 0.8630 [0.8585, 0.8675] | 0.7690 [0.7630, 0.7751] | 0.2074 [0.1951, 0.2199] | 0.6435 [0.6338, 0.6532] (0 excl.) | n/a |
| L7-distilled-s3-original-hybrid-aug-onnx-l128-b50-int8-operating-grid-x7b47b796c60af9e0eb18 | L7 | 3 | 0.8625 [0.8580, 0.8669] | 0.7680 [0.7619, 0.7740] | 0.2093 [0.1969, 0.2221] | 0.6399 [0.6301, 0.6497] (0 excl.) | n/a |
| L7-distilled-s3-original-hybrid-aug-onnx-l32-b10-fp32-operating-grid-x831425e930e676481ce4 | L7 | 3 | 0.8584 [0.8538, 0.8629] | 0.7588 [0.7526, 0.7650] | 0.2152 [0.2026, 0.2280] | 0.6327 [0.6229, 0.6426] (0 excl.) | n/a |
| L7-distilled-s3-original-hybrid-aug-onnx-l32-b10-int8-operating-grid-x831425e930e676481ce4 | L7 | 3 | 0.8587 [0.8542, 0.8632] | 0.7590 [0.7529, 0.7652] | 0.2135 [0.2011, 0.2262] | 0.6307 [0.6209, 0.6407] (0 excl.) | n/a |
| L7-distilled-s3-original-hybrid-aug-onnx-l32-b20-fp32-operating-grid-x831425e930e676481ce4 | L7 | 3 | 0.8584 [0.8538, 0.8629] | 0.7588 [0.7526, 0.7650] | 0.2152 [0.2026, 0.2280] | 0.6327 [0.6229, 0.6426] (0 excl.) | n/a |
| L7-distilled-s3-original-hybrid-aug-onnx-l32-b20-int8-operating-grid-x831425e930e676481ce4 | L7 | 3 | 0.8590 [0.8544, 0.8634] | 0.7596 [0.7534, 0.7658] | 0.2143 [0.2017, 0.2268] | 0.6330 [0.6232, 0.6428] (0 excl.) | n/a |
| L7-distilled-s3-original-hybrid-aug-onnx-l32-b50-fp32-operating-grid-x831425e930e676481ce4 | L7 | 3 | 0.8584 [0.8538, 0.8629] | 0.7588 [0.7526, 0.7650] | 0.2152 [0.2026, 0.2280] | 0.6327 [0.6229, 0.6426] (0 excl.) | n/a |
| L7-distilled-s3-original-hybrid-aug-onnx-l32-b50-int8-operating-grid-x831425e930e676481ce4 | L7 | 3 | 0.8590 [0.8545, 0.8634] | 0.7595 [0.7534, 0.7656] | 0.2143 [0.2017, 0.2269] | 0.6325 [0.6227, 0.6424] (0 excl.) | n/a |
| L7-distilled-s3-original-hybrid-aug-onnx-l64-b10-fp32-operating-grid-x1b00d91b1dc4affd7ee3 | L7 | 3 | 0.8629 [0.8585, 0.8674] | 0.7690 [0.7630, 0.7751] | 0.2074 [0.1951, 0.2198] | 0.6432 [0.6334, 0.6530] (0 excl.) | n/a |
| L7-distilled-s3-original-hybrid-aug-onnx-l64-b10-int8-operating-grid-x1b00d91b1dc4affd7ee3 | L7 | 3 | 0.8624 [0.8580, 0.8669] | 0.7680 [0.7618, 0.7741] | 0.2113 [0.1990, 0.2237] | 0.6413 [0.6316, 0.6511] (0 excl.) | n/a |
| L7-distilled-s3-original-hybrid-aug-onnx-l64-b20-fp32-operating-grid-x1b00d91b1dc4affd7ee3 | L7 | 3 | 0.8629 [0.8585, 0.8674] | 0.7690 [0.7630, 0.7751] | 0.2074 [0.1951, 0.2198] | 0.6432 [0.6334, 0.6530] (0 excl.) | n/a |
| L7-distilled-s3-original-hybrid-aug-onnx-l64-b20-int8-operating-grid-x1b00d91b1dc4affd7ee3 | L7 | 3 | 0.8625 [0.8580, 0.8670] | 0.7678 [0.7617, 0.7738] | 0.2076 [0.1954, 0.2203] | 0.6420 [0.6322, 0.6518] (0 excl.) | n/a |
| L7-distilled-s3-original-hybrid-aug-onnx-l64-b50-fp32-operating-grid-x1b00d91b1dc4affd7ee3 | L7 | 3 | 0.8629 [0.8585, 0.8674] | 0.7690 [0.7630, 0.7751] | 0.2074 [0.1951, 0.2198] | 0.6432 [0.6334, 0.6530] (0 excl.) | n/a |
| L7-distilled-s3-original-hybrid-aug-onnx-l64-b50-int8-operating-grid-x1b00d91b1dc4affd7ee3 | L7 | 3 | 0.8626 [0.8582, 0.8671] | 0.7683 [0.7622, 0.7744] | 0.2093 [0.1969, 0.2220] | 0.6417 [0.6320, 0.6514] (0 excl.) | n/a |
| L7-distilled-s3-original-hybrid-tbcb-cuda-fp32 | L7 | 3 | 0.8652 [0.8607, 0.8696] | 0.7722 [0.7660, 0.7782] | 0.2106 [0.1985, 0.2232] | 0.6464 [0.6368, 0.6561] (0 excl.) | n/a |
| L7-distilled-s3-original-hybrid-tbcd-cuda-fp32 | L7 | 3 | 0.8637 [0.8593, 0.8682] | 0.7699 [0.7638, 0.7760] | 0.2075 [0.1952, 0.2200] | 0.6443 [0.6346, 0.6540] (0 excl.) | n/a |
| L7-distilled-s3-original-judged-cuda-fp32 | L7 | 3 | 0.8618 [0.8573, 0.8662] | 0.7668 [0.7608, 0.7730] | 0.2170 [0.2044, 0.2299] | 0.6390 [0.6294, 0.6487] (0 excl.) | n/a |
| L7-label-twin-s1-original-hybrid-aug-cuda-fp32 | L7 | 1 | 0.8459 [0.8412, 0.8505] | 0.7369 [0.7305, 0.7432] | 0.2421 [0.2291, 0.2557] | 0.6079 [0.5983, 0.6177] (0 excl.) | n/a |
| L7-label-twin-s1-original-hybrid-binary-bce-cuda-fp32 | L7 | 1 | 0.8515 [0.8469, 0.8561] | 0.7481 [0.7418, 0.7543] | 0.2313 [0.2188, 0.2448] | 0.6195 [0.6096, 0.6293] (0 excl.) | n/a |
| L7-label-twin-s1-original-hybrid-class-ce-cuda-fp32 | L7 | 1 | 0.8440 [0.8394, 0.8487] | 0.7359 [0.7294, 0.7423] | 0.2383 [0.2252, 0.2515] | 0.6063 [0.5966, 0.6161] (0 excl.) | n/a |
| L7-label-twin-s1-original-hybrid-gain-mse-cuda-fp32 | L7 | 1 | 0.8490 [0.8444, 0.8536] | 0.7444 [0.7381, 0.7508] | 0.2351 [0.2224, 0.2484] | 0.6163 [0.6064, 0.6260] (0 excl.) | n/a |
| L7-label-twin-s2-original-hybrid-aug-cuda-fp32 | L7 | 2 | 0.8446 [0.8399, 0.8492] | 0.7357 [0.7292, 0.7420] | 0.2470 [0.2339, 0.2607] | 0.6068 [0.5971, 0.6164] (0 excl.) | n/a |
| L7-label-twin-s2-original-hybrid-binary-bce-cuda-fp32 | L7 | 2 | 0.8517 [0.8471, 0.8563] | 0.7487 [0.7424, 0.7548] | 0.2366 [0.2238, 0.2499] | 0.6187 [0.6089, 0.6283] (0 excl.) | n/a |
| L7-label-twin-s2-original-hybrid-class-ce-cuda-fp32 | L7 | 2 | 0.8447 [0.8401, 0.8494] | 0.7359 [0.7294, 0.7423] | 0.2435 [0.2304, 0.2566] | 0.6053 [0.5956, 0.6152] (0 excl.) | n/a |
| L7-label-twin-s2-original-hybrid-gain-mse-cuda-fp32 | L7 | 2 | 0.8477 [0.8431, 0.8524] | 0.7428 [0.7363, 0.7491] | 0.2345 [0.2216, 0.2478] | 0.6152 [0.6054, 0.6251] (0 excl.) | n/a |
| L7-label-twin-s3-original-hybrid-aug-cuda-fp32 | L7 | 3 | 0.8449 [0.8403, 0.8496] | 0.7346 [0.7281, 0.7409] | 0.2499 [0.2367, 0.2633] | 0.6043 [0.5945, 0.6139] (0 excl.) | n/a |
| L7-label-twin-s3-original-hybrid-binary-bce-cuda-fp32 | L7 | 3 | 0.8509 [0.8462, 0.8555] | 0.7471 [0.7407, 0.7533] | 0.2359 [0.2233, 0.2492] | 0.6190 [0.6093, 0.6286] (0 excl.) | n/a |
| L7-label-twin-s3-original-hybrid-class-ce-cuda-fp32 | L7 | 3 | 0.8433 [0.8387, 0.8479] | 0.7347 [0.7282, 0.7411] | 0.2473 [0.2342, 0.2609] | 0.6046 [0.5947, 0.6144] (0 excl.) | n/a |
| L7-label-twin-s3-original-hybrid-gain-mse-cuda-fp32 | L7 | 3 | 0.8486 [0.8439, 0.8531] | 0.7424 [0.7359, 0.7487] | 0.2374 [0.2245, 0.2505] | 0.6135 [0.6038, 0.6234] (0 excl.) | n/a |

Dev configurations tried (source):

- L0-expected-random: n/a (not recorded (sidecar has no n_dev_configs))
- L0-random: 1 (closed form: selects nothing)
- L1-bm25-tuned: n/a (not recorded (sidecar has no n_dev_configs))
- L1-bm25-untuned: n/a (not recorded (sidecar has no n_dev_configs))
- L2-bge-small-zs: 1 (zero-shot: nothing tuned on dev)
- L2-minilm-l12-zs: 1 (zero-shot: nothing tuned on dev)
- L3-bge-reranker-v2-m3: 1 (zero-shot: nothing tuned on dev)
- L3-minilm-l6-tbc-l128-onnx-fp32: 1 (zero-shot: nothing tuned on dev)
- L3-minilm-l6-tbc-l128-onnx-int8: 1 (zero-shot: nothing tuned on dev)
- L3-minilm-l6-tbc-l32-onnx-fp32: 1 (zero-shot: nothing tuned on dev)
- L3-minilm-l6-tbc-l32-onnx-int8: 1 (zero-shot: nothing tuned on dev)
- L3-minilm-l6-tbc-l64-onnx-fp32: 1 (zero-shot: nothing tuned on dev)
- L3-minilm-l6-tbc-l64-onnx-int8: 1 (zero-shot: nothing tuned on dev)
- L3-msmarco-minilm-l12: 1 (zero-shot: nothing tuned on dev)
- L3-msmarco-minilm-l6: 1 (zero-shot: nothing tuned on dev)
- L4-readme-h400-s1: 1 (published recipe: nothing tuned on dev; seeds are replicates)
- L4-readme-h400-s2: 1 (published recipe: nothing tuned on dev; seeds are replicates)
- L4-readme-h400-s3: 1 (published recipe: nothing tuned on dev; seeds are replicates)
- L4-readme-s1: 1 (published recipe: nothing tuned on dev; seeds are replicates)
- L4-readme-s2: 1 (published recipe: nothing tuned on dev; seeds are replicates)
- L4-readme-s3: 1 (published recipe: nothing tuned on dev; seeds are replicates)
- L5-fused-lambdamart-s1: n/a (not recorded (sidecar has no n_dev_configs))
- L5-fused-lambdamart-s2: n/a (not recorded (sidecar has no n_dev_configs))
- L5-fused-lambdamart-s3: n/a (not recorded (sidecar has no n_dev_configs))
- L5-lambdamart-cosine-s1: n/a (not recorded (sidecar has no n_dev_configs))
- L5-lambdamart-cosine-s2: n/a (not recorded (sidecar has no n_dev_configs))
- L5-lambdamart-cosine-s3: n/a (not recorded (sidecar has no n_dev_configs))
- L5-lambdamart-noneg-s1: n/a (not recorded (sidecar has no n_dev_configs))
- L5-lambdamart-noneg-s2: n/a (not recorded (sidecar has no n_dev_configs))
- L5-lambdamart-noneg-s3: n/a (not recorded (sidecar has no n_dev_configs))
- L5-lambdamart-s1: n/a (not recorded (sidecar has no n_dev_configs))
- L5-lambdamart-s2: n/a (not recorded (sidecar has no n_dev_configs))
- L5-lambdamart-s3: n/a (not recorded (sidecar has no n_dev_configs))
- L5-train-b-ltr-ce343cba2671764dda2b-s1: n/a (not recorded (sidecar has no n_dev_configs))
- L5-train-b-ltr-ce343cba2671764dda2b-s2: n/a (not recorded (sidecar has no n_dev_configs))
- L5-train-b-ltr-ce343cba2671764dda2b-s3: n/a (not recorded (sidecar has no n_dev_configs))
- L6-teacher: n/a (not recorded (sidecar has no n_dev_configs))
- L6-teacher-f0: n/a (not recorded (sidecar has no n_dev_configs))
- L6-teacher-f1: n/a (not recorded (sidecar has no n_dev_configs))
- L7-distilled-s1-original-hybrid-aug-cuda-fp32: n/a (not recorded (sidecar has no n_dev_configs))
- L7-distilled-s1-original-hybrid-tbcb-cuda-fp32: n/a (not recorded (sidecar has no n_dev_configs))
- L7-distilled-s1-original-hybrid-tbcd-cuda-fp32: n/a (not recorded (sidecar has no n_dev_configs))
- L7-distilled-s1-original-judged-cuda-fp32: n/a (not recorded (sidecar has no n_dev_configs))
- L7-distilled-s2-original-hybrid-aug-cuda-fp32: n/a (not recorded (sidecar has no n_dev_configs))
- L7-distilled-s2-original-hybrid-tbcb-cuda-fp32: n/a (not recorded (sidecar has no n_dev_configs))
- L7-distilled-s2-original-hybrid-tbcd-cuda-fp32: n/a (not recorded (sidecar has no n_dev_configs))
- L7-distilled-s2-original-judged-cuda-fp32: n/a (not recorded (sidecar has no n_dev_configs))
- L7-distilled-s3-original-hybrid-aug-cuda-fp32: n/a (not recorded (sidecar has no n_dev_configs))
- L7-distilled-s3-original-hybrid-aug-onnx-l128-b10-fp32-operating-grid-x7b47b796c60af9e0eb18: n/a (not recorded (sidecar has no n_dev_configs))
- L7-distilled-s3-original-hybrid-aug-onnx-l128-b10-int8-operating-grid-x7b47b796c60af9e0eb18: n/a (not recorded (sidecar has no n_dev_configs))
- L7-distilled-s3-original-hybrid-aug-onnx-l128-b20-fp32-operating-grid-x7b47b796c60af9e0eb18: n/a (not recorded (sidecar has no n_dev_configs))
- L7-distilled-s3-original-hybrid-aug-onnx-l128-b20-int8-operating-grid-x7b47b796c60af9e0eb18: n/a (not recorded (sidecar has no n_dev_configs))
- L7-distilled-s3-original-hybrid-aug-onnx-l128-b50-fp32-operating-grid-x7b47b796c60af9e0eb18: n/a (not recorded (sidecar has no n_dev_configs))
- L7-distilled-s3-original-hybrid-aug-onnx-l128-b50-int8-operating-grid-x7b47b796c60af9e0eb18: n/a (not recorded (sidecar has no n_dev_configs))
- L7-distilled-s3-original-hybrid-aug-onnx-l32-b10-fp32-operating-grid-x831425e930e676481ce4: n/a (not recorded (sidecar has no n_dev_configs))
- L7-distilled-s3-original-hybrid-aug-onnx-l32-b10-int8-operating-grid-x831425e930e676481ce4: n/a (not recorded (sidecar has no n_dev_configs))
- L7-distilled-s3-original-hybrid-aug-onnx-l32-b20-fp32-operating-grid-x831425e930e676481ce4: n/a (not recorded (sidecar has no n_dev_configs))
- L7-distilled-s3-original-hybrid-aug-onnx-l32-b20-int8-operating-grid-x831425e930e676481ce4: n/a (not recorded (sidecar has no n_dev_configs))
- L7-distilled-s3-original-hybrid-aug-onnx-l32-b50-fp32-operating-grid-x831425e930e676481ce4: n/a (not recorded (sidecar has no n_dev_configs))
- L7-distilled-s3-original-hybrid-aug-onnx-l32-b50-int8-operating-grid-x831425e930e676481ce4: n/a (not recorded (sidecar has no n_dev_configs))
- L7-distilled-s3-original-hybrid-aug-onnx-l64-b10-fp32-operating-grid-x1b00d91b1dc4affd7ee3: n/a (not recorded (sidecar has no n_dev_configs))
- L7-distilled-s3-original-hybrid-aug-onnx-l64-b10-int8-operating-grid-x1b00d91b1dc4affd7ee3: n/a (not recorded (sidecar has no n_dev_configs))
- L7-distilled-s3-original-hybrid-aug-onnx-l64-b20-fp32-operating-grid-x1b00d91b1dc4affd7ee3: n/a (not recorded (sidecar has no n_dev_configs))
- L7-distilled-s3-original-hybrid-aug-onnx-l64-b20-int8-operating-grid-x1b00d91b1dc4affd7ee3: n/a (not recorded (sidecar has no n_dev_configs))
- L7-distilled-s3-original-hybrid-aug-onnx-l64-b50-fp32-operating-grid-x1b00d91b1dc4affd7ee3: n/a (not recorded (sidecar has no n_dev_configs))
- L7-distilled-s3-original-hybrid-aug-onnx-l64-b50-int8-operating-grid-x1b00d91b1dc4affd7ee3: n/a (not recorded (sidecar has no n_dev_configs))
- L7-distilled-s3-original-hybrid-tbcb-cuda-fp32: n/a (not recorded (sidecar has no n_dev_configs))
- L7-distilled-s3-original-hybrid-tbcd-cuda-fp32: n/a (not recorded (sidecar has no n_dev_configs))
- L7-distilled-s3-original-judged-cuda-fp32: n/a (not recorded (sidecar has no n_dev_configs))
- L7-label-twin-s1-original-hybrid-aug-cuda-fp32: n/a (not recorded (sidecar has no n_dev_configs))
- L7-label-twin-s1-original-hybrid-binary-bce-cuda-fp32: n/a (not recorded (sidecar has no n_dev_configs))
- L7-label-twin-s1-original-hybrid-class-ce-cuda-fp32: n/a (not recorded (sidecar has no n_dev_configs))
- L7-label-twin-s1-original-hybrid-gain-mse-cuda-fp32: n/a (not recorded (sidecar has no n_dev_configs))
- L7-label-twin-s2-original-hybrid-aug-cuda-fp32: n/a (not recorded (sidecar has no n_dev_configs))
- L7-label-twin-s2-original-hybrid-binary-bce-cuda-fp32: n/a (not recorded (sidecar has no n_dev_configs))
- L7-label-twin-s2-original-hybrid-class-ce-cuda-fp32: n/a (not recorded (sidecar has no n_dev_configs))
- L7-label-twin-s2-original-hybrid-gain-mse-cuda-fp32: n/a (not recorded (sidecar has no n_dev_configs))
- L7-label-twin-s3-original-hybrid-aug-cuda-fp32: n/a (not recorded (sidecar has no n_dev_configs))
- L7-label-twin-s3-original-hybrid-binary-bce-cuda-fp32: n/a (not recorded (sidecar has no n_dev_configs))
- L7-label-twin-s3-original-hybrid-class-ce-cuda-fp32: n/a (not recorded (sidecar has no n_dev_configs))
- L7-label-twin-s3-original-hybrid-gain-mse-cuda-fp32: n/a (not recorded (sidecar has no n_dev_configs))

## References

- closed-form random (L0): L0-random
- tuned BM25 (L1-bm25-tuned): L1-bm25-tuned
- best L3 on dev: L3-bge-reranker-v2-m3
- L4 comparator, median-dev seed: L4-readme-s2
- Key systems (one per rung; slices and the negation rate): L0-random, L1-bm25-tuned, L2-bge-small-zs, L3-bge-reranker-v2-m3, L4-readme-s2, L5-lambdamart-cosine-s3, L5-train-b-ltr-ce343cba2671764dda2b-s3, L6-teacher, L6-teacher-f0, L7-distilled-s2-original-hybrid-tbcb-cuda-fp32

## Seed groups

Median-dev seed rule: the seed whose dev full-list nDCG (linear_corrected, tie-aware, all dev queries, unrounded) is the median of its group; an exact tie goes to the lower seed number; with an even number of seeds, the lower of the two middle values.

| Group | Metric | Per seed | Mean | SD | SE |
|---|---|---|---|---|---|
| L4-readme-h400-s* | nDCG (full list) | s1 0.851410, s2 0.851594, s3 0.851404 | 0.851470 | 0.000108 | 0.000062 |
| L4-readme-h400-s* | nDCG@10 | s1 0.747972, s2 0.747295, s3 0.747995 | 0.747754 | 0.000398 | 0.000230 |
| L4-readme-h400-s* | Irrelevant@4 | s1 0.229328, s2 0.227730, s3 0.230434 | 0.229164 | 0.001359 | 0.000785 |
| L4-readme-h400-s* | Exact-P@4 | s1 0.617145, s2 0.618598, s3 0.616006 | 0.617250 | 0.001299 | 0.000750 |
| L4-readme-s* | nDCG (full list) | s1 0.851888, s2 0.852847, s3 0.852944 | 0.852560 | 0.000584 | 0.000337 |
| L4-readme-s* | nDCG@10 | s1 0.749049, s2 0.749765, s3 0.749995 | 0.749603 | 0.000493 | 0.000285 |
| L4-readme-s* | Irrelevant@4 | s1 0.229246, s2 0.226419, s3 0.228713 | 0.228126 | 0.001502 | 0.000867 |
| L4-readme-s* | Exact-P@4 | s1 0.619284, s2 0.617962, s3 0.620021 | 0.619089 | 0.001043 | 0.000602 |
| L5-fused-lambdamart-s* | nDCG (full list) | s1 0.826942, s2 0.826516, s3 0.826262 | 0.826573 | 0.000344 | 0.000198 |
| L5-fused-lambdamart-s* | nDCG@10 | s1 0.702585, s2 0.701364, s3 0.700773 | 0.701574 | 0.000924 | 0.000534 |
| L5-fused-lambdamart-s* | Irrelevant@4 | s1 0.274877, s2 0.274996, s3 0.276704 | 0.275525 | 0.001023 | 0.000590 |
| L5-fused-lambdamart-s* | Exact-P@4 | s1 0.577125, s2 0.573306, s3 0.574491 | 0.574974 | 0.001955 | 0.001129 |
| L5-lambdamart-cosine-s* | nDCG (full list) | s1 0.853430, s2 0.854381, s3 0.853782 | 0.853864 | 0.000481 | 0.000278 |
| L5-lambdamart-cosine-s* | nDCG@10 | s1 0.751628, s2 0.752850, s3 0.752166 | 0.752215 | 0.000612 | 0.000353 |
| L5-lambdamart-cosine-s* | Irrelevant@4 | s1 0.223607, s2 0.224288, s3 0.222678 | 0.223524 | 0.000808 | 0.000467 |
| L5-lambdamart-cosine-s* | Exact-P@4 | s1 0.619234, s2 0.618783, s3 0.618465 | 0.618827 | 0.000386 | 0.000223 |
| L5-lambdamart-noneg-s* | nDCG (full list) | s1 0.837390, s2 0.837088, s3 0.837296 | 0.837258 | 0.000155 | 0.000089 |
| L5-lambdamart-noneg-s* | nDCG@10 | s1 0.724293, s2 0.724944, s3 0.724948 | 0.724729 | 0.000377 | 0.000218 |
| L5-lambdamart-noneg-s* | Irrelevant@4 | s1 0.253531, s2 0.254969, s3 0.255275 | 0.254592 | 0.000931 | 0.000538 |
| L5-lambdamart-noneg-s* | Exact-P@4 | s1 0.591412, s2 0.592000, s3 0.590460 | 0.591290 | 0.000777 | 0.000449 |
| L5-lambdamart-s* | nDCG (full list) | s1 0.842132, s2 0.842385, s3 0.841706 | 0.842074 | 0.000343 | 0.000198 |
| L5-lambdamart-s* | nDCG@10 | s1 0.733258, s2 0.733147, s3 0.733022 | 0.733142 | 0.000118 | 0.000068 |
| L5-lambdamart-s* | Irrelevant@4 | s1 0.246496, s2 0.246547, s3 0.247813 | 0.246952 | 0.000746 | 0.000431 |
| L5-lambdamart-s* | Exact-P@4 | s1 0.603726, s2 0.602960, s3 0.602230 | 0.602972 | 0.000748 | 0.000432 |
| L5-train-b-ltr-ce343cba2671764dda2b-s* | nDCG (full list) | s1 0.825143, s2 0.825612, s3 0.825346 | 0.825367 | 0.000235 | 0.000136 |
| L5-train-b-ltr-ce343cba2671764dda2b-s* | nDCG@10 | s1 0.698140, s2 0.698545, s3 0.698048 | 0.698244 | 0.000265 | 0.000153 |
| L5-train-b-ltr-ce343cba2671764dda2b-s* | Irrelevant@4 | s1 0.285713, s2 0.285029, s3 0.281994 | 0.284245 | 0.001979 | 0.001143 |
| L5-train-b-ltr-ce343cba2671764dda2b-s* | Exact-P@4 | s1 0.571637, s2 0.572757, s3 0.571759 | 0.572051 | 0.000615 | 0.000355 |
| L7-distilled-s*-original-hybrid-aug-cuda-fp32 | nDCG (full list) | s1 0.863416, s2 0.862434, s3 0.862929 | 0.862926 | 0.000491 | 0.000284 |
| L7-distilled-s*-original-hybrid-aug-cuda-fp32 | nDCG@10 | s1 0.768776, s2 0.767927, s3 0.769037 | 0.768580 | 0.000581 | 0.000335 |
| L7-distilled-s*-original-hybrid-aug-cuda-fp32 | Irrelevant@4 | s1 0.206876, s2 0.211301, s3 0.207368 | 0.208515 | 0.002425 | 0.001400 |
| L7-distilled-s*-original-hybrid-aug-cuda-fp32 | Exact-P@4 | s1 0.643344, s2 0.641308, s3 0.643213 | 0.642621 | 0.001139 | 0.000658 |
| L7-distilled-s*-original-hybrid-tbcb-cuda-fp32 | nDCG (full list) | s1 0.865713, s2 0.865344, s3 0.865174 | 0.865411 | 0.000275 | 0.000159 |
| L7-distilled-s*-original-hybrid-tbcb-cuda-fp32 | nDCG@10 | s1 0.773083, s2 0.773191, s3 0.772151 | 0.772808 | 0.000572 | 0.000330 |
| L7-distilled-s*-original-hybrid-tbcb-cuda-fp32 | Irrelevant@4 | s1 0.209703, s2 0.206139, s3 0.210563 | 0.208802 | 0.002346 | 0.001354 |
| L7-distilled-s*-original-hybrid-tbcb-cuda-fp32 | Exact-P@4 | s1 0.647576, s2 0.647269, s3 0.646439 | 0.647095 | 0.000588 | 0.000340 |
| L7-distilled-s*-original-hybrid-tbcd-cuda-fp32 | nDCG (full list) | s1 0.864253, s2 0.863974, s3 0.863703 | 0.863977 | 0.000275 | 0.000159 |
| L7-distilled-s*-original-hybrid-tbcd-cuda-fp32 | nDCG@10 | s1 0.770152, s2 0.770116, s3 0.769907 | 0.770058 | 0.000133 | 0.000077 |
| L7-distilled-s*-original-hybrid-tbcd-cuda-fp32 | Irrelevant@4 | s1 0.207104, s2 0.204769, s3 0.207473 | 0.206449 | 0.001466 | 0.000847 |
| L7-distilled-s*-original-hybrid-tbcd-cuda-fp32 | Exact-P@4 | s1 0.644596, s2 0.644596, s3 0.644258 | 0.644483 | 0.000195 | 0.000113 |
| L7-distilled-s*-original-judged-cuda-fp32 | nDCG (full list) | s1 0.862227, s2 0.863371, s3 0.861774 | 0.862457 | 0.000823 | 0.000475 |
| L7-distilled-s*-original-judged-cuda-fp32 | nDCG@10 | s1 0.767331, s2 0.768483, s3 0.766832 | 0.767549 | 0.000847 | 0.000489 |
| L7-distilled-s*-original-judged-cuda-fp32 | Irrelevant@4 | s1 0.218061, s2 0.217323, s3 0.216955 | 0.217446 | 0.000563 | 0.000325 |
| L7-distilled-s*-original-judged-cuda-fp32 | Exact-P@4 | s1 0.640108, s2 0.640013, s3 0.639019 | 0.639713 | 0.000603 | 0.000348 |
| L7-label-twin-s*-original-hybrid-aug-cuda-fp32 | nDCG (full list) | s1 0.845874, s2 0.844587, s3 0.844948 | 0.845136 | 0.000664 | 0.000383 |
| L7-label-twin-s*-original-hybrid-aug-cuda-fp32 | nDCG@10 | s1 0.736884, s2 0.735690, s3 0.734604 | 0.735726 | 0.001140 | 0.000658 |
| L7-label-twin-s*-original-hybrid-aug-cuda-fp32 | Irrelevant@4 | s1 0.242075, s2 0.246992, s3 0.249854 | 0.246307 | 0.003934 | 0.002271 |
| L7-label-twin-s*-original-hybrid-aug-cuda-fp32 | Exact-P@4 | s1 0.607901, s2 0.606777, s3 0.604269 | 0.606316 | 0.001859 | 0.001074 |
| L7-label-twin-s*-original-hybrid-binary-bce-cuda-fp32 | nDCG (full list) | s1 0.851542, s2 0.851698, s3 0.850871 | 0.851370 | 0.000439 | 0.000254 |
| L7-label-twin-s*-original-hybrid-binary-bce-cuda-fp32 | nDCG@10 | s1 0.748084, s2 0.748685, s3 0.747136 | 0.747968 | 0.000781 | 0.000451 |
| L7-label-twin-s*-original-hybrid-binary-bce-cuda-fp32 | Irrelevant@4 | s1 0.231294, s2 0.236620, s3 0.235883 | 0.234599 | 0.002886 | 0.001666 |
| L7-label-twin-s*-original-hybrid-binary-bce-cuda-fp32 | Exact-P@4 | s1 0.619544, s2 0.618651, s3 0.619021 | 0.619072 | 0.000449 | 0.000259 |
| L7-label-twin-s*-original-hybrid-class-ce-cuda-fp32 | nDCG (full list) | s1 0.844025, s2 0.844728, s3 0.843324 | 0.844026 | 0.000702 | 0.000406 |
| L7-label-twin-s*-original-hybrid-class-ce-cuda-fp32 | nDCG@10 | s1 0.735888, s2 0.735862, s3 0.734736 | 0.735495 | 0.000657 | 0.000380 |
| L7-label-twin-s*-original-hybrid-class-ce-cuda-fp32 | Irrelevant@4 | s1 0.238283, s2 0.243468, s3 0.247314 | 0.243021 | 0.004532 | 0.002617 |
| L7-label-twin-s*-original-hybrid-class-ce-cuda-fp32 | Exact-P@4 | s1 0.606278, s2 0.605321, s3 0.604639 | 0.605412 | 0.000823 | 0.000475 |
| L7-label-twin-s*-original-hybrid-gain-mse-cuda-fp32 | nDCG (full list) | s1 0.849004, s2 0.847748, s3 0.848554 | 0.848435 | 0.000636 | 0.000367 |
| L7-label-twin-s*-original-hybrid-gain-mse-cuda-fp32 | nDCG@10 | s1 0.744411, s2 0.742836, s3 0.742441 | 0.743229 | 0.001042 | 0.000602 |
| L7-label-twin-s*-original-hybrid-gain-mse-cuda-fp32 | Irrelevant@4 | s1 0.235104, s2 0.234490, s3 0.237358 | 0.235651 | 0.001510 | 0.000872 |
| L7-label-twin-s*-original-hybrid-gain-mse-cuda-fp32 | Exact-P@4 | s1 0.616282, s2 0.615168, s3 0.613532 | 0.614994 | 0.001384 | 0.000799 |

- L4-readme-h400-s* (robustness rows (carve with the recipe's 400-query holdout)): median-dev seed s1 = L4-readme-h400-s1.
- L4-readme-s* (pre-registered L4 comparator (carve, no 400-query holdout)): median-dev seed s2 = L4-readme-s2.
- L5-fused-lambdamart-s*: median-dev seed s2 = L5-fused-lambdamart-s2.
- L5-lambdamart-cosine-s*: median-dev seed s3 = L5-lambdamart-cosine-s3.
- L5-lambdamart-noneg-s*: median-dev seed s3 = L5-lambdamart-noneg-s3.
- L5-lambdamart-s*: median-dev seed s1 = L5-lambdamart-s1.
- L5-train-b-ltr-ce343cba2671764dda2b-s*: median-dev seed s3 = L5-train-b-ltr-ce343cba2671764dda2b-s3.
- L7-distilled-s*-original-hybrid-aug-cuda-fp32: median-dev seed s3 = L7-distilled-s3-original-hybrid-aug-cuda-fp32.
- L7-distilled-s*-original-hybrid-tbcb-cuda-fp32: median-dev seed s2 = L7-distilled-s2-original-hybrid-tbcb-cuda-fp32.
- L7-distilled-s*-original-hybrid-tbcd-cuda-fp32: median-dev seed s2 = L7-distilled-s2-original-hybrid-tbcd-cuda-fp32.
- L7-distilled-s*-original-judged-cuda-fp32: median-dev seed s1 = L7-distilled-s1-original-judged-cuda-fp32.
- L7-label-twin-s*-original-hybrid-aug-cuda-fp32: median-dev seed s3 = L7-label-twin-s3-original-hybrid-aug-cuda-fp32.
- L7-label-twin-s*-original-hybrid-binary-bce-cuda-fp32: median-dev seed s1 = L7-label-twin-s1-original-hybrid-binary-bce-cuda-fp32.
- L7-label-twin-s*-original-hybrid-class-ce-cuda-fp32: median-dev seed s1 = L7-label-twin-s1-original-hybrid-class-ce-cuda-fp32.
- L7-label-twin-s*-original-hybrid-gain-mse-cuda-fp32: median-dev seed s3 = L7-label-twin-s3-original-hybrid-gain-mse-cuda-fp32.

Seed-matched group differences (seed k of one group minus seed k of the other, dev means; both arms' seed noise is in the SE):

| Groups | Metric | Per seed | Mean | Seed SE | Sign-consistent | Claim |
|---|---|---|---|---|---|---|
| L4-readme-h400-s* - L4-readme-s* | nDCG (full list) | s1 -0.00048, s2 -0.00125, s3 -0.00154 | -0.00109 | 0.00032 | True | True |
| L4-readme-h400-s* - L4-readme-s* | nDCG@10 | s1 -0.00108, s2 -0.00247, s3 -0.00200 | -0.00185 | 0.00041 | True | True |
| L4-readme-h400-s* - L4-readme-s* | Irrelevant@4 | s1 +0.00008, s2 +0.00131, s3 +0.00172 | +0.00104 | 0.00049 | True | True |
| L4-readme-h400-s* - L4-readme-s* | Exact-P@4 | s1 -0.00214, s2 +0.00064, s3 -0.00402 | -0.00184 | 0.00135 | False | False |
| L4-readme-s* - L4-readme-h400-s* | nDCG (full list) | s1 +0.00048, s2 +0.00125, s3 +0.00154 | +0.00109 | 0.00032 | True | True |
| L4-readme-s* - L4-readme-h400-s* | nDCG@10 | s1 +0.00108, s2 +0.00247, s3 +0.00200 | +0.00185 | 0.00041 | True | True |
| L4-readme-s* - L4-readme-h400-s* | Irrelevant@4 | s1 -0.00008, s2 -0.00131, s3 -0.00172 | -0.00104 | 0.00049 | True | True |
| L4-readme-s* - L4-readme-h400-s* | Exact-P@4 | s1 +0.00214, s2 -0.00064, s3 +0.00402 | +0.00184 | 0.00135 | False | False |
| L5-fused-lambdamart-s* - L5-lambdamart-cosine-s* | nDCG (full list) | s1 -0.02649, s2 -0.02786, s3 -0.02752 | -0.02729 | 0.00041 | True | True |
| L5-fused-lambdamart-s* - L5-lambdamart-cosine-s* | nDCG@10 | s1 -0.04904, s2 -0.05149, s3 -0.05139 | -0.05064 | 0.00080 | True | True |
| L5-fused-lambdamart-s* - L5-lambdamart-cosine-s* | Irrelevant@4 | s1 +0.05127, s2 +0.05071, s3 +0.05403 | +0.05200 | 0.00103 | True | True |
| L5-fused-lambdamart-s* - L5-lambdamart-cosine-s* | Exact-P@4 | s1 -0.04211, s2 -0.04548, s3 -0.04397 | -0.04385 | 0.00097 | True | True |
| L5-fused-lambdamart-s* - L5-lambdamart-noneg-s* | nDCG (full list) | s1 -0.01045, s2 -0.01057, s3 -0.01103 | -0.01068 | 0.00018 | True | True |
| L5-fused-lambdamart-s* - L5-lambdamart-noneg-s* | nDCG@10 | s1 -0.02171, s2 -0.02358, s3 -0.02418 | -0.02315 | 0.00074 | True | True |
| L5-fused-lambdamart-s* - L5-lambdamart-noneg-s* | Irrelevant@4 | s1 +0.02135, s2 +0.02003, s3 +0.02143 | +0.02093 | 0.00045 | True | True |
| L5-fused-lambdamart-s* - L5-lambdamart-noneg-s* | Exact-P@4 | s1 -0.01429, s2 -0.01869, s3 -0.01597 | -0.01632 | 0.00128 | True | True |
| L5-fused-lambdamart-s* - L5-lambdamart-s* | nDCG (full list) | s1 -0.01519, s2 -0.01587, s3 -0.01544 | -0.01550 | 0.00020 | True | True |
| L5-fused-lambdamart-s* - L5-lambdamart-s* | nDCG@10 | s1 -0.03067, s2 -0.03178, s3 -0.03225 | -0.03157 | 0.00047 | True | True |
| L5-fused-lambdamart-s* - L5-lambdamart-s* | Irrelevant@4 | s1 +0.02838, s2 +0.02845, s3 +0.02889 | +0.02857 | 0.00016 | True | True |
| L5-fused-lambdamart-s* - L5-lambdamart-s* | Exact-P@4 | s1 -0.02660, s2 -0.02965, s3 -0.02774 | -0.02800 | 0.00089 | True | True |
| L5-lambdamart-cosine-s* - L5-fused-lambdamart-s* | nDCG (full list) | s1 +0.02649, s2 +0.02786, s3 +0.02752 | +0.02729 | 0.00041 | True | True |
| L5-lambdamart-cosine-s* - L5-fused-lambdamart-s* | nDCG@10 | s1 +0.04904, s2 +0.05149, s3 +0.05139 | +0.05064 | 0.00080 | True | True |
| L5-lambdamart-cosine-s* - L5-fused-lambdamart-s* | Irrelevant@4 | s1 -0.05127, s2 -0.05071, s3 -0.05403 | -0.05200 | 0.00103 | True | True |
| L5-lambdamart-cosine-s* - L5-fused-lambdamart-s* | Exact-P@4 | s1 +0.04211, s2 +0.04548, s3 +0.04397 | +0.04385 | 0.00097 | True | True |
| L5-lambdamart-cosine-s* - L5-lambdamart-noneg-s* | nDCG (full list) | s1 +0.01604, s2 +0.01729, s3 +0.01649 | +0.01661 | 0.00037 | True | True |
| L5-lambdamart-cosine-s* - L5-lambdamart-noneg-s* | nDCG@10 | s1 +0.02734, s2 +0.02791, s3 +0.02722 | +0.02749 | 0.00021 | True | True |
| L5-lambdamart-cosine-s* - L5-lambdamart-noneg-s* | Irrelevant@4 | s1 -0.02992, s2 -0.03068, s3 -0.03260 | -0.03107 | 0.00080 | True | True |
| L5-lambdamart-cosine-s* - L5-lambdamart-noneg-s* | Exact-P@4 | s1 +0.02782, s2 +0.02678, s3 +0.02801 | +0.02754 | 0.00038 | True | True |
| L5-lambdamart-cosine-s* - L5-lambdamart-s* | nDCG (full list) | s1 +0.01130, s2 +0.01200, s3 +0.01208 | +0.01179 | 0.00025 | True | True |
| L5-lambdamart-cosine-s* - L5-lambdamart-s* | nDCG@10 | s1 +0.01837, s2 +0.01970, s3 +0.01914 | +0.01907 | 0.00039 | True | True |
| L5-lambdamart-cosine-s* - L5-lambdamart-s* | Irrelevant@4 | s1 -0.02289, s2 -0.02226, s3 -0.02513 | -0.02343 | 0.00087 | True | True |
| L5-lambdamart-cosine-s* - L5-lambdamart-s* | Exact-P@4 | s1 +0.01551, s2 +0.01582, s3 +0.01623 | +0.01585 | 0.00021 | True | True |
| L5-lambdamart-noneg-s* - L5-fused-lambdamart-s* | nDCG (full list) | s1 +0.01045, s2 +0.01057, s3 +0.01103 | +0.01068 | 0.00018 | True | True |
| L5-lambdamart-noneg-s* - L5-fused-lambdamart-s* | nDCG@10 | s1 +0.02171, s2 +0.02358, s3 +0.02418 | +0.02315 | 0.00074 | True | True |
| L5-lambdamart-noneg-s* - L5-fused-lambdamart-s* | Irrelevant@4 | s1 -0.02135, s2 -0.02003, s3 -0.02143 | -0.02093 | 0.00045 | True | True |
| L5-lambdamart-noneg-s* - L5-fused-lambdamart-s* | Exact-P@4 | s1 +0.01429, s2 +0.01869, s3 +0.01597 | +0.01632 | 0.00128 | True | True |
| L5-lambdamart-noneg-s* - L5-lambdamart-cosine-s* | nDCG (full list) | s1 -0.01604, s2 -0.01729, s3 -0.01649 | -0.01661 | 0.00037 | True | True |
| L5-lambdamart-noneg-s* - L5-lambdamart-cosine-s* | nDCG@10 | s1 -0.02734, s2 -0.02791, s3 -0.02722 | -0.02749 | 0.00021 | True | True |
| L5-lambdamart-noneg-s* - L5-lambdamart-cosine-s* | Irrelevant@4 | s1 +0.02992, s2 +0.03068, s3 +0.03260 | +0.03107 | 0.00080 | True | True |
| L5-lambdamart-noneg-s* - L5-lambdamart-cosine-s* | Exact-P@4 | s1 -0.02782, s2 -0.02678, s3 -0.02801 | -0.02754 | 0.00038 | True | True |
| L5-lambdamart-noneg-s* - L5-lambdamart-s* | nDCG (full list) | s1 -0.00474, s2 -0.00530, s3 -0.00441 | -0.00482 | 0.00026 | True | True |
| L5-lambdamart-noneg-s* - L5-lambdamart-s* | nDCG@10 | s1 -0.00896, s2 -0.00820, s3 -0.00807 | -0.00841 | 0.00028 | True | True |
| L5-lambdamart-noneg-s* - L5-lambdamart-s* | Irrelevant@4 | s1 +0.00704, s2 +0.00842, s3 +0.00746 | +0.00764 | 0.00041 | True | True |
| L5-lambdamart-noneg-s* - L5-lambdamart-s* | Exact-P@4 | s1 -0.01231, s2 -0.01096, s3 -0.01177 | -0.01168 | 0.00039 | True | True |
| L5-lambdamart-s* - L5-fused-lambdamart-s* | nDCG (full list) | s1 +0.01519, s2 +0.01587, s3 +0.01544 | +0.01550 | 0.00020 | True | True |
| L5-lambdamart-s* - L5-fused-lambdamart-s* | nDCG@10 | s1 +0.03067, s2 +0.03178, s3 +0.03225 | +0.03157 | 0.00047 | True | True |
| L5-lambdamart-s* - L5-fused-lambdamart-s* | Irrelevant@4 | s1 -0.02838, s2 -0.02845, s3 -0.02889 | -0.02857 | 0.00016 | True | True |
| L5-lambdamart-s* - L5-fused-lambdamart-s* | Exact-P@4 | s1 +0.02660, s2 +0.02965, s3 +0.02774 | +0.02800 | 0.00089 | True | True |
| L5-lambdamart-s* - L5-lambdamart-cosine-s* | nDCG (full list) | s1 -0.01130, s2 -0.01200, s3 -0.01208 | -0.01179 | 0.00025 | True | True |
| L5-lambdamart-s* - L5-lambdamart-cosine-s* | nDCG@10 | s1 -0.01837, s2 -0.01970, s3 -0.01914 | -0.01907 | 0.00039 | True | True |
| L5-lambdamart-s* - L5-lambdamart-cosine-s* | Irrelevant@4 | s1 +0.02289, s2 +0.02226, s3 +0.02513 | +0.02343 | 0.00087 | True | True |
| L5-lambdamart-s* - L5-lambdamart-cosine-s* | Exact-P@4 | s1 -0.01551, s2 -0.01582, s3 -0.01623 | -0.01585 | 0.00021 | True | True |
| L5-lambdamart-s* - L5-lambdamart-noneg-s* | nDCG (full list) | s1 +0.00474, s2 +0.00530, s3 +0.00441 | +0.00482 | 0.00026 | True | True |
| L5-lambdamart-s* - L5-lambdamart-noneg-s* | nDCG@10 | s1 +0.00896, s2 +0.00820, s3 +0.00807 | +0.00841 | 0.00028 | True | True |
| L5-lambdamart-s* - L5-lambdamart-noneg-s* | Irrelevant@4 | s1 -0.00704, s2 -0.00842, s3 -0.00746 | -0.00764 | 0.00041 | True | True |
| L5-lambdamart-s* - L5-lambdamart-noneg-s* | Exact-P@4 | s1 +0.01231, s2 +0.01096, s3 +0.01177 | +0.01168 | 0.00039 | True | True |
| L7-distilled-s*-original-hybrid-aug-cuda-fp32 - L7-distilled-s*-original-hybrid-tbcb-cuda-fp32 | nDCG (full list) | s1 -0.00230, s2 -0.00291, s3 -0.00225 | -0.00248 | 0.00021 | True | True |
| L7-distilled-s*-original-hybrid-aug-cuda-fp32 - L7-distilled-s*-original-hybrid-tbcb-cuda-fp32 | nDCG@10 | s1 -0.00431, s2 -0.00526, s3 -0.00311 | -0.00423 | 0.00062 | True | True |
| L7-distilled-s*-original-hybrid-aug-cuda-fp32 - L7-distilled-s*-original-hybrid-tbcb-cuda-fp32 | Irrelevant@4 | s1 -0.00283, s2 +0.00516, s3 -0.00320 | -0.00029 | 0.00273 | False | False |
| L7-distilled-s*-original-hybrid-aug-cuda-fp32 - L7-distilled-s*-original-hybrid-tbcb-cuda-fp32 | Exact-P@4 | s1 -0.00423, s2 -0.00596, s3 -0.00323 | -0.00447 | 0.00080 | True | True |
| L7-distilled-s*-original-hybrid-aug-cuda-fp32 - L7-distilled-s*-original-hybrid-tbcd-cuda-fp32 | nDCG (full list) | s1 -0.00084, s2 -0.00154, s3 -0.00077 | -0.00105 | 0.00025 | True | True |
| L7-distilled-s*-original-hybrid-aug-cuda-fp32 - L7-distilled-s*-original-hybrid-tbcd-cuda-fp32 | nDCG@10 | s1 -0.00138, s2 -0.00219, s3 -0.00087 | -0.00148 | 0.00038 | True | True |
| L7-distilled-s*-original-hybrid-aug-cuda-fp32 - L7-distilled-s*-original-hybrid-tbcd-cuda-fp32 | Irrelevant@4 | s1 -0.00023, s2 +0.00653, s3 -0.00011 | +0.00207 | 0.00223 | False | False |
| L7-distilled-s*-original-hybrid-aug-cuda-fp32 - L7-distilled-s*-original-hybrid-tbcd-cuda-fp32 | Exact-P@4 | s1 -0.00125, s2 -0.00329, s3 -0.00105 | -0.00186 | 0.00072 | True | True |
| L7-distilled-s*-original-hybrid-aug-cuda-fp32 - L7-distilled-s*-original-judged-cuda-fp32 | nDCG (full list) | s1 +0.00119, s2 -0.00094, s3 +0.00115 | +0.00047 | 0.00070 | False | False |
| L7-distilled-s*-original-hybrid-aug-cuda-fp32 - L7-distilled-s*-original-judged-cuda-fp32 | nDCG@10 | s1 +0.00145, s2 -0.00056, s3 +0.00220 | +0.00103 | 0.00082 | False | False |
| L7-distilled-s*-original-hybrid-aug-cuda-fp32 - L7-distilled-s*-original-judged-cuda-fp32 | Irrelevant@4 | s1 -0.01118, s2 -0.00602, s3 -0.00959 | -0.00893 | 0.00153 | True | True |
| L7-distilled-s*-original-hybrid-aug-cuda-fp32 - L7-distilled-s*-original-judged-cuda-fp32 | Exact-P@4 | s1 +0.00324, s2 +0.00130, s3 +0.00419 | +0.00291 | 0.00085 | True | True |
| L7-distilled-s*-original-hybrid-aug-cuda-fp32 - L7-label-twin-s*-original-hybrid-aug-cuda-fp32 | nDCG (full list) | s1 +0.01754, s2 +0.01785, s3 +0.01798 | +0.01779 | 0.00013 | True | True |
| L7-distilled-s*-original-hybrid-aug-cuda-fp32 - L7-label-twin-s*-original-hybrid-aug-cuda-fp32 | nDCG@10 | s1 +0.03189, s2 +0.03224, s3 +0.03443 | +0.03285 | 0.00080 | True | True |
| L7-distilled-s*-original-hybrid-aug-cuda-fp32 - L7-label-twin-s*-original-hybrid-aug-cuda-fp32 | Irrelevant@4 | s1 -0.03520, s2 -0.03569, s3 -0.04249 | -0.03779 | 0.00235 | True | True |
| L7-distilled-s*-original-hybrid-aug-cuda-fp32 - L7-label-twin-s*-original-hybrid-aug-cuda-fp32 | Exact-P@4 | s1 +0.03544, s2 +0.03453, s3 +0.03894 | +0.03631 | 0.00135 | True | True |
| L7-distilled-s*-original-hybrid-aug-cuda-fp32 - L7-label-twin-s*-original-hybrid-binary-bce-cuda-fp32 | nDCG (full list) | s1 +0.01187, s2 +0.01074, s3 +0.01206 | +0.01156 | 0.00041 | True | True |
| L7-distilled-s*-original-hybrid-aug-cuda-fp32 - L7-label-twin-s*-original-hybrid-binary-bce-cuda-fp32 | nDCG@10 | s1 +0.02069, s2 +0.01924, s3 +0.02190 | +0.02061 | 0.00077 | True | True |
| L7-distilled-s*-original-hybrid-aug-cuda-fp32 - L7-label-twin-s*-original-hybrid-binary-bce-cuda-fp32 | Irrelevant@4 | s1 -0.02442, s2 -0.02532, s3 -0.02852 | -0.02608 | 0.00124 | True | True |
| L7-distilled-s*-original-hybrid-aug-cuda-fp32 - L7-label-twin-s*-original-hybrid-binary-bce-cuda-fp32 | Exact-P@4 | s1 +0.02380, s2 +0.02266, s3 +0.02419 | +0.02355 | 0.00046 | True | True |
| L7-distilled-s*-original-hybrid-aug-cuda-fp32 - L7-label-twin-s*-original-hybrid-class-ce-cuda-fp32 | nDCG (full list) | s1 +0.01939, s2 +0.01771, s3 +0.01961 | +0.01890 | 0.00060 | True | True |
| L7-distilled-s*-original-hybrid-aug-cuda-fp32 - L7-label-twin-s*-original-hybrid-class-ce-cuda-fp32 | nDCG@10 | s1 +0.03289, s2 +0.03207, s3 +0.03430 | +0.03308 | 0.00065 | True | True |
| L7-distilled-s*-original-hybrid-aug-cuda-fp32 - L7-label-twin-s*-original-hybrid-class-ce-cuda-fp32 | Irrelevant@4 | s1 -0.03141, s2 -0.03217, s3 -0.03995 | -0.03451 | 0.00273 | True | True |
| L7-distilled-s*-original-hybrid-aug-cuda-fp32 - L7-label-twin-s*-original-hybrid-class-ce-cuda-fp32 | Exact-P@4 | s1 +0.03707, s2 +0.03599, s3 +0.03857 | +0.03721 | 0.00075 | True | True |
| L7-distilled-s*-original-hybrid-aug-cuda-fp32 - L7-label-twin-s*-original-hybrid-gain-mse-cuda-fp32 | nDCG (full list) | s1 +0.01441, s2 +0.01469, s3 +0.01437 | +0.01449 | 0.00010 | True | True |
| L7-distilled-s*-original-hybrid-aug-cuda-fp32 - L7-label-twin-s*-original-hybrid-gain-mse-cuda-fp32 | nDCG@10 | s1 +0.02436, s2 +0.02509, s3 +0.02660 | +0.02535 | 0.00066 | True | True |
| L7-distilled-s*-original-hybrid-aug-cuda-fp32 - L7-label-twin-s*-original-hybrid-gain-mse-cuda-fp32 | Irrelevant@4 | s1 -0.02823, s2 -0.02319, s3 -0.02999 | -0.02714 | 0.00204 | True | True |
| L7-distilled-s*-original-hybrid-aug-cuda-fp32 - L7-label-twin-s*-original-hybrid-gain-mse-cuda-fp32 | Exact-P@4 | s1 +0.02706, s2 +0.02614, s3 +0.02968 | +0.02763 | 0.00106 | True | True |
| L7-distilled-s*-original-hybrid-tbcb-cuda-fp32 - L7-distilled-s*-original-hybrid-aug-cuda-fp32 | nDCG (full list) | s1 +0.00230, s2 +0.00291, s3 +0.00225 | +0.00248 | 0.00021 | True | True |
| L7-distilled-s*-original-hybrid-tbcb-cuda-fp32 - L7-distilled-s*-original-hybrid-aug-cuda-fp32 | nDCG@10 | s1 +0.00431, s2 +0.00526, s3 +0.00311 | +0.00423 | 0.00062 | True | True |
| L7-distilled-s*-original-hybrid-tbcb-cuda-fp32 - L7-distilled-s*-original-hybrid-aug-cuda-fp32 | Irrelevant@4 | s1 +0.00283, s2 -0.00516, s3 +0.00320 | +0.00029 | 0.00273 | False | False |
| L7-distilled-s*-original-hybrid-tbcb-cuda-fp32 - L7-distilled-s*-original-hybrid-aug-cuda-fp32 | Exact-P@4 | s1 +0.00423, s2 +0.00596, s3 +0.00323 | +0.00447 | 0.00080 | True | True |
| L7-distilled-s*-original-hybrid-tbcb-cuda-fp32 - L7-distilled-s*-original-hybrid-tbcd-cuda-fp32 | nDCG (full list) | s1 +0.00146, s2 +0.00137, s3 +0.00147 | +0.00143 | 0.00003 | True | True |
| L7-distilled-s*-original-hybrid-tbcb-cuda-fp32 - L7-distilled-s*-original-hybrid-tbcd-cuda-fp32 | nDCG@10 | s1 +0.00293, s2 +0.00307, s3 +0.00224 | +0.00275 | 0.00026 | True | True |
| L7-distilled-s*-original-hybrid-tbcb-cuda-fp32 - L7-distilled-s*-original-hybrid-tbcd-cuda-fp32 | Irrelevant@4 | s1 +0.00260, s2 +0.00137, s3 +0.00309 | +0.00235 | 0.00051 | True | True |
| L7-distilled-s*-original-hybrid-tbcb-cuda-fp32 - L7-distilled-s*-original-hybrid-tbcd-cuda-fp32 | Exact-P@4 | s1 +0.00298, s2 +0.00267, s3 +0.00218 | +0.00261 | 0.00023 | True | True |
| L7-distilled-s*-original-hybrid-tbcb-cuda-fp32 - L7-distilled-s*-original-judged-cuda-fp32 | nDCG (full list) | s1 +0.00349, s2 +0.00197, s3 +0.00340 | +0.00295 | 0.00049 | True | True |
| L7-distilled-s*-original-hybrid-tbcb-cuda-fp32 - L7-distilled-s*-original-judged-cuda-fp32 | nDCG@10 | s1 +0.00575, s2 +0.00471, s3 +0.00532 | +0.00526 | 0.00030 | True | True |
| L7-distilled-s*-original-hybrid-tbcb-cuda-fp32 - L7-distilled-s*-original-judged-cuda-fp32 | Irrelevant@4 | s1 -0.00836, s2 -0.01118, s3 -0.00639 | -0.00864 | 0.00139 | True | True |
| L7-distilled-s*-original-hybrid-tbcb-cuda-fp32 - L7-distilled-s*-original-judged-cuda-fp32 | Exact-P@4 | s1 +0.00747, s2 +0.00726, s3 +0.00742 | +0.00738 | 0.00006 | True | True |
| L7-distilled-s*-original-hybrid-tbcb-cuda-fp32 - L7-label-twin-s*-original-hybrid-aug-cuda-fp32 | nDCG (full list) | s1 +0.01984, s2 +0.02076, s3 +0.02023 | +0.02027 | 0.00027 | True | True |
| L7-distilled-s*-original-hybrid-tbcb-cuda-fp32 - L7-label-twin-s*-original-hybrid-aug-cuda-fp32 | nDCG@10 | s1 +0.03620, s2 +0.03750, s3 +0.03755 | +0.03708 | 0.00044 | True | True |
| L7-distilled-s*-original-hybrid-tbcb-cuda-fp32 - L7-label-twin-s*-original-hybrid-aug-cuda-fp32 | Irrelevant@4 | s1 -0.03237, s2 -0.04085, s3 -0.03929 | -0.03751 | 0.00261 | True | True |
| L7-distilled-s*-original-hybrid-tbcb-cuda-fp32 - L7-label-twin-s*-original-hybrid-aug-cuda-fp32 | Exact-P@4 | s1 +0.03967, s2 +0.04049, s3 +0.04217 | +0.04078 | 0.00073 | True | True |
| L7-distilled-s*-original-hybrid-tbcb-cuda-fp32 - L7-label-twin-s*-original-hybrid-binary-bce-cuda-fp32 | nDCG (full list) | s1 +0.01417, s2 +0.01365, s3 +0.01430 | +0.01404 | 0.00020 | True | True |
| L7-distilled-s*-original-hybrid-tbcb-cuda-fp32 - L7-label-twin-s*-original-hybrid-binary-bce-cuda-fp32 | nDCG@10 | s1 +0.02500, s2 +0.02451, s3 +0.02501 | +0.02484 | 0.00017 | True | True |
| L7-distilled-s*-original-hybrid-tbcb-cuda-fp32 - L7-label-twin-s*-original-hybrid-binary-bce-cuda-fp32 | Irrelevant@4 | s1 -0.02159, s2 -0.03048, s3 -0.02532 | -0.02580 | 0.00258 | True | True |
| L7-distilled-s*-original-hybrid-tbcb-cuda-fp32 - L7-label-twin-s*-original-hybrid-binary-bce-cuda-fp32 | Exact-P@4 | s1 +0.02803, s2 +0.02862, s3 +0.02742 | +0.02802 | 0.00035 | True | True |
| L7-distilled-s*-original-hybrid-tbcb-cuda-fp32 - L7-label-twin-s*-original-hybrid-class-ce-cuda-fp32 | nDCG (full list) | s1 +0.02169, s2 +0.02062, s3 +0.02185 | +0.02138 | 0.00039 | True | True |
| L7-distilled-s*-original-hybrid-tbcb-cuda-fp32 - L7-label-twin-s*-original-hybrid-class-ce-cuda-fp32 | nDCG@10 | s1 +0.03720, s2 +0.03733, s3 +0.03741 | +0.03731 | 0.00006 | True | True |
| L7-distilled-s*-original-hybrid-tbcb-cuda-fp32 - L7-label-twin-s*-original-hybrid-class-ce-cuda-fp32 | Irrelevant@4 | s1 -0.02858, s2 -0.03733, s3 -0.03675 | -0.03422 | 0.00283 | True | True |
| L7-distilled-s*-original-hybrid-tbcb-cuda-fp32 - L7-label-twin-s*-original-hybrid-class-ce-cuda-fp32 | Exact-P@4 | s1 +0.04130, s2 +0.04195, s3 +0.04180 | +0.04168 | 0.00020 | True | True |
| L7-distilled-s*-original-hybrid-tbcb-cuda-fp32 - L7-label-twin-s*-original-hybrid-gain-mse-cuda-fp32 | nDCG (full list) | s1 +0.01671, s2 +0.01760, s3 +0.01662 | +0.01698 | 0.00031 | True | True |
| L7-distilled-s*-original-hybrid-tbcb-cuda-fp32 - L7-label-twin-s*-original-hybrid-gain-mse-cuda-fp32 | nDCG@10 | s1 +0.02867, s2 +0.03036, s3 +0.02971 | +0.02958 | 0.00049 | True | True |
| L7-distilled-s*-original-hybrid-tbcb-cuda-fp32 - L7-label-twin-s*-original-hybrid-gain-mse-cuda-fp32 | Irrelevant@4 | s1 -0.02540, s2 -0.02835, s3 -0.02679 | -0.02685 | 0.00085 | True | True |
| L7-distilled-s*-original-hybrid-tbcb-cuda-fp32 - L7-label-twin-s*-original-hybrid-gain-mse-cuda-fp32 | Exact-P@4 | s1 +0.03129, s2 +0.03210, s3 +0.03291 | +0.03210 | 0.00047 | True | True |
| L7-distilled-s*-original-hybrid-tbcd-cuda-fp32 - L7-distilled-s*-original-hybrid-aug-cuda-fp32 | nDCG (full list) | s1 +0.00084, s2 +0.00154, s3 +0.00077 | +0.00105 | 0.00025 | True | True |
| L7-distilled-s*-original-hybrid-tbcd-cuda-fp32 - L7-distilled-s*-original-hybrid-aug-cuda-fp32 | nDCG@10 | s1 +0.00138, s2 +0.00219, s3 +0.00087 | +0.00148 | 0.00038 | True | True |
| L7-distilled-s*-original-hybrid-tbcd-cuda-fp32 - L7-distilled-s*-original-hybrid-aug-cuda-fp32 | Irrelevant@4 | s1 +0.00023, s2 -0.00653, s3 +0.00011 | -0.00207 | 0.00223 | False | False |
| L7-distilled-s*-original-hybrid-tbcd-cuda-fp32 - L7-distilled-s*-original-hybrid-aug-cuda-fp32 | Exact-P@4 | s1 +0.00125, s2 +0.00329, s3 +0.00105 | +0.00186 | 0.00072 | True | True |
| L7-distilled-s*-original-hybrid-tbcd-cuda-fp32 - L7-distilled-s*-original-hybrid-tbcb-cuda-fp32 | nDCG (full list) | s1 -0.00146, s2 -0.00137, s3 -0.00147 | -0.00143 | 0.00003 | True | True |
| L7-distilled-s*-original-hybrid-tbcd-cuda-fp32 - L7-distilled-s*-original-hybrid-tbcb-cuda-fp32 | nDCG@10 | s1 -0.00293, s2 -0.00307, s3 -0.00224 | -0.00275 | 0.00026 | True | True |
| L7-distilled-s*-original-hybrid-tbcd-cuda-fp32 - L7-distilled-s*-original-hybrid-tbcb-cuda-fp32 | Irrelevant@4 | s1 -0.00260, s2 -0.00137, s3 -0.00309 | -0.00235 | 0.00051 | True | True |
| L7-distilled-s*-original-hybrid-tbcd-cuda-fp32 - L7-distilled-s*-original-hybrid-tbcb-cuda-fp32 | Exact-P@4 | s1 -0.00298, s2 -0.00267, s3 -0.00218 | -0.00261 | 0.00023 | True | True |
| L7-distilled-s*-original-hybrid-tbcd-cuda-fp32 - L7-distilled-s*-original-judged-cuda-fp32 | nDCG (full list) | s1 +0.00203, s2 +0.00060, s3 +0.00193 | +0.00152 | 0.00046 | True | True |
| L7-distilled-s*-original-hybrid-tbcd-cuda-fp32 - L7-distilled-s*-original-judged-cuda-fp32 | nDCG@10 | s1 +0.00282, s2 +0.00163, s3 +0.00307 | +0.00251 | 0.00044 | True | True |
| L7-distilled-s*-original-hybrid-tbcd-cuda-fp32 - L7-distilled-s*-original-judged-cuda-fp32 | Irrelevant@4 | s1 -0.01096, s2 -0.01255, s3 -0.00948 | -0.01100 | 0.00089 | True | True |
| L7-distilled-s*-original-hybrid-tbcd-cuda-fp32 - L7-distilled-s*-original-judged-cuda-fp32 | Exact-P@4 | s1 +0.00449, s2 +0.00458, s3 +0.00524 | +0.00477 | 0.00024 | True | True |
| L7-distilled-s*-original-hybrid-tbcd-cuda-fp32 - L7-label-twin-s*-original-hybrid-aug-cuda-fp32 | nDCG (full list) | s1 +0.01838, s2 +0.01939, s3 +0.01875 | +0.01884 | 0.00029 | True | True |
| L7-distilled-s*-original-hybrid-tbcd-cuda-fp32 - L7-label-twin-s*-original-hybrid-aug-cuda-fp32 | nDCG@10 | s1 +0.03327, s2 +0.03443, s3 +0.03530 | +0.03433 | 0.00059 | True | True |
| L7-distilled-s*-original-hybrid-tbcd-cuda-fp32 - L7-label-twin-s*-original-hybrid-aug-cuda-fp32 | Irrelevant@4 | s1 -0.03497, s2 -0.04222, s3 -0.04238 | -0.03986 | 0.00244 | True | True |
| L7-distilled-s*-original-hybrid-tbcd-cuda-fp32 - L7-label-twin-s*-original-hybrid-aug-cuda-fp32 | Exact-P@4 | s1 +0.03669, s2 +0.03782, s3 +0.03999 | +0.03817 | 0.00097 | True | True |
| L7-distilled-s*-original-hybrid-tbcd-cuda-fp32 - L7-label-twin-s*-original-hybrid-binary-bce-cuda-fp32 | nDCG (full list) | s1 +0.01271, s2 +0.01228, s3 +0.01283 | +0.01261 | 0.00017 | True | True |
| L7-distilled-s*-original-hybrid-tbcd-cuda-fp32 - L7-label-twin-s*-original-hybrid-binary-bce-cuda-fp32 | nDCG@10 | s1 +0.02207, s2 +0.02143, s3 +0.02277 | +0.02209 | 0.00039 | True | True |
| L7-distilled-s*-original-hybrid-tbcd-cuda-fp32 - L7-label-twin-s*-original-hybrid-binary-bce-cuda-fp32 | Irrelevant@4 | s1 -0.02419, s2 -0.03185, s3 -0.02841 | -0.02815 | 0.00222 | True | True |
| L7-distilled-s*-original-hybrid-tbcd-cuda-fp32 - L7-label-twin-s*-original-hybrid-binary-bce-cuda-fp32 | Exact-P@4 | s1 +0.02505, s2 +0.02595, s3 +0.02524 | +0.02541 | 0.00027 | True | True |
| L7-distilled-s*-original-hybrid-tbcd-cuda-fp32 - L7-label-twin-s*-original-hybrid-class-ce-cuda-fp32 | nDCG (full list) | s1 +0.02023, s2 +0.01925, s3 +0.02038 | +0.01995 | 0.00036 | True | True |
| L7-distilled-s*-original-hybrid-tbcd-cuda-fp32 - L7-label-twin-s*-original-hybrid-class-ce-cuda-fp32 | nDCG@10 | s1 +0.03426, s2 +0.03425, s3 +0.03517 | +0.03456 | 0.00030 | True | True |
| L7-distilled-s*-original-hybrid-tbcd-cuda-fp32 - L7-label-twin-s*-original-hybrid-class-ce-cuda-fp32 | Irrelevant@4 | s1 -0.03118, s2 -0.03870, s3 -0.03984 | -0.03657 | 0.00272 | True | True |
| L7-distilled-s*-original-hybrid-tbcd-cuda-fp32 - L7-label-twin-s*-original-hybrid-class-ce-cuda-fp32 | Exact-P@4 | s1 +0.03832, s2 +0.03928, s3 +0.03962 | +0.03907 | 0.00039 | True | True |
| L7-distilled-s*-original-hybrid-tbcd-cuda-fp32 - L7-label-twin-s*-original-hybrid-gain-mse-cuda-fp32 | nDCG (full list) | s1 +0.01525, s2 +0.01623, s3 +0.01515 | +0.01554 | 0.00034 | True | True |
| L7-distilled-s*-original-hybrid-tbcd-cuda-fp32 - L7-label-twin-s*-original-hybrid-gain-mse-cuda-fp32 | nDCG@10 | s1 +0.02574, s2 +0.02728, s3 +0.02747 | +0.02683 | 0.00055 | True | True |
| L7-distilled-s*-original-hybrid-tbcd-cuda-fp32 - L7-label-twin-s*-original-hybrid-gain-mse-cuda-fp32 | Irrelevant@4 | s1 -0.02800, s2 -0.02972, s3 -0.02988 | -0.02920 | 0.00060 | True | True |
| L7-distilled-s*-original-hybrid-tbcd-cuda-fp32 - L7-label-twin-s*-original-hybrid-gain-mse-cuda-fp32 | Exact-P@4 | s1 +0.02831, s2 +0.02943, s3 +0.03073 | +0.02949 | 0.00070 | True | True |
| L7-distilled-s*-original-judged-cuda-fp32 - L7-distilled-s*-original-hybrid-aug-cuda-fp32 | nDCG (full list) | s1 -0.00119, s2 +0.00094, s3 -0.00115 | -0.00047 | 0.00070 | False | False |
| L7-distilled-s*-original-judged-cuda-fp32 - L7-distilled-s*-original-hybrid-aug-cuda-fp32 | nDCG@10 | s1 -0.00145, s2 +0.00056, s3 -0.00220 | -0.00103 | 0.00082 | False | False |
| L7-distilled-s*-original-judged-cuda-fp32 - L7-distilled-s*-original-hybrid-aug-cuda-fp32 | Irrelevant@4 | s1 +0.01118, s2 +0.00602, s3 +0.00959 | +0.00893 | 0.00153 | True | True |
| L7-distilled-s*-original-judged-cuda-fp32 - L7-distilled-s*-original-hybrid-aug-cuda-fp32 | Exact-P@4 | s1 -0.00324, s2 -0.00130, s3 -0.00419 | -0.00291 | 0.00085 | True | True |
| L7-distilled-s*-original-judged-cuda-fp32 - L7-distilled-s*-original-hybrid-tbcb-cuda-fp32 | nDCG (full list) | s1 -0.00349, s2 -0.00197, s3 -0.00340 | -0.00295 | 0.00049 | True | True |
| L7-distilled-s*-original-judged-cuda-fp32 - L7-distilled-s*-original-hybrid-tbcb-cuda-fp32 | nDCG@10 | s1 -0.00575, s2 -0.00471, s3 -0.00532 | -0.00526 | 0.00030 | True | True |
| L7-distilled-s*-original-judged-cuda-fp32 - L7-distilled-s*-original-hybrid-tbcb-cuda-fp32 | Irrelevant@4 | s1 +0.00836, s2 +0.01118, s3 +0.00639 | +0.00864 | 0.00139 | True | True |
| L7-distilled-s*-original-judged-cuda-fp32 - L7-distilled-s*-original-hybrid-tbcb-cuda-fp32 | Exact-P@4 | s1 -0.00747, s2 -0.00726, s3 -0.00742 | -0.00738 | 0.00006 | True | True |
| L7-distilled-s*-original-judged-cuda-fp32 - L7-distilled-s*-original-hybrid-tbcd-cuda-fp32 | nDCG (full list) | s1 -0.00203, s2 -0.00060, s3 -0.00193 | -0.00152 | 0.00046 | True | True |
| L7-distilled-s*-original-judged-cuda-fp32 - L7-distilled-s*-original-hybrid-tbcd-cuda-fp32 | nDCG@10 | s1 -0.00282, s2 -0.00163, s3 -0.00307 | -0.00251 | 0.00044 | True | True |
| L7-distilled-s*-original-judged-cuda-fp32 - L7-distilled-s*-original-hybrid-tbcd-cuda-fp32 | Irrelevant@4 | s1 +0.01096, s2 +0.01255, s3 +0.00948 | +0.01100 | 0.00089 | True | True |
| L7-distilled-s*-original-judged-cuda-fp32 - L7-distilled-s*-original-hybrid-tbcd-cuda-fp32 | Exact-P@4 | s1 -0.00449, s2 -0.00458, s3 -0.00524 | -0.00477 | 0.00024 | True | True |
| L7-distilled-s*-original-judged-cuda-fp32 - L7-label-twin-s*-original-hybrid-aug-cuda-fp32 | nDCG (full list) | s1 +0.01635, s2 +0.01878, s3 +0.01683 | +0.01732 | 0.00074 | True | True |
| L7-distilled-s*-original-judged-cuda-fp32 - L7-label-twin-s*-original-hybrid-aug-cuda-fp32 | nDCG@10 | s1 +0.03045, s2 +0.03279, s3 +0.03223 | +0.03182 | 0.00071 | True | True |
| L7-distilled-s*-original-judged-cuda-fp32 - L7-label-twin-s*-original-hybrid-aug-cuda-fp32 | Irrelevant@4 | s1 -0.02401, s2 -0.02967, s3 -0.03290 | -0.02886 | 0.00260 | True | True |
| L7-distilled-s*-original-judged-cuda-fp32 - L7-label-twin-s*-original-hybrid-aug-cuda-fp32 | Exact-P@4 | s1 +0.03221, s2 +0.03324, s3 +0.03475 | +0.03340 | 0.00074 | True | True |
| L7-distilled-s*-original-judged-cuda-fp32 - L7-label-twin-s*-original-hybrid-binary-bce-cuda-fp32 | nDCG (full list) | s1 +0.01068, s2 +0.01167, s3 +0.01090 | +0.01109 | 0.00030 | True | True |
| L7-distilled-s*-original-judged-cuda-fp32 - L7-label-twin-s*-original-hybrid-binary-bce-cuda-fp32 | nDCG@10 | s1 +0.01925, s2 +0.01980, s3 +0.01970 | +0.01958 | 0.00017 | True | True |
| L7-distilled-s*-original-judged-cuda-fp32 - L7-label-twin-s*-original-hybrid-binary-bce-cuda-fp32 | Irrelevant@4 | s1 -0.01323, s2 -0.01930, s3 -0.01893 | -0.01715 | 0.00196 | True | True |
| L7-distilled-s*-original-judged-cuda-fp32 - L7-label-twin-s*-original-hybrid-binary-bce-cuda-fp32 | Exact-P@4 | s1 +0.02056, s2 +0.02136, s3 +0.02000 | +0.02064 | 0.00040 | True | True |
| L7-distilled-s*-original-judged-cuda-fp32 - L7-label-twin-s*-original-hybrid-class-ce-cuda-fp32 | nDCG (full list) | s1 +0.01820, s2 +0.01864, s3 +0.01845 | +0.01843 | 0.00013 | True | True |
| L7-distilled-s*-original-judged-cuda-fp32 - L7-label-twin-s*-original-hybrid-class-ce-cuda-fp32 | nDCG@10 | s1 +0.03144, s2 +0.03262, s3 +0.03210 | +0.03205 | 0.00034 | True | True |
| L7-distilled-s*-original-judged-cuda-fp32 - L7-label-twin-s*-original-hybrid-class-ce-cuda-fp32 | Irrelevant@4 | s1 -0.02022, s2 -0.02614, s3 -0.03036 | -0.02558 | 0.00294 | True | True |
| L7-distilled-s*-original-judged-cuda-fp32 - L7-label-twin-s*-original-hybrid-class-ce-cuda-fp32 | Exact-P@4 | s1 +0.03383, s2 +0.03469, s3 +0.03438 | +0.03430 | 0.00025 | True | True |
| L7-distilled-s*-original-judged-cuda-fp32 - L7-label-twin-s*-original-hybrid-gain-mse-cuda-fp32 | nDCG (full list) | s1 +0.01322, s2 +0.01562, s3 +0.01322 | +0.01402 | 0.00080 | True | True |
| L7-distilled-s*-original-judged-cuda-fp32 - L7-label-twin-s*-original-hybrid-gain-mse-cuda-fp32 | nDCG@10 | s1 +0.02292, s2 +0.02565, s3 +0.02439 | +0.02432 | 0.00079 | True | True |
| L7-distilled-s*-original-judged-cuda-fp32 - L7-label-twin-s*-original-hybrid-gain-mse-cuda-fp32 | Irrelevant@4 | s1 -0.01704, s2 -0.01717, s3 -0.02040 | -0.01820 | 0.00110 | True | True |
| L7-distilled-s*-original-judged-cuda-fp32 - L7-label-twin-s*-original-hybrid-gain-mse-cuda-fp32 | Exact-P@4 | s1 +0.02383, s2 +0.02484, s3 +0.02549 | +0.02472 | 0.00048 | True | True |
| L7-label-twin-s*-original-hybrid-aug-cuda-fp32 - L7-distilled-s*-original-hybrid-aug-cuda-fp32 | nDCG (full list) | s1 -0.01754, s2 -0.01785, s3 -0.01798 | -0.01779 | 0.00013 | True | True |
| L7-label-twin-s*-original-hybrid-aug-cuda-fp32 - L7-distilled-s*-original-hybrid-aug-cuda-fp32 | nDCG@10 | s1 -0.03189, s2 -0.03224, s3 -0.03443 | -0.03285 | 0.00080 | True | True |
| L7-label-twin-s*-original-hybrid-aug-cuda-fp32 - L7-distilled-s*-original-hybrid-aug-cuda-fp32 | Irrelevant@4 | s1 +0.03520, s2 +0.03569, s3 +0.04249 | +0.03779 | 0.00235 | True | True |
| L7-label-twin-s*-original-hybrid-aug-cuda-fp32 - L7-distilled-s*-original-hybrid-aug-cuda-fp32 | Exact-P@4 | s1 -0.03544, s2 -0.03453, s3 -0.03894 | -0.03631 | 0.00135 | True | True |
| L7-label-twin-s*-original-hybrid-aug-cuda-fp32 - L7-distilled-s*-original-hybrid-tbcb-cuda-fp32 | nDCG (full list) | s1 -0.01984, s2 -0.02076, s3 -0.02023 | -0.02027 | 0.00027 | True | True |
| L7-label-twin-s*-original-hybrid-aug-cuda-fp32 - L7-distilled-s*-original-hybrid-tbcb-cuda-fp32 | nDCG@10 | s1 -0.03620, s2 -0.03750, s3 -0.03755 | -0.03708 | 0.00044 | True | True |
| L7-label-twin-s*-original-hybrid-aug-cuda-fp32 - L7-distilled-s*-original-hybrid-tbcb-cuda-fp32 | Irrelevant@4 | s1 +0.03237, s2 +0.04085, s3 +0.03929 | +0.03751 | 0.00261 | True | True |
| L7-label-twin-s*-original-hybrid-aug-cuda-fp32 - L7-distilled-s*-original-hybrid-tbcb-cuda-fp32 | Exact-P@4 | s1 -0.03967, s2 -0.04049, s3 -0.04217 | -0.04078 | 0.00073 | True | True |
| L7-label-twin-s*-original-hybrid-aug-cuda-fp32 - L7-distilled-s*-original-hybrid-tbcd-cuda-fp32 | nDCG (full list) | s1 -0.01838, s2 -0.01939, s3 -0.01875 | -0.01884 | 0.00029 | True | True |
| L7-label-twin-s*-original-hybrid-aug-cuda-fp32 - L7-distilled-s*-original-hybrid-tbcd-cuda-fp32 | nDCG@10 | s1 -0.03327, s2 -0.03443, s3 -0.03530 | -0.03433 | 0.00059 | True | True |
| L7-label-twin-s*-original-hybrid-aug-cuda-fp32 - L7-distilled-s*-original-hybrid-tbcd-cuda-fp32 | Irrelevant@4 | s1 +0.03497, s2 +0.04222, s3 +0.04238 | +0.03986 | 0.00244 | True | True |
| L7-label-twin-s*-original-hybrid-aug-cuda-fp32 - L7-distilled-s*-original-hybrid-tbcd-cuda-fp32 | Exact-P@4 | s1 -0.03669, s2 -0.03782, s3 -0.03999 | -0.03817 | 0.00097 | True | True |
| L7-label-twin-s*-original-hybrid-aug-cuda-fp32 - L7-distilled-s*-original-judged-cuda-fp32 | nDCG (full list) | s1 -0.01635, s2 -0.01878, s3 -0.01683 | -0.01732 | 0.00074 | True | True |
| L7-label-twin-s*-original-hybrid-aug-cuda-fp32 - L7-distilled-s*-original-judged-cuda-fp32 | nDCG@10 | s1 -0.03045, s2 -0.03279, s3 -0.03223 | -0.03182 | 0.00071 | True | True |
| L7-label-twin-s*-original-hybrid-aug-cuda-fp32 - L7-distilled-s*-original-judged-cuda-fp32 | Irrelevant@4 | s1 +0.02401, s2 +0.02967, s3 +0.03290 | +0.02886 | 0.00260 | True | True |
| L7-label-twin-s*-original-hybrid-aug-cuda-fp32 - L7-distilled-s*-original-judged-cuda-fp32 | Exact-P@4 | s1 -0.03221, s2 -0.03324, s3 -0.03475 | -0.03340 | 0.00074 | True | True |
| L7-label-twin-s*-original-hybrid-aug-cuda-fp32 - L7-label-twin-s*-original-hybrid-binary-bce-cuda-fp32 | nDCG (full list) | s1 -0.00567, s2 -0.00711, s3 -0.00592 | -0.00623 | 0.00044 | True | True |
| L7-label-twin-s*-original-hybrid-aug-cuda-fp32 - L7-label-twin-s*-original-hybrid-binary-bce-cuda-fp32 | nDCG@10 | s1 -0.01120, s2 -0.01299, s3 -0.01253 | -0.01224 | 0.00054 | True | True |
| L7-label-twin-s*-original-hybrid-aug-cuda-fp32 - L7-label-twin-s*-original-hybrid-binary-bce-cuda-fp32 | Irrelevant@4 | s1 +0.01078, s2 +0.01037, s3 +0.01397 | +0.01171 | 0.00114 | True | True |
| L7-label-twin-s*-original-hybrid-aug-cuda-fp32 - L7-label-twin-s*-original-hybrid-binary-bce-cuda-fp32 | Exact-P@4 | s1 -0.01164, s2 -0.01187, s3 -0.01475 | -0.01276 | 0.00100 | True | True |
| L7-label-twin-s*-original-hybrid-aug-cuda-fp32 - L7-label-twin-s*-original-hybrid-class-ce-cuda-fp32 | nDCG (full list) | s1 +0.00185, s2 -0.00014, s3 +0.00162 | +0.00111 | 0.00063 | False | False |
| L7-label-twin-s*-original-hybrid-aug-cuda-fp32 - L7-label-twin-s*-original-hybrid-class-ce-cuda-fp32 | nDCG@10 | s1 +0.00100, s2 -0.00017, s3 -0.00013 | +0.00023 | 0.00038 | False | False |
| L7-label-twin-s*-original-hybrid-aug-cuda-fp32 - L7-label-twin-s*-original-hybrid-class-ce-cuda-fp32 | Irrelevant@4 | s1 +0.00379, s2 +0.00352, s3 +0.00254 | +0.00329 | 0.00038 | True | True |
| L7-label-twin-s*-original-hybrid-aug-cuda-fp32 - L7-label-twin-s*-original-hybrid-class-ce-cuda-fp32 | Exact-P@4 | s1 +0.00162, s2 +0.00146, s3 -0.00037 | +0.00090 | 0.00064 | False | False |
| L7-label-twin-s*-original-hybrid-aug-cuda-fp32 - L7-label-twin-s*-original-hybrid-gain-mse-cuda-fp32 | nDCG (full list) | s1 -0.00313, s2 -0.00316, s3 -0.00361 | -0.00330 | 0.00015 | True | True |
| L7-label-twin-s*-original-hybrid-aug-cuda-fp32 - L7-label-twin-s*-original-hybrid-gain-mse-cuda-fp32 | nDCG@10 | s1 -0.00753, s2 -0.00715, s3 -0.00784 | -0.00750 | 0.00020 | True | True |
| L7-label-twin-s*-original-hybrid-aug-cuda-fp32 - L7-label-twin-s*-original-hybrid-gain-mse-cuda-fp32 | Irrelevant@4 | s1 +0.00697, s2 +0.01250, s3 +0.01250 | +0.01066 | 0.00184 | True | True |
| L7-label-twin-s*-original-hybrid-aug-cuda-fp32 - L7-label-twin-s*-original-hybrid-gain-mse-cuda-fp32 | Exact-P@4 | s1 -0.00838, s2 -0.00839, s3 -0.00926 | -0.00868 | 0.00029 | True | True |
| L7-label-twin-s*-original-hybrid-binary-bce-cuda-fp32 - L7-distilled-s*-original-hybrid-aug-cuda-fp32 | nDCG (full list) | s1 -0.01187, s2 -0.01074, s3 -0.01206 | -0.01156 | 0.00041 | True | True |
| L7-label-twin-s*-original-hybrid-binary-bce-cuda-fp32 - L7-distilled-s*-original-hybrid-aug-cuda-fp32 | nDCG@10 | s1 -0.02069, s2 -0.01924, s3 -0.02190 | -0.02061 | 0.00077 | True | True |
| L7-label-twin-s*-original-hybrid-binary-bce-cuda-fp32 - L7-distilled-s*-original-hybrid-aug-cuda-fp32 | Irrelevant@4 | s1 +0.02442, s2 +0.02532, s3 +0.02852 | +0.02608 | 0.00124 | True | True |
| L7-label-twin-s*-original-hybrid-binary-bce-cuda-fp32 - L7-distilled-s*-original-hybrid-aug-cuda-fp32 | Exact-P@4 | s1 -0.02380, s2 -0.02266, s3 -0.02419 | -0.02355 | 0.00046 | True | True |
| L7-label-twin-s*-original-hybrid-binary-bce-cuda-fp32 - L7-distilled-s*-original-hybrid-tbcb-cuda-fp32 | nDCG (full list) | s1 -0.01417, s2 -0.01365, s3 -0.01430 | -0.01404 | 0.00020 | True | True |
| L7-label-twin-s*-original-hybrid-binary-bce-cuda-fp32 - L7-distilled-s*-original-hybrid-tbcb-cuda-fp32 | nDCG@10 | s1 -0.02500, s2 -0.02451, s3 -0.02501 | -0.02484 | 0.00017 | True | True |
| L7-label-twin-s*-original-hybrid-binary-bce-cuda-fp32 - L7-distilled-s*-original-hybrid-tbcb-cuda-fp32 | Irrelevant@4 | s1 +0.02159, s2 +0.03048, s3 +0.02532 | +0.02580 | 0.00258 | True | True |
| L7-label-twin-s*-original-hybrid-binary-bce-cuda-fp32 - L7-distilled-s*-original-hybrid-tbcb-cuda-fp32 | Exact-P@4 | s1 -0.02803, s2 -0.02862, s3 -0.02742 | -0.02802 | 0.00035 | True | True |
| L7-label-twin-s*-original-hybrid-binary-bce-cuda-fp32 - L7-distilled-s*-original-hybrid-tbcd-cuda-fp32 | nDCG (full list) | s1 -0.01271, s2 -0.01228, s3 -0.01283 | -0.01261 | 0.00017 | True | True |
| L7-label-twin-s*-original-hybrid-binary-bce-cuda-fp32 - L7-distilled-s*-original-hybrid-tbcd-cuda-fp32 | nDCG@10 | s1 -0.02207, s2 -0.02143, s3 -0.02277 | -0.02209 | 0.00039 | True | True |
| L7-label-twin-s*-original-hybrid-binary-bce-cuda-fp32 - L7-distilled-s*-original-hybrid-tbcd-cuda-fp32 | Irrelevant@4 | s1 +0.02419, s2 +0.03185, s3 +0.02841 | +0.02815 | 0.00222 | True | True |
| L7-label-twin-s*-original-hybrid-binary-bce-cuda-fp32 - L7-distilled-s*-original-hybrid-tbcd-cuda-fp32 | Exact-P@4 | s1 -0.02505, s2 -0.02595, s3 -0.02524 | -0.02541 | 0.00027 | True | True |
| L7-label-twin-s*-original-hybrid-binary-bce-cuda-fp32 - L7-distilled-s*-original-judged-cuda-fp32 | nDCG (full list) | s1 -0.01068, s2 -0.01167, s3 -0.01090 | -0.01109 | 0.00030 | True | True |
| L7-label-twin-s*-original-hybrid-binary-bce-cuda-fp32 - L7-distilled-s*-original-judged-cuda-fp32 | nDCG@10 | s1 -0.01925, s2 -0.01980, s3 -0.01970 | -0.01958 | 0.00017 | True | True |
| L7-label-twin-s*-original-hybrid-binary-bce-cuda-fp32 - L7-distilled-s*-original-judged-cuda-fp32 | Irrelevant@4 | s1 +0.01323, s2 +0.01930, s3 +0.01893 | +0.01715 | 0.00196 | True | True |
| L7-label-twin-s*-original-hybrid-binary-bce-cuda-fp32 - L7-distilled-s*-original-judged-cuda-fp32 | Exact-P@4 | s1 -0.02056, s2 -0.02136, s3 -0.02000 | -0.02064 | 0.00040 | True | True |
| L7-label-twin-s*-original-hybrid-binary-bce-cuda-fp32 - L7-label-twin-s*-original-hybrid-aug-cuda-fp32 | nDCG (full list) | s1 +0.00567, s2 +0.00711, s3 +0.00592 | +0.00623 | 0.00044 | True | True |
| L7-label-twin-s*-original-hybrid-binary-bce-cuda-fp32 - L7-label-twin-s*-original-hybrid-aug-cuda-fp32 | nDCG@10 | s1 +0.01120, s2 +0.01299, s3 +0.01253 | +0.01224 | 0.00054 | True | True |
| L7-label-twin-s*-original-hybrid-binary-bce-cuda-fp32 - L7-label-twin-s*-original-hybrid-aug-cuda-fp32 | Irrelevant@4 | s1 -0.01078, s2 -0.01037, s3 -0.01397 | -0.01171 | 0.00114 | True | True |
| L7-label-twin-s*-original-hybrid-binary-bce-cuda-fp32 - L7-label-twin-s*-original-hybrid-aug-cuda-fp32 | Exact-P@4 | s1 +0.01164, s2 +0.01187, s3 +0.01475 | +0.01276 | 0.00100 | True | True |
| L7-label-twin-s*-original-hybrid-binary-bce-cuda-fp32 - L7-label-twin-s*-original-hybrid-class-ce-cuda-fp32 | nDCG (full list) | s1 +0.00752, s2 +0.00697, s3 +0.00755 | +0.00734 | 0.00019 | True | True |
| L7-label-twin-s*-original-hybrid-binary-bce-cuda-fp32 - L7-label-twin-s*-original-hybrid-class-ce-cuda-fp32 | nDCG@10 | s1 +0.01220, s2 +0.01282, s3 +0.01240 | +0.01247 | 0.00018 | True | True |
| L7-label-twin-s*-original-hybrid-binary-bce-cuda-fp32 - L7-label-twin-s*-original-hybrid-class-ce-cuda-fp32 | Irrelevant@4 | s1 -0.00699, s2 -0.00685, s3 -0.01143 | -0.00842 | 0.00150 | True | True |
| L7-label-twin-s*-original-hybrid-binary-bce-cuda-fp32 - L7-label-twin-s*-original-hybrid-class-ce-cuda-fp32 | Exact-P@4 | s1 +0.01327, s2 +0.01333, s3 +0.01438 | +0.01366 | 0.00036 | True | True |
| L7-label-twin-s*-original-hybrid-binary-bce-cuda-fp32 - L7-label-twin-s*-original-hybrid-gain-mse-cuda-fp32 | nDCG (full list) | s1 +0.00254, s2 +0.00395, s3 +0.00232 | +0.00294 | 0.00051 | True | True |
| L7-label-twin-s*-original-hybrid-binary-bce-cuda-fp32 - L7-label-twin-s*-original-hybrid-gain-mse-cuda-fp32 | nDCG@10 | s1 +0.00367, s2 +0.00585, s3 +0.00470 | +0.00474 | 0.00063 | True | True |
| L7-label-twin-s*-original-hybrid-binary-bce-cuda-fp32 - L7-label-twin-s*-original-hybrid-gain-mse-cuda-fp32 | Irrelevant@4 | s1 -0.00381, s2 +0.00213, s3 -0.00147 | -0.00105 | 0.00173 | False | False |
| L7-label-twin-s*-original-hybrid-binary-bce-cuda-fp32 - L7-label-twin-s*-original-hybrid-gain-mse-cuda-fp32 | Exact-P@4 | s1 +0.00326, s2 +0.00348, s3 +0.00549 | +0.00408 | 0.00071 | True | True |
| L7-label-twin-s*-original-hybrid-class-ce-cuda-fp32 - L7-distilled-s*-original-hybrid-aug-cuda-fp32 | nDCG (full list) | s1 -0.01939, s2 -0.01771, s3 -0.01961 | -0.01890 | 0.00060 | True | True |
| L7-label-twin-s*-original-hybrid-class-ce-cuda-fp32 - L7-distilled-s*-original-hybrid-aug-cuda-fp32 | nDCG@10 | s1 -0.03289, s2 -0.03207, s3 -0.03430 | -0.03308 | 0.00065 | True | True |
| L7-label-twin-s*-original-hybrid-class-ce-cuda-fp32 - L7-distilled-s*-original-hybrid-aug-cuda-fp32 | Irrelevant@4 | s1 +0.03141, s2 +0.03217, s3 +0.03995 | +0.03451 | 0.00273 | True | True |
| L7-label-twin-s*-original-hybrid-class-ce-cuda-fp32 - L7-distilled-s*-original-hybrid-aug-cuda-fp32 | Exact-P@4 | s1 -0.03707, s2 -0.03599, s3 -0.03857 | -0.03721 | 0.00075 | True | True |
| L7-label-twin-s*-original-hybrid-class-ce-cuda-fp32 - L7-distilled-s*-original-hybrid-tbcb-cuda-fp32 | nDCG (full list) | s1 -0.02169, s2 -0.02062, s3 -0.02185 | -0.02138 | 0.00039 | True | True |
| L7-label-twin-s*-original-hybrid-class-ce-cuda-fp32 - L7-distilled-s*-original-hybrid-tbcb-cuda-fp32 | nDCG@10 | s1 -0.03720, s2 -0.03733, s3 -0.03741 | -0.03731 | 0.00006 | True | True |
| L7-label-twin-s*-original-hybrid-class-ce-cuda-fp32 - L7-distilled-s*-original-hybrid-tbcb-cuda-fp32 | Irrelevant@4 | s1 +0.02858, s2 +0.03733, s3 +0.03675 | +0.03422 | 0.00283 | True | True |
| L7-label-twin-s*-original-hybrid-class-ce-cuda-fp32 - L7-distilled-s*-original-hybrid-tbcb-cuda-fp32 | Exact-P@4 | s1 -0.04130, s2 -0.04195, s3 -0.04180 | -0.04168 | 0.00020 | True | True |
| L7-label-twin-s*-original-hybrid-class-ce-cuda-fp32 - L7-distilled-s*-original-hybrid-tbcd-cuda-fp32 | nDCG (full list) | s1 -0.02023, s2 -0.01925, s3 -0.02038 | -0.01995 | 0.00036 | True | True |
| L7-label-twin-s*-original-hybrid-class-ce-cuda-fp32 - L7-distilled-s*-original-hybrid-tbcd-cuda-fp32 | nDCG@10 | s1 -0.03426, s2 -0.03425, s3 -0.03517 | -0.03456 | 0.00030 | True | True |
| L7-label-twin-s*-original-hybrid-class-ce-cuda-fp32 - L7-distilled-s*-original-hybrid-tbcd-cuda-fp32 | Irrelevant@4 | s1 +0.03118, s2 +0.03870, s3 +0.03984 | +0.03657 | 0.00272 | True | True |
| L7-label-twin-s*-original-hybrid-class-ce-cuda-fp32 - L7-distilled-s*-original-hybrid-tbcd-cuda-fp32 | Exact-P@4 | s1 -0.03832, s2 -0.03928, s3 -0.03962 | -0.03907 | 0.00039 | True | True |
| L7-label-twin-s*-original-hybrid-class-ce-cuda-fp32 - L7-distilled-s*-original-judged-cuda-fp32 | nDCG (full list) | s1 -0.01820, s2 -0.01864, s3 -0.01845 | -0.01843 | 0.00013 | True | True |
| L7-label-twin-s*-original-hybrid-class-ce-cuda-fp32 - L7-distilled-s*-original-judged-cuda-fp32 | nDCG@10 | s1 -0.03144, s2 -0.03262, s3 -0.03210 | -0.03205 | 0.00034 | True | True |
| L7-label-twin-s*-original-hybrid-class-ce-cuda-fp32 - L7-distilled-s*-original-judged-cuda-fp32 | Irrelevant@4 | s1 +0.02022, s2 +0.02614, s3 +0.03036 | +0.02558 | 0.00294 | True | True |
| L7-label-twin-s*-original-hybrid-class-ce-cuda-fp32 - L7-distilled-s*-original-judged-cuda-fp32 | Exact-P@4 | s1 -0.03383, s2 -0.03469, s3 -0.03438 | -0.03430 | 0.00025 | True | True |
| L7-label-twin-s*-original-hybrid-class-ce-cuda-fp32 - L7-label-twin-s*-original-hybrid-aug-cuda-fp32 | nDCG (full list) | s1 -0.00185, s2 +0.00014, s3 -0.00162 | -0.00111 | 0.00063 | False | False |
| L7-label-twin-s*-original-hybrid-class-ce-cuda-fp32 - L7-label-twin-s*-original-hybrid-aug-cuda-fp32 | nDCG@10 | s1 -0.00100, s2 +0.00017, s3 +0.00013 | -0.00023 | 0.00038 | False | False |
| L7-label-twin-s*-original-hybrid-class-ce-cuda-fp32 - L7-label-twin-s*-original-hybrid-aug-cuda-fp32 | Irrelevant@4 | s1 -0.00379, s2 -0.00352, s3 -0.00254 | -0.00329 | 0.00038 | True | True |
| L7-label-twin-s*-original-hybrid-class-ce-cuda-fp32 - L7-label-twin-s*-original-hybrid-aug-cuda-fp32 | Exact-P@4 | s1 -0.00162, s2 -0.00146, s3 +0.00037 | -0.00090 | 0.00064 | False | False |
| L7-label-twin-s*-original-hybrid-class-ce-cuda-fp32 - L7-label-twin-s*-original-hybrid-binary-bce-cuda-fp32 | nDCG (full list) | s1 -0.00752, s2 -0.00697, s3 -0.00755 | -0.00734 | 0.00019 | True | True |
| L7-label-twin-s*-original-hybrid-class-ce-cuda-fp32 - L7-label-twin-s*-original-hybrid-binary-bce-cuda-fp32 | nDCG@10 | s1 -0.01220, s2 -0.01282, s3 -0.01240 | -0.01247 | 0.00018 | True | True |
| L7-label-twin-s*-original-hybrid-class-ce-cuda-fp32 - L7-label-twin-s*-original-hybrid-binary-bce-cuda-fp32 | Irrelevant@4 | s1 +0.00699, s2 +0.00685, s3 +0.01143 | +0.00842 | 0.00150 | True | True |
| L7-label-twin-s*-original-hybrid-class-ce-cuda-fp32 - L7-label-twin-s*-original-hybrid-binary-bce-cuda-fp32 | Exact-P@4 | s1 -0.01327, s2 -0.01333, s3 -0.01438 | -0.01366 | 0.00036 | True | True |
| L7-label-twin-s*-original-hybrid-class-ce-cuda-fp32 - L7-label-twin-s*-original-hybrid-gain-mse-cuda-fp32 | nDCG (full list) | s1 -0.00498, s2 -0.00302, s3 -0.00523 | -0.00441 | 0.00070 | True | True |
| L7-label-twin-s*-original-hybrid-class-ce-cuda-fp32 - L7-label-twin-s*-original-hybrid-gain-mse-cuda-fp32 | nDCG@10 | s1 -0.00852, s2 -0.00697, s3 -0.00770 | -0.00773 | 0.00045 | True | True |
| L7-label-twin-s*-original-hybrid-class-ce-cuda-fp32 - L7-label-twin-s*-original-hybrid-gain-mse-cuda-fp32 | Irrelevant@4 | s1 +0.00318, s2 +0.00898, s3 +0.00996 | +0.00737 | 0.00212 | True | True |
| L7-label-twin-s*-original-hybrid-class-ce-cuda-fp32 - L7-label-twin-s*-original-hybrid-gain-mse-cuda-fp32 | Exact-P@4 | s1 -0.01000, s2 -0.00985, s3 -0.00889 | -0.00958 | 0.00035 | True | True |
| L7-label-twin-s*-original-hybrid-gain-mse-cuda-fp32 - L7-distilled-s*-original-hybrid-aug-cuda-fp32 | nDCG (full list) | s1 -0.01441, s2 -0.01469, s3 -0.01437 | -0.01449 | 0.00010 | True | True |
| L7-label-twin-s*-original-hybrid-gain-mse-cuda-fp32 - L7-distilled-s*-original-hybrid-aug-cuda-fp32 | nDCG@10 | s1 -0.02436, s2 -0.02509, s3 -0.02660 | -0.02535 | 0.00066 | True | True |
| L7-label-twin-s*-original-hybrid-gain-mse-cuda-fp32 - L7-distilled-s*-original-hybrid-aug-cuda-fp32 | Irrelevant@4 | s1 +0.02823, s2 +0.02319, s3 +0.02999 | +0.02714 | 0.00204 | True | True |
| L7-label-twin-s*-original-hybrid-gain-mse-cuda-fp32 - L7-distilled-s*-original-hybrid-aug-cuda-fp32 | Exact-P@4 | s1 -0.02706, s2 -0.02614, s3 -0.02968 | -0.02763 | 0.00106 | True | True |
| L7-label-twin-s*-original-hybrid-gain-mse-cuda-fp32 - L7-distilled-s*-original-hybrid-tbcb-cuda-fp32 | nDCG (full list) | s1 -0.01671, s2 -0.01760, s3 -0.01662 | -0.01698 | 0.00031 | True | True |
| L7-label-twin-s*-original-hybrid-gain-mse-cuda-fp32 - L7-distilled-s*-original-hybrid-tbcb-cuda-fp32 | nDCG@10 | s1 -0.02867, s2 -0.03036, s3 -0.02971 | -0.02958 | 0.00049 | True | True |
| L7-label-twin-s*-original-hybrid-gain-mse-cuda-fp32 - L7-distilled-s*-original-hybrid-tbcb-cuda-fp32 | Irrelevant@4 | s1 +0.02540, s2 +0.02835, s3 +0.02679 | +0.02685 | 0.00085 | True | True |
| L7-label-twin-s*-original-hybrid-gain-mse-cuda-fp32 - L7-distilled-s*-original-hybrid-tbcb-cuda-fp32 | Exact-P@4 | s1 -0.03129, s2 -0.03210, s3 -0.03291 | -0.03210 | 0.00047 | True | True |
| L7-label-twin-s*-original-hybrid-gain-mse-cuda-fp32 - L7-distilled-s*-original-hybrid-tbcd-cuda-fp32 | nDCG (full list) | s1 -0.01525, s2 -0.01623, s3 -0.01515 | -0.01554 | 0.00034 | True | True |
| L7-label-twin-s*-original-hybrid-gain-mse-cuda-fp32 - L7-distilled-s*-original-hybrid-tbcd-cuda-fp32 | nDCG@10 | s1 -0.02574, s2 -0.02728, s3 -0.02747 | -0.02683 | 0.00055 | True | True |
| L7-label-twin-s*-original-hybrid-gain-mse-cuda-fp32 - L7-distilled-s*-original-hybrid-tbcd-cuda-fp32 | Irrelevant@4 | s1 +0.02800, s2 +0.02972, s3 +0.02988 | +0.02920 | 0.00060 | True | True |
| L7-label-twin-s*-original-hybrid-gain-mse-cuda-fp32 - L7-distilled-s*-original-hybrid-tbcd-cuda-fp32 | Exact-P@4 | s1 -0.02831, s2 -0.02943, s3 -0.03073 | -0.02949 | 0.00070 | True | True |
| L7-label-twin-s*-original-hybrid-gain-mse-cuda-fp32 - L7-distilled-s*-original-judged-cuda-fp32 | nDCG (full list) | s1 -0.01322, s2 -0.01562, s3 -0.01322 | -0.01402 | 0.00080 | True | True |
| L7-label-twin-s*-original-hybrid-gain-mse-cuda-fp32 - L7-distilled-s*-original-judged-cuda-fp32 | nDCG@10 | s1 -0.02292, s2 -0.02565, s3 -0.02439 | -0.02432 | 0.00079 | True | True |
| L7-label-twin-s*-original-hybrid-gain-mse-cuda-fp32 - L7-distilled-s*-original-judged-cuda-fp32 | Irrelevant@4 | s1 +0.01704, s2 +0.01717, s3 +0.02040 | +0.01820 | 0.00110 | True | True |
| L7-label-twin-s*-original-hybrid-gain-mse-cuda-fp32 - L7-distilled-s*-original-judged-cuda-fp32 | Exact-P@4 | s1 -0.02383, s2 -0.02484, s3 -0.02549 | -0.02472 | 0.00048 | True | True |
| L7-label-twin-s*-original-hybrid-gain-mse-cuda-fp32 - L7-label-twin-s*-original-hybrid-aug-cuda-fp32 | nDCG (full list) | s1 +0.00313, s2 +0.00316, s3 +0.00361 | +0.00330 | 0.00015 | True | True |
| L7-label-twin-s*-original-hybrid-gain-mse-cuda-fp32 - L7-label-twin-s*-original-hybrid-aug-cuda-fp32 | nDCG@10 | s1 +0.00753, s2 +0.00715, s3 +0.00784 | +0.00750 | 0.00020 | True | True |
| L7-label-twin-s*-original-hybrid-gain-mse-cuda-fp32 - L7-label-twin-s*-original-hybrid-aug-cuda-fp32 | Irrelevant@4 | s1 -0.00697, s2 -0.01250, s3 -0.01250 | -0.01066 | 0.00184 | True | True |
| L7-label-twin-s*-original-hybrid-gain-mse-cuda-fp32 - L7-label-twin-s*-original-hybrid-aug-cuda-fp32 | Exact-P@4 | s1 +0.00838, s2 +0.00839, s3 +0.00926 | +0.00868 | 0.00029 | True | True |
| L7-label-twin-s*-original-hybrid-gain-mse-cuda-fp32 - L7-label-twin-s*-original-hybrid-binary-bce-cuda-fp32 | nDCG (full list) | s1 -0.00254, s2 -0.00395, s3 -0.00232 | -0.00294 | 0.00051 | True | True |
| L7-label-twin-s*-original-hybrid-gain-mse-cuda-fp32 - L7-label-twin-s*-original-hybrid-binary-bce-cuda-fp32 | nDCG@10 | s1 -0.00367, s2 -0.00585, s3 -0.00470 | -0.00474 | 0.00063 | True | True |
| L7-label-twin-s*-original-hybrid-gain-mse-cuda-fp32 - L7-label-twin-s*-original-hybrid-binary-bce-cuda-fp32 | Irrelevant@4 | s1 +0.00381, s2 -0.00213, s3 +0.00147 | +0.00105 | 0.00173 | False | False |
| L7-label-twin-s*-original-hybrid-gain-mse-cuda-fp32 - L7-label-twin-s*-original-hybrid-binary-bce-cuda-fp32 | Exact-P@4 | s1 -0.00326, s2 -0.00348, s3 -0.00549 | -0.00408 | 0.00071 | True | True |
| L7-label-twin-s*-original-hybrid-gain-mse-cuda-fp32 - L7-label-twin-s*-original-hybrid-class-ce-cuda-fp32 | nDCG (full list) | s1 +0.00498, s2 +0.00302, s3 +0.00523 | +0.00441 | 0.00070 | True | True |
| L7-label-twin-s*-original-hybrid-gain-mse-cuda-fp32 - L7-label-twin-s*-original-hybrid-class-ce-cuda-fp32 | nDCG@10 | s1 +0.00852, s2 +0.00697, s3 +0.00770 | +0.00773 | 0.00045 | True | True |
| L7-label-twin-s*-original-hybrid-gain-mse-cuda-fp32 - L7-label-twin-s*-original-hybrid-class-ce-cuda-fp32 | Irrelevant@4 | s1 -0.00318, s2 -0.00898, s3 -0.00996 | -0.00737 | 0.00212 | True | True |
| L7-label-twin-s*-original-hybrid-gain-mse-cuda-fp32 - L7-label-twin-s*-original-hybrid-class-ce-cuda-fp32 | Exact-P@4 | s1 +0.01000, s2 +0.00985, s3 +0.00889 | +0.00958 | 0.00035 | True | True |

Seed rule on effects (seed minus reference, dev): a procedure-level claim needs k >= 3, every seed on the mean's side, and |mean| > 2 seed-SEs (stats.seed_summary).

| Group | Reference | Metric | Mean effect | Seed SE | Sign-consistent | Claim |
|---|---|---|---|---|---|---|
| L4-readme-h400-s* | L0-random | nDCG (full list) | +0.10829 | 0.00006 | True | True |
| L4-readme-h400-s* | L0-random | Irrelevant@4 | -0.12480 | 0.00078 | True | True |
| L4-readme-h400-s* | L1-bm25-tuned | nDCG (full list) | +0.01963 | 0.00006 | True | True |
| L4-readme-h400-s* | L1-bm25-tuned | Irrelevant@4 | -0.02136 | 0.00078 | True | True |
| L4-readme-h400-s* | L3-bge-reranker-v2-m3 | nDCG (full list) | -0.00430 | 0.00006 | True | True |
| L4-readme-h400-s* | L3-bge-reranker-v2-m3 | Irrelevant@4 | -0.00287 | 0.00078 | True | True |
| L4-readme-h400-s* | L4-readme-s2 | nDCG (full list) | -0.00138 | 0.00006 | True | True |
| L4-readme-h400-s* | L4-readme-s2 | Irrelevant@4 | +0.00275 | 0.00078 | True | True |
| L4-readme-s* | L0-random | nDCG (full list) | +0.10938 | 0.00034 | True | True |
| L4-readme-s* | L0-random | Irrelevant@4 | -0.12584 | 0.00087 | True | True |
| L4-readme-s* | L1-bm25-tuned | nDCG (full list) | +0.02072 | 0.00034 | True | True |
| L4-readme-s* | L1-bm25-tuned | Irrelevant@4 | -0.02239 | 0.00087 | True | True |
| L4-readme-s* | L3-bge-reranker-v2-m3 | nDCG (full list) | -0.00321 | 0.00034 | True | True |
| L4-readme-s* | L3-bge-reranker-v2-m3 | Irrelevant@4 | -0.00391 | 0.00087 | True | True |
| L5-fused-lambdamart-s* | L0-random | nDCG (full list) | +0.08339 | 0.00020 | True | True |
| L5-fused-lambdamart-s* | L0-random | Irrelevant@4 | -0.07844 | 0.00059 | True | True |
| L5-fused-lambdamart-s* | L1-bm25-tuned | nDCG (full list) | -0.00526 | 0.00020 | True | True |
| L5-fused-lambdamart-s* | L1-bm25-tuned | Irrelevant@4 | +0.02501 | 0.00059 | True | True |
| L5-fused-lambdamart-s* | L3-bge-reranker-v2-m3 | nDCG (full list) | -0.02920 | 0.00020 | True | True |
| L5-fused-lambdamart-s* | L3-bge-reranker-v2-m3 | Irrelevant@4 | +0.04349 | 0.00059 | True | True |
| L5-fused-lambdamart-s* | L4-readme-s2 | nDCG (full list) | -0.02627 | 0.00020 | True | True |
| L5-fused-lambdamart-s* | L4-readme-s2 | Irrelevant@4 | +0.04911 | 0.00059 | True | True |
| L5-lambdamart-cosine-s* | L0-random | nDCG (full list) | +0.11068 | 0.00028 | True | True |
| L5-lambdamart-cosine-s* | L0-random | Irrelevant@4 | -0.13044 | 0.00047 | True | True |
| L5-lambdamart-cosine-s* | L1-bm25-tuned | nDCG (full list) | +0.02203 | 0.00028 | True | True |
| L5-lambdamart-cosine-s* | L1-bm25-tuned | Irrelevant@4 | -0.02700 | 0.00047 | True | True |
| L5-lambdamart-cosine-s* | L3-bge-reranker-v2-m3 | nDCG (full list) | -0.00191 | 0.00028 | True | True |
| L5-lambdamart-cosine-s* | L3-bge-reranker-v2-m3 | Irrelevant@4 | -0.00851 | 0.00047 | True | True |
| L5-lambdamart-cosine-s* | L4-readme-s2 | nDCG (full list) | +0.00102 | 0.00028 | True | True |
| L5-lambdamart-cosine-s* | L4-readme-s2 | Irrelevant@4 | -0.00289 | 0.00047 | True | True |
| L5-lambdamart-noneg-s* | L0-random | nDCG (full list) | +0.09408 | 0.00009 | True | True |
| L5-lambdamart-noneg-s* | L0-random | Irrelevant@4 | -0.09937 | 0.00054 | True | True |
| L5-lambdamart-noneg-s* | L1-bm25-tuned | nDCG (full list) | +0.00542 | 0.00009 | True | True |
| L5-lambdamart-noneg-s* | L1-bm25-tuned | Irrelevant@4 | +0.00407 | 0.00054 | True | True |
| L5-lambdamart-noneg-s* | L3-bge-reranker-v2-m3 | nDCG (full list) | -0.01851 | 0.00009 | True | True |
| L5-lambdamart-noneg-s* | L3-bge-reranker-v2-m3 | Irrelevant@4 | +0.02256 | 0.00054 | True | True |
| L5-lambdamart-noneg-s* | L4-readme-s2 | nDCG (full list) | -0.01559 | 0.00009 | True | True |
| L5-lambdamart-noneg-s* | L4-readme-s2 | Irrelevant@4 | +0.02817 | 0.00054 | True | True |
| L5-lambdamart-s* | L0-random | nDCG (full list) | +0.09889 | 0.00020 | True | True |
| L5-lambdamart-s* | L0-random | Irrelevant@4 | -0.10701 | 0.00043 | True | True |
| L5-lambdamart-s* | L1-bm25-tuned | nDCG (full list) | +0.01024 | 0.00020 | True | True |
| L5-lambdamart-s* | L1-bm25-tuned | Irrelevant@4 | -0.00357 | 0.00043 | True | True |
| L5-lambdamart-s* | L3-bge-reranker-v2-m3 | nDCG (full list) | -0.01370 | 0.00020 | True | True |
| L5-lambdamart-s* | L3-bge-reranker-v2-m3 | Irrelevant@4 | +0.01492 | 0.00043 | True | True |
| L5-lambdamart-s* | L4-readme-s2 | nDCG (full list) | -0.01077 | 0.00020 | True | True |
| L5-lambdamart-s* | L4-readme-s2 | Irrelevant@4 | +0.02053 | 0.00043 | True | True |
| L5-train-b-ltr-ce343cba2671764dda2b-s* | L0-random | nDCG (full list) | +0.08219 | 0.00014 | True | True |
| L5-train-b-ltr-ce343cba2671764dda2b-s* | L0-random | Irrelevant@4 | -0.06972 | 0.00114 | True | True |
| L5-train-b-ltr-ce343cba2671764dda2b-s* | L1-bm25-tuned | nDCG (full list) | -0.00647 | 0.00014 | True | True |
| L5-train-b-ltr-ce343cba2671764dda2b-s* | L1-bm25-tuned | Irrelevant@4 | +0.03373 | 0.00114 | True | True |
| L5-train-b-ltr-ce343cba2671764dda2b-s* | L3-bge-reranker-v2-m3 | nDCG (full list) | -0.03040 | 0.00014 | True | True |
| L5-train-b-ltr-ce343cba2671764dda2b-s* | L3-bge-reranker-v2-m3 | Irrelevant@4 | +0.05221 | 0.00114 | True | True |
| L5-train-b-ltr-ce343cba2671764dda2b-s* | L4-readme-s2 | nDCG (full list) | -0.02748 | 0.00014 | True | True |
| L5-train-b-ltr-ce343cba2671764dda2b-s* | L4-readme-s2 | Irrelevant@4 | +0.05783 | 0.00114 | True | True |
| L7-distilled-s*-original-hybrid-aug-cuda-fp32 | L0-random | nDCG (full list) | +0.11975 | 0.00028 | True | True |
| L7-distilled-s*-original-hybrid-aug-cuda-fp32 | L0-random | Irrelevant@4 | -0.14545 | 0.00140 | True | True |
| L7-distilled-s*-original-hybrid-aug-cuda-fp32 | L1-bm25-tuned | nDCG (full list) | +0.03109 | 0.00028 | True | True |
| L7-distilled-s*-original-hybrid-aug-cuda-fp32 | L1-bm25-tuned | Irrelevant@4 | -0.04201 | 0.00140 | True | True |
| L7-distilled-s*-original-hybrid-aug-cuda-fp32 | L3-bge-reranker-v2-m3 | nDCG (full list) | +0.00715 | 0.00028 | True | True |
| L7-distilled-s*-original-hybrid-aug-cuda-fp32 | L3-bge-reranker-v2-m3 | Irrelevant@4 | -0.02352 | 0.00140 | True | True |
| L7-distilled-s*-original-hybrid-aug-cuda-fp32 | L4-readme-s2 | nDCG (full list) | +0.01008 | 0.00028 | True | True |
| L7-distilled-s*-original-hybrid-aug-cuda-fp32 | L4-readme-s2 | Irrelevant@4 | -0.01790 | 0.00140 | True | True |
| L7-distilled-s*-original-hybrid-tbcb-cuda-fp32 | L0-random | nDCG (full list) | +0.12223 | 0.00016 | True | True |
| L7-distilled-s*-original-hybrid-tbcb-cuda-fp32 | L0-random | Irrelevant@4 | -0.14516 | 0.00135 | True | True |
| L7-distilled-s*-original-hybrid-tbcb-cuda-fp32 | L1-bm25-tuned | nDCG (full list) | +0.03357 | 0.00016 | True | True |
| L7-distilled-s*-original-hybrid-tbcb-cuda-fp32 | L1-bm25-tuned | Irrelevant@4 | -0.04172 | 0.00135 | True | True |
| L7-distilled-s*-original-hybrid-tbcb-cuda-fp32 | L3-bge-reranker-v2-m3 | nDCG (full list) | +0.00964 | 0.00016 | True | True |
| L7-distilled-s*-original-hybrid-tbcb-cuda-fp32 | L3-bge-reranker-v2-m3 | Irrelevant@4 | -0.02323 | 0.00135 | True | True |
| L7-distilled-s*-original-hybrid-tbcb-cuda-fp32 | L4-readme-s2 | nDCG (full list) | +0.01256 | 0.00016 | True | True |
| L7-distilled-s*-original-hybrid-tbcb-cuda-fp32 | L4-readme-s2 | Irrelevant@4 | -0.01762 | 0.00135 | True | True |
| L7-distilled-s*-original-hybrid-tbcd-cuda-fp32 | L0-random | nDCG (full list) | +0.12080 | 0.00016 | True | True |
| L7-distilled-s*-original-hybrid-tbcd-cuda-fp32 | L0-random | Irrelevant@4 | -0.14751 | 0.00085 | True | True |
| L7-distilled-s*-original-hybrid-tbcd-cuda-fp32 | L1-bm25-tuned | nDCG (full list) | +0.03214 | 0.00016 | True | True |
| L7-distilled-s*-original-hybrid-tbcd-cuda-fp32 | L1-bm25-tuned | Irrelevant@4 | -0.04407 | 0.00085 | True | True |
| L7-distilled-s*-original-hybrid-tbcd-cuda-fp32 | L3-bge-reranker-v2-m3 | nDCG (full list) | +0.00820 | 0.00016 | True | True |
| L7-distilled-s*-original-hybrid-tbcd-cuda-fp32 | L3-bge-reranker-v2-m3 | Irrelevant@4 | -0.02558 | 0.00085 | True | True |
| L7-distilled-s*-original-hybrid-tbcd-cuda-fp32 | L4-readme-s2 | nDCG (full list) | +0.01113 | 0.00016 | True | True |
| L7-distilled-s*-original-hybrid-tbcd-cuda-fp32 | L4-readme-s2 | Irrelevant@4 | -0.01997 | 0.00085 | True | True |
| L7-distilled-s*-original-judged-cuda-fp32 | L0-random | nDCG (full list) | +0.11928 | 0.00048 | True | True |
| L7-distilled-s*-original-judged-cuda-fp32 | L0-random | Irrelevant@4 | -0.13652 | 0.00033 | True | True |
| L7-distilled-s*-original-judged-cuda-fp32 | L1-bm25-tuned | nDCG (full list) | +0.03062 | 0.00048 | True | True |
| L7-distilled-s*-original-judged-cuda-fp32 | L1-bm25-tuned | Irrelevant@4 | -0.03307 | 0.00033 | True | True |
| L7-distilled-s*-original-judged-cuda-fp32 | L3-bge-reranker-v2-m3 | nDCG (full list) | +0.00669 | 0.00048 | True | True |
| L7-distilled-s*-original-judged-cuda-fp32 | L3-bge-reranker-v2-m3 | Irrelevant@4 | -0.01459 | 0.00033 | True | True |
| L7-distilled-s*-original-judged-cuda-fp32 | L4-readme-s2 | nDCG (full list) | +0.00961 | 0.00048 | True | True |
| L7-distilled-s*-original-judged-cuda-fp32 | L4-readme-s2 | Irrelevant@4 | -0.00897 | 0.00033 | True | True |
| L7-label-twin-s*-original-hybrid-aug-cuda-fp32 | L0-random | nDCG (full list) | +0.10196 | 0.00038 | True | True |
| L7-label-twin-s*-original-hybrid-aug-cuda-fp32 | L0-random | Irrelevant@4 | -0.10766 | 0.00227 | True | True |
| L7-label-twin-s*-original-hybrid-aug-cuda-fp32 | L1-bm25-tuned | nDCG (full list) | +0.01330 | 0.00038 | True | True |
| L7-label-twin-s*-original-hybrid-aug-cuda-fp32 | L1-bm25-tuned | Irrelevant@4 | -0.00421 | 0.00227 | True | False |
| L7-label-twin-s*-original-hybrid-aug-cuda-fp32 | L3-bge-reranker-v2-m3 | nDCG (full list) | -0.01064 | 0.00038 | True | True |
| L7-label-twin-s*-original-hybrid-aug-cuda-fp32 | L3-bge-reranker-v2-m3 | Irrelevant@4 | +0.01428 | 0.00227 | True | True |
| L7-label-twin-s*-original-hybrid-aug-cuda-fp32 | L4-readme-s2 | nDCG (full list) | -0.00771 | 0.00038 | True | True |
| L7-label-twin-s*-original-hybrid-aug-cuda-fp32 | L4-readme-s2 | Irrelevant@4 | +0.01989 | 0.00227 | True | True |
| L7-label-twin-s*-original-hybrid-binary-bce-cuda-fp32 | L0-random | nDCG (full list) | +0.10819 | 0.00025 | True | True |
| L7-label-twin-s*-original-hybrid-binary-bce-cuda-fp32 | L0-random | Irrelevant@4 | -0.11936 | 0.00167 | True | True |
| L7-label-twin-s*-original-hybrid-binary-bce-cuda-fp32 | L1-bm25-tuned | nDCG (full list) | +0.01953 | 0.00025 | True | True |
| L7-label-twin-s*-original-hybrid-binary-bce-cuda-fp32 | L1-bm25-tuned | Irrelevant@4 | -0.01592 | 0.00167 | True | True |
| L7-label-twin-s*-original-hybrid-binary-bce-cuda-fp32 | L3-bge-reranker-v2-m3 | nDCG (full list) | -0.00440 | 0.00025 | True | True |
| L7-label-twin-s*-original-hybrid-binary-bce-cuda-fp32 | L3-bge-reranker-v2-m3 | Irrelevant@4 | +0.00257 | 0.00167 | False | False |
| L7-label-twin-s*-original-hybrid-binary-bce-cuda-fp32 | L4-readme-s2 | nDCG (full list) | -0.00148 | 0.00025 | True | True |
| L7-label-twin-s*-original-hybrid-binary-bce-cuda-fp32 | L4-readme-s2 | Irrelevant@4 | +0.00818 | 0.00167 | True | True |
| L7-label-twin-s*-original-hybrid-class-ce-cuda-fp32 | L0-random | nDCG (full list) | +0.10085 | 0.00041 | True | True |
| L7-label-twin-s*-original-hybrid-class-ce-cuda-fp32 | L0-random | Irrelevant@4 | -0.11094 | 0.00262 | True | True |
| L7-label-twin-s*-original-hybrid-class-ce-cuda-fp32 | L1-bm25-tuned | nDCG (full list) | +0.01219 | 0.00041 | True | True |
| L7-label-twin-s*-original-hybrid-class-ce-cuda-fp32 | L1-bm25-tuned | Irrelevant@4 | -0.00750 | 0.00262 | True | True |
| L7-label-twin-s*-original-hybrid-class-ce-cuda-fp32 | L3-bge-reranker-v2-m3 | nDCG (full list) | -0.01175 | 0.00041 | True | True |
| L7-label-twin-s*-original-hybrid-class-ce-cuda-fp32 | L3-bge-reranker-v2-m3 | Irrelevant@4 | +0.01099 | 0.00262 | True | True |
| L7-label-twin-s*-original-hybrid-class-ce-cuda-fp32 | L4-readme-s2 | nDCG (full list) | -0.00882 | 0.00041 | True | True |
| L7-label-twin-s*-original-hybrid-class-ce-cuda-fp32 | L4-readme-s2 | Irrelevant@4 | +0.01660 | 0.00262 | True | True |
| L7-label-twin-s*-original-hybrid-gain-mse-cuda-fp32 | L0-random | nDCG (full list) | +0.10526 | 0.00037 | True | True |
| L7-label-twin-s*-original-hybrid-gain-mse-cuda-fp32 | L0-random | Irrelevant@4 | -0.11831 | 0.00087 | True | True |
| L7-label-twin-s*-original-hybrid-gain-mse-cuda-fp32 | L1-bm25-tuned | nDCG (full list) | +0.01660 | 0.00037 | True | True |
| L7-label-twin-s*-original-hybrid-gain-mse-cuda-fp32 | L1-bm25-tuned | Irrelevant@4 | -0.01487 | 0.00087 | True | True |
| L7-label-twin-s*-original-hybrid-gain-mse-cuda-fp32 | L3-bge-reranker-v2-m3 | nDCG (full list) | -0.00734 | 0.00037 | True | True |
| L7-label-twin-s*-original-hybrid-gain-mse-cuda-fp32 | L3-bge-reranker-v2-m3 | Irrelevant@4 | +0.00362 | 0.00087 | True | True |
| L7-label-twin-s*-original-hybrid-gain-mse-cuda-fp32 | L4-readme-s2 | nDCG (full list) | -0.00441 | 0.00037 | True | True |
| L7-label-twin-s*-original-hybrid-gain-mse-cuda-fp32 | L4-readme-s2 | Irrelevant@4 | +0.00923 | 0.00087 | True | True |

## Paired differences vs L0-random (closed-form random (L0))

System minus reference on the same dev queries; 95% CI; two-sided p.

| System | nDCG diff [95% CI] | nDCG@10 diff | Irrelevant@4 diff | Exact-P@4 diff | p (nDCG) | SD_d (nDCG) |
|---|---|---|---|---|---|---|
| L0-expected-random | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] | +0.0000 [+0.0000, +0.0000] | 1.0000 | 0.0000 |
| L1-bm25-tuned | +0.0887 [+0.0844, +0.0929] | +0.1410 [+0.1348, +0.1473] | -0.1034 [-0.1138, -0.0931] | +0.1527 [+0.1449, +0.1606] | 2.0e-04 | 0.1362 |
| L1-bm25-untuned | +0.0770 [+0.0728, +0.0811] | +0.1244 [+0.1181, +0.1305] | -0.0919 [-0.1020, -0.0820] | +0.1346 [+0.1269, +0.1422] | 2.0e-04 | 0.1324 |
| L2-bge-small-zs | +0.0932 [+0.0890, +0.0974] | +0.1495 [+0.1435, +0.1556] | -0.1159 [-0.1260, -0.1056] | +0.1582 [+0.1507, +0.1657] | 2.0e-04 | 0.1344 |
| L2-minilm-l12-zs | +0.0812 [+0.0771, +0.0854] | +0.1307 [+0.1247, +0.1367] | -0.1062 [-0.1165, -0.0962] | +0.1337 [+0.1261, +0.1411] | 2.0e-04 | 0.1340 |
| L3-bge-reranker-v2-m3 | +0.1126 [+0.1083, +0.1168] | +0.1790 [+0.1729, +0.1851] | -0.1219 [-0.1323, -0.1116] | +0.1964 [+0.1887, +0.2041] | 2.0e-04 | 0.1383 |
| L3-minilm-l6-tbc-l128-onnx-fp32 | +0.0897 [+0.0856, +0.0938] | +0.1421 [+0.1359, +0.1481] | -0.1021 [-0.1125, -0.0918] | +0.1500 [+0.1423, +0.1578] | 2.0e-04 | 0.1321 |
| L3-minilm-l6-tbc-l128-onnx-int8 | +0.0891 [+0.0850, +0.0932] | +0.1411 [+0.1350, +0.1471] | -0.1011 [-0.1115, -0.0908] | +0.1503 [+0.1425, +0.1580] | 2.0e-04 | 0.1319 |
| L3-minilm-l6-tbc-l32-onnx-fp32 | +0.0883 [+0.0842, +0.0925] | +0.1386 [+0.1325, +0.1446] | -0.1051 [-0.1155, -0.0947] | +0.1461 [+0.1383, +0.1538] | 2.0e-04 | 0.1339 |
| L3-minilm-l6-tbc-l32-onnx-int8 | +0.0885 [+0.0843, +0.0926] | +0.1388 [+0.1327, +0.1448] | -0.1049 [-0.1155, -0.0944] | +0.1467 [+0.1388, +0.1544] | 2.0e-04 | 0.1334 |
| L3-minilm-l6-tbc-l64-onnx-fp32 | +0.0897 [+0.0856, +0.0939] | +0.1419 [+0.1358, +0.1480] | -0.1026 [-0.1130, -0.0923] | +0.1502 [+0.1424, +0.1580] | 2.0e-04 | 0.1322 |
| L3-minilm-l6-tbc-l64-onnx-int8 | +0.0889 [+0.0848, +0.0930] | +0.1409 [+0.1349, +0.1470] | -0.1023 [-0.1128, -0.0921] | +0.1491 [+0.1413, +0.1568] | 2.0e-04 | 0.1321 |
| L3-msmarco-minilm-l12 | +0.0878 [+0.0837, +0.0919] | +0.1398 [+0.1338, +0.1459] | -0.1015 [-0.1120, -0.0911] | +0.1462 [+0.1383, +0.1540] | 2.0e-04 | 0.1308 |
| L3-msmarco-minilm-l6 | +0.0897 [+0.0856, +0.0938] | +0.1421 [+0.1359, +0.1481] | -0.1021 [-0.1125, -0.0918] | +0.1500 [+0.1423, +0.1578] | 2.0e-04 | 0.1321 |
| L4-readme-h400-s1 | +0.1082 [+0.1039, +0.1124] | +0.1748 [+0.1686, +0.1809] | -0.1246 [-0.1351, -0.1144] | +0.1892 [+0.1816, +0.1968] | 2.0e-04 | 0.1363 |
| L4-readme-h400-s2 | +0.1084 [+0.1042, +0.1126] | +0.1741 [+0.1681, +0.1802] | -0.1262 [-0.1365, -0.1160] | +0.1907 [+0.1832, +0.1982] | 2.0e-04 | 0.1360 |
| L4-readme-h400-s3 | +0.1082 [+0.1040, +0.1124] | +0.1748 [+0.1687, +0.1809] | -0.1235 [-0.1338, -0.1134] | +0.1881 [+0.1804, +0.1956] | 2.0e-04 | 0.1366 |
| L4-readme-s1 | +0.1087 [+0.1045, +0.1129] | +0.1759 [+0.1697, +0.1820] | -0.1247 [-0.1348, -0.1145] | +0.1913 [+0.1837, +0.1989] | 2.0e-04 | 0.1352 |
| L4-readme-s2 | +0.1097 [+0.1054, +0.1139] | +0.1766 [+0.1705, +0.1827] | -0.1275 [-0.1379, -0.1173] | +0.1900 [+0.1824, +0.1975] | 2.0e-04 | 0.1367 |
| L4-readme-s3 | +0.1098 [+0.1056, +0.1139] | +0.1768 [+0.1708, +0.1828] | -0.1252 [-0.1357, -0.1151] | +0.1921 [+0.1845, +0.1997] | 2.0e-04 | 0.1351 |
| L5-fused-lambdamart-s1 | +0.0838 [+0.0795, +0.0879] | +0.1294 [+0.1233, +0.1355] | -0.0791 [-0.0892, -0.0690] | +0.1492 [+0.1415, +0.1569] | 2.0e-04 | 0.1361 |
| L5-fused-lambdamart-s2 | +0.0833 [+0.0791, +0.0875] | +0.1282 [+0.1220, +0.1344] | -0.0790 [-0.0891, -0.0689] | +0.1454 [+0.1376, +0.1532] | 2.0e-04 | 0.1364 |
| L5-fused-lambdamart-s3 | +0.0831 [+0.0789, +0.0873] | +0.1276 [+0.1215, +0.1338] | -0.0773 [-0.0874, -0.0670] | +0.1465 [+0.1388, +0.1543] | 2.0e-04 | 0.1360 |
| L5-lambdamart-cosine-s1 | +0.1103 [+0.1060, +0.1145] | +0.1785 [+0.1725, +0.1844] | -0.1304 [-0.1406, -0.1202] | +0.1913 [+0.1836, +0.1989] | 2.0e-04 | 0.1368 |
| L5-lambdamart-cosine-s2 | +0.1112 [+0.1069, +0.1155] | +0.1797 [+0.1736, +0.1857] | -0.1297 [-0.1401, -0.1194] | +0.1908 [+0.1831, +0.1985] | 2.0e-04 | 0.1375 |
| L5-lambdamart-cosine-s3 | +0.1106 [+0.1063, +0.1148] | +0.1790 [+0.1730, +0.1850] | -0.1313 [-0.1416, -0.1209] | +0.1905 [+0.1828, +0.1982] | 2.0e-04 | 0.1371 |
| L5-lambdamart-noneg-s1 | +0.0942 [+0.0900, +0.0985] | +0.1511 [+0.1450, +0.1573] | -0.1004 [-0.1108, -0.0901] | +0.1635 [+0.1556, +0.1713] | 2.0e-04 | 0.1369 |
| L5-lambdamart-noneg-s2 | +0.0939 [+0.0897, +0.0981] | +0.1518 [+0.1456, +0.1580] | -0.0990 [-0.1095, -0.0886] | +0.1641 [+0.1562, +0.1719] | 2.0e-04 | 0.1366 |
| L5-lambdamart-noneg-s3 | +0.0941 [+0.0898, +0.0984] | +0.1518 [+0.1456, +0.1579] | -0.0987 [-0.1091, -0.0882] | +0.1625 [+0.1547, +0.1703] | 2.0e-04 | 0.1371 |
| L5-lambdamart-s1 | +0.0990 [+0.0948, +0.1032] | +0.1601 [+0.1540, +0.1662] | -0.1075 [-0.1178, -0.0972] | +0.1758 [+0.1680, +0.1835] | 2.0e-04 | 0.1365 |
| L5-lambdamart-s2 | +0.0992 [+0.0950, +0.1035] | +0.1600 [+0.1539, +0.1661] | -0.1074 [-0.1178, -0.0971] | +0.1750 [+0.1672, +0.1828] | 2.0e-04 | 0.1361 |
| L5-lambdamart-s3 | +0.0985 [+0.0944, +0.1028] | +0.1599 [+0.1538, +0.1659] | -0.1062 [-0.1165, -0.0959] | +0.1743 [+0.1665, +0.1821] | 2.0e-04 | 0.1354 |
| L5-train-b-ltr-ce343cba2671764dda2b-s1 | +0.0820 [+0.0778, +0.0862] | +0.1250 [+0.1188, +0.1312] | -0.0683 [-0.0783, -0.0583] | +0.1437 [+0.1360, +0.1515] | 2.0e-04 | 0.1358 |
| L5-train-b-ltr-ce343cba2671764dda2b-s2 | +0.0824 [+0.0782, +0.0867] | +0.1254 [+0.1192, +0.1316] | -0.0689 [-0.0792, -0.0588] | +0.1448 [+0.1370, +0.1527] | 2.0e-04 | 0.1366 |
| L5-train-b-ltr-ce343cba2671764dda2b-s3 | +0.0822 [+0.0780, +0.0864] | +0.1249 [+0.1187, +0.1311] | -0.0720 [-0.0821, -0.0619] | +0.1438 [+0.1361, +0.1516] | 2.0e-04 | 0.1356 |
| L6-teacher | +0.1375 [+0.1333, +0.1418] | +0.2248 [+0.2188, +0.2308] | -0.1557 [-0.1663, -0.1452] | +0.2442 [+0.2368, +0.2516] | 2.0e-04 | 0.1375 |
| L6-teacher-f0 | +0.1354 [+0.1312, +0.1396] | +0.2224 [+0.2165, +0.2282] | -0.1566 [-0.1671, -0.1464] | +0.2439 [+0.2365, +0.2515] | 2.0e-04 | 0.1363 |
| L6-teacher-f1 | +0.1348 [+0.1304, +0.1391] | +0.2197 [+0.2137, +0.2257] | -0.1491 [-0.1595, -0.1390] | +0.2394 [+0.2318, +0.2469] | 2.0e-04 | 0.1390 |
| L7-distilled-s1-original-hybrid-aug-cuda-fp32 | +0.1202 [+0.1160, +0.1245] | +0.1956 [+0.1895, +0.2018] | -0.1471 [-0.1574, -0.1369] | +0.2154 [+0.2078, +0.2230] | 2.0e-04 | 0.1386 |
| L7-distilled-s1-original-hybrid-tbcb-cuda-fp32 | +0.1225 [+0.1183, +0.1268] | +0.1999 [+0.1937, +0.2061] | -0.1443 [-0.1547, -0.1340] | +0.2196 [+0.2120, +0.2273] | 2.0e-04 | 0.1378 |
| L7-distilled-s1-original-hybrid-tbcd-cuda-fp32 | +0.1211 [+0.1168, +0.1254] | +0.1970 [+0.1909, +0.2031] | -0.1469 [-0.1573, -0.1366] | +0.2167 [+0.2089, +0.2243] | 2.0e-04 | 0.1384 |
| L7-distilled-s1-original-judged-cuda-fp32 | +0.1190 [+0.1147, +0.1233] | +0.1942 [+0.1881, +0.2003] | -0.1359 [-0.1463, -0.1255] | +0.2122 [+0.2044, +0.2198] | 2.0e-04 | 0.1382 |
| L7-distilled-s2-original-hybrid-aug-cuda-fp32 | +0.1193 [+0.1150, +0.1235] | +0.1948 [+0.1886, +0.2009] | -0.1427 [-0.1529, -0.1325] | +0.2134 [+0.2058, +0.2210] | 2.0e-04 | 0.1379 |
| L7-distilled-s2-original-hybrid-tbcb-cuda-fp32 | +0.1222 [+0.1179, +0.1264] | +0.2000 [+0.1939, +0.2062] | -0.1478 [-0.1582, -0.1375] | +0.2193 [+0.2116, +0.2270] | 2.0e-04 | 0.1378 |
| L7-distilled-s2-original-hybrid-tbcd-cuda-fp32 | +0.1208 [+0.1165, +0.1250] | +0.1969 [+0.1909, +0.2030] | -0.1492 [-0.1596, -0.1389] | +0.2167 [+0.2090, +0.2243] | 2.0e-04 | 0.1374 |
| L7-distilled-s2-original-judged-cuda-fp32 | +0.1202 [+0.1158, +0.1245] | +0.1953 [+0.1892, +0.2014] | -0.1366 [-0.1473, -0.1261] | +0.2121 [+0.2044, +0.2197] | 2.0e-04 | 0.1387 |
| L7-distilled-s3-original-hybrid-aug-cuda-fp32 | +0.1197 [+0.1154, +0.1241] | +0.1959 [+0.1898, +0.2020] | -0.1466 [-0.1571, -0.1363] | +0.2153 [+0.2076, +0.2229] | 2.0e-04 | 0.1387 |
| L7-distilled-s3-original-hybrid-aug-onnx-l128-b10-fp32-operating-grid-x7b47b796c60af9e0eb18 | +0.1198 [+0.1155, +0.1241] | +0.1959 [+0.1898, +0.2020] | -0.1466 [-0.1571, -0.1363] | +0.2155 [+0.2079, +0.2232] | 2.0e-04 | 0.1388 |
| L7-distilled-s3-original-hybrid-aug-onnx-l128-b10-int8-operating-grid-x7b47b796c60af9e0eb18 | +0.1195 [+0.1153, +0.1238] | +0.1950 [+0.1889, +0.2012] | -0.1412 [-0.1517, -0.1309] | +0.2132 [+0.2055, +0.2209] | 2.0e-04 | 0.1384 |
| L7-distilled-s3-original-hybrid-aug-onnx-l128-b20-fp32-operating-grid-x7b47b796c60af9e0eb18 | +0.1198 [+0.1155, +0.1241] | +0.1959 [+0.1898, +0.2020] | -0.1466 [-0.1571, -0.1363] | +0.2155 [+0.2079, +0.2232] | 2.0e-04 | 0.1388 |
| L7-distilled-s3-original-hybrid-aug-onnx-l128-b20-int8-operating-grid-x7b47b796c60af9e0eb18 | +0.1193 [+0.1149, +0.1236] | +0.1947 [+0.1886, +0.2009] | -0.1446 [-0.1551, -0.1343] | +0.2122 [+0.2046, +0.2199] | 2.0e-04 | 0.1387 |
| L7-distilled-s3-original-hybrid-aug-onnx-l128-b50-fp32-operating-grid-x7b47b796c60af9e0eb18 | +0.1198 [+0.1155, +0.1241] | +0.1959 [+0.1898, +0.2020] | -0.1466 [-0.1571, -0.1363] | +0.2155 [+0.2079, +0.2232] | 2.0e-04 | 0.1388 |
| L7-distilled-s3-original-hybrid-aug-onnx-l128-b50-int8-operating-grid-x7b47b796c60af9e0eb18 | +0.1193 [+0.1150, +0.1236] | +0.1948 [+0.1886, +0.2009] | -0.1446 [-0.1550, -0.1343] | +0.2120 [+0.2044, +0.2196] | 2.0e-04 | 0.1390 |
| L7-distilled-s3-original-hybrid-aug-onnx-l32-b10-fp32-operating-grid-x831425e930e676481ce4 | +0.1152 [+0.1110, +0.1195] | +0.1856 [+0.1795, +0.1917] | -0.1387 [-0.1491, -0.1285] | +0.2047 [+0.1971, +0.2124] | 2.0e-04 | 0.1394 |
| L7-distilled-s3-original-hybrid-aug-onnx-l32-b10-int8-operating-grid-x831425e930e676481ce4 | +0.1156 [+0.1113, +0.1199] | +0.1859 [+0.1798, +0.1920] | -0.1404 [-0.1510, -0.1301] | +0.2027 [+0.1951, +0.2104] | 2.0e-04 | 0.1390 |
| L7-distilled-s3-original-hybrid-aug-onnx-l32-b20-fp32-operating-grid-x831425e930e676481ce4 | +0.1152 [+0.1110, +0.1195] | +0.1856 [+0.1795, +0.1917] | -0.1387 [-0.1491, -0.1285] | +0.2047 [+0.1971, +0.2124] | 2.0e-04 | 0.1394 |
| L7-distilled-s3-original-hybrid-aug-onnx-l32-b20-int8-operating-grid-x831425e930e676481ce4 | +0.1158 [+0.1115, +0.1201] | +0.1864 [+0.1803, +0.1925] | -0.1397 [-0.1503, -0.1293] | +0.2050 [+0.1974, +0.2127] | 2.0e-04 | 0.1388 |
| L7-distilled-s3-original-hybrid-aug-onnx-l32-b50-fp32-operating-grid-x831425e930e676481ce4 | +0.1152 [+0.1110, +0.1195] | +0.1856 [+0.1795, +0.1917] | -0.1387 [-0.1491, -0.1285] | +0.2047 [+0.1971, +0.2124] | 2.0e-04 | 0.1394 |
| L7-distilled-s3-original-hybrid-aug-onnx-l32-b50-int8-operating-grid-x831425e930e676481ce4 | +0.1158 [+0.1115, +0.1201] | +0.1863 [+0.1802, +0.1924] | -0.1397 [-0.1501, -0.1295] | +0.2045 [+0.1969, +0.2121] | 2.0e-04 | 0.1388 |
| L7-distilled-s3-original-hybrid-aug-onnx-l64-b10-fp32-operating-grid-x1b00d91b1dc4affd7ee3 | +0.1197 [+0.1154, +0.1241] | +0.1959 [+0.1898, +0.2020] | -0.1466 [-0.1571, -0.1363] | +0.2153 [+0.2076, +0.2229] | 2.0e-04 | 0.1387 |
| L7-distilled-s3-original-hybrid-aug-onnx-l64-b10-int8-operating-grid-x1b00d91b1dc4affd7ee3 | +0.1192 [+0.1150, +0.1235] | +0.1949 [+0.1888, +0.2010] | -0.1427 [-0.1531, -0.1325] | +0.2134 [+0.2057, +0.2210] | 2.0e-04 | 0.1381 |
| L7-distilled-s3-original-hybrid-aug-onnx-l64-b20-fp32-operating-grid-x1b00d91b1dc4affd7ee3 | +0.1197 [+0.1154, +0.1241] | +0.1959 [+0.1898, +0.2020] | -0.1466 [-0.1571, -0.1363] | +0.2153 [+0.2076, +0.2229] | 2.0e-04 | 0.1387 |
| L7-distilled-s3-original-hybrid-aug-onnx-l64-b20-int8-operating-grid-x1b00d91b1dc4affd7ee3 | +0.1193 [+0.1150, +0.1236] | +0.1946 [+0.1885, +0.2007] | -0.1463 [-0.1567, -0.1361] | +0.2141 [+0.2064, +0.2217] | 2.0e-04 | 0.1381 |
| L7-distilled-s3-original-hybrid-aug-onnx-l64-b50-fp32-operating-grid-x1b00d91b1dc4affd7ee3 | +0.1197 [+0.1154, +0.1241] | +0.1959 [+0.1898, +0.2020] | -0.1466 [-0.1571, -0.1363] | +0.2153 [+0.2076, +0.2229] | 2.0e-04 | 0.1387 |
| L7-distilled-s3-original-hybrid-aug-onnx-l64-b50-int8-operating-grid-x1b00d91b1dc4affd7ee3 | +0.1194 [+0.1152, +0.1237] | +0.1951 [+0.1890, +0.2012] | -0.1446 [-0.1551, -0.1343] | +0.2138 [+0.2062, +0.2214] | 2.0e-04 | 0.1380 |
| L7-distilled-s3-original-hybrid-tbcb-cuda-fp32 | +0.1220 [+0.1177, +0.1263] | +0.1990 [+0.1929, +0.2051] | -0.1434 [-0.1538, -0.1330] | +0.2185 [+0.2108, +0.2261] | 2.0e-04 | 0.1378 |
| L7-distilled-s3-original-hybrid-tbcd-cuda-fp32 | +0.1205 [+0.1162, +0.1248] | +0.1967 [+0.1906, +0.2029] | -0.1465 [-0.1570, -0.1361] | +0.2163 [+0.2086, +0.2240] | 2.0e-04 | 0.1386 |
| L7-distilled-s3-original-judged-cuda-fp32 | +0.1186 [+0.1143, +0.1229] | +0.1937 [+0.1876, +0.1997] | -0.1370 [-0.1475, -0.1267] | +0.2111 [+0.2033, +0.2188] | 2.0e-04 | 0.1384 |
| L7-label-twin-s1-original-hybrid-aug-cuda-fp32 | +0.1027 [+0.0985, +0.1070] | +0.1637 [+0.1575, +0.1699] | -0.1119 [-0.1221, -0.1018] | +0.1800 [+0.1722, +0.1876] | 2.0e-04 | 0.1376 |
| L7-label-twin-s1-original-hybrid-binary-bce-cuda-fp32 | +0.1084 [+0.1041, +0.1127] | +0.1749 [+0.1688, +0.1811] | -0.1227 [-0.1330, -0.1125] | +0.1916 [+0.1837, +0.1994] | 2.0e-04 | 0.1368 |
| L7-label-twin-s1-original-hybrid-class-ce-cuda-fp32 | +0.1008 [+0.0966, +0.1051] | +0.1627 [+0.1565, +0.1690] | -0.1157 [-0.1259, -0.1056] | +0.1783 [+0.1704, +0.1861] | 2.0e-04 | 0.1373 |
| L7-label-twin-s1-original-hybrid-gain-mse-cuda-fp32 | +0.1058 [+0.1016, +0.1100] | +0.1712 [+0.1652, +0.1773] | -0.1189 [-0.1293, -0.1086] | +0.1883 [+0.1806, +0.1960] | 2.0e-04 | 0.1367 |
| L7-label-twin-s2-original-hybrid-aug-cuda-fp32 | +0.1014 [+0.0972, +0.1056] | +0.1625 [+0.1563, +0.1688] | -0.1070 [-0.1173, -0.0967] | +0.1788 [+0.1712, +0.1864] | 2.0e-04 | 0.1360 |
| L7-label-twin-s2-original-hybrid-binary-bce-cuda-fp32 | +0.1085 [+0.1043, +0.1127] | +0.1755 [+0.1695, +0.1816] | -0.1173 [-0.1276, -0.1072] | +0.1907 [+0.1830, +0.1983] | 2.0e-04 | 0.1358 |
| L7-label-twin-s2-original-hybrid-class-ce-cuda-fp32 | +0.1015 [+0.0973, +0.1058] | +0.1627 [+0.1564, +0.1690] | -0.1105 [-0.1207, -0.1003] | +0.1774 [+0.1695, +0.1851] | 2.0e-04 | 0.1383 |
| L7-label-twin-s2-original-hybrid-gain-mse-cuda-fp32 | +0.1046 [+0.1003, +0.1088] | +0.1697 [+0.1634, +0.1759] | -0.1195 [-0.1299, -0.1093] | +0.1872 [+0.1794, +0.1950] | 2.0e-04 | 0.1367 |
| L7-label-twin-s3-original-hybrid-aug-cuda-fp32 | +0.1018 [+0.0976, +0.1060] | +0.1614 [+0.1552, +0.1676] | -0.1041 [-0.1142, -0.0941] | +0.1763 [+0.1687, +0.1840] | 2.0e-04 | 0.1374 |
| L7-label-twin-s3-original-hybrid-binary-bce-cuda-fp32 | +0.1077 [+0.1034, +0.1119] | +0.1740 [+0.1678, +0.1801] | -0.1181 [-0.1283, -0.1081] | +0.1911 [+0.1833, +0.1988] | 2.0e-04 | 0.1373 |
| L7-label-twin-s3-original-hybrid-class-ce-cuda-fp32 | +0.1001 [+0.0959, +0.1044] | +0.1616 [+0.1554, +0.1678] | -0.1066 [-0.1169, -0.0964] | +0.1767 [+0.1689, +0.1844] | 2.0e-04 | 0.1368 |
| L7-label-twin-s3-original-hybrid-gain-mse-cuda-fp32 | +0.1054 [+0.1011, +0.1096] | +0.1693 [+0.1630, +0.1755] | -0.1166 [-0.1268, -0.1066] | +0.1856 [+0.1778, +0.1934] | 2.0e-04 | 0.1382 |

## Paired differences vs L1-bm25-tuned (tuned BM25 (L1-bm25-tuned))

System minus reference on the same dev queries; 95% CI; two-sided p.

| System | nDCG diff [95% CI] | nDCG@10 diff | Irrelevant@4 diff | Exact-P@4 diff | p (nDCG) | SD_d (nDCG) |
|---|---|---|---|---|---|---|
| L0-random | -0.0887 [-0.0929, -0.0844] | -0.1410 [-0.1473, -0.1348] | +0.1034 [+0.0931, +0.1138] | -0.1527 [-0.1606, -0.1449] | 2.0e-04 | 0.1362 |
| L0-expected-random | -0.0887 [-0.0929, -0.0844] | -0.1410 [-0.1473, -0.1348] | +0.1034 [+0.0931, +0.1138] | -0.1527 [-0.1606, -0.1449] | 2.0e-04 | 0.1362 |
| L1-bm25-untuned | -0.0117 [-0.0140, -0.0094] | -0.0167 [-0.0198, -0.0136] | +0.0115 [+0.0041, +0.0190] | -0.0181 [-0.0229, -0.0133] | 2.0e-04 | 0.0738 |
| L2-bge-small-zs | +0.0045 [+0.0008, +0.0082] | +0.0085 [+0.0031, +0.0139] | -0.0124 [-0.0231, -0.0017] | +0.0055 [-0.0021, +0.0131] | 0.0185 | 0.1202 |
| L2-minilm-l12-zs | -0.0074 [-0.0114, -0.0035] | -0.0103 [-0.0161, -0.0045] | -0.0028 [-0.0138, +0.0081] | -0.0191 [-0.0269, -0.0113] | 8.0e-04 | 0.1266 |
| L3-bge-reranker-v2-m3 | +0.0239 [+0.0204, +0.0275] | +0.0380 [+0.0328, +0.0432] | -0.0185 [-0.0291, -0.0079] | +0.0437 [+0.0362, +0.0511] | 2.0e-04 | 0.1174 |
| L3-minilm-l6-tbc-l128-onnx-fp32 | +0.0010 [-0.0022, +0.0043] | +0.0010 [-0.0037, +0.0058] | +0.0013 [-0.0088, +0.0115] | -0.0027 [-0.0096, +0.0042] | 0.5569 | 0.1049 |
| L3-minilm-l6-tbc-l128-onnx-int8 | +0.0004 [-0.0029, +0.0037] | +0.0000 [-0.0047, +0.0048] | +0.0023 [-0.0077, +0.0124] | -0.0025 [-0.0093, +0.0044] | 0.8255 | 0.1045 |
| L3-minilm-l6-tbc-l32-onnx-fp32 | -0.0003 [-0.0038, +0.0031] | -0.0024 [-0.0076, +0.0027] | -0.0017 [-0.0121, +0.0089] | -0.0067 [-0.0138, +0.0005] | 0.8482 | 0.1110 |
| L3-minilm-l6-tbc-l32-onnx-int8 | -0.0002 [-0.0036, +0.0032] | -0.0023 [-0.0075, +0.0029] | -0.0014 [-0.0121, +0.0091] | -0.0061 [-0.0133, +0.0011] | 0.9112 | 0.1108 |
| L3-minilm-l6-tbc-l64-onnx-fp32 | +0.0011 [-0.0022, +0.0043] | +0.0009 [-0.0039, +0.0057] | +0.0008 [-0.0093, +0.0110] | -0.0026 [-0.0095, +0.0043] | 0.5345 | 0.1057 |
| L3-minilm-l6-tbc-l64-onnx-int8 | +0.0003 [-0.0030, +0.0035] | -0.0001 [-0.0049, +0.0047] | +0.0011 [-0.0089, +0.0111] | -0.0037 [-0.0106, +0.0032] | 0.8879 | 0.1053 |
| L3-msmarco-minilm-l12 | -0.0008 [-0.0040, +0.0024] | -0.0012 [-0.0059, +0.0035] | +0.0020 [-0.0080, +0.0120] | -0.0066 [-0.0135, +0.0003] | 0.6151 | 0.1035 |
| L3-msmarco-minilm-l6 | +0.0010 [-0.0022, +0.0043] | +0.0010 [-0.0037, +0.0058] | +0.0013 [-0.0088, +0.0115] | -0.0027 [-0.0096, +0.0042] | 0.5569 | 0.1049 |
| L4-readme-h400-s1 | +0.0196 [+0.0156, +0.0236] | +0.0338 [+0.0277, +0.0398] | -0.0212 [-0.0328, -0.0096] | +0.0365 [+0.0284, +0.0444] | 2.0e-04 | 0.1273 |
| L4-readme-h400-s2 | +0.0198 [+0.0158, +0.0236] | +0.0331 [+0.0271, +0.0390] | -0.0228 [-0.0343, -0.0112] | +0.0379 [+0.0300, +0.0457] | 2.0e-04 | 0.1256 |
| L4-readme-h400-s3 | +0.0196 [+0.0156, +0.0236] | +0.0338 [+0.0278, +0.0399] | -0.0201 [-0.0317, -0.0083] | +0.0353 [+0.0272, +0.0433] | 2.0e-04 | 0.1281 |
| L4-readme-s1 | +0.0201 [+0.0161, +0.0240] | +0.0348 [+0.0288, +0.0410] | -0.0213 [-0.0329, -0.0096] | +0.0386 [+0.0308, +0.0465] | 2.0e-04 | 0.1269 |
| L4-readme-s2 | +0.0210 [+0.0171, +0.0249] | +0.0356 [+0.0296, +0.0416] | -0.0241 [-0.0356, -0.0125] | +0.0373 [+0.0294, +0.0451] | 2.0e-04 | 0.1258 |
| L4-readme-s3 | +0.0211 [+0.0172, +0.0250] | +0.0358 [+0.0298, +0.0418] | -0.0218 [-0.0333, -0.0103] | +0.0393 [+0.0315, +0.0471] | 2.0e-04 | 0.1251 |
| L5-fused-lambdamart-s1 | -0.0049 [-0.0083, -0.0015] | -0.0116 [-0.0174, -0.0058] | +0.0244 [+0.0135, +0.0352] | -0.0036 [-0.0107, +0.0036] | 0.0048 | 0.1102 |
| L5-fused-lambdamart-s2 | -0.0053 [-0.0088, -0.0018] | -0.0128 [-0.0186, -0.0070] | +0.0245 [+0.0137, +0.0352] | -0.0074 [-0.0146, -0.0001] | 0.0038 | 0.1126 |
| L5-fused-lambdamart-s3 | -0.0056 [-0.0090, -0.0022] | -0.0134 [-0.0192, -0.0076] | +0.0262 [+0.0153, +0.0370] | -0.0062 [-0.0134, +0.0011] | 0.0022 | 0.1105 |
| L5-lambdamart-cosine-s1 | +0.0216 [+0.0184, +0.0248] | +0.0374 [+0.0325, +0.0423] | -0.0269 [-0.0369, -0.0171] | +0.0385 [+0.0319, +0.0452] | 2.0e-04 | 0.1045 |
| L5-lambdamart-cosine-s2 | +0.0225 [+0.0193, +0.0258] | +0.0386 [+0.0337, +0.0436] | -0.0262 [-0.0362, -0.0163] | +0.0381 [+0.0314, +0.0447] | 2.0e-04 | 0.1045 |
| L5-lambdamart-cosine-s3 | +0.0219 [+0.0187, +0.0252] | +0.0380 [+0.0331, +0.0428] | -0.0278 [-0.0376, -0.0180] | +0.0378 [+0.0311, +0.0444] | 2.0e-04 | 0.1043 |
| L5-lambdamart-noneg-s1 | +0.0056 [+0.0029, +0.0083] | +0.0101 [+0.0061, +0.0141] | +0.0030 [-0.0060, +0.0120] | +0.0107 [+0.0047, +0.0167] | 2.0e-04 | 0.0884 |
| L5-lambdamart-noneg-s2 | +0.0053 [+0.0026, +0.0079] | +0.0107 [+0.0068, +0.0147] | +0.0044 [-0.0046, +0.0135] | +0.0113 [+0.0053, +0.0173] | 2.0e-04 | 0.0876 |
| L5-lambdamart-noneg-s3 | +0.0055 [+0.0028, +0.0081] | +0.0107 [+0.0068, +0.0147] | +0.0048 [-0.0041, +0.0138] | +0.0098 [+0.0038, +0.0158] | 4.0e-04 | 0.0877 |
| L5-lambdamart-s1 | +0.0103 [+0.0075, +0.0131] | +0.0191 [+0.0146, +0.0235] | -0.0040 [-0.0135, +0.0054] | +0.0230 [+0.0167, +0.0295] | 2.0e-04 | 0.0921 |
| L5-lambdamart-s2 | +0.0105 [+0.0077, +0.0134] | +0.0189 [+0.0146, +0.0233] | -0.0040 [-0.0134, +0.0055] | +0.0223 [+0.0160, +0.0287] | 2.0e-04 | 0.0916 |
| L5-lambdamart-s3 | +0.0099 [+0.0070, +0.0127] | +0.0188 [+0.0145, +0.0232] | -0.0027 [-0.0120, +0.0066] | +0.0215 [+0.0153, +0.0280] | 2.0e-04 | 0.0919 |
| L5-train-b-ltr-ce343cba2671764dda2b-s1 | -0.0067 [-0.0100, -0.0034] | -0.0161 [-0.0217, -0.0105] | +0.0352 [+0.0244, +0.0462] | -0.0090 [-0.0161, -0.0020] | 2.0e-04 | 0.1066 |
| L5-train-b-ltr-ce343cba2671764dda2b-s2 | -0.0062 [-0.0095, -0.0029] | -0.0157 [-0.0213, -0.0099] | +0.0345 [+0.0238, +0.0454] | -0.0079 [-0.0150, -0.0009] | 8.0e-04 | 0.1077 |
| L5-train-b-ltr-ce343cba2671764dda2b-s3 | -0.0065 [-0.0098, -0.0032] | -0.0162 [-0.0218, -0.0105] | +0.0315 [+0.0209, +0.0420] | -0.0089 [-0.0160, -0.0018] | 2.0e-04 | 0.1084 |
| L6-teacher | +0.0488 [+0.0446, +0.0532] | +0.0838 [+0.0775, +0.0902] | -0.0522 [-0.0642, -0.0403] | +0.0914 [+0.0831, +0.0999] | 2.0e-04 | 0.1383 |
| L6-teacher-f0 | +0.0468 [+0.0427, +0.0509] | +0.0813 [+0.0752, +0.0875] | -0.0532 [-0.0650, -0.0415] | +0.0912 [+0.0831, +0.0992] | 2.0e-04 | 0.1321 |
| L6-teacher-f1 | +0.0461 [+0.0420, +0.0503] | +0.0787 [+0.0724, +0.0851] | -0.0457 [-0.0578, -0.0338] | +0.0866 [+0.0786, +0.0948] | 2.0e-04 | 0.1345 |
| L7-distilled-s1-original-hybrid-aug-cuda-fp32 | +0.0316 [+0.0275, +0.0358] | +0.0546 [+0.0482, +0.0609] | -0.0436 [-0.0555, -0.0320] | +0.0627 [+0.0544, +0.0709] | 2.0e-04 | 0.1344 |
| L7-distilled-s1-original-hybrid-tbcb-cuda-fp32 | +0.0339 [+0.0298, +0.0380] | +0.0589 [+0.0526, +0.0652] | -0.0408 [-0.0524, -0.0293] | +0.0669 [+0.0587, +0.0750] | 2.0e-04 | 0.1338 |
| L7-distilled-s1-original-hybrid-tbcd-cuda-fp32 | +0.0324 [+0.0282, +0.0366] | +0.0559 [+0.0496, +0.0623] | -0.0434 [-0.0552, -0.0317] | +0.0639 [+0.0558, +0.0720] | 2.0e-04 | 0.1352 |
| L7-distilled-s1-original-judged-cuda-fp32 | +0.0304 [+0.0264, +0.0344] | +0.0531 [+0.0471, +0.0592] | -0.0325 [-0.0439, -0.0209] | +0.0594 [+0.0515, +0.0674] | 2.0e-04 | 0.1306 |
| L7-distilled-s2-original-hybrid-aug-cuda-fp32 | +0.0306 [+0.0264, +0.0348] | +0.0537 [+0.0473, +0.0602] | -0.0392 [-0.0510, -0.0274] | +0.0606 [+0.0525, +0.0689] | 2.0e-04 | 0.1342 |
| L7-distilled-s2-original-hybrid-tbcb-cuda-fp32 | +0.0335 [+0.0294, +0.0377] | +0.0590 [+0.0527, +0.0652] | -0.0444 [-0.0560, -0.0328] | +0.0666 [+0.0583, +0.0748] | 2.0e-04 | 0.1338 |
| L7-distilled-s2-original-hybrid-tbcd-cuda-fp32 | +0.0321 [+0.0280, +0.0364] | +0.0559 [+0.0496, +0.0623] | -0.0458 [-0.0576, -0.0340] | +0.0639 [+0.0558, +0.0720] | 2.0e-04 | 0.1345 |
| L7-distilled-s2-original-judged-cuda-fp32 | +0.0315 [+0.0275, +0.0356] | +0.0543 [+0.0482, +0.0604] | -0.0332 [-0.0449, -0.0215] | +0.0593 [+0.0514, +0.0674] | 2.0e-04 | 0.1311 |
| L7-distilled-s3-original-hybrid-aug-cuda-fp32 | +0.0311 [+0.0269, +0.0353] | +0.0548 [+0.0485, +0.0613] | -0.0432 [-0.0548, -0.0315] | +0.0625 [+0.0544, +0.0706] | 2.0e-04 | 0.1351 |
| L7-distilled-s3-original-hybrid-aug-onnx-l128-b10-fp32-operating-grid-x7b47b796c60af9e0eb18 | +0.0312 [+0.0270, +0.0354] | +0.0548 [+0.0485, +0.0613] | -0.0432 [-0.0549, -0.0314] | +0.0628 [+0.0548, +0.0708] | 2.0e-04 | 0.1353 |
| L7-distilled-s3-original-hybrid-aug-onnx-l128-b10-int8-operating-grid-x7b47b796c60af9e0eb18 | +0.0309 [+0.0267, +0.0351] | +0.0540 [+0.0476, +0.0604] | -0.0377 [-0.0495, -0.0260] | +0.0605 [+0.0523, +0.0686] | 2.0e-04 | 0.1353 |
| L7-distilled-s3-original-hybrid-aug-onnx-l128-b20-fp32-operating-grid-x7b47b796c60af9e0eb18 | +0.0312 [+0.0270, +0.0354] | +0.0548 [+0.0485, +0.0613] | -0.0432 [-0.0549, -0.0314] | +0.0628 [+0.0548, +0.0708] | 2.0e-04 | 0.1353 |
| L7-distilled-s3-original-hybrid-aug-onnx-l128-b20-int8-operating-grid-x7b47b796c60af9e0eb18 | +0.0306 [+0.0264, +0.0348] | +0.0537 [+0.0473, +0.0602] | -0.0412 [-0.0530, -0.0294] | +0.0595 [+0.0514, +0.0676] | 2.0e-04 | 0.1353 |
| L7-distilled-s3-original-hybrid-aug-onnx-l128-b50-fp32-operating-grid-x7b47b796c60af9e0eb18 | +0.0312 [+0.0270, +0.0354] | +0.0548 [+0.0485, +0.0613] | -0.0432 [-0.0549, -0.0314] | +0.0628 [+0.0548, +0.0708] | 2.0e-04 | 0.1353 |
| L7-distilled-s3-original-hybrid-aug-onnx-l128-b50-int8-operating-grid-x7b47b796c60af9e0eb18 | +0.0307 [+0.0264, +0.0349] | +0.0537 [+0.0473, +0.0603] | -0.0412 [-0.0530, -0.0294] | +0.0592 [+0.0512, +0.0673] | 2.0e-04 | 0.1355 |
| L7-distilled-s3-original-hybrid-aug-onnx-l32-b10-fp32-operating-grid-x831425e930e676481ce4 | +0.0266 [+0.0223, +0.0308] | +0.0445 [+0.0381, +0.0510] | -0.0353 [-0.0475, -0.0231] | +0.0520 [+0.0435, +0.0604] | 2.0e-04 | 0.1378 |
| L7-distilled-s3-original-hybrid-aug-onnx-l32-b10-int8-operating-grid-x831425e930e676481ce4 | +0.0269 [+0.0227, +0.0311] | +0.0448 [+0.0384, +0.0514] | -0.0370 [-0.0491, -0.0249] | +0.0500 [+0.0415, +0.0584] | 2.0e-04 | 0.1372 |
| L7-distilled-s3-original-hybrid-aug-onnx-l32-b20-fp32-operating-grid-x831425e930e676481ce4 | +0.0266 [+0.0223, +0.0308] | +0.0445 [+0.0381, +0.0510] | -0.0353 [-0.0475, -0.0231] | +0.0520 [+0.0435, +0.0604] | 2.0e-04 | 0.1378 |
| L7-distilled-s3-original-hybrid-aug-onnx-l32-b20-int8-operating-grid-x831425e930e676481ce4 | +0.0271 [+0.0229, +0.0314] | +0.0454 [+0.0389, +0.0520] | -0.0363 [-0.0486, -0.0241] | +0.0523 [+0.0439, +0.0606] | 2.0e-04 | 0.1372 |
| L7-distilled-s3-original-hybrid-aug-onnx-l32-b50-fp32-operating-grid-x831425e930e676481ce4 | +0.0266 [+0.0223, +0.0308] | +0.0445 [+0.0381, +0.0510] | -0.0353 [-0.0475, -0.0231] | +0.0520 [+0.0435, +0.0604] | 2.0e-04 | 0.1378 |
| L7-distilled-s3-original-hybrid-aug-onnx-l32-b50-int8-operating-grid-x831425e930e676481ce4 | +0.0272 [+0.0230, +0.0314] | +0.0453 [+0.0388, +0.0518] | -0.0363 [-0.0484, -0.0244] | +0.0518 [+0.0434, +0.0601] | 2.0e-04 | 0.1373 |
| L7-distilled-s3-original-hybrid-aug-onnx-l64-b10-fp32-operating-grid-x1b00d91b1dc4affd7ee3 | +0.0311 [+0.0269, +0.0353] | +0.0548 [+0.0485, +0.0613] | -0.0432 [-0.0548, -0.0315] | +0.0625 [+0.0544, +0.0706] | 2.0e-04 | 0.1351 |
| L7-distilled-s3-original-hybrid-aug-onnx-l64-b10-int8-operating-grid-x1b00d91b1dc4affd7ee3 | +0.0306 [+0.0264, +0.0348] | +0.0538 [+0.0475, +0.0602] | -0.0392 [-0.0509, -0.0274] | +0.0606 [+0.0524, +0.0687] | 2.0e-04 | 0.1354 |
| L7-distilled-s3-original-hybrid-aug-onnx-l64-b20-fp32-operating-grid-x1b00d91b1dc4affd7ee3 | +0.0311 [+0.0269, +0.0353] | +0.0548 [+0.0485, +0.0613] | -0.0432 [-0.0548, -0.0315] | +0.0625 [+0.0544, +0.0706] | 2.0e-04 | 0.1351 |
| L7-distilled-s3-original-hybrid-aug-onnx-l64-b20-int8-operating-grid-x1b00d91b1dc4affd7ee3 | +0.0307 [+0.0264, +0.0349] | +0.0536 [+0.0472, +0.0599] | -0.0429 [-0.0547, -0.0310] | +0.0613 [+0.0533, +0.0694] | 2.0e-04 | 0.1357 |
| L7-distilled-s3-original-hybrid-aug-onnx-l64-b50-fp32-operating-grid-x1b00d91b1dc4affd7ee3 | +0.0311 [+0.0269, +0.0353] | +0.0548 [+0.0485, +0.0613] | -0.0432 [-0.0548, -0.0315] | +0.0625 [+0.0544, +0.0706] | 2.0e-04 | 0.1351 |
| L7-distilled-s3-original-hybrid-aug-onnx-l64-b50-int8-operating-grid-x1b00d91b1dc4affd7ee3 | +0.0308 [+0.0265, +0.0350] | +0.0541 [+0.0477, +0.0605] | -0.0412 [-0.0530, -0.0294] | +0.0610 [+0.0530, +0.0691] | 2.0e-04 | 0.1356 |
| L7-distilled-s3-original-hybrid-tbcb-cuda-fp32 | +0.0333 [+0.0292, +0.0375] | +0.0579 [+0.0517, +0.0643] | -0.0400 [-0.0515, -0.0284] | +0.0658 [+0.0576, +0.0740] | 2.0e-04 | 0.1333 |
| L7-distilled-s3-original-hybrid-tbcd-cuda-fp32 | +0.0319 [+0.0277, +0.0361] | +0.0557 [+0.0493, +0.0621] | -0.0430 [-0.0548, -0.0314] | +0.0636 [+0.0555, +0.0716] | 2.0e-04 | 0.1356 |
| L7-distilled-s3-original-judged-cuda-fp32 | +0.0299 [+0.0259, +0.0341] | +0.0526 [+0.0465, +0.0588] | -0.0336 [-0.0452, -0.0220] | +0.0583 [+0.0503, +0.0664] | 2.0e-04 | 0.1318 |
| L7-label-twin-s1-original-hybrid-aug-cuda-fp32 | +0.0140 [+0.0099, +0.0182] | +0.0227 [+0.0162, +0.0292] | -0.0084 [-0.0205, +0.0036] | +0.0272 [+0.0190, +0.0354] | 2.0e-04 | 0.1352 |
| L7-label-twin-s1-original-hybrid-binary-bce-cuda-fp32 | +0.0197 [+0.0155, +0.0239] | +0.0339 [+0.0274, +0.0404] | -0.0192 [-0.0311, -0.0074] | +0.0389 [+0.0305, +0.0471] | 2.0e-04 | 0.1370 |
| L7-label-twin-s1-original-hybrid-class-ce-cuda-fp32 | +0.0122 [+0.0079, +0.0165] | +0.0217 [+0.0149, +0.0285] | -0.0122 [-0.0242, -0.0002] | +0.0256 [+0.0171, +0.0340] | 2.0e-04 | 0.1396 |
| L7-label-twin-s1-original-hybrid-gain-mse-cuda-fp32 | +0.0172 [+0.0129, +0.0214] | +0.0302 [+0.0236, +0.0368] | -0.0154 [-0.0272, -0.0036] | +0.0356 [+0.0273, +0.0439] | 2.0e-04 | 0.1382 |
| L7-label-twin-s2-original-hybrid-aug-cuda-fp32 | +0.0127 [+0.0086, +0.0169] | +0.0215 [+0.0149, +0.0281] | -0.0035 [-0.0155, +0.0084] | +0.0261 [+0.0178, +0.0342] | 2.0e-04 | 0.1354 |
| L7-label-twin-s2-original-hybrid-binary-bce-cuda-fp32 | +0.0199 [+0.0157, +0.0240] | +0.0345 [+0.0280, +0.0410] | -0.0139 [-0.0259, -0.0019] | +0.0380 [+0.0296, +0.0462] | 2.0e-04 | 0.1354 |
| L7-label-twin-s2-original-hybrid-class-ce-cuda-fp32 | +0.0129 [+0.0085, +0.0174] | +0.0217 [+0.0148, +0.0285] | -0.0071 [-0.0193, +0.0051] | +0.0246 [+0.0163, +0.0330] | 2.0e-04 | 0.1425 |
| L7-label-twin-s2-original-hybrid-gain-mse-cuda-fp32 | +0.0159 [+0.0116, +0.0202] | +0.0286 [+0.0220, +0.0353] | -0.0160 [-0.0283, -0.0038] | +0.0345 [+0.0260, +0.0430] | 2.0e-04 | 0.1394 |
| L7-label-twin-s3-original-hybrid-aug-cuda-fp32 | +0.0131 [+0.0089, +0.0173] | +0.0204 [+0.0138, +0.0270] | -0.0007 [-0.0125, +0.0112] | +0.0236 [+0.0155, +0.0316] | 2.0e-04 | 0.1359 |
| L7-label-twin-s3-original-hybrid-binary-bce-cuda-fp32 | +0.0190 [+0.0148, +0.0233] | +0.0329 [+0.0264, +0.0394] | -0.0146 [-0.0264, -0.0028] | +0.0383 [+0.0301, +0.0465] | 2.0e-04 | 0.1364 |
| L7-label-twin-s3-original-hybrid-class-ce-cuda-fp32 | +0.0115 [+0.0072, +0.0158] | +0.0205 [+0.0139, +0.0273] | -0.0032 [-0.0155, +0.0091] | +0.0240 [+0.0156, +0.0323] | 2.0e-04 | 0.1391 |
| L7-label-twin-s3-original-hybrid-gain-mse-cuda-fp32 | +0.0167 [+0.0125, +0.0210] | +0.0282 [+0.0216, +0.0349] | -0.0132 [-0.0252, -0.0012] | +0.0328 [+0.0245, +0.0411] | 2.0e-04 | 0.1393 |

## Paired differences vs L3-bge-reranker-v2-m3 (best L3 on dev)

System minus reference on the same dev queries; 95% CI; two-sided p.

| System | nDCG diff [95% CI] | nDCG@10 diff | Irrelevant@4 diff | Exact-P@4 diff | p (nDCG) | SD_d (nDCG) |
|---|---|---|---|---|---|---|
| L0-random | -0.1126 [-0.1168, -0.1083] | -0.1790 [-0.1851, -0.1729] | +0.1219 [+0.1116, +0.1323] | -0.1964 [-0.2041, -0.1887] | 2.0e-04 | 0.1383 |
| L0-expected-random | -0.1126 [-0.1168, -0.1083] | -0.1790 [-0.1851, -0.1729] | +0.1219 [+0.1116, +0.1323] | -0.1964 [-0.2041, -0.1887] | 2.0e-04 | 0.1383 |
| L1-bm25-tuned | -0.0239 [-0.0275, -0.0204] | -0.0380 [-0.0432, -0.0328] | +0.0185 [+0.0079, +0.0291] | -0.0437 [-0.0511, -0.0362] | 2.0e-04 | 0.1174 |
| L1-bm25-untuned | -0.0356 [-0.0397, -0.0317] | -0.0547 [-0.0604, -0.0490] | +0.0300 [+0.0191, +0.0409] | -0.0618 [-0.0698, -0.0538] | 2.0e-04 | 0.1308 |
| L2-bge-small-zs | -0.0194 [-0.0229, -0.0160] | -0.0295 [-0.0344, -0.0247] | +0.0061 [-0.0043, +0.0167] | -0.0382 [-0.0455, -0.0311] | 2.0e-04 | 0.1111 |
| L2-minilm-l12-zs | -0.0314 [-0.0352, -0.0276] | -0.0483 [-0.0538, -0.0429] | +0.0157 [+0.0051, +0.0265] | -0.0627 [-0.0706, -0.0550] | 2.0e-04 | 0.1235 |
| L3-minilm-l6-tbc-l128-onnx-fp32 | -0.0229 [-0.0258, -0.0200] | -0.0370 [-0.0410, -0.0329] | +0.0198 [+0.0110, +0.0287] | -0.0464 [-0.0524, -0.0404] | 2.0e-04 | 0.0939 |
| L3-minilm-l6-tbc-l128-onnx-int8 | -0.0235 [-0.0265, -0.0207] | -0.0380 [-0.0421, -0.0339] | +0.0208 [+0.0119, +0.0297] | -0.0461 [-0.0522, -0.0402] | 2.0e-04 | 0.0943 |
| L3-minilm-l6-tbc-l32-onnx-fp32 | -0.0243 [-0.0274, -0.0212] | -0.0404 [-0.0450, -0.0360] | +0.0168 [+0.0075, +0.0262] | -0.0503 [-0.0571, -0.0437] | 2.0e-04 | 0.1026 |
| L3-minilm-l6-tbc-l32-onnx-int8 | -0.0241 [-0.0273, -0.0210] | -0.0403 [-0.0448, -0.0358] | +0.0171 [+0.0078, +0.0264] | -0.0497 [-0.0564, -0.0432] | 2.0e-04 | 0.1030 |
| L3-minilm-l6-tbc-l64-onnx-fp32 | -0.0229 [-0.0258, -0.0200] | -0.0371 [-0.0412, -0.0330] | +0.0193 [+0.0104, +0.0282] | -0.0462 [-0.0523, -0.0403] | 2.0e-04 | 0.0938 |
| L3-minilm-l6-tbc-l64-onnx-int8 | -0.0237 [-0.0266, -0.0208] | -0.0381 [-0.0422, -0.0341] | +0.0196 [+0.0106, +0.0285] | -0.0474 [-0.0535, -0.0413] | 2.0e-04 | 0.0941 |
| L3-msmarco-minilm-l12 | -0.0248 [-0.0277, -0.0219] | -0.0392 [-0.0433, -0.0352] | +0.0204 [+0.0119, +0.0292] | -0.0502 [-0.0561, -0.0444] | 2.0e-04 | 0.0934 |
| L3-msmarco-minilm-l6 | -0.0229 [-0.0258, -0.0200] | -0.0370 [-0.0410, -0.0329] | +0.0198 [+0.0110, +0.0287] | -0.0464 [-0.0524, -0.0404] | 2.0e-04 | 0.0939 |
| L4-readme-h400-s1 | -0.0044 [-0.0077, -0.0011] | -0.0042 [-0.0091, +0.0007] | -0.0027 [-0.0125, +0.0071] | -0.0072 [-0.0139, -0.0006] | 0.0093 | 0.1082 |
| L4-readme-h400-s2 | -0.0042 [-0.0075, -0.0009] | -0.0049 [-0.0098, -0.0000] | -0.0043 [-0.0145, +0.0059] | -0.0058 [-0.0124, +0.0009] | 0.0117 | 0.1076 |
| L4-readme-h400-s3 | -0.0044 [-0.0077, -0.0011] | -0.0042 [-0.0091, +0.0007] | -0.0016 [-0.0117, +0.0085] | -0.0083 [-0.0152, -0.0016] | 0.0106 | 0.1083 |
| L4-readme-s1 | -0.0039 [-0.0072, -0.0006] | -0.0032 [-0.0081, +0.0017] | -0.0028 [-0.0128, +0.0072] | -0.0051 [-0.0119, +0.0017] | 0.0205 | 0.1082 |
| L4-readme-s2 | -0.0029 [-0.0063, +0.0004] | -0.0024 [-0.0074, +0.0025] | -0.0056 [-0.0158, +0.0045] | -0.0064 [-0.0133, +0.0004] | 0.0827 | 0.1083 |
| L4-readme-s3 | -0.0028 [-0.0061, +0.0004] | -0.0022 [-0.0070, +0.0026] | -0.0033 [-0.0134, +0.0068] | -0.0043 [-0.0112, +0.0024] | 0.0868 | 0.1066 |
| L5-fused-lambdamart-s1 | -0.0288 [-0.0328, -0.0249] | -0.0496 [-0.0557, -0.0435] | +0.0428 [+0.0318, +0.0540] | -0.0472 [-0.0549, -0.0395] | 2.0e-04 | 0.1283 |
| L5-fused-lambdamart-s2 | -0.0293 [-0.0332, -0.0253] | -0.0508 [-0.0570, -0.0447] | +0.0430 [+0.0318, +0.0541] | -0.0510 [-0.0587, -0.0433] | 2.0e-04 | 0.1297 |
| L5-fused-lambdamart-s3 | -0.0295 [-0.0335, -0.0255] | -0.0514 [-0.0576, -0.0453] | +0.0447 [+0.0335, +0.0560] | -0.0499 [-0.0576, -0.0421] | 2.0e-04 | 0.1290 |
| L5-lambdamart-cosine-s1 | -0.0023 [-0.0057, +0.0010] | -0.0006 [-0.0054, +0.0042] | -0.0084 [-0.0183, +0.0015] | -0.0051 [-0.0121, +0.0018] | 0.1712 | 0.1094 |
| L5-lambdamart-cosine-s2 | -0.0014 [-0.0047, +0.0019] | +0.0006 [-0.0041, +0.0054] | -0.0077 [-0.0178, +0.0024] | -0.0056 [-0.0125, +0.0013] | 0.4200 | 0.1088 |
| L5-lambdamart-cosine-s3 | -0.0020 [-0.0053, +0.0014] | -0.0000 [-0.0048, +0.0047] | -0.0094 [-0.0194, +0.0007] | -0.0059 [-0.0128, +0.0010] | 0.2476 | 0.1092 |
| L5-lambdamart-noneg-s1 | -0.0184 [-0.0220, -0.0147] | -0.0279 [-0.0331, -0.0226] | +0.0215 [+0.0111, +0.0320] | -0.0329 [-0.0404, -0.0254] | 2.0e-04 | 0.1168 |
| L5-lambdamart-noneg-s2 | -0.0187 [-0.0223, -0.0151] | -0.0273 [-0.0325, -0.0220] | +0.0229 [+0.0126, +0.0333] | -0.0324 [-0.0397, -0.0250] | 2.0e-04 | 0.1166 |
| L5-lambdamart-noneg-s3 | -0.0185 [-0.0220, -0.0149] | -0.0273 [-0.0324, -0.0220] | +0.0232 [+0.0130, +0.0336] | -0.0339 [-0.0413, -0.0265] | 2.0e-04 | 0.1158 |
| L5-lambdamart-s1 | -0.0136 [-0.0173, -0.0100] | -0.0189 [-0.0242, -0.0136] | +0.0145 [+0.0038, +0.0252] | -0.0206 [-0.0281, -0.0130] | 2.0e-04 | 0.1184 |
| L5-lambdamart-s2 | -0.0134 [-0.0170, -0.0097] | -0.0191 [-0.0243, -0.0137] | +0.0145 [+0.0039, +0.0253] | -0.0214 [-0.0289, -0.0138] | 2.0e-04 | 0.1187 |
| L5-lambdamart-s3 | -0.0141 [-0.0177, -0.0104] | -0.0192 [-0.0245, -0.0138] | +0.0158 [+0.0051, +0.0263] | -0.0221 [-0.0296, -0.0145] | 2.0e-04 | 0.1184 |
| L5-train-b-ltr-ce343cba2671764dda2b-s1 | -0.0306 [-0.0345, -0.0268] | -0.0541 [-0.0601, -0.0480] | +0.0537 [+0.0427, +0.0648] | -0.0527 [-0.0604, -0.0451] | 2.0e-04 | 0.1251 |
| L5-train-b-ltr-ce343cba2671764dda2b-s2 | -0.0302 [-0.0341, -0.0262] | -0.0537 [-0.0598, -0.0475] | +0.0530 [+0.0420, +0.0641] | -0.0516 [-0.0595, -0.0438] | 2.0e-04 | 0.1281 |
| L5-train-b-ltr-ce343cba2671764dda2b-s3 | -0.0304 [-0.0344, -0.0265] | -0.0542 [-0.0602, -0.0481] | +0.0500 [+0.0389, +0.0612] | -0.0526 [-0.0603, -0.0450] | 2.0e-04 | 0.1272 |
| L6-teacher | +0.0249 [+0.0214, +0.0285] | +0.0458 [+0.0406, +0.0511] | -0.0338 [-0.0444, -0.0232] | +0.0478 [+0.0408, +0.0547] | 2.0e-04 | 0.1143 |
| L6-teacher-f0 | +0.0228 [+0.0194, +0.0263] | +0.0433 [+0.0383, +0.0484] | -0.0347 [-0.0450, -0.0245] | +0.0475 [+0.0407, +0.0543] | 2.0e-04 | 0.1109 |
| L6-teacher-f1 | +0.0222 [+0.0187, +0.0257] | +0.0407 [+0.0355, +0.0459] | -0.0272 [-0.0380, -0.0166] | +0.0429 [+0.0360, +0.0498] | 2.0e-04 | 0.1130 |
| L7-distilled-s1-original-hybrid-aug-cuda-fp32 | +0.0076 [+0.0041, +0.0111] | +0.0166 [+0.0113, +0.0218] | -0.0252 [-0.0355, -0.0148] | +0.0190 [+0.0119, +0.0260] | 2.0e-04 | 0.1123 |
| L7-distilled-s1-original-hybrid-tbcb-cuda-fp32 | +0.0099 [+0.0064, +0.0134] | +0.0209 [+0.0157, +0.0261] | -0.0223 [-0.0326, -0.0121] | +0.0232 [+0.0161, +0.0303] | 2.0e-04 | 0.1144 |
| L7-distilled-s1-original-hybrid-tbcd-cuda-fp32 | +0.0085 [+0.0049, +0.0120] | +0.0180 [+0.0127, +0.0232] | -0.0249 [-0.0355, -0.0143] | +0.0202 [+0.0131, +0.0273] | 2.0e-04 | 0.1137 |
| L7-distilled-s1-original-judged-cuda-fp32 | +0.0065 [+0.0032, +0.0097] | +0.0151 [+0.0103, +0.0199] | -0.0140 [-0.0241, -0.0040] | +0.0158 [+0.0089, +0.0226] | 2.0e-04 | 0.1065 |
| L7-distilled-s2-original-hybrid-aug-cuda-fp32 | +0.0067 [+0.0032, +0.0101] | +0.0157 [+0.0105, +0.0209] | -0.0207 [-0.0313, -0.0103] | +0.0170 [+0.0097, +0.0241] | 2.0e-04 | 0.1121 |
| L7-distilled-s2-original-hybrid-tbcb-cuda-fp32 | +0.0096 [+0.0061, +0.0130] | +0.0210 [+0.0159, +0.0261] | -0.0259 [-0.0363, -0.0156] | +0.0229 [+0.0159, +0.0299] | 2.0e-04 | 0.1135 |
| L7-distilled-s2-original-hybrid-tbcd-cuda-fp32 | +0.0082 [+0.0047, +0.0117] | +0.0179 [+0.0128, +0.0231] | -0.0273 [-0.0378, -0.0168] | +0.0202 [+0.0132, +0.0273] | 2.0e-04 | 0.1123 |
| L7-distilled-s2-original-judged-cuda-fp32 | +0.0076 [+0.0043, +0.0109] | +0.0163 [+0.0114, +0.0212] | -0.0147 [-0.0252, -0.0043] | +0.0157 [+0.0089, +0.0225] | 2.0e-04 | 0.1068 |
| L7-distilled-s3-original-hybrid-aug-cuda-fp32 | +0.0072 [+0.0036, +0.0107] | +0.0168 [+0.0115, +0.0221] | -0.0247 [-0.0354, -0.0141] | +0.0189 [+0.0118, +0.0259] | 2.0e-04 | 0.1140 |
| L7-distilled-s3-original-hybrid-aug-onnx-l128-b10-fp32-operating-grid-x7b47b796c60af9e0eb18 | +0.0072 [+0.0036, +0.0108] | +0.0168 [+0.0115, +0.0221] | -0.0247 [-0.0353, -0.0142] | +0.0191 [+0.0121, +0.0261] | 2.0e-04 | 0.1140 |
| L7-distilled-s3-original-hybrid-aug-onnx-l128-b10-int8-operating-grid-x7b47b796c60af9e0eb18 | +0.0069 [+0.0034, +0.0104] | +0.0160 [+0.0107, +0.0212] | -0.0193 [-0.0299, -0.0088] | +0.0168 [+0.0097, +0.0238] | 2.0e-04 | 0.1142 |
| L7-distilled-s3-original-hybrid-aug-onnx-l128-b20-fp32-operating-grid-x7b47b796c60af9e0eb18 | +0.0072 [+0.0036, +0.0108] | +0.0168 [+0.0115, +0.0221] | -0.0247 [-0.0353, -0.0142] | +0.0191 [+0.0121, +0.0261] | 2.0e-04 | 0.1140 |
| L7-distilled-s3-original-hybrid-aug-onnx-l128-b20-int8-operating-grid-x7b47b796c60af9e0eb18 | +0.0067 [+0.0031, +0.0102] | +0.0157 [+0.0104, +0.0210] | -0.0227 [-0.0332, -0.0123] | +0.0158 [+0.0087, +0.0227] | 2.0e-04 | 0.1146 |
| L7-distilled-s3-original-hybrid-aug-onnx-l128-b50-fp32-operating-grid-x7b47b796c60af9e0eb18 | +0.0072 [+0.0036, +0.0108] | +0.0168 [+0.0115, +0.0221] | -0.0247 [-0.0353, -0.0142] | +0.0191 [+0.0121, +0.0261] | 2.0e-04 | 0.1140 |
| L7-distilled-s3-original-hybrid-aug-onnx-l128-b50-int8-operating-grid-x7b47b796c60af9e0eb18 | +0.0067 [+0.0031, +0.0103] | +0.0158 [+0.0104, +0.0211] | -0.0227 [-0.0332, -0.0122] | +0.0156 [+0.0085, +0.0225] | 2.0e-04 | 0.1146 |
| L7-distilled-s3-original-hybrid-aug-onnx-l32-b10-fp32-operating-grid-x831425e930e676481ce4 | +0.0026 [-0.0011, +0.0063] | +0.0066 [+0.0011, +0.0120] | -0.0168 [-0.0278, -0.0058] | +0.0083 [+0.0009, +0.0157] | 0.1598 | 0.1193 |
| L7-distilled-s3-original-hybrid-aug-onnx-l32-b10-int8-operating-grid-x831425e930e676481ce4 | +0.0030 [-0.0007, +0.0066] | +0.0068 [+0.0014, +0.0122] | -0.0185 [-0.0296, -0.0076] | +0.0063 [-0.0011, +0.0137] | 0.1130 | 0.1182 |
| L7-distilled-s3-original-hybrid-aug-onnx-l32-b20-fp32-operating-grid-x831425e930e676481ce4 | +0.0026 [-0.0011, +0.0063] | +0.0066 [+0.0011, +0.0120] | -0.0168 [-0.0278, -0.0058] | +0.0083 [+0.0009, +0.0157] | 0.1598 | 0.1193 |
| L7-distilled-s3-original-hybrid-aug-onnx-l32-b20-int8-operating-grid-x831425e930e676481ce4 | +0.0032 [-0.0005, +0.0068] | +0.0074 [+0.0020, +0.0128] | -0.0178 [-0.0289, -0.0069] | +0.0086 [+0.0012, +0.0159] | 0.0868 | 0.1181 |
| L7-distilled-s3-original-hybrid-aug-onnx-l32-b50-fp32-operating-grid-x831425e930e676481ce4 | +0.0026 [-0.0011, +0.0063] | +0.0066 [+0.0011, +0.0120] | -0.0168 [-0.0278, -0.0058] | +0.0083 [+0.0009, +0.0157] | 0.1598 | 0.1193 |
| L7-distilled-s3-original-hybrid-aug-onnx-l32-b50-int8-operating-grid-x831425e930e676481ce4 | +0.0032 [-0.0004, +0.0069] | +0.0073 [+0.0019, +0.0127] | -0.0178 [-0.0288, -0.0070] | +0.0081 [+0.0008, +0.0154] | 0.0824 | 0.1182 |
| L7-distilled-s3-original-hybrid-aug-onnx-l64-b10-fp32-operating-grid-x1b00d91b1dc4affd7ee3 | +0.0072 [+0.0036, +0.0107] | +0.0168 [+0.0115, +0.0221] | -0.0247 [-0.0354, -0.0141] | +0.0189 [+0.0118, +0.0259] | 2.0e-04 | 0.1140 |
| L7-distilled-s3-original-hybrid-aug-onnx-l64-b10-int8-operating-grid-x1b00d91b1dc4affd7ee3 | +0.0067 [+0.0031, +0.0102] | +0.0158 [+0.0105, +0.0211] | -0.0207 [-0.0313, -0.0102] | +0.0169 [+0.0099, +0.0239] | 2.0e-04 | 0.1146 |
| L7-distilled-s3-original-hybrid-aug-onnx-l64-b20-fp32-operating-grid-x1b00d91b1dc4affd7ee3 | +0.0072 [+0.0036, +0.0107] | +0.0168 [+0.0115, +0.0221] | -0.0247 [-0.0354, -0.0141] | +0.0189 [+0.0118, +0.0259] | 2.0e-04 | 0.1140 |
| L7-distilled-s3-original-hybrid-aug-onnx-l64-b20-int8-operating-grid-x1b00d91b1dc4affd7ee3 | +0.0067 [+0.0031, +0.0103] | +0.0156 [+0.0103, +0.0209] | -0.0244 [-0.0348, -0.0140] | +0.0177 [+0.0106, +0.0247] | 2.0e-04 | 0.1150 |
| L7-distilled-s3-original-hybrid-aug-onnx-l64-b50-fp32-operating-grid-x1b00d91b1dc4affd7ee3 | +0.0072 [+0.0036, +0.0107] | +0.0168 [+0.0115, +0.0221] | -0.0247 [-0.0354, -0.0141] | +0.0189 [+0.0118, +0.0259] | 2.0e-04 | 0.1140 |
| L7-distilled-s3-original-hybrid-aug-onnx-l64-b50-int8-operating-grid-x1b00d91b1dc4affd7ee3 | +0.0068 [+0.0033, +0.0104] | +0.0161 [+0.0108, +0.0214] | -0.0227 [-0.0332, -0.0122] | +0.0174 [+0.0103, +0.0243] | 2.0e-04 | 0.1150 |
| L7-distilled-s3-original-hybrid-tbcb-cuda-fp32 | +0.0094 [+0.0058, +0.0130] | +0.0199 [+0.0147, +0.0252] | -0.0215 [-0.0318, -0.0111] | +0.0221 [+0.0149, +0.0292] | 2.0e-04 | 0.1154 |
| L7-distilled-s3-original-hybrid-tbcd-cuda-fp32 | +0.0079 [+0.0043, +0.0115] | +0.0177 [+0.0124, +0.0230] | -0.0246 [-0.0352, -0.0140] | +0.0199 [+0.0128, +0.0269] | 2.0e-04 | 0.1148 |
| L7-distilled-s3-original-judged-cuda-fp32 | +0.0060 [+0.0027, +0.0093] | +0.0146 [+0.0098, +0.0194] | -0.0151 [-0.0254, -0.0048] | +0.0147 [+0.0078, +0.0215] | 6.0e-04 | 0.1071 |
| L7-label-twin-s1-original-hybrid-aug-cuda-fp32 | -0.0099 [-0.0136, -0.0062] | -0.0153 [-0.0209, -0.0097] | +0.0100 [-0.0007, +0.0208] | -0.0165 [-0.0238, -0.0092] | 2.0e-04 | 0.1208 |
| L7-label-twin-s1-original-hybrid-binary-bce-cuda-fp32 | -0.0042 [-0.0079, -0.0007] | -0.0041 [-0.0096, +0.0013] | -0.0007 [-0.0116, +0.0101] | -0.0048 [-0.0121, +0.0025] | 0.0208 | 0.1191 |
| L7-label-twin-s1-original-hybrid-class-ce-cuda-fp32 | -0.0117 [-0.0156, -0.0080] | -0.0163 [-0.0221, -0.0106] | +0.0063 [-0.0047, +0.0172] | -0.0181 [-0.0256, -0.0106] | 2.0e-04 | 0.1238 |
| L7-label-twin-s1-original-hybrid-gain-mse-cuda-fp32 | -0.0068 [-0.0105, -0.0031] | -0.0078 [-0.0135, -0.0021] | +0.0031 [-0.0079, +0.0140] | -0.0081 [-0.0153, -0.0008] | 2.0e-04 | 0.1210 |
| L7-label-twin-s2-original-hybrid-aug-cuda-fp32 | -0.0112 [-0.0150, -0.0075] | -0.0165 [-0.0221, -0.0109] | +0.0150 [+0.0041, +0.0258] | -0.0176 [-0.0250, -0.0104] | 2.0e-04 | 0.1201 |
| L7-label-twin-s2-original-hybrid-binary-bce-cuda-fp32 | -0.0041 [-0.0076, -0.0005] | -0.0035 [-0.0089, +0.0019] | +0.0046 [-0.0063, +0.0154] | -0.0057 [-0.0131, +0.0015] | 0.0223 | 0.1169 |
| L7-label-twin-s2-original-hybrid-class-ce-cuda-fp32 | -0.0110 [-0.0149, -0.0073] | -0.0163 [-0.0222, -0.0105] | +0.0114 [+0.0003, +0.0225] | -0.0190 [-0.0266, -0.0115] | 2.0e-04 | 0.1258 |
| L7-label-twin-s2-original-hybrid-gain-mse-cuda-fp32 | -0.0080 [-0.0118, -0.0043] | -0.0094 [-0.0150, -0.0037] | +0.0025 [-0.0086, +0.0135] | -0.0092 [-0.0168, -0.0017] | 2.0e-04 | 0.1215 |
| L7-label-twin-s3-original-hybrid-aug-cuda-fp32 | -0.0108 [-0.0146, -0.0071] | -0.0176 [-0.0234, -0.0119] | +0.0178 [+0.0070, +0.0287] | -0.0201 [-0.0274, -0.0130] | 2.0e-04 | 0.1212 |
| L7-label-twin-s3-original-hybrid-binary-bce-cuda-fp32 | -0.0049 [-0.0086, -0.0013] | -0.0051 [-0.0106, +0.0005] | +0.0039 [-0.0068, +0.0145] | -0.0053 [-0.0126, +0.0019] | 0.0081 | 0.1199 |
| L7-label-twin-s3-original-hybrid-class-ce-cuda-fp32 | -0.0124 [-0.0163, -0.0087] | -0.0175 [-0.0233, -0.0117] | +0.0153 [+0.0040, +0.0265] | -0.0197 [-0.0271, -0.0123] | 2.0e-04 | 0.1246 |
| L7-label-twin-s3-original-hybrid-gain-mse-cuda-fp32 | -0.0072 [-0.0109, -0.0036] | -0.0098 [-0.0155, -0.0041] | +0.0053 [-0.0056, +0.0162] | -0.0108 [-0.0183, -0.0035] | 3.0e-04 | 0.1222 |

## Paired differences vs L4-readme-s2 (L4 comparator, median-dev seed)

System minus reference on the same dev queries; 95% CI; two-sided p.

| System | nDCG diff [95% CI] | nDCG@10 diff | Irrelevant@4 diff | Exact-P@4 diff | p (nDCG) | SD_d (nDCG) |
|---|---|---|---|---|---|---|
| L0-random | -0.1097 [-0.1139, -0.1054] | -0.1766 [-0.1827, -0.1705] | +0.1275 [+0.1173, +0.1379] | -0.1900 [-0.1975, -0.1824] | 2.0e-04 | 0.1367 |
| L0-expected-random | -0.1097 [-0.1139, -0.1054] | -0.1766 [-0.1827, -0.1705] | +0.1275 [+0.1173, +0.1379] | -0.1900 [-0.1975, -0.1824] | 2.0e-04 | 0.1367 |
| L1-bm25-tuned | -0.0210 [-0.0249, -0.0171] | -0.0356 [-0.0416, -0.0296] | +0.0241 [+0.0125, +0.0356] | -0.0373 [-0.0451, -0.0294] | 2.0e-04 | 0.1258 |
| L1-bm25-untuned | -0.0327 [-0.0369, -0.0286] | -0.0522 [-0.0584, -0.0461] | +0.0356 [+0.0239, +0.0474] | -0.0554 [-0.0636, -0.0472] | 2.0e-04 | 0.1363 |
| L2-bge-small-zs | -0.0165 [-0.0201, -0.0128] | -0.0271 [-0.0324, -0.0217] | +0.0117 [+0.0008, +0.0225] | -0.0318 [-0.0393, -0.0243] | 2.0e-04 | 0.1178 |
| L2-minilm-l12-zs | -0.0285 [-0.0323, -0.0246] | -0.0459 [-0.0516, -0.0402] | +0.0213 [+0.0104, +0.0325] | -0.0563 [-0.0643, -0.0484] | 2.0e-04 | 0.1253 |
| L3-bge-reranker-v2-m3 | +0.0029 [-0.0004, +0.0063] | +0.0024 [-0.0025, +0.0074] | +0.0056 [-0.0045, +0.0158] | +0.0064 [-0.0004, +0.0133] | 0.0827 | 0.1083 |
| L3-minilm-l6-tbc-l128-onnx-fp32 | -0.0200 [-0.0232, -0.0168] | -0.0345 [-0.0394, -0.0296] | +0.0254 [+0.0152, +0.0359] | -0.0400 [-0.0469, -0.0332] | 2.0e-04 | 0.1023 |
| L3-minilm-l6-tbc-l128-onnx-int8 | -0.0206 [-0.0238, -0.0174] | -0.0355 [-0.0404, -0.0307] | +0.0264 [+0.0165, +0.0366] | -0.0397 [-0.0467, -0.0329] | 2.0e-04 | 0.1028 |
| L3-minilm-l6-tbc-l32-onnx-fp32 | -0.0213 [-0.0247, -0.0180] | -0.0380 [-0.0431, -0.0329] | +0.0224 [+0.0121, +0.0328] | -0.0439 [-0.0510, -0.0369] | 2.0e-04 | 0.1080 |
| L3-minilm-l6-tbc-l32-onnx-int8 | -0.0212 [-0.0246, -0.0178] | -0.0378 [-0.0430, -0.0327] | +0.0227 [+0.0123, +0.0331] | -0.0433 [-0.0504, -0.0364] | 2.0e-04 | 0.1088 |
| L3-minilm-l6-tbc-l64-onnx-fp32 | -0.0199 [-0.0231, -0.0168] | -0.0347 [-0.0395, -0.0297] | +0.0250 [+0.0147, +0.0354] | -0.0399 [-0.0467, -0.0331] | 2.0e-04 | 0.1021 |
| L3-minilm-l6-tbc-l64-onnx-int8 | -0.0207 [-0.0239, -0.0176] | -0.0357 [-0.0405, -0.0308] | +0.0252 [+0.0151, +0.0354] | -0.0410 [-0.0477, -0.0342] | 2.0e-04 | 0.1026 |
| L3-msmarco-minilm-l12 | -0.0218 [-0.0250, -0.0187] | -0.0368 [-0.0416, -0.0319] | +0.0261 [+0.0161, +0.0360] | -0.0438 [-0.0505, -0.0371] | 2.0e-04 | 0.1010 |
| L3-msmarco-minilm-l6 | -0.0200 [-0.0232, -0.0168] | -0.0345 [-0.0394, -0.0296] | +0.0254 [+0.0152, +0.0359] | -0.0400 [-0.0469, -0.0332] | 2.0e-04 | 0.1023 |
| L4-readme-h400-s1 | -0.0014 [-0.0027, -0.0001] | -0.0018 [-0.0037, +0.0001] | +0.0029 [-0.0023, +0.0081] | -0.0008 [-0.0040, +0.0023] | 0.0299 | 0.0418 |
| L4-readme-h400-s2 | -0.0013 [-0.0026, +0.0001] | -0.0025 [-0.0044, -0.0006] | +0.0013 [-0.0041, +0.0068] | +0.0006 [-0.0026, +0.0039] | 0.0599 | 0.0429 |
| L4-readme-h400-s3 | -0.0014 [-0.0029, -0.0000] | -0.0018 [-0.0038, +0.0003] | +0.0040 [-0.0015, +0.0096] | -0.0020 [-0.0052, +0.0013] | 0.0480 | 0.0458 |
| L4-readme-s1 | -0.0010 [-0.0022, +0.0003] | -0.0007 [-0.0026, +0.0011] | +0.0028 [-0.0022, +0.0079] | +0.0013 [-0.0018, +0.0045] | 0.1367 | 0.0411 |
| L4-readme-s3 | +0.0001 [-0.0012, +0.0014] | +0.0002 [-0.0016, +0.0021] | +0.0023 [-0.0028, +0.0074] | +0.0021 [-0.0010, +0.0051] | 0.8856 | 0.0422 |
| L5-fused-lambdamart-s1 | -0.0259 [-0.0297, -0.0220] | -0.0472 [-0.0530, -0.0413] | +0.0485 [+0.0372, +0.0600] | -0.0408 [-0.0485, -0.0331] | 2.0e-04 | 0.1249 |
| L5-fused-lambdamart-s2 | -0.0263 [-0.0302, -0.0225] | -0.0484 [-0.0544, -0.0424] | +0.0486 [+0.0372, +0.0602] | -0.0447 [-0.0524, -0.0368] | 2.0e-04 | 0.1256 |
| L5-fused-lambdamart-s3 | -0.0266 [-0.0304, -0.0227] | -0.0490 [-0.0549, -0.0430] | +0.0503 [+0.0388, +0.0619] | -0.0435 [-0.0511, -0.0358] | 2.0e-04 | 0.1247 |
| L5-lambdamart-cosine-s1 | +0.0006 [-0.0028, +0.0040] | +0.0019 [-0.0030, +0.0068] | -0.0028 [-0.0131, +0.0075] | +0.0013 [-0.0056, +0.0082] | 0.7393 | 0.1104 |
| L5-lambdamart-cosine-s2 | +0.0015 [-0.0018, +0.0049] | +0.0031 [-0.0017, +0.0079] | -0.0021 [-0.0125, +0.0082] | +0.0008 [-0.0060, +0.0077] | 0.3834 | 0.1100 |
| L5-lambdamart-cosine-s3 | +0.0009 [-0.0024, +0.0044] | +0.0024 [-0.0024, +0.0072] | -0.0037 [-0.0139, +0.0066] | +0.0005 [-0.0063, +0.0074] | 0.5929 | 0.1095 |
| L5-lambdamart-noneg-s1 | -0.0155 [-0.0193, -0.0116] | -0.0255 [-0.0311, -0.0197] | +0.0271 [+0.0159, +0.0383] | -0.0266 [-0.0341, -0.0189] | 2.0e-04 | 0.1236 |
| L5-lambdamart-noneg-s2 | -0.0158 [-0.0196, -0.0119] | -0.0248 [-0.0305, -0.0191] | +0.0286 [+0.0174, +0.0397] | -0.0260 [-0.0336, -0.0183] | 2.0e-04 | 0.1231 |
| L5-lambdamart-noneg-s3 | -0.0156 [-0.0194, -0.0117] | -0.0248 [-0.0305, -0.0190] | +0.0289 [+0.0177, +0.0401] | -0.0275 [-0.0351, -0.0198] | 2.0e-04 | 0.1241 |
| L5-lambdamart-s1 | -0.0107 [-0.0145, -0.0069] | -0.0165 [-0.0220, -0.0109] | +0.0201 [+0.0092, +0.0309] | -0.0142 [-0.0216, -0.0069] | 2.0e-04 | 0.1204 |
| L5-lambdamart-s2 | -0.0105 [-0.0142, -0.0067] | -0.0166 [-0.0220, -0.0111] | +0.0201 [+0.0093, +0.0308] | -0.0150 [-0.0224, -0.0076] | 2.0e-04 | 0.1202 |
| L5-lambdamart-s3 | -0.0111 [-0.0149, -0.0074] | -0.0167 [-0.0221, -0.0113] | +0.0214 [+0.0106, +0.0322] | -0.0157 [-0.0231, -0.0083] | 2.0e-04 | 0.1204 |
| L5-train-b-ltr-ce343cba2671764dda2b-s1 | -0.0277 [-0.0316, -0.0237] | -0.0516 [-0.0577, -0.0455] | +0.0593 [+0.0478, +0.0710] | -0.0463 [-0.0539, -0.0387] | 2.0e-04 | 0.1269 |
| L5-train-b-ltr-ce343cba2671764dda2b-s2 | -0.0272 [-0.0312, -0.0232] | -0.0512 [-0.0573, -0.0450] | +0.0586 [+0.0467, +0.0706] | -0.0452 [-0.0530, -0.0373] | 2.0e-04 | 0.1287 |
| L5-train-b-ltr-ce343cba2671764dda2b-s3 | -0.0275 [-0.0315, -0.0235] | -0.0517 [-0.0578, -0.0456] | +0.0556 [+0.0439, +0.0673] | -0.0462 [-0.0539, -0.0385] | 2.0e-04 | 0.1276 |
| L6-teacher | +0.0278 [+0.0244, +0.0313] | +0.0482 [+0.0433, +0.0532] | -0.0281 [-0.0385, -0.0178] | +0.0541 [+0.0474, +0.0610] | 2.0e-04 | 0.1109 |
| L6-teacher-f0 | +0.0258 [+0.0224, +0.0291] | +0.0458 [+0.0409, +0.0507] | -0.0291 [-0.0391, -0.0190] | +0.0539 [+0.0471, +0.0608] | 2.0e-04 | 0.1090 |
| L6-teacher-f1 | +0.0251 [+0.0217, +0.0285] | +0.0431 [+0.0382, +0.0481] | -0.0216 [-0.0320, -0.0111] | +0.0493 [+0.0426, +0.0561] | 2.0e-04 | 0.1109 |
| L7-distilled-s1-original-hybrid-aug-cuda-fp32 | +0.0106 [+0.0079, +0.0132] | +0.0190 [+0.0151, +0.0229] | -0.0195 [-0.0282, -0.0109] | +0.0254 [+0.0197, +0.0310] | 2.0e-04 | 0.0856 |
| L7-distilled-s1-original-hybrid-tbcb-cuda-fp32 | +0.0129 [+0.0101, +0.0156] | +0.0233 [+0.0192, +0.0274] | -0.0167 [-0.0258, -0.0076] | +0.0296 [+0.0238, +0.0355] | 2.0e-04 | 0.0904 |
| L7-distilled-s1-original-hybrid-tbcd-cuda-fp32 | +0.0114 [+0.0087, +0.0141] | +0.0204 [+0.0164, +0.0244] | -0.0193 [-0.0283, -0.0105] | +0.0266 [+0.0209, +0.0324] | 2.0e-04 | 0.0881 |
| L7-distilled-s1-original-judged-cuda-fp32 | +0.0094 [+0.0069, +0.0119] | +0.0176 [+0.0139, +0.0213] | -0.0084 [-0.0166, -0.0001] | +0.0221 [+0.0167, +0.0277] | 2.0e-04 | 0.0813 |
| L7-distilled-s2-original-hybrid-aug-cuda-fp32 | +0.0096 [+0.0069, +0.0122] | +0.0182 [+0.0143, +0.0221] | -0.0151 [-0.0238, -0.0065] | +0.0233 [+0.0177, +0.0291] | 2.0e-04 | 0.0857 |
| L7-distilled-s2-original-hybrid-tbcb-cuda-fp32 | +0.0125 [+0.0097, +0.0152] | +0.0234 [+0.0193, +0.0275] | -0.0203 [-0.0295, -0.0112] | +0.0293 [+0.0235, +0.0351] | 2.0e-04 | 0.0895 |
| L7-distilled-s2-original-hybrid-tbcd-cuda-fp32 | +0.0111 [+0.0085, +0.0138] | +0.0204 [+0.0165, +0.0243] | -0.0216 [-0.0305, -0.0128] | +0.0266 [+0.0209, +0.0324] | 2.0e-04 | 0.0876 |
| L7-distilled-s2-original-judged-cuda-fp32 | +0.0105 [+0.0079, +0.0131] | +0.0187 [+0.0150, +0.0225] | -0.0091 [-0.0178, -0.0005] | +0.0221 [+0.0165, +0.0277] | 2.0e-04 | 0.0823 |
| L7-distilled-s3-original-hybrid-aug-cuda-fp32 | +0.0101 [+0.0074, +0.0127] | +0.0193 [+0.0153, +0.0232] | -0.0191 [-0.0280, -0.0102] | +0.0253 [+0.0196, +0.0309] | 2.0e-04 | 0.0850 |
| L7-distilled-s3-original-hybrid-aug-onnx-l128-b10-fp32-operating-grid-x7b47b796c60af9e0eb18 | +0.0101 [+0.0075, +0.0128] | +0.0193 [+0.0153, +0.0232] | -0.0191 [-0.0280, -0.0101] | +0.0255 [+0.0199, +0.0312] | 2.0e-04 | 0.0854 |
| L7-distilled-s3-original-hybrid-aug-onnx-l128-b10-int8-operating-grid-x7b47b796c60af9e0eb18 | +0.0099 [+0.0072, +0.0125] | +0.0184 [+0.0144, +0.0224] | -0.0136 [-0.0228, -0.0047] | +0.0232 [+0.0175, +0.0289] | 2.0e-04 | 0.0858 |
| L7-distilled-s3-original-hybrid-aug-onnx-l128-b20-fp32-operating-grid-x7b47b796c60af9e0eb18 | +0.0101 [+0.0075, +0.0128] | +0.0193 [+0.0153, +0.0232] | -0.0191 [-0.0280, -0.0101] | +0.0255 [+0.0199, +0.0312] | 2.0e-04 | 0.0854 |
| L7-distilled-s3-original-hybrid-aug-onnx-l128-b20-int8-operating-grid-x7b47b796c60af9e0eb18 | +0.0096 [+0.0069, +0.0123] | +0.0182 [+0.0141, +0.0222] | -0.0171 [-0.0260, -0.0084] | +0.0222 [+0.0166, +0.0280] | 2.0e-04 | 0.0869 |
| L7-distilled-s3-original-hybrid-aug-onnx-l128-b50-fp32-operating-grid-x7b47b796c60af9e0eb18 | +0.0101 [+0.0075, +0.0128] | +0.0193 [+0.0153, +0.0232] | -0.0191 [-0.0280, -0.0101] | +0.0255 [+0.0199, +0.0312] | 2.0e-04 | 0.0854 |
| L7-distilled-s3-original-hybrid-aug-onnx-l128-b50-int8-operating-grid-x7b47b796c60af9e0eb18 | +0.0096 [+0.0069, +0.0124] | +0.0182 [+0.0142, +0.0222] | -0.0171 [-0.0259, -0.0082] | +0.0220 [+0.0163, +0.0277] | 2.0e-04 | 0.0871 |
| L7-distilled-s3-original-hybrid-aug-onnx-l32-b10-fp32-operating-grid-x831425e930e676481ce4 | +0.0056 [+0.0027, +0.0084] | +0.0090 [+0.0048, +0.0132] | -0.0112 [-0.0205, -0.0018] | +0.0147 [+0.0088, +0.0207] | 2.0e-04 | 0.0916 |
| L7-distilled-s3-original-hybrid-aug-onnx-l32-b10-int8-operating-grid-x831425e930e676481ce4 | +0.0059 [+0.0031, +0.0087] | +0.0093 [+0.0051, +0.0135] | -0.0129 [-0.0224, -0.0036] | +0.0127 [+0.0066, +0.0189] | 4.0e-04 | 0.0918 |
| L7-distilled-s3-original-hybrid-aug-onnx-l32-b20-fp32-operating-grid-x831425e930e676481ce4 | +0.0056 [+0.0027, +0.0084] | +0.0090 [+0.0048, +0.0132] | -0.0112 [-0.0205, -0.0018] | +0.0147 [+0.0088, +0.0207] | 2.0e-04 | 0.0916 |
| L7-distilled-s3-original-hybrid-aug-onnx-l32-b20-int8-operating-grid-x831425e930e676481ce4 | +0.0061 [+0.0033, +0.0090] | +0.0098 [+0.0056, +0.0141] | -0.0122 [-0.0217, -0.0028] | +0.0150 [+0.0090, +0.0211] | 2.0e-04 | 0.0927 |
| L7-distilled-s3-original-hybrid-aug-onnx-l32-b50-fp32-operating-grid-x831425e930e676481ce4 | +0.0056 [+0.0027, +0.0084] | +0.0090 [+0.0048, +0.0132] | -0.0112 [-0.0205, -0.0018] | +0.0147 [+0.0088, +0.0207] | 2.0e-04 | 0.0916 |
| L7-distilled-s3-original-hybrid-aug-onnx-l32-b50-int8-operating-grid-x831425e930e676481ce4 | +0.0062 [+0.0033, +0.0090] | +0.0097 [+0.0054, +0.0140] | -0.0122 [-0.0215, -0.0028] | +0.0145 [+0.0085, +0.0206] | 2.0e-04 | 0.0929 |
| L7-distilled-s3-original-hybrid-aug-onnx-l64-b10-fp32-operating-grid-x1b00d91b1dc4affd7ee3 | +0.0101 [+0.0074, +0.0127] | +0.0193 [+0.0153, +0.0232] | -0.0191 [-0.0280, -0.0102] | +0.0253 [+0.0196, +0.0309] | 2.0e-04 | 0.0850 |
| L7-distilled-s3-original-hybrid-aug-onnx-l64-b10-int8-operating-grid-x1b00d91b1dc4affd7ee3 | +0.0096 [+0.0069, +0.0123] | +0.0183 [+0.0142, +0.0223] | -0.0151 [-0.0242, -0.0061] | +0.0233 [+0.0178, +0.0289] | 2.0e-04 | 0.0865 |
| L7-distilled-s3-original-hybrid-aug-onnx-l64-b20-fp32-operating-grid-x1b00d91b1dc4affd7ee3 | +0.0101 [+0.0074, +0.0127] | +0.0193 [+0.0153, +0.0232] | -0.0191 [-0.0280, -0.0102] | +0.0253 [+0.0196, +0.0309] | 2.0e-04 | 0.0850 |
| L7-distilled-s3-original-hybrid-aug-onnx-l64-b20-int8-operating-grid-x1b00d91b1dc4affd7ee3 | +0.0096 [+0.0069, +0.0124] | +0.0180 [+0.0140, +0.0221] | -0.0188 [-0.0276, -0.0100] | +0.0241 [+0.0184, +0.0298] | 2.0e-04 | 0.0873 |
| L7-distilled-s3-original-hybrid-aug-onnx-l64-b50-fp32-operating-grid-x1b00d91b1dc4affd7ee3 | +0.0101 [+0.0074, +0.0127] | +0.0193 [+0.0153, +0.0232] | -0.0191 [-0.0280, -0.0102] | +0.0253 [+0.0196, +0.0309] | 2.0e-04 | 0.0850 |
| L7-distilled-s3-original-hybrid-aug-onnx-l64-b50-int8-operating-grid-x1b00d91b1dc4affd7ee3 | +0.0098 [+0.0070, +0.0125] | +0.0185 [+0.0145, +0.0226] | -0.0171 [-0.0260, -0.0082] | +0.0238 [+0.0181, +0.0295] | 2.0e-04 | 0.0874 |
| L7-distilled-s3-original-hybrid-tbcb-cuda-fp32 | +0.0123 [+0.0096, +0.0151] | +0.0224 [+0.0182, +0.0265] | -0.0159 [-0.0250, -0.0068] | +0.0285 [+0.0228, +0.0342] | 2.0e-04 | 0.0897 |
| L7-distilled-s3-original-hybrid-tbcd-cuda-fp32 | +0.0109 [+0.0082, +0.0136] | +0.0201 [+0.0161, +0.0242] | -0.0189 [-0.0278, -0.0099] | +0.0263 [+0.0206, +0.0321] | 2.0e-04 | 0.0888 |
| L7-distilled-s3-original-judged-cuda-fp32 | +0.0089 [+0.0064, +0.0115] | +0.0171 [+0.0133, +0.0209] | -0.0095 [-0.0178, -0.0012] | +0.0211 [+0.0156, +0.0266] | 2.0e-04 | 0.0833 |
| L7-label-twin-s1-original-hybrid-aug-cuda-fp32 | -0.0070 [-0.0101, -0.0038] | -0.0129 [-0.0176, -0.0082] | +0.0157 [+0.0058, +0.0255] | -0.0101 [-0.0164, -0.0038] | 2.0e-04 | 0.1020 |
| L7-label-twin-s1-original-hybrid-binary-bce-cuda-fp32 | -0.0013 [-0.0043, +0.0017] | -0.0017 [-0.0062, +0.0028] | +0.0049 [-0.0047, +0.0144] | +0.0016 [-0.0047, +0.0079] | 0.3854 | 0.0966 |
| L7-label-twin-s1-original-hybrid-class-ce-cuda-fp32 | -0.0088 [-0.0120, -0.0056] | -0.0139 [-0.0188, -0.0090] | +0.0119 [+0.0018, +0.0218] | -0.0117 [-0.0183, -0.0052] | 2.0e-04 | 0.1044 |
| L7-label-twin-s1-original-hybrid-gain-mse-cuda-fp32 | -0.0038 [-0.0070, -0.0007] | -0.0054 [-0.0100, -0.0007] | +0.0087 [-0.0009, +0.0183] | -0.0017 [-0.0080, +0.0046] | 0.0151 | 0.1002 |
| L7-label-twin-s2-original-hybrid-aug-cuda-fp32 | -0.0083 [-0.0114, -0.0051] | -0.0141 [-0.0188, -0.0094] | +0.0206 [+0.0106, +0.0306] | -0.0112 [-0.0176, -0.0048] | 2.0e-04 | 0.1017 |
| L7-label-twin-s2-original-hybrid-binary-bce-cuda-fp32 | -0.0011 [-0.0041, +0.0018] | -0.0011 [-0.0055, +0.0033] | +0.0102 [+0.0007, +0.0197] | +0.0007 [-0.0055, +0.0070] | 0.4392 | 0.0948 |
| L7-label-twin-s2-original-hybrid-class-ce-cuda-fp32 | -0.0081 [-0.0114, -0.0048] | -0.0139 [-0.0189, -0.0089] | +0.0170 [+0.0070, +0.0272] | -0.0126 [-0.0193, -0.0060] | 2.0e-04 | 0.1056 |
| L7-label-twin-s2-original-hybrid-gain-mse-cuda-fp32 | -0.0051 [-0.0082, -0.0020] | -0.0069 [-0.0116, -0.0023] | +0.0081 [-0.0016, +0.0178] | -0.0028 [-0.0092, +0.0036] | 0.0018 | 0.0999 |
| L7-label-twin-s3-original-hybrid-aug-cuda-fp32 | -0.0079 [-0.0110, -0.0048] | -0.0152 [-0.0200, -0.0104] | +0.0234 [+0.0137, +0.0334] | -0.0137 [-0.0199, -0.0074] | 2.0e-04 | 0.1023 |
| L7-label-twin-s3-original-hybrid-binary-bce-cuda-fp32 | -0.0020 [-0.0050, +0.0010] | -0.0026 [-0.0071, +0.0018] | +0.0095 [-0.0000, +0.0189] | +0.0011 [-0.0049, +0.0071] | 0.1978 | 0.0966 |
| L7-label-twin-s3-original-hybrid-class-ce-cuda-fp32 | -0.0095 [-0.0128, -0.0063] | -0.0150 [-0.0200, -0.0101] | +0.0209 [+0.0108, +0.0310] | -0.0133 [-0.0200, -0.0068] | 2.0e-04 | 0.1054 |
| L7-label-twin-s3-original-hybrid-gain-mse-cuda-fp32 | -0.0043 [-0.0074, -0.0012] | -0.0073 [-0.0121, -0.0026] | +0.0109 [+0.0012, +0.0207] | -0.0044 [-0.0108, +0.0019] | 0.0073 | 0.1012 |

## Ablation 10: the four gain tables

Full-list nDCG under each table; gap = corrected minus swapped. The linear gap's CI is a paired bootstrap of the same run under the two tables.

| System | linear_corrected | linear_swapped | exp_corrected | exp_swapped | Gap, linear [95% CI] | Gap, exp | Gap, linear, nDCG@10 |
|---|---|---|---|---|---|---|---|
| L0-expected-random | 0.7432 | 0.7100 | 0.7324 | 0.7072 | +0.0331 [+0.0316, +0.0347] | +0.0252 | +0.0360 |
| L0-random | 0.7432 | 0.7100 | 0.7324 | 0.7072 | +0.0331 [+0.0316, +0.0347] | +0.0252 | +0.0360 |
| L1-bm25-tuned | 0.8318 | 0.8123 | 0.8251 | 0.8102 | +0.0195 [+0.0181, +0.0210] | +0.0149 | +0.0199 |
| L1-bm25-untuned | 0.8201 | 0.7991 | 0.8129 | 0.7968 | +0.0211 [+0.0196, +0.0225] | +0.0160 | +0.0217 |
| L2-bge-small-zs | 0.8364 | 0.8146 | 0.8294 | 0.8127 | +0.0218 [+0.0204, +0.0232] | +0.0166 | +0.0234 |
| L2-minilm-l12-zs | 0.8244 | 0.8002 | 0.8167 | 0.7982 | +0.0242 [+0.0228, +0.0257] | +0.0184 | +0.0265 |
| L3-bge-reranker-v2-m3 | 0.8558 | 0.8382 | 0.8500 | 0.8366 | +0.0176 [+0.0163, +0.0190] | +0.0134 | +0.0182 |
| L3-minilm-l6-tbc-l128-onnx-fp32 | 0.8329 | 0.8118 | 0.8259 | 0.8098 | +0.0211 [+0.0197, +0.0225] | +0.0161 | +0.0221 |
| L3-minilm-l6-tbc-l128-onnx-int8 | 0.8322 | 0.8111 | 0.8253 | 0.8091 | +0.0212 [+0.0197, +0.0226] | +0.0162 | +0.0222 |
| L3-minilm-l6-tbc-l32-onnx-fp32 | 0.8315 | 0.8101 | 0.8245 | 0.8081 | +0.0214 [+0.0200, +0.0229] | +0.0164 | +0.0229 |
| L3-minilm-l6-tbc-l32-onnx-int8 | 0.8316 | 0.8102 | 0.8246 | 0.8083 | +0.0214 [+0.0200, +0.0229] | +0.0163 | +0.0229 |
| L3-minilm-l6-tbc-l64-onnx-fp32 | 0.8329 | 0.8119 | 0.8260 | 0.8100 | +0.0210 [+0.0195, +0.0224] | +0.0160 | +0.0221 |
| L3-minilm-l6-tbc-l64-onnx-int8 | 0.8321 | 0.8109 | 0.8252 | 0.8090 | +0.0212 [+0.0197, +0.0226] | +0.0162 | +0.0221 |
| L3-msmarco-minilm-l12 | 0.8310 | 0.8098 | 0.8241 | 0.8078 | +0.0212 [+0.0198, +0.0227] | +0.0162 | +0.0223 |
| L3-msmarco-minilm-l6 | 0.8329 | 0.8118 | 0.8259 | 0.8098 | +0.0211 [+0.0197, +0.0225] | +0.0161 | +0.0221 |
| L4-readme-h400-s1 | 0.8514 | 0.8322 | 0.8453 | 0.8306 | +0.0192 [+0.0179, +0.0206] | +0.0147 | +0.0199 |
| L4-readme-h400-s2 | 0.8516 | 0.8323 | 0.8454 | 0.8307 | +0.0193 [+0.0180, +0.0207] | +0.0148 | +0.0202 |
| L4-readme-h400-s3 | 0.8514 | 0.8323 | 0.8453 | 0.8307 | +0.0191 [+0.0178, +0.0205] | +0.0146 | +0.0197 |
| L4-readme-s1 | 0.8519 | 0.8327 | 0.8458 | 0.8311 | +0.0192 [+0.0178, +0.0206] | +0.0146 | +0.0198 |
| L4-readme-s2 | 0.8528 | 0.8337 | 0.8467 | 0.8321 | +0.0191 [+0.0178, +0.0205] | +0.0146 | +0.0199 |
| L4-readme-s3 | 0.8529 | 0.8342 | 0.8469 | 0.8326 | +0.0187 [+0.0174, +0.0201] | +0.0143 | +0.0193 |
| L5-fused-lambdamart-s1 | 0.8269 | 0.8066 | 0.8201 | 0.8046 | +0.0203 [+0.0189, +0.0218] | +0.0155 | +0.0211 |
| L5-fused-lambdamart-s2 | 0.8265 | 0.8060 | 0.8197 | 0.8040 | +0.0205 [+0.0191, +0.0220] | +0.0157 | +0.0214 |
| L5-fused-lambdamart-s3 | 0.8263 | 0.8057 | 0.8194 | 0.8037 | +0.0205 [+0.0191, +0.0220] | +0.0157 | +0.0214 |
| L5-lambdamart-cosine-s1 | 0.8534 | 0.8354 | 0.8475 | 0.8337 | +0.0181 [+0.0167, +0.0194] | +0.0138 | +0.0184 |
| L5-lambdamart-cosine-s2 | 0.8544 | 0.8364 | 0.8484 | 0.8347 | +0.0180 [+0.0166, +0.0193] | +0.0137 | +0.0184 |
| L5-lambdamart-cosine-s3 | 0.8538 | 0.8356 | 0.8478 | 0.8339 | +0.0181 [+0.0168, +0.0195] | +0.0139 | +0.0186 |
| L5-lambdamart-noneg-s1 | 0.8374 | 0.8187 | 0.8310 | 0.8167 | +0.0187 [+0.0174, +0.0201] | +0.0143 | +0.0188 |
| L5-lambdamart-noneg-s2 | 0.8371 | 0.8182 | 0.8307 | 0.8163 | +0.0189 [+0.0175, +0.0203] | +0.0144 | +0.0189 |
| L5-lambdamart-noneg-s3 | 0.8373 | 0.8184 | 0.8309 | 0.8165 | +0.0189 [+0.0175, +0.0203] | +0.0144 | +0.0189 |
| L5-lambdamart-s1 | 0.8421 | 0.8239 | 0.8359 | 0.8220 | +0.0183 [+0.0169, +0.0197] | +0.0140 | +0.0184 |
| L5-lambdamart-s2 | 0.8424 | 0.8241 | 0.8362 | 0.8222 | +0.0183 [+0.0169, +0.0197] | +0.0140 | +0.0184 |
| L5-lambdamart-s3 | 0.8417 | 0.8233 | 0.8354 | 0.8214 | +0.0185 [+0.0171, +0.0199] | +0.0141 | +0.0185 |
| L5-train-b-ltr-ce343cba2671764dda2b-s1 | 0.8251 | 0.8047 | 0.8183 | 0.8027 | +0.0204 [+0.0190, +0.0219] | +0.0156 | +0.0212 |
| L5-train-b-ltr-ce343cba2671764dda2b-s2 | 0.8256 | 0.8054 | 0.8188 | 0.8034 | +0.0202 [+0.0188, +0.0217] | +0.0155 | +0.0211 |
| L5-train-b-ltr-ce343cba2671764dda2b-s3 | 0.8253 | 0.8050 | 0.8185 | 0.8030 | +0.0204 [+0.0189, +0.0218] | +0.0156 | +0.0213 |
| L6-teacher | 0.8807 | 0.8644 | 0.8757 | 0.8633 | +0.0163 [+0.0151, +0.0176] | +0.0124 | +0.0176 |
| L6-teacher-f0 | 0.8786 | 0.8620 | 0.8735 | 0.8608 | +0.0166 [+0.0154, +0.0179] | +0.0127 | +0.0179 |
| L6-teacher-f1 | 0.8779 | 0.8615 | 0.8729 | 0.8604 | +0.0164 [+0.0152, +0.0177] | +0.0125 | +0.0178 |
| L7-distilled-s1-original-hybrid-aug-cuda-fp32 | 0.8634 | 0.8440 | 0.8575 | 0.8427 | +0.0194 [+0.0180, +0.0207] | +0.0148 | +0.0213 |
| L7-distilled-s1-original-hybrid-tbcb-cuda-fp32 | 0.8657 | 0.8467 | 0.8599 | 0.8454 | +0.0190 [+0.0177, +0.0203] | +0.0145 | +0.0209 |
| L7-distilled-s1-original-hybrid-tbcd-cuda-fp32 | 0.8643 | 0.8450 | 0.8583 | 0.8437 | +0.0192 [+0.0179, +0.0206] | +0.0147 | +0.0213 |
| L7-distilled-s1-original-judged-cuda-fp32 | 0.8622 | 0.8439 | 0.8565 | 0.8424 | +0.0184 [+0.0170, +0.0197] | +0.0140 | +0.0193 |
| L7-distilled-s2-original-hybrid-aug-cuda-fp32 | 0.8624 | 0.8430 | 0.8565 | 0.8416 | +0.0194 [+0.0181, +0.0208] | +0.0148 | +0.0212 |
| L7-distilled-s2-original-hybrid-tbcb-cuda-fp32 | 0.8653 | 0.8464 | 0.8595 | 0.8451 | +0.0190 [+0.0177, +0.0203] | +0.0145 | +0.0206 |
| L7-distilled-s2-original-hybrid-tbcd-cuda-fp32 | 0.8640 | 0.8447 | 0.8581 | 0.8433 | +0.0193 [+0.0180, +0.0207] | +0.0147 | +0.0211 |
| L7-distilled-s2-original-judged-cuda-fp32 | 0.8634 | 0.8453 | 0.8577 | 0.8439 | +0.0181 [+0.0168, +0.0194] | +0.0138 | +0.0190 |
| L7-distilled-s3-original-hybrid-aug-cuda-fp32 | 0.8629 | 0.8435 | 0.8569 | 0.8421 | +0.0195 [+0.0181, +0.0208] | +0.0149 | +0.0212 |
| L7-distilled-s3-original-hybrid-aug-onnx-l128-b10-fp32-operating-grid-x7b47b796c60af9e0eb18 | 0.8630 | 0.8436 | 0.8570 | 0.8422 | +0.0194 [+0.0181, +0.0208] | +0.0148 | +0.0212 |
| L7-distilled-s3-original-hybrid-aug-onnx-l128-b10-int8-operating-grid-x7b47b796c60af9e0eb18 | 0.8627 | 0.8432 | 0.8567 | 0.8418 | +0.0195 [+0.0182, +0.0209] | +0.0149 | +0.0212 |
| L7-distilled-s3-original-hybrid-aug-onnx-l128-b20-fp32-operating-grid-x7b47b796c60af9e0eb18 | 0.8630 | 0.8436 | 0.8570 | 0.8422 | +0.0194 [+0.0181, +0.0208] | +0.0148 | +0.0212 |
| L7-distilled-s3-original-hybrid-aug-onnx-l128-b20-int8-operating-grid-x7b47b796c60af9e0eb18 | 0.8624 | 0.8430 | 0.8565 | 0.8417 | +0.0194 [+0.0181, +0.0208] | +0.0148 | +0.0212 |
| L7-distilled-s3-original-hybrid-aug-onnx-l128-b50-fp32-operating-grid-x7b47b796c60af9e0eb18 | 0.8630 | 0.8436 | 0.8570 | 0.8422 | +0.0194 [+0.0181, +0.0208] | +0.0148 | +0.0212 |
| L7-distilled-s3-original-hybrid-aug-onnx-l128-b50-int8-operating-grid-x7b47b796c60af9e0eb18 | 0.8625 | 0.8431 | 0.8565 | 0.8417 | +0.0194 [+0.0181, +0.0207] | +0.0148 | +0.0211 |
| L7-distilled-s3-original-hybrid-aug-onnx-l32-b10-fp32-operating-grid-x831425e930e676481ce4 | 0.8584 | 0.8385 | 0.8523 | 0.8371 | +0.0199 [+0.0186, +0.0213] | +0.0152 | +0.0222 |
| L7-distilled-s3-original-hybrid-aug-onnx-l32-b10-int8-operating-grid-x831425e930e676481ce4 | 0.8587 | 0.8388 | 0.8526 | 0.8374 | +0.0199 [+0.0185, +0.0213] | +0.0152 | +0.0221 |
| L7-distilled-s3-original-hybrid-aug-onnx-l32-b20-fp32-operating-grid-x831425e930e676481ce4 | 0.8584 | 0.8385 | 0.8523 | 0.8371 | +0.0199 [+0.0186, +0.0213] | +0.0152 | +0.0222 |
| L7-distilled-s3-original-hybrid-aug-onnx-l32-b20-int8-operating-grid-x831425e930e676481ce4 | 0.8590 | 0.8392 | 0.8529 | 0.8379 | +0.0197 [+0.0184, +0.0211] | +0.0150 | +0.0219 |
| L7-distilled-s3-original-hybrid-aug-onnx-l32-b50-fp32-operating-grid-x831425e930e676481ce4 | 0.8584 | 0.8385 | 0.8523 | 0.8371 | +0.0199 [+0.0186, +0.0213] | +0.0152 | +0.0222 |
| L7-distilled-s3-original-hybrid-aug-onnx-l32-b50-int8-operating-grid-x831425e930e676481ce4 | 0.8590 | 0.8393 | 0.8529 | 0.8379 | +0.0197 [+0.0184, +0.0211] | +0.0151 | +0.0219 |
| L7-distilled-s3-original-hybrid-aug-onnx-l64-b10-fp32-operating-grid-x1b00d91b1dc4affd7ee3 | 0.8629 | 0.8435 | 0.8569 | 0.8421 | +0.0195 [+0.0181, +0.0208] | +0.0149 | +0.0212 |
| L7-distilled-s3-original-hybrid-aug-onnx-l64-b10-int8-operating-grid-x1b00d91b1dc4affd7ee3 | 0.8624 | 0.8429 | 0.8564 | 0.8416 | +0.0195 [+0.0182, +0.0208] | +0.0149 | +0.0212 |
| L7-distilled-s3-original-hybrid-aug-onnx-l64-b20-fp32-operating-grid-x1b00d91b1dc4affd7ee3 | 0.8629 | 0.8435 | 0.8569 | 0.8421 | +0.0195 [+0.0181, +0.0208] | +0.0149 | +0.0212 |
| L7-distilled-s3-original-hybrid-aug-onnx-l64-b20-int8-operating-grid-x1b00d91b1dc4affd7ee3 | 0.8625 | 0.8432 | 0.8565 | 0.8418 | +0.0193 [+0.0180, +0.0206] | +0.0147 | +0.0211 |
| L7-distilled-s3-original-hybrid-aug-onnx-l64-b50-fp32-operating-grid-x1b00d91b1dc4affd7ee3 | 0.8629 | 0.8435 | 0.8569 | 0.8421 | +0.0195 [+0.0181, +0.0208] | +0.0149 | +0.0212 |
| L7-distilled-s3-original-hybrid-aug-onnx-l64-b50-int8-operating-grid-x1b00d91b1dc4affd7ee3 | 0.8626 | 0.8433 | 0.8567 | 0.8419 | +0.0193 [+0.0180, +0.0206] | +0.0147 | +0.0211 |
| L7-distilled-s3-original-hybrid-tbcb-cuda-fp32 | 0.8652 | 0.8462 | 0.8593 | 0.8449 | +0.0189 [+0.0176, +0.0203] | +0.0145 | +0.0207 |
| L7-distilled-s3-original-hybrid-tbcd-cuda-fp32 | 0.8637 | 0.8444 | 0.8578 | 0.8430 | +0.0193 [+0.0180, +0.0207] | +0.0147 | +0.0212 |
| L7-distilled-s3-original-judged-cuda-fp32 | 0.8618 | 0.8434 | 0.8560 | 0.8420 | +0.0184 [+0.0171, +0.0197] | +0.0140 | +0.0195 |
| L7-label-twin-s1-original-hybrid-aug-cuda-fp32 | 0.8459 | 0.8258 | 0.8395 | 0.8242 | +0.0200 [+0.0187, +0.0214] | +0.0153 | +0.0214 |
| L7-label-twin-s1-original-hybrid-binary-bce-cuda-fp32 | 0.8515 | 0.8319 | 0.8454 | 0.8304 | +0.0196 [+0.0183, +0.0210] | +0.0150 | +0.0211 |
| L7-label-twin-s1-original-hybrid-class-ce-cuda-fp32 | 0.8440 | 0.8227 | 0.8374 | 0.8211 | +0.0213 [+0.0199, +0.0227] | +0.0163 | +0.0236 |
| L7-label-twin-s1-original-hybrid-gain-mse-cuda-fp32 | 0.8490 | 0.8287 | 0.8427 | 0.8272 | +0.0203 [+0.0189, +0.0217] | +0.0155 | +0.0220 |
| L7-label-twin-s2-original-hybrid-aug-cuda-fp32 | 0.8446 | 0.8245 | 0.8382 | 0.8229 | +0.0201 [+0.0187, +0.0215] | +0.0153 | +0.0214 |
| L7-label-twin-s2-original-hybrid-binary-bce-cuda-fp32 | 0.8517 | 0.8318 | 0.8454 | 0.8302 | +0.0199 [+0.0186, +0.0213] | +0.0152 | +0.0213 |
| L7-label-twin-s2-original-hybrid-class-ce-cuda-fp32 | 0.8447 | 0.8235 | 0.8381 | 0.8219 | +0.0213 [+0.0199, +0.0227] | +0.0162 | +0.0234 |
| L7-label-twin-s2-original-hybrid-gain-mse-cuda-fp32 | 0.8477 | 0.8272 | 0.8413 | 0.8256 | +0.0206 [+0.0192, +0.0220] | +0.0157 | +0.0222 |
| L7-label-twin-s3-original-hybrid-aug-cuda-fp32 | 0.8449 | 0.8249 | 0.8386 | 0.8233 | +0.0200 [+0.0186, +0.0214] | +0.0153 | +0.0215 |
| L7-label-twin-s3-original-hybrid-binary-bce-cuda-fp32 | 0.8509 | 0.8311 | 0.8446 | 0.8295 | +0.0197 [+0.0184, +0.0211] | +0.0151 | +0.0210 |
| L7-label-twin-s3-original-hybrid-class-ce-cuda-fp32 | 0.8433 | 0.8221 | 0.8367 | 0.8205 | +0.0212 [+0.0199, +0.0226] | +0.0162 | +0.0230 |
| L7-label-twin-s3-original-hybrid-gain-mse-cuda-fp32 | 0.8486 | 0.8283 | 0.8422 | 0.8267 | +0.0203 [+0.0189, +0.0217] | +0.0155 | +0.0218 |

Pairs of systems whose order flips between the corrected and swapped tables: linear 49, exponential 44 (among the key systems: linear 0, exponential 0).
- linear: L1-bm25-tuned vs L3-minilm-l6-tbc-l128-onnx-fp32: -0.001019 corrected, +0.000518 swapped
- linear: L1-bm25-tuned vs L3-minilm-l6-tbc-l128-onnx-int8: -0.000407 corrected, +0.001199 swapped
- linear: L1-bm25-tuned vs L3-minilm-l6-tbc-l64-onnx-fp32: -0.001065 corrected, +0.000364 swapped
- linear: L1-bm25-tuned vs L3-minilm-l6-tbc-l64-onnx-int8: -0.000261 corrected, +0.001351 swapped
- linear: L1-bm25-tuned vs L3-msmarco-minilm-l6: -0.001019 corrected, +0.000518 swapped
- linear: L4-readme-h400-s1 vs L4-readme-h400-s3: +0.000006 corrected, -0.000075 swapped
- linear: L4-readme-h400-s1 vs L7-label-twin-s1-original-hybrid-binary-bce-cuda-fp32: -0.000132 corrected, +0.000287 swapped
- linear: L4-readme-h400-s1 vs L7-label-twin-s2-original-hybrid-binary-bce-cuda-fp32: -0.000288 corrected, +0.000433 swapped
- linear: L4-readme-h400-s2 vs L4-readme-h400-s3: +0.000190 corrected, -0.000028 swapped
- linear: L4-readme-h400-s2 vs L7-label-twin-s2-original-hybrid-binary-bce-cuda-fp32: -0.000103 corrected, +0.000479 swapped
- linear: L4-readme-h400-s3 vs L7-label-twin-s1-original-hybrid-binary-bce-cuda-fp32: -0.000138 corrected, +0.000362 swapped
- linear: L4-readme-h400-s3 vs L7-label-twin-s2-original-hybrid-binary-bce-cuda-fp32: -0.000294 corrected, +0.000507 swapped
- linear: L5-lambdamart-s1 vs L7-label-twin-s1-original-hybrid-class-ce-cuda-fp32: -0.001894 corrected, +0.001150 swapped
- linear: L5-lambdamart-s1 vs L7-label-twin-s2-original-hybrid-class-ce-cuda-fp32: -0.002597 corrected, +0.000378 swapped
- linear: L5-lambdamart-s1 vs L7-label-twin-s3-original-hybrid-class-ce-cuda-fp32: -0.001192 corrected, +0.001769 swapped
- linear: L5-lambdamart-s2 vs L7-label-twin-s1-original-hybrid-class-ce-cuda-fp32: -0.001640 corrected, +0.001380 swapped
- linear: L5-lambdamart-s2 vs L7-label-twin-s2-original-hybrid-class-ce-cuda-fp32: -0.002343 corrected, +0.000608 swapped
- linear: L5-lambdamart-s2 vs L7-label-twin-s3-original-hybrid-class-ce-cuda-fp32: -0.000939 corrected, +0.001999 swapped
- linear: L5-lambdamart-s3 vs L7-label-twin-s1-original-hybrid-class-ce-cuda-fp32: -0.002319 corrected, +0.000552 swapped
- linear: L5-lambdamart-s3 vs L7-label-twin-s3-original-hybrid-class-ce-cuda-fp32: -0.001618 corrected, +0.001172 swapped
- linear: L7-distilled-s1-original-hybrid-aug-cuda-fp32 vs L7-distilled-s2-original-judged-cuda-fp32: +0.000045 corrected, -0.001234 swapped
- linear: L7-distilled-s1-original-hybrid-tbcd-cuda-fp32 vs L7-distilled-s2-original-judged-cuda-fp32: +0.000883 corrected, -0.000267 swapped
- linear: L7-distilled-s1-original-judged-cuda-fp32 vs L7-distilled-s2-original-hybrid-aug-cuda-fp32: -0.000207 corrected, +0.000845 swapped
- linear: L7-distilled-s1-original-judged-cuda-fp32 vs L7-distilled-s3-original-hybrid-aug-cuda-fp32: -0.000702 corrected, +0.000394 swapped
- linear: L7-distilled-s1-original-judged-cuda-fp32 vs L7-distilled-s3-original-hybrid-aug-onnx-l128-b10-fp32-operating-grid-x7b47b796c60af9e0eb18: -0.000769 corrected, +0.000298 swapped
- linear: L7-distilled-s1-original-judged-cuda-fp32 vs L7-distilled-s3-original-hybrid-aug-onnx-l128-b10-int8-operating-grid-x7b47b796c60af9e0eb18: -0.000486 corrected, +0.000664 swapped
- linear: L7-distilled-s1-original-judged-cuda-fp32 vs L7-distilled-s3-original-hybrid-aug-onnx-l128-b20-fp32-operating-grid-x7b47b796c60af9e0eb18: -0.000769 corrected, +0.000298 swapped
- linear: L7-distilled-s1-original-judged-cuda-fp32 vs L7-distilled-s3-original-hybrid-aug-onnx-l128-b20-int8-operating-grid-x7b47b796c60af9e0eb18: -0.000211 corrected, +0.000820 swapped
- linear: L7-distilled-s1-original-judged-cuda-fp32 vs L7-distilled-s3-original-hybrid-aug-onnx-l128-b50-fp32-operating-grid-x7b47b796c60af9e0eb18: -0.000769 corrected, +0.000298 swapped
- linear: L7-distilled-s1-original-judged-cuda-fp32 vs L7-distilled-s3-original-hybrid-aug-onnx-l128-b50-int8-operating-grid-x7b47b796c60af9e0eb18: -0.000267 corrected, +0.000743 swapped
- linear: L7-distilled-s1-original-judged-cuda-fp32 vs L7-distilled-s3-original-hybrid-aug-onnx-l64-b10-fp32-operating-grid-x1b00d91b1dc4affd7ee3: -0.000702 corrected, +0.000394 swapped
- linear: L7-distilled-s1-original-judged-cuda-fp32 vs L7-distilled-s3-original-hybrid-aug-onnx-l64-b10-int8-operating-grid-x1b00d91b1dc4affd7ee3: -0.000200 corrected, +0.000909 swapped
- linear: L7-distilled-s1-original-judged-cuda-fp32 vs L7-distilled-s3-original-hybrid-aug-onnx-l64-b20-fp32-operating-grid-x1b00d91b1dc4affd7ee3: -0.000702 corrected, +0.000394 swapped
- linear: L7-distilled-s1-original-judged-cuda-fp32 vs L7-distilled-s3-original-hybrid-aug-onnx-l64-b20-int8-operating-grid-x1b00d91b1dc4affd7ee3: -0.000263 corrected, +0.000666 swapped
- linear: L7-distilled-s1-original-judged-cuda-fp32 vs L7-distilled-s3-original-hybrid-aug-onnx-l64-b50-fp32-operating-grid-x1b00d91b1dc4affd7ee3: -0.000702 corrected, +0.000394 swapped
- linear: L7-distilled-s1-original-judged-cuda-fp32 vs L7-distilled-s3-original-hybrid-aug-onnx-l64-b50-int8-operating-grid-x1b00d91b1dc4affd7ee3: -0.000393 corrected, +0.000532 swapped
- linear: L7-distilled-s2-original-hybrid-aug-cuda-fp32 vs L7-distilled-s3-original-judged-cuda-fp32: +0.000660 corrected, -0.000392 swapped
- linear: L7-distilled-s2-original-hybrid-tbcd-cuda-fp32 vs L7-distilled-s2-original-judged-cuda-fp32: +0.000604 corrected, -0.000601 swapped
- linear: L7-distilled-s2-original-judged-cuda-fp32 vs L7-distilled-s3-original-hybrid-tbcd-cuda-fp32: -0.000332 corrected, +0.000897 swapped
- linear: L7-distilled-s3-original-hybrid-aug-onnx-l128-b10-int8-operating-grid-x7b47b796c60af9e0eb18 vs L7-distilled-s3-original-hybrid-aug-onnx-l64-b50-int8-operating-grid-x1b00d91b1dc4affd7ee3: +0.000093 corrected, -0.000132 swapped
- linear: L7-distilled-s3-original-hybrid-aug-onnx-l128-b10-int8-operating-grid-x7b47b796c60af9e0eb18 vs L7-distilled-s3-original-judged-cuda-fp32: +0.000939 corrected, -0.000212 swapped
- linear: L7-distilled-s3-original-hybrid-aug-onnx-l128-b20-int8-operating-grid-x7b47b796c60af9e0eb18 vs L7-distilled-s3-original-judged-cuda-fp32: +0.000664 corrected, -0.000368 swapped
- linear: L7-distilled-s3-original-hybrid-aug-onnx-l128-b50-int8-operating-grid-x7b47b796c60af9e0eb18 vs L7-distilled-s3-original-hybrid-aug-onnx-l64-b20-int8-operating-grid-x1b00d91b1dc4affd7ee3: +0.000004 corrected, -0.000076 swapped
- linear: L7-distilled-s3-original-hybrid-aug-onnx-l128-b50-int8-operating-grid-x7b47b796c60af9e0eb18 vs L7-distilled-s3-original-judged-cuda-fp32: +0.000720 corrected, -0.000290 swapped
- linear: L7-distilled-s3-original-hybrid-aug-onnx-l64-b10-int8-operating-grid-x1b00d91b1dc4affd7ee3 vs L7-distilled-s3-original-judged-cuda-fp32: +0.000653 corrected, -0.000456 swapped
- linear: L7-distilled-s3-original-hybrid-aug-onnx-l64-b20-int8-operating-grid-x1b00d91b1dc4affd7ee3 vs L7-distilled-s3-original-judged-cuda-fp32: +0.000716 corrected, -0.000214 swapped
- linear: L7-distilled-s3-original-hybrid-aug-onnx-l64-b50-int8-operating-grid-x1b00d91b1dc4affd7ee3 vs L7-distilled-s3-original-judged-cuda-fp32: +0.000846 corrected, -0.000080 swapped
- linear: L7-label-twin-s1-original-hybrid-binary-bce-cuda-fp32 vs L7-label-twin-s2-original-hybrid-binary-bce-cuda-fp32: -0.000155 corrected, +0.000145 swapped
- linear: L7-label-twin-s2-original-hybrid-aug-cuda-fp32 vs L7-label-twin-s2-original-hybrid-class-ce-cuda-fp32: -0.000141 corrected, +0.001016 swapped
- exp: L1-bm25-tuned vs L3-minilm-l6-tbc-l128-onnx-fp32: -0.000803 corrected, +0.000402 swapped
- exp: L1-bm25-tuned vs L3-minilm-l6-tbc-l128-onnx-int8: -0.000163 corrected, +0.001094 swapped
- exp: L1-bm25-tuned vs L3-minilm-l6-tbc-l64-onnx-fp32: -0.000874 corrected, +0.000248 swapped
- exp: L1-bm25-tuned vs L3-minilm-l6-tbc-l64-onnx-int8: -0.000024 corrected, +0.001238 swapped
- exp: L1-bm25-tuned vs L3-msmarco-minilm-l6: -0.000803 corrected, +0.000402 swapped
- exp: L4-readme-h400-s1 vs L7-label-twin-s1-original-hybrid-binary-bce-cuda-fp32: -0.000084 corrected, +0.000239 swapped
- exp: L4-readme-h400-s1 vs L7-label-twin-s2-original-hybrid-binary-bce-cuda-fp32: -0.000168 corrected, +0.000398 swapped
- exp: L4-readme-h400-s2 vs L4-readme-h400-s3: +0.000134 corrected, -0.000032 swapped
- exp: L4-readme-h400-s2 vs L7-label-twin-s2-original-hybrid-binary-bce-cuda-fp32: -0.000005 corrected, +0.000455 swapped
- exp: L4-readme-h400-s3 vs L7-label-twin-s1-original-hybrid-binary-bce-cuda-fp32: -0.000055 corrected, +0.000328 swapped
- exp: L4-readme-h400-s3 vs L7-label-twin-s2-original-hybrid-binary-bce-cuda-fp32: -0.000139 corrected, +0.000487 swapped
- exp: L5-lambdamart-s1 vs L7-label-twin-s1-original-hybrid-class-ce-cuda-fp32: -0.001471 corrected, +0.000848 swapped
- exp: L5-lambdamart-s1 vs L7-label-twin-s2-original-hybrid-class-ce-cuda-fp32: -0.002181 corrected, +0.000082 swapped
- exp: L5-lambdamart-s1 vs L7-label-twin-s3-original-hybrid-class-ce-cuda-fp32: -0.000774 corrected, +0.001486 swapped
- exp: L5-lambdamart-s2 vs L7-label-twin-s1-original-hybrid-class-ce-cuda-fp32: -0.001221 corrected, +0.001081 swapped
- exp: L5-lambdamart-s2 vs L7-label-twin-s2-original-hybrid-class-ce-cuda-fp32: -0.001932 corrected, +0.000315 swapped
- exp: L5-lambdamart-s2 vs L7-label-twin-s3-original-hybrid-class-ce-cuda-fp32: -0.000525 corrected, +0.001719 swapped
- exp: L5-lambdamart-s3 vs L7-label-twin-s1-original-hybrid-class-ce-cuda-fp32: -0.001941 corrected, +0.000248 swapped
- exp: L5-lambdamart-s3 vs L7-label-twin-s3-original-hybrid-class-ce-cuda-fp32: -0.001245 corrected, +0.000886 swapped
- exp: L7-distilled-s1-original-hybrid-tbcd-cuda-fp32 vs L7-distilled-s2-original-judged-cuda-fp32: +0.000641 corrected, -0.000233 swapped
- exp: L7-distilled-s1-original-judged-cuda-fp32 vs L7-distilled-s3-original-hybrid-aug-cuda-fp32: -0.000462 corrected, +0.000358 swapped
- exp: L7-distilled-s1-original-judged-cuda-fp32 vs L7-distilled-s3-original-hybrid-aug-onnx-l128-b10-fp32-operating-grid-x7b47b796c60af9e0eb18: -0.000537 corrected, +0.000262 swapped
- exp: L7-distilled-s1-original-judged-cuda-fp32 vs L7-distilled-s3-original-hybrid-aug-onnx-l128-b10-int8-operating-grid-x7b47b796c60af9e0eb18: -0.000224 corrected, +0.000642 swapped
- exp: L7-distilled-s1-original-judged-cuda-fp32 vs L7-distilled-s3-original-hybrid-aug-onnx-l128-b20-fp32-operating-grid-x7b47b796c60af9e0eb18: -0.000537 corrected, +0.000262 swapped
- exp: L7-distilled-s1-original-judged-cuda-fp32 vs L7-distilled-s3-original-hybrid-aug-onnx-l128-b50-fp32-operating-grid-x7b47b796c60af9e0eb18: -0.000537 corrected, +0.000262 swapped
- exp: L7-distilled-s1-original-judged-cuda-fp32 vs L7-distilled-s3-original-hybrid-aug-onnx-l128-b50-int8-operating-grid-x7b47b796c60af9e0eb18: -0.000037 corrected, +0.000717 swapped
- exp: L7-distilled-s1-original-judged-cuda-fp32 vs L7-distilled-s3-original-hybrid-aug-onnx-l64-b10-fp32-operating-grid-x1b00d91b1dc4affd7ee3: -0.000462 corrected, +0.000358 swapped
- exp: L7-distilled-s1-original-judged-cuda-fp32 vs L7-distilled-s3-original-hybrid-aug-onnx-l64-b20-fp32-operating-grid-x1b00d91b1dc4affd7ee3: -0.000462 corrected, +0.000358 swapped
- exp: L7-distilled-s1-original-judged-cuda-fp32 vs L7-distilled-s3-original-hybrid-aug-onnx-l64-b20-int8-operating-grid-x1b00d91b1dc4affd7ee3: -0.000057 corrected, +0.000631 swapped
- exp: L7-distilled-s1-original-judged-cuda-fp32 vs L7-distilled-s3-original-hybrid-aug-onnx-l64-b50-fp32-operating-grid-x1b00d91b1dc4affd7ee3: -0.000462 corrected, +0.000358 swapped
- exp: L7-distilled-s1-original-judged-cuda-fp32 vs L7-distilled-s3-original-hybrid-aug-onnx-l64-b50-int8-operating-grid-x1b00d91b1dc4affd7ee3: -0.000188 corrected, +0.000498 swapped
- exp: L7-distilled-s2-original-hybrid-aug-cuda-fp32 vs L7-distilled-s3-original-hybrid-aug-onnx-l128-b20-int8-operating-grid-x7b47b796c60af9e0eb18: +0.000006 corrected, -0.000013 swapped
- exp: L7-distilled-s2-original-hybrid-aug-cuda-fp32 vs L7-distilled-s3-original-judged-cuda-fp32: +0.000439 corrected, -0.000357 swapped
- exp: L7-distilled-s2-original-hybrid-tbcd-cuda-fp32 vs L7-distilled-s2-original-judged-cuda-fp32: +0.000350 corrected, -0.000572 swapped
- exp: L7-distilled-s2-original-judged-cuda-fp32 vs L7-distilled-s3-original-hybrid-tbcd-cuda-fp32: -0.000053 corrected, +0.000882 swapped
- exp: L7-distilled-s3-original-hybrid-aug-onnx-l128-b10-int8-operating-grid-x7b47b796c60af9e0eb18 vs L7-distilled-s3-original-hybrid-aug-onnx-l64-b20-int8-operating-grid-x1b00d91b1dc4affd7ee3: +0.000167 corrected, -0.000011 swapped
- exp: L7-distilled-s3-original-hybrid-aug-onnx-l128-b10-int8-operating-grid-x7b47b796c60af9e0eb18 vs L7-distilled-s3-original-hybrid-aug-onnx-l64-b50-int8-operating-grid-x1b00d91b1dc4affd7ee3: +0.000036 corrected, -0.000145 swapped
- exp: L7-distilled-s3-original-hybrid-aug-onnx-l128-b10-int8-operating-grid-x7b47b796c60af9e0eb18 vs L7-distilled-s3-original-judged-cuda-fp32: +0.000684 corrected, -0.000190 swapped
- exp: L7-distilled-s3-original-hybrid-aug-onnx-l128-b20-int8-operating-grid-x7b47b796c60af9e0eb18 vs L7-distilled-s3-original-judged-cuda-fp32: +0.000434 corrected, -0.000344 swapped
- exp: L7-distilled-s3-original-hybrid-aug-onnx-l128-b50-int8-operating-grid-x7b47b796c60af9e0eb18 vs L7-distilled-s3-original-judged-cuda-fp32: +0.000496 corrected, -0.000265 swapped
- exp: L7-distilled-s3-original-hybrid-aug-onnx-l64-b10-int8-operating-grid-x1b00d91b1dc4affd7ee3 vs L7-distilled-s3-original-judged-cuda-fp32: +0.000402 corrected, -0.000439 swapped
- exp: L7-distilled-s3-original-hybrid-aug-onnx-l64-b20-int8-operating-grid-x1b00d91b1dc4affd7ee3 vs L7-distilled-s3-original-judged-cuda-fp32: +0.000517 corrected, -0.000179 swapped
- exp: L7-distilled-s3-original-hybrid-aug-onnx-l64-b50-int8-operating-grid-x1b00d91b1dc4affd7ee3 vs L7-distilled-s3-original-judged-cuda-fp32: +0.000648 corrected, -0.000046 swapped
- exp: L7-label-twin-s1-original-hybrid-binary-bce-cuda-fp32 vs L7-label-twin-s2-original-hybrid-binary-bce-cuda-fp32: -0.000084 corrected, +0.000159 swapped

Consecutive key-system deltas under each table (higher minus lower):

| Pair | linear_corrected | linear_swapped | exp_corrected | exp_swapped |
|---|---|---|---|---|
| L5-train-b-ltr-ce343cba2671764dda2b-s3 - L0-random | +0.0822 | +0.0949 | +0.0861 | +0.0958 |
| L1-bm25-tuned - L5-train-b-ltr-ce343cba2671764dda2b-s3 | +0.0065 | +0.0073 | +0.0066 | +0.0073 |
| L2-bge-small-zs - L1-bm25-tuned | +0.0045 | +0.0023 | +0.0042 | +0.0025 |
| L4-readme-s2 - L2-bge-small-zs | +0.0165 | +0.0191 | +0.0174 | +0.0194 |
| L5-lambdamart-cosine-s3 - L4-readme-s2 | +0.0009 | +0.0019 | +0.0011 | +0.0018 |
| L3-bge-reranker-v2-m3 - L5-lambdamart-cosine-s3 | +0.0020 | +0.0025 | +0.0022 | +0.0026 |
| L7-distilled-s2-original-hybrid-tbcb-cuda-fp32 - L3-bge-reranker-v2-m3 | +0.0096 | +0.0082 | +0.0095 | +0.0085 |
| L6-teacher-f0 - L7-distilled-s2-original-hybrid-tbcb-cuda-fp32 | +0.0133 | +0.0156 | +0.0140 | +0.0158 |
| L6-teacher - L6-teacher-f0 | +0.0021 | +0.0024 | +0.0022 | +0.0025 |

## Slices (key systems)

Slice sizes on dev (queries): negation 320, number_unit 393, long 577, hard 1,006, not_hard 3,062, source:behavioral 104, source:negations 334, source:nlqec 14, source:other 3,266, source:parse_pattern 350.

### L0-random

| Slice | n | nDCG | nDCG@10 | Irrelevant@4 | Exact-P@4 |
|---|---|---|---|---|---|
| negation | 320 | 0.7234 [0.7083, 0.7381] | 0.4956 [0.4767, 0.5146] | 0.6096 [0.5774, 0.6423] | 0.4000 [0.3759, 0.4239] |
| number_unit | 393 | 0.7236 [0.7113, 0.7357] | 0.5442 [0.5298, 0.5589] | 0.3279 [0.2923, 0.3645] | 0.3735 [0.3514, 0.3958] |
| long | 577 | 0.7227 [0.7113, 0.7340] | 0.5388 [0.5253, 0.5524] | 0.3854 [0.3551, 0.4161] | 0.3856 [0.3660, 0.4051] |
| hard | 1,006 | 0.7273 [0.7190, 0.7355] | 0.5397 [0.5298, 0.5497] | 0.3999 [0.3762, 0.4235] | 0.3933 [0.3790, 0.4079] |
| not_hard | 3,062 | 0.7484 [0.7435, 0.7532] | 0.5841 [0.5786, 0.5895] | 0.3389 [0.3257, 0.3528] | 0.4393 [0.4306, 0.4479] |
| source:behavioral | 104 | 0.7589 [0.7353, 0.7816] | 0.5138 [0.4785, 0.5478] | 0.4351 [0.3696, 0.5026] | 0.4434 [0.4025, 0.4837] |
| source:negations | 334 | 0.7044 [0.6896, 0.7187] | 0.4698 [0.4520, 0.4873] | 0.6756 [0.6474, 0.7037] | 0.3724 [0.3506, 0.3944] |
| source:nlqec | 14 | 0.5626 [0.4704, 0.6564] | 0.3615 [0.2584, 0.4729] | 0.8336 [0.7031, 0.9451] | 0.2355 [0.1372, 0.3478] |
| source:other | 3,266 | 0.7441 [0.7395, 0.7488] | 0.5916 [0.5867, 0.5966] | 0.3159 [0.3026, 0.3291] | 0.4304 [0.4219, 0.4388] |
| source:parse_pattern | 350 | 0.7738 [0.7616, 0.7858] | 0.5256 [0.5076, 0.5435] | 0.3590 [0.3257, 0.3927] | 0.4611 [0.4389, 0.4828] |

### L1-bm25-tuned

| Slice | n | nDCG | nDCG@10 | Irrelevant@4 | Exact-P@4 |
|---|---|---|---|---|---|
| negation | 320 | 0.7590 [0.7416, 0.7759] | 0.5448 [0.5169, 0.5721] | 0.5372 [0.4840, 0.5924] | 0.4401 [0.4073, 0.4737] |
| number_unit | 393 | 0.8221 [0.8067, 0.8372] | 0.7012 [0.6789, 0.7231] | 0.2389 [0.1979, 0.2822] | 0.5385 [0.5065, 0.5700] |
| long | 577 | 0.8132 [0.8004, 0.8259] | 0.6876 [0.6696, 0.7057] | 0.2733 [0.2369, 0.3097] | 0.5346 [0.5090, 0.5604] |
| hard | 1,006 | 0.8116 [0.8019, 0.8213] | 0.6734 [0.6591, 0.6881] | 0.3018 [0.2731, 0.3306] | 0.5290 [0.5095, 0.5489] |
| not_hard | 3,062 | 0.8385 [0.8332, 0.8439] | 0.7276 [0.7205, 0.7347] | 0.2337 [0.2192, 0.2489] | 0.5977 [0.5868, 0.6088] |
| source:behavioral | 104 | 0.8513 [0.8264, 0.8742] | 0.6877 [0.6476, 0.7258] | 0.2416 [0.1622, 0.3257] | 0.6750 [0.6173, 0.7307] |
| source:negations | 334 | 0.7476 [0.7296, 0.7648] | 0.5358 [0.5086, 0.5633] | 0.5839 [0.5303, 0.6372] | 0.4321 [0.3988, 0.4641] |
| source:nlqec | 14 | 0.7192 [0.6168, 0.8200] | 0.6090 [0.4626, 0.7496] | 0.4286 [0.2143, 0.7143] | 0.3750 [0.2321, 0.5179] |
| source:other | 3,266 | 0.8377 [0.8324, 0.8429] | 0.7358 [0.7289, 0.7425] | 0.2214 [0.2077, 0.2357] | 0.5828 [0.5723, 0.5936] |
| source:parse_pattern | 350 | 0.8565 [0.8434, 0.8689] | 0.6953 [0.6732, 0.7177] | 0.1998 [0.1587, 0.2422] | 0.6825 [0.6504, 0.7144] |

### L2-bge-small-zs

| Slice | n | nDCG | nDCG@10 | Irrelevant@4 | Exact-P@4 |
|---|---|---|---|---|---|
| negation | 320 | 0.7734 [0.7552, 0.7907] | 0.5824 [0.5557, 0.6088] | 0.4562 [0.4031, 0.5094] | 0.5086 [0.4734, 0.5437] |
| number_unit | 393 | 0.8029 [0.7875, 0.8176] | 0.6737 [0.6518, 0.6949] | 0.2366 [0.1959, 0.2799] | 0.5000 [0.4682, 0.5305] |
| long | 577 | 0.8146 [0.8020, 0.8272] | 0.6884 [0.6706, 0.7057] | 0.2513 [0.2166, 0.2877] | 0.5391 [0.5129, 0.5645] |
| hard | 1,006 | 0.8104 [0.8007, 0.8198] | 0.6755 [0.6618, 0.6891] | 0.2704 [0.2425, 0.2982] | 0.5331 [0.5135, 0.5520] |
| not_hard | 3,062 | 0.8449 [0.8397, 0.8501] | 0.7382 [0.7315, 0.7450] | 0.2275 [0.2125, 0.2426] | 0.6036 [0.5928, 0.6144] |
| source:behavioral | 104 | 0.8669 [0.8434, 0.8892] | 0.7137 [0.6735, 0.7540] | 0.2212 [0.1442, 0.3077] | 0.7212 [0.6683, 0.7716] |
| source:negations | 334 | 0.7685 [0.7506, 0.7856] | 0.5779 [0.5517, 0.6038] | 0.5137 [0.4602, 0.5689] | 0.4965 [0.4613, 0.5299] |
| source:nlqec | 14 | 0.8400 [0.7697, 0.9097] | 0.7749 [0.6615, 0.8810] | 0.3571 [0.1429, 0.6429] | 0.4643 [0.3571, 0.5893] |
| source:other | 3,266 | 0.8394 [0.8343, 0.8445] | 0.7398 [0.7336, 0.7464] | 0.2174 [0.2032, 0.2317] | 0.5811 [0.5709, 0.5916] |
| source:parse_pattern | 350 | 0.8637 [0.8516, 0.8751] | 0.7013 [0.6803, 0.7220] | 0.1686 [0.1286, 0.2086] | 0.6832 [0.6514, 0.7139] |

### L3-bge-reranker-v2-m3

| Slice | n | nDCG | nDCG@10 | Irrelevant@4 | Exact-P@4 |
|---|---|---|---|---|---|
| negation | 320 | 0.7934 [0.7758, 0.8104] | 0.6190 [0.5927, 0.6447] | 0.4469 [0.3938, 0.5031] | 0.5430 [0.5070, 0.5781] |
| number_unit | 393 | 0.8542 [0.8394, 0.8680] | 0.7538 [0.7328, 0.7736] | 0.2239 [0.1832, 0.2646] | 0.5999 [0.5687, 0.6304] |
| long | 577 | 0.8342 [0.8217, 0.8466] | 0.7234 [0.7063, 0.7400] | 0.2357 [0.2010, 0.2721] | 0.5760 [0.5500, 0.6023] |
| hard | 1,006 | 0.8370 [0.8275, 0.8463] | 0.7193 [0.7059, 0.7328] | 0.2674 [0.2406, 0.2952] | 0.5840 [0.5645, 0.6031] |
| not_hard | 3,062 | 0.8619 [0.8569, 0.8669] | 0.7630 [0.7564, 0.7695] | 0.2204 [0.2057, 0.2353] | 0.6376 [0.6270, 0.6482] |
| source:behavioral | 104 | 0.8751 [0.8544, 0.8943] | 0.7282 [0.6923, 0.7636] | 0.2596 [0.1827, 0.3462] | 0.7260 [0.6779, 0.7740] |
| source:negations | 334 | 0.7852 [0.7677, 0.8026] | 0.6100 [0.5833, 0.6364] | 0.5047 [0.4521, 0.5599] | 0.5339 [0.4981, 0.5685] |
| source:nlqec | 14 | 0.8177 [0.7194, 0.9082] | 0.7602 [0.6473, 0.8678] | 0.3571 [0.1429, 0.6429] | 0.5000 [0.3214, 0.6786] |
| source:other | 3,266 | 0.8599 [0.8549, 0.8649] | 0.7688 [0.7625, 0.7751] | 0.2095 [0.1954, 0.2237] | 0.6190 [0.6087, 0.6296] |
| source:parse_pattern | 350 | 0.8802 [0.8685, 0.8913] | 0.7395 [0.7185, 0.7598] | 0.1686 [0.1314, 0.2086] | 0.7350 [0.7050, 0.7643] |

### L4-readme-s2

| Slice | n | nDCG | nDCG@10 | Irrelevant@4 | Exact-P@4 |
|---|---|---|---|---|---|
| negation | 320 | 0.8378 [0.8192, 0.8550] | 0.7051 [0.6779, 0.7315] | 0.3375 [0.2875, 0.3906] | 0.6500 [0.6141, 0.6844] |
| number_unit | 393 | 0.8591 [0.8447, 0.8732] | 0.7639 [0.7430, 0.7841] | 0.1807 [0.1450, 0.2188] | 0.6088 [0.5776, 0.6393] |
| long | 577 | 0.8429 [0.8303, 0.8554] | 0.7390 [0.7216, 0.7563] | 0.2166 [0.1837, 0.2513] | 0.5975 [0.5715, 0.6235] |
| hard | 1,006 | 0.8502 [0.8405, 0.8594] | 0.7461 [0.7328, 0.7594] | 0.2306 [0.2048, 0.2565] | 0.6185 [0.5987, 0.6379] |
| not_hard | 3,062 | 0.8537 [0.8485, 0.8588] | 0.7510 [0.7442, 0.7579] | 0.2250 [0.2104, 0.2402] | 0.6178 [0.6068, 0.6287] |
| source:behavioral | 104 | 0.8751 [0.8531, 0.8951] | 0.7283 [0.6896, 0.7647] | 0.2212 [0.1442, 0.2981] | 0.7188 [0.6659, 0.7692] |
| source:negations | 334 | 0.8261 [0.8081, 0.8435] | 0.6865 [0.6597, 0.7130] | 0.3909 [0.3400, 0.4431] | 0.6222 [0.5876, 0.6571] |
| source:nlqec | 14 | 0.7908 [0.6857, 0.8924] | 0.7075 [0.5649, 0.8440] | 0.4286 [0.1429, 0.7143] | 0.4464 [0.2857, 0.6250] |
| source:other | 3,266 | 0.8521 [0.8471, 0.8571] | 0.7578 [0.7514, 0.7644] | 0.2157 [0.2015, 0.2301] | 0.6020 [0.5916, 0.6125] |
| source:parse_pattern | 350 | 0.8810 [0.8691, 0.8921] | 0.7434 [0.7223, 0.7633] | 0.1629 [0.1229, 0.2029] | 0.7400 [0.7093, 0.7700] |

### L5-lambdamart-cosine-s3

| Slice | n | nDCG | nDCG@10 | Irrelevant@4 | Exact-P@4 |
|---|---|---|---|---|---|
| negation | 320 | 0.8316 [0.8141, 0.8486] | 0.6907 [0.6647, 0.7162] | 0.3656 [0.3156, 0.4187] | 0.6184 [0.5828, 0.6531] |
| number_unit | 393 | 0.8423 [0.8278, 0.8562] | 0.7361 [0.7152, 0.7564] | 0.1997 [0.1616, 0.2405] | 0.5736 [0.5416, 0.6047] |
| long | 577 | 0.8363 [0.8240, 0.8485] | 0.7261 [0.7092, 0.7424] | 0.2270 [0.1924, 0.2617] | 0.5713 [0.5451, 0.5978] |
| hard | 1,006 | 0.8441 [0.8348, 0.8533] | 0.7340 [0.7210, 0.7468] | 0.2341 [0.2087, 0.2604] | 0.5958 [0.5758, 0.6151] |
| not_hard | 3,062 | 0.8570 [0.8518, 0.8620] | 0.7581 [0.7514, 0.7647] | 0.2189 [0.2043, 0.2339] | 0.6259 [0.6151, 0.6368] |
| source:behavioral | 104 | 0.8732 [0.8511, 0.8938] | 0.7228 [0.6862, 0.7595] | 0.2019 [0.1250, 0.2788] | 0.7115 [0.6562, 0.7644] |
| source:negations | 334 | 0.8199 [0.8020, 0.8370] | 0.6740 [0.6476, 0.6990] | 0.4089 [0.3550, 0.4628] | 0.5945 [0.5588, 0.6299] |
| source:nlqec | 14 | 0.8086 [0.7160, 0.8905] | 0.7518 [0.6403, 0.8551] | 0.4286 [0.2143, 0.7143] | 0.4464 [0.3036, 0.5893] |
| source:other | 3,266 | 0.8552 [0.8502, 0.8602] | 0.7647 [0.7583, 0.7711] | 0.2086 [0.1949, 0.2225] | 0.6072 [0.5968, 0.6179] |
| source:parse_pattern | 350 | 0.8689 [0.8566, 0.8804] | 0.7190 [0.6977, 0.7397] | 0.1743 [0.1343, 0.2143] | 0.7254 [0.6950, 0.7546] |

### L5-train-b-ltr-ce343cba2671764dda2b-s3

| Slice | n | nDCG | nDCG@10 | Irrelevant@4 | Exact-P@4 |
|---|---|---|---|---|---|
| negation | 320 | 0.8007 [0.7820, 0.8185] | 0.6323 [0.6052, 0.6592] | 0.4539 [0.3992, 0.5078] | 0.5594 [0.5243, 0.5941] |
| number_unit | 393 | 0.8349 [0.8191, 0.8502] | 0.7220 [0.6990, 0.7438] | 0.2074 [0.1679, 0.2481] | 0.5785 [0.5459, 0.6107] |
| long | 577 | 0.8159 [0.8022, 0.8293] | 0.6886 [0.6696, 0.7071] | 0.2718 [0.2360, 0.3083] | 0.5440 [0.5178, 0.5701] |
| hard | 1,006 | 0.8228 [0.8126, 0.8328] | 0.6941 [0.6794, 0.7087] | 0.2868 [0.2596, 0.3151] | 0.5679 [0.5479, 0.5873] |
| not_hard | 3,062 | 0.8262 [0.8205, 0.8318] | 0.6994 [0.6917, 0.7071] | 0.2804 [0.2648, 0.2965] | 0.5730 [0.5620, 0.5842] |
| source:behavioral | 104 | 0.8509 [0.8280, 0.8724] | 0.6807 [0.6415, 0.7184] | 0.2767 [0.1923, 0.3654] | 0.6596 [0.6050, 0.7119] |
| source:negations | 334 | 0.7855 [0.7664, 0.8039] | 0.6107 [0.5824, 0.6376] | 0.5023 [0.4495, 0.5569] | 0.5314 [0.4962, 0.5655] |
| source:nlqec | 14 | 0.5969 [0.4864, 0.7077] | 0.4374 [0.3048, 0.5629] | 0.7143 [0.5000, 0.9286] | 0.3214 [0.1607, 0.5000] |
| source:other | 3,266 | 0.8270 [0.8215, 0.8326] | 0.7109 [0.7036, 0.7181] | 0.2635 [0.2487, 0.2787] | 0.5635 [0.5528, 0.5746] |
| source:parse_pattern | 350 | 0.8492 [0.8358, 0.8620] | 0.6775 [0.6540, 0.7005] | 0.2289 [0.1861, 0.2727] | 0.6712 [0.6397, 0.7025] |

### L6-teacher

| Slice | n | nDCG | nDCG@10 | Irrelevant@4 | Exact-P@4 |
|---|---|---|---|---|---|
| negation | 320 | 0.8594 [0.8422, 0.8750] | 0.7486 [0.7226, 0.7728] | 0.3094 [0.2594, 0.3625] | 0.6844 [0.6484, 0.7187] |
| number_unit | 393 | 0.8776 [0.8636, 0.8913] | 0.8008 [0.7806, 0.8200] | 0.1679 [0.1323, 0.2061] | 0.6559 [0.6247, 0.6858] |
| long | 577 | 0.8665 [0.8546, 0.8785] | 0.7805 [0.7637, 0.7970] | 0.2028 [0.1716, 0.2357] | 0.6282 [0.6023, 0.6547] |
| hard | 1,006 | 0.8714 [0.8623, 0.8802] | 0.7860 [0.7732, 0.7984] | 0.2078 [0.1829, 0.2336] | 0.6553 [0.6357, 0.6745] |
| not_hard | 3,062 | 0.8837 [0.8788, 0.8886] | 0.8019 [0.7953, 0.8086] | 0.1952 [0.1815, 0.2091] | 0.6776 [0.6666, 0.6883] |
| source:behavioral | 104 | 0.8853 [0.8652, 0.9039] | 0.7499 [0.7123, 0.7873] | 0.2596 [0.1827, 0.3462] | 0.7404 [0.6875, 0.7909] |
| source:negations | 334 | 0.8440 [0.8268, 0.8604] | 0.7273 [0.7016, 0.7518] | 0.3610 [0.3101, 0.4123] | 0.6604 [0.6252, 0.6943] |
| source:nlqec | 14 | 0.8806 [0.7979, 0.9532] | 0.8315 [0.7058, 0.9394] | 0.2857 [0.0714, 0.5696] | 0.5357 [0.3750, 0.7143] |
| source:other | 3,266 | 0.8831 [0.8783, 0.8879] | 0.8098 [0.8036, 0.8161] | 0.1828 [0.1696, 0.1962] | 0.6615 [0.6509, 0.6721] |
| source:parse_pattern | 350 | 0.8916 [0.8798, 0.9027] | 0.7682 [0.7469, 0.7889] | 0.1657 [0.1257, 0.2057] | 0.7679 [0.7379, 0.7964] |

### L6-teacher-f0

| Slice | n | nDCG | nDCG@10 | Irrelevant@4 | Exact-P@4 |
|---|---|---|---|---|---|
| negation | 320 | 0.8535 [0.8361, 0.8694] | 0.7400 [0.7136, 0.7649] | 0.3000 [0.2500, 0.3531] | 0.6828 [0.6461, 0.7176] |
| number_unit | 393 | 0.8799 [0.8660, 0.8932] | 0.8025 [0.7824, 0.8219] | 0.1807 [0.1425, 0.2188] | 0.6520 [0.6209, 0.6826] |
| long | 577 | 0.8599 [0.8479, 0.8718] | 0.7705 [0.7536, 0.7871] | 0.2010 [0.1681, 0.2340] | 0.6347 [0.6083, 0.6610] |
| hard | 1,006 | 0.8694 [0.8602, 0.8782] | 0.7821 [0.7690, 0.7947] | 0.2048 [0.1809, 0.2306] | 0.6581 [0.6383, 0.6777] |
| not_hard | 3,062 | 0.8817 [0.8767, 0.8865] | 0.8000 [0.7934, 0.8067] | 0.1949 [0.1809, 0.2091] | 0.6764 [0.6654, 0.6873] |
| source:behavioral | 104 | 0.8806 [0.8586, 0.9017] | 0.7548 [0.7157, 0.7928] | 0.2500 [0.1731, 0.3365] | 0.7524 [0.6971, 0.8053] |
| source:negations | 334 | 0.8382 [0.8204, 0.8547] | 0.7177 [0.6912, 0.7432] | 0.3580 [0.3084, 0.4102] | 0.6589 [0.6239, 0.6926] |
| source:nlqec | 14 | 0.8474 [0.7594, 0.9278] | 0.7962 [0.6776, 0.9050] | 0.2857 [0.0714, 0.5696] | 0.5000 [0.3393, 0.6607] |
| source:other | 3,266 | 0.8812 [0.8763, 0.8860] | 0.8071 [0.8008, 0.8135] | 0.1838 [0.1705, 0.1973] | 0.6597 [0.6490, 0.6704] |
| source:parse_pattern | 350 | 0.8940 [0.8828, 0.9047] | 0.7743 [0.7541, 0.7938] | 0.1514 [0.1143, 0.1886] | 0.7807 [0.7529, 0.8079] |

### L7-distilled-s2-original-hybrid-tbcb-cuda-fp32

| Slice | n | nDCG | nDCG@10 | Irrelevant@4 | Exact-P@4 |
|---|---|---|---|---|---|
| negation | 320 | 0.8494 [0.8316, 0.8656] | 0.7305 [0.7047, 0.7552] | 0.3000 [0.2500, 0.3500] | 0.6750 [0.6383, 0.7086] |
| number_unit | 393 | 0.8707 [0.8563, 0.8846] | 0.7856 [0.7651, 0.8056] | 0.1730 [0.1374, 0.2112] | 0.6317 [0.6005, 0.6616] |
| long | 577 | 0.8534 [0.8407, 0.8659] | 0.7596 [0.7422, 0.7766] | 0.2010 [0.1681, 0.2340] | 0.6166 [0.5897, 0.6438] |
| hard | 1,006 | 0.8625 [0.8534, 0.8715] | 0.7693 [0.7565, 0.7820] | 0.2078 [0.1829, 0.2336] | 0.6424 [0.6220, 0.6620] |
| not_hard | 3,062 | 0.8663 [0.8611, 0.8714] | 0.7745 [0.7675, 0.7814] | 0.2056 [0.1912, 0.2198] | 0.6489 [0.6376, 0.6599] |
| source:behavioral | 104 | 0.8795 [0.8599, 0.8977] | 0.7352 [0.6978, 0.7720] | 0.1923 [0.1250, 0.2692] | 0.7260 [0.6755, 0.7764] |
| source:negations | 334 | 0.8357 [0.8180, 0.8526] | 0.7115 [0.6857, 0.7365] | 0.3490 [0.2994, 0.3999] | 0.6499 [0.6147, 0.6846] |
| source:nlqec | 14 | 0.8409 [0.7469, 0.9259] | 0.7950 [0.6887, 0.8954] | 0.2857 [0.0714, 0.5696] | 0.5536 [0.3750, 0.7321] |
| source:other | 3,266 | 0.8660 [0.8610, 0.8710] | 0.7830 [0.7765, 0.7895] | 0.1969 [0.1828, 0.2110] | 0.6336 [0.6228, 0.6446] |
| source:parse_pattern | 350 | 0.8843 [0.8720, 0.8959] | 0.7512 [0.7289, 0.7725] | 0.1571 [0.1200, 0.1943] | 0.7529 [0.7221, 0.7829] |

### Slice-wise differences vs tuned BM25

| System | Slice | nDCG diff | Irrelevant@4 diff |
|---|---|---|---|
| L0-random | negation | -0.0356 [-0.0498, -0.0221] | +0.0724 [+0.0242, +0.1212] |
| L0-random | number_unit | -0.0984 [-0.1125, -0.0847] | +0.0889 [+0.0543, +0.1238] |
| L0-random | long | -0.0905 [-0.1016, -0.0797] | +0.1121 [+0.0825, +0.1422] |
| L0-random | hard | -0.0843 [-0.0930, -0.0758] | +0.0981 [+0.0748, +0.1217] |
| L0-random | not_hard | -0.0901 [-0.0949, -0.0852] | +0.1052 [+0.0936, +0.1167] |
| L0-random | source:behavioral | -0.0924 [-0.1124, -0.0728] | +0.1934 [+0.1188, +0.2688] |
| L0-random | source:negations | -0.0432 [-0.0571, -0.0296] | +0.0917 [+0.0428, +0.1411] |
| L0-random | source:nlqec | -0.1566 [-0.3301, -0.0436] | +0.4051 [+0.1765, +0.6695] |
| L0-random | source:other | -0.0935 [-0.0983, -0.0888] | +0.0945 [+0.0836, +0.1056] |
| L0-random | source:parse_pattern | -0.0828 [-0.0932, -0.0725] | +0.1593 [+0.1198, +0.1975] |
| L2-bge-small-zs | negation | +0.0144 [+0.0023, +0.0263] | -0.0809 [-0.1383, -0.0244] |
| L2-bge-small-zs | number_unit | -0.0191 [-0.0324, -0.0060] | -0.0023 [-0.0357, +0.0314] |
| L2-bge-small-zs | long | +0.0013 [-0.0085, +0.0114] | -0.0220 [-0.0497, +0.0054] |
| L2-bge-small-zs | hard | -0.0012 [-0.0088, +0.0065] | -0.0314 [-0.0555, -0.0078] |
| L2-bge-small-zs | not_hard | +0.0064 [+0.0021, +0.0107] | -0.0062 [-0.0182, +0.0057] |
| L2-bge-small-zs | source:behavioral | +0.0156 [+0.0027, +0.0300] | -0.0205 [-0.1002, +0.0572] |
| L2-bge-small-zs | source:negations | +0.0209 [+0.0096, +0.0323] | -0.0702 [-0.1249, -0.0160] |
| L2-bge-small-zs | source:nlqec | +0.1208 [+0.0031, +0.3459] | -0.0714 [-inf, +0.0714] |
| L2-bge-small-zs | source:other | +0.0017 [-0.0026, +0.0060] | -0.0040 [-0.0149, +0.0070] |
| L2-bge-small-zs | source:parse_pattern | +0.0072 [-0.0007, +0.0155] | -0.0312 [-0.0699, +0.0070] |
| L3-bge-reranker-v2-m3 | negation | +0.0344 [+0.0222, +0.0465] | -0.0903 [-0.1435, -0.0400] |
| L3-bge-reranker-v2-m3 | number_unit | +0.0321 [+0.0213, +0.0430] | -0.0150 [-0.0495, +0.0189] |
| L3-bge-reranker-v2-m3 | long | +0.0209 [+0.0116, +0.0305] | -0.0376 [-0.0676, -0.0081] |
| L3-bge-reranker-v2-m3 | hard | +0.0254 [+0.0183, +0.0326] | -0.0344 [-0.0569, -0.0120] |
| L3-bge-reranker-v2-m3 | not_hard | +0.0235 [+0.0193, +0.0278] | -0.0133 [-0.0248, -0.0017] |
| L3-bge-reranker-v2-m3 | source:behavioral | +0.0238 [+0.0101, +0.0390] | +0.0180 [-0.0699, +0.1074] |
| L3-bge-reranker-v2-m3 | source:negations | +0.0376 [+0.0254, +0.0499] | -0.0792 [-0.1328, -0.0278] |
| L3-bge-reranker-v2-m3 | source:nlqec | +0.0984 [-0.0014, +0.2370] | -0.0714 [-inf, +0.0714] |
| L3-bge-reranker-v2-m3 | source:other | +0.0222 [+0.0181, +0.0264] | -0.0118 [-0.0225, -0.0012] |
| L3-bge-reranker-v2-m3 | source:parse_pattern | +0.0237 [+0.0163, +0.0318] | -0.0312 [-0.0699, +0.0067] |
| L4-readme-s2 | negation | +0.0788 [+0.0627, +0.0948] | -0.1997 [-0.2606, -0.1384] |
| L4-readme-s2 | number_unit | +0.0370 [+0.0232, +0.0511] | -0.0583 [-0.0976, -0.0201] |
| L4-readme-s2 | long | +0.0297 [+0.0191, +0.0405] | -0.0567 [-0.0890, -0.0255] |
| L4-readme-s2 | hard | +0.0386 [+0.0304, +0.0469] | -0.0712 [-0.0980, -0.0446] |
| L4-readme-s2 | not_hard | +0.0152 [+0.0109, +0.0196] | -0.0086 [-0.0213, +0.0040] |
| L4-readme-s2 | source:behavioral | +0.0238 [+0.0084, +0.0404] | -0.0205 [-0.1060, +0.0633] |
| L4-readme-s2 | source:negations | +0.0785 [+0.0623, +0.0948] | -0.1930 [-0.2519, -0.1351] |
| L4-readme-s2 | source:nlqec | +0.0716 [-0.0212, +0.1613] | +0.0000 [-0.2143, +0.2143] |
| L4-readme-s2 | source:other | +0.0144 [+0.0101, +0.0188] | -0.0057 [-0.0174, +0.0062] |
| L4-readme-s2 | source:parse_pattern | +0.0245 [+0.0167, +0.0325] | -0.0369 [-0.0816, +0.0070] |
| L5-lambdamart-cosine-s3 | negation | +0.0726 [+0.0574, +0.0880] | -0.1715 [-0.2301, -0.1142] |
| L5-lambdamart-cosine-s3 | number_unit | +0.0202 [+0.0090, +0.0319] | -0.0392 [-0.0732, -0.0061] |
| L5-lambdamart-cosine-s3 | long | +0.0231 [+0.0136, +0.0328] | -0.0463 [-0.0765, -0.0173] |
| L5-lambdamart-cosine-s3 | hard | +0.0325 [+0.0252, +0.0402] | -0.0677 [-0.0917, -0.0443] |
| L5-lambdamart-cosine-s3 | not_hard | +0.0185 [+0.0149, +0.0221] | -0.0148 [-0.0251, -0.0043] |
| L5-lambdamart-cosine-s3 | source:behavioral | +0.0219 [+0.0116, +0.0339] | -0.0397 [-0.1110, +0.0280] |
| L5-lambdamart-cosine-s3 | source:negations | +0.0723 [+0.0578, +0.0872] | -0.1750 [-0.2321, -0.1191] |
| L5-lambdamart-cosine-s3 | source:nlqec | +0.0894 [-0.0114, +0.2323] | +0.0000 [+0.0000, +0.0000] |
| L5-lambdamart-cosine-s3 | source:other | +0.0175 [+0.0140, +0.0210] | -0.0128 [-0.0223, -0.0033] |
| L5-lambdamart-cosine-s3 | source:parse_pattern | +0.0123 [+0.0056, +0.0193] | -0.0255 [-0.0609, +0.0087] |
| L5-train-b-ltr-ce343cba2671764dda2b-s3 | negation | +0.0417 [+0.0260, +0.0572] | -0.0833 [-0.1434, -0.0224] |
| L5-train-b-ltr-ce343cba2671764dda2b-s3 | number_unit | +0.0129 [+0.0011, +0.0245] | -0.0315 [-0.0682, +0.0044] |
| L5-train-b-ltr-ce343cba2671764dda2b-s3 | long | +0.0027 [-0.0067, +0.0121] | -0.0015 [-0.0316, +0.0283] |
| L5-train-b-ltr-ce343cba2671764dda2b-s3 | hard | +0.0112 [+0.0037, +0.0187] | -0.0149 [-0.0403, +0.0099] |
| L5-train-b-ltr-ce343cba2671764dda2b-s3 | not_hard | -0.0123 [-0.0160, -0.0087] | +0.0467 [+0.0352, +0.0583] |
| L5-train-b-ltr-ce343cba2671764dda2b-s3 | source:behavioral | -0.0004 [-0.0154, +0.0179] | +0.0350 [-0.0403, +0.1149] |
| L5-train-b-ltr-ce343cba2671764dda2b-s3 | source:negations | +0.0380 [+0.0223, +0.0535] | -0.0816 [-0.1405, -0.0219] |
| L5-train-b-ltr-ce343cba2671764dda2b-s3 | source:nlqec | -0.1223 [-0.3304, +0.0248] | +0.2857 [+0.0714, +0.6616] |
| L5-train-b-ltr-ce343cba2671764dda2b-s3 | source:other | -0.0106 [-0.0144, -0.0070] | +0.0421 [+0.0312, +0.0531] |
| L5-train-b-ltr-ce343cba2671764dda2b-s3 | source:parse_pattern | -0.0073 [-0.0143, -0.0005] | +0.0291 [-0.0055, +0.0645] |
| L6-teacher | negation | +0.1004 [+0.0843, +0.1168] | -0.2278 [-0.2865, -0.1712] |
| L6-teacher | number_unit | +0.0555 [+0.0419, +0.0696] | -0.0710 [-0.1113, -0.0325] |
| L6-teacher | long | +0.0533 [+0.0414, +0.0656] | -0.0705 [-0.1042, -0.0376] |
| L6-teacher | hard | +0.0598 [+0.0510, +0.0689] | -0.0940 [-0.1207, -0.0678] |
| L6-teacher | not_hard | +0.0452 [+0.0405, +0.0501] | -0.0385 [-0.0517, -0.0253] |
| L6-teacher | source:behavioral | +0.0340 [+0.0193, +0.0502] | +0.0180 [-0.0806, +0.1137] |
| L6-teacher | source:negations | +0.0965 [+0.0808, +0.1121] | -0.2229 [-0.2803, -0.1654] |
| L6-teacher | source:nlqec | +0.1614 [+0.0433, +0.3391] | -0.1429 [-inf, +0.0136] |
| L6-teacher | source:other | +0.0454 [+0.0405, +0.0504] | -0.0386 [-0.0507, -0.0264] |
| L6-teacher | source:parse_pattern | +0.0351 [+0.0258, +0.0447] | -0.0341 [-0.0756, +0.0061] |
| L6-teacher-f0 | negation | +0.0945 [+0.0789, +0.1103] | -0.2372 [-0.2979, -0.1768] |
| L6-teacher-f0 | number_unit | +0.0578 [+0.0449, +0.0711] | -0.0583 [-0.0989, -0.0178] |
| L6-teacher-f0 | long | +0.0466 [+0.0355, +0.0580] | -0.0723 [-0.1049, -0.0400] |
| L6-teacher-f0 | hard | +0.0578 [+0.0494, +0.0663] | -0.0970 [-0.1237, -0.0706] |
| L6-teacher-f0 | not_hard | +0.0432 [+0.0386, +0.0478] | -0.0388 [-0.0520, -0.0257] |
| L6-teacher-f0 | source:behavioral | +0.0294 [+0.0164, +0.0438] | +0.0084 [-0.0837, +0.1019] |
| L6-teacher-f0 | source:negations | +0.0906 [+0.0750, +0.1063] | -0.2259 [-0.2863, -0.1663] |
| L6-teacher-f0 | source:nlqec | +0.1282 [+0.0235, +0.2559] | -0.1429 [-inf, +0.0136] |
| L6-teacher-f0 | source:other | +0.0435 [+0.0389, +0.0481] | -0.0376 [-0.0497, -0.0255] |
| L6-teacher-f0 | source:parse_pattern | +0.0374 [+0.0281, +0.0471] | -0.0484 [-0.0902, -0.0077] |
| L7-distilled-s2-original-hybrid-tbcb-cuda-fp32 | negation | +0.0904 [+0.0744, +0.1063] | -0.2372 [-0.2966, -0.1781] |
| L7-distilled-s2-original-hybrid-tbcb-cuda-fp32 | number_unit | +0.0486 [+0.0344, +0.0631] | -0.0659 [-0.1040, -0.0303] |
| L7-distilled-s2-original-hybrid-tbcb-cuda-fp32 | long | +0.0402 [+0.0285, +0.0523] | -0.0723 [-0.1044, -0.0411] |
| L7-distilled-s2-original-hybrid-tbcb-cuda-fp32 | hard | +0.0509 [+0.0422, +0.0598] | -0.0940 [-0.1202, -0.0682] |
| L7-distilled-s2-original-hybrid-tbcb-cuda-fp32 | not_hard | +0.0278 [+0.0231, +0.0324] | -0.0281 [-0.0410, -0.0152] |
| L7-distilled-s2-original-hybrid-tbcb-cuda-fp32 | source:behavioral | +0.0282 [+0.0126, +0.0453] | -0.0493 [-0.1430, +0.0436] |
| L7-distilled-s2-original-hybrid-tbcb-cuda-fp32 | source:negations | +0.0881 [+0.0726, +0.1038] | -0.2349 [-0.2941, -0.1775] |
| L7-distilled-s2-original-hybrid-tbcb-cuda-fp32 | source:nlqec | +0.1217 [+0.0038, +0.2043] | -0.1429 [-inf, +0.0136] |
| L7-distilled-s2-original-hybrid-tbcb-cuda-fp32 | source:other | +0.0283 [+0.0236, +0.0331] | -0.0245 [-0.0360, -0.0129] |
| L7-distilled-s2-original-hybrid-tbcb-cuda-fp32 | source:parse_pattern | +0.0278 [+0.0190, +0.0371] | -0.0426 [-0.0830, -0.0033] |

## Negation violation rate (dev)

share of dev negation queries with a checkable negated term whose top-1 product (doc_text template tbc) mentions one; tie-aware (evaluator.evaluate_flags via text.negation_violations); lower is better. n = 308 scored queries.

| System | Violation@1 [95% CI] |
|---|---|
| L0-random | 0.3253 [0.2923, 0.3590] |
| L1-bm25-tuned | 0.5108 [0.4545, 0.5660] |
| L2-bge-small-zs | 0.4383 [0.3831, 0.4935] |
| L3-bge-reranker-v2-m3 | 0.3766 [0.3247, 0.4318] |
| L4-readme-s2 | 0.0682 [0.0422, 0.0974] |
| L5-lambdamart-cosine-s3 | 0.0422 [0.0227, 0.0649] |
| L5-train-b-ltr-ce343cba2671764dda2b-s3 | 0.0747 [0.0455, 0.1039] |
| L6-teacher | 0.0682 [0.0422, 0.0974] |
| L6-teacher-f0 | 0.0812 [0.0519, 0.1136] |
| L7-distilled-s2-original-hybrid-tbcb-cuda-fp32 | 0.0812 [0.0519, 0.1136] |

Paired vs L0-random:

| System | Diff [95% CI] | p |
|---|---|---|
| L1-bm25-tuned | +0.1855 [+0.1418, +0.2296] | 2.0e-04 |
| L2-bge-small-zs | +0.1130 [+0.0674, +0.1578] | 2.0e-04 |
| L3-bge-reranker-v2-m3 | +0.0513 [+0.0053, +0.0967] | 0.0298 |
| L4-readme-s2 | -0.2571 [-0.2924, -0.2211] | 2.0e-04 |
| L5-lambdamart-cosine-s3 | -0.2831 [-0.3183, -0.2476] | 2.0e-04 |
| L5-train-b-ltr-ce343cba2671764dda2b-s3 | -0.2506 [-0.2858, -0.2158] | 2.0e-04 |
| L6-teacher | -0.2571 [-0.2930, -0.2209] | 2.0e-04 |
| L6-teacher-f0 | -0.2441 [-0.2806, -0.2083] | 2.0e-04 |
| L7-distilled-s2-original-hybrid-tbcb-cuda-fp32 | -0.2441 [-0.2806, -0.2071] | 2.0e-04 |

Paired vs L1-bm25-tuned:

| System | Diff [95% CI] | p |
|---|---|---|
| L0-random | -0.1855 [-0.2296, -0.1418] | 2.0e-04 |
| L2-bge-small-zs | -0.0725 [-0.1210, -0.0260] | 0.0025 |
| L3-bge-reranker-v2-m3 | -0.1342 [-0.1828, -0.0877] | 2.0e-04 |
| L4-readme-s2 | -0.4426 [-0.5000, -0.3857] | 2.0e-04 |
| L5-lambdamart-cosine-s3 | -0.4686 [-0.5256, -0.4123] | 2.0e-04 |
| L5-train-b-ltr-ce343cba2671764dda2b-s3 | -0.4361 [-0.4925, -0.3810] | 2.0e-04 |
| L6-teacher | -0.4426 [-0.5012, -0.3845] | 2.0e-04 |
| L6-teacher-f0 | -0.4297 [-0.4889, -0.3712] | 2.0e-04 |
| L7-distilled-s2-original-hybrid-tbcb-cuda-fp32 | -0.4297 [-0.4876, -0.3722] | 2.0e-04 |

Paired vs L3-bge-reranker-v2-m3:

| System | Diff [95% CI] | p |
|---|---|---|
| L0-random | -0.0513 [-0.0967, -0.0053] | 0.0298 |
| L1-bm25-tuned | +0.1342 [+0.0877, +0.1828] | 2.0e-04 |
| L2-bge-small-zs | +0.0617 [+0.0130, +0.1104] | 0.0134 |
| L4-readme-s2 | -0.3084 [-0.3604, -0.2565] | 2.0e-04 |
| L5-lambdamart-cosine-s3 | -0.3344 [-0.3889, -0.2810] | 2.0e-04 |
| L5-train-b-ltr-ce343cba2671764dda2b-s3 | -0.3019 [-0.3570, -0.2500] | 2.0e-04 |
| L6-teacher | -0.3084 [-0.3632, -0.2565] | 2.0e-04 |
| L6-teacher-f0 | -0.2955 [-0.3487, -0.2435] | 2.0e-04 |
| L7-distilled-s2-original-hybrid-tbcb-cuda-fp32 | -0.2955 [-0.3495, -0.2432] | 2.0e-04 |

Paired vs L4-readme-s2:

| System | Diff [95% CI] | p |
|---|---|---|
| L0-random | +0.2571 [+0.2211, +0.2924] | 2.0e-04 |
| L1-bm25-tuned | +0.4426 [+0.3857, +0.5000] | 2.0e-04 |
| L2-bge-small-zs | +0.3701 [+0.3147, +0.4266] | 2.0e-04 |
| L3-bge-reranker-v2-m3 | +0.3084 [+0.2565, +0.3604] | 2.0e-04 |
| L5-lambdamart-cosine-s3 | -0.0260 [-0.0549, +0.0000] | 0.0699 |
| L5-train-b-ltr-ce343cba2671764dda2b-s3 | +0.0065 [-0.0263, +0.0390] | 0.7665 |
| L6-teacher | +0.0000 [-0.0260, +0.0260] | 1.0000 |
| L6-teacher-f0 | +0.0130 [-0.0130, +0.0390] | 0.3726 |
| L7-distilled-s2-original-hybrid-tbcb-cuda-fp32 | +0.0130 [-0.0065, +0.0359] | 0.2625 |

## Run files

| System | sha256 (first 16) | Sidecar created (UTC) |
|---|---|---|
| L0-expected-random | 6f7515534ad1070f | 2026-10-31T03:09:30Z |
| L0-random | closed-form:d8fa |  |
| L1-bm25-tuned | 18cb10f8f30b3b6f | 2026-10-30T21:04:29Z |
| L1-bm25-untuned | 5662e022fb7e1547 | 2026-10-30T21:04:29Z |
| L2-bge-small-zs | f7e9c10285f66de6 | 2026-10-28T18:14:28Z |
| L2-minilm-l12-zs | faee30091bd8fdf3 | 2026-10-28T18:05:23Z |
| L3-bge-reranker-v2-m3 | 461a839ec9c44849 | 2026-10-31T01:35:20Z |
| L3-minilm-l6-tbc-l128-onnx-fp32 | 9bd66ad3f624edfc | 2026-10-31T01:29:11Z |
| L3-minilm-l6-tbc-l128-onnx-int8 | 43ad27c2b0596f76 | 2026-10-31T01:33:17Z |
| L3-minilm-l6-tbc-l32-onnx-fp32 | d9e78456a48eb540 | 2026-10-31T01:20:10Z |
| L3-minilm-l6-tbc-l32-onnx-int8 | fb133a784b9f3f6d | 2026-10-31T01:21:14Z |
| L3-minilm-l6-tbc-l64-onnx-fp32 | 7371920b7167fbae | 2026-10-31T01:27:45Z |
| L3-minilm-l6-tbc-l64-onnx-int8 | 6445d7b223cd538a | 2026-10-31T01:31:42Z |
| L3-msmarco-minilm-l12 | 7cbb72b5f60130d5 | 2026-10-31T01:06:10Z |
| L3-msmarco-minilm-l6 | 5b69775db9027e6a | 2026-10-28T23:35:57Z |
| L4-readme-h400-s1 | 173d02f6ee821c31 | 2026-10-28T23:06:35Z |
| L4-readme-h400-s2 | 4b2594d604967c2b | 2026-10-28T23:06:35Z |
| L4-readme-h400-s3 | 50c32ac4f822398d | 2026-10-28T23:06:35Z |
| L4-readme-s1 | df52d5fb74c1e1d1 | 2026-10-28T23:12:20Z |
| L4-readme-s2 | 42494e6cf4c6c580 | 2026-10-28T23:20:40Z |
| L4-readme-s3 | 09e79a7f5b4c695c | 2026-10-28T23:30:01Z |
| L5-fused-lambdamart-s1 | e6c68016685106ef | 2026-10-31T02:22:03Z |
| L5-fused-lambdamart-s2 | 84cc0770963a14aa | 2026-10-31T02:22:03Z |
| L5-fused-lambdamart-s3 | 0307c9680474c8d5 | 2026-10-31T02:22:03Z |
| L5-lambdamart-cosine-s1 | a149d8a67c523e5f | 2026-10-30T21:29:10Z |
| L5-lambdamart-cosine-s2 | 35c5612064a1674e | 2026-10-30T21:29:11Z |
| L5-lambdamart-cosine-s3 | 836605bf00c9fd6e | 2026-10-30T21:29:11Z |
| L5-lambdamart-noneg-s1 | 49f86c91c004726f | 2026-10-30T21:32:32Z |
| L5-lambdamart-noneg-s2 | 07ed8266f489d81d | 2026-10-30T21:32:33Z |
| L5-lambdamart-noneg-s3 | b65bfacb87f95107 | 2026-10-30T21:32:33Z |
| L5-lambdamart-s1 | 6ec301c495ac53fb | 2026-10-30T21:32:30Z |
| L5-lambdamart-s2 | d0dd2d76fa98c7fb | 2026-10-30T21:32:30Z |
| L5-lambdamart-s3 | 0bdc9b27c69ec063 | 2026-10-30T21:32:31Z |
| L5-train-b-ltr-ce343cba2671764dda2b-s1 | cd597e795d552898 | 2026-11-17T15:42:04Z |
| L5-train-b-ltr-ce343cba2671764dda2b-s2 | 0b01520fa4d87c06 | 2026-11-17T15:42:04Z |
| L5-train-b-ltr-ce343cba2671764dda2b-s3 | 0081d1d487a848aa | 2026-11-17T15:42:04Z |
| L6-teacher | 432f790f21ba3ce6 | 2026-10-31T03:05:51Z |
| L6-teacher-f0 | 3ff39eabc6d343f0 | 2026-10-31T03:25:44Z |
| L6-teacher-f1 | 52676d768f343e87 | 2026-10-31T03:37:22Z |
| L7-distilled-s1-original-hybrid-aug-cuda-fp32 | 5c83e701fee006c8 | 2026-10-31T11:18:27Z |
| L7-distilled-s1-original-hybrid-tbcb-cuda-fp32 | e9032dcd937f033c | 2026-11-17T03:30:01Z |
| L7-distilled-s1-original-hybrid-tbcd-cuda-fp32 | 9d92b076b6df01f7 | 2026-11-17T11:13:26Z |
| L7-distilled-s1-original-judged-cuda-fp32 | 57eb906c3090c62d | 2026-10-31T11:28:30Z |
| L7-distilled-s2-original-hybrid-aug-cuda-fp32 | 17aa0ad3bfde6a29 | 2026-10-31T11:21:48Z |
| L7-distilled-s2-original-hybrid-tbcb-cuda-fp32 | 544ae916c8b9f3cb | 2026-11-17T08:41:46Z |
| L7-distilled-s2-original-hybrid-tbcd-cuda-fp32 | bd06f76378682ccc | 2026-11-17T11:52:16Z |
| L7-distilled-s2-original-judged-cuda-fp32 | 8dae1aab069f69ad | 2026-10-31T11:32:01Z |
| L7-distilled-s3-original-hybrid-aug-cuda-fp32 | 672efa280e4e53c2 | 2026-10-31T11:25:03Z |
| L7-distilled-s3-original-hybrid-aug-onnx-l128-b10-fp32-operating-grid-x7b47b796c60af9e0eb18 | f5e1d5b423e5b3a3 | 2026-10-31T13:32:03Z |
| L7-distilled-s3-original-hybrid-aug-onnx-l128-b10-int8-operating-grid-x7b47b796c60af9e0eb18 | 4c741b3390952598 | 2026-10-31T13:36:32Z |
| L7-distilled-s3-original-hybrid-aug-onnx-l128-b20-fp32-operating-grid-x7b47b796c60af9e0eb18 | f5e1d5b423e5b3a3 | 2026-10-31T14:58:33Z |
| L7-distilled-s3-original-hybrid-aug-onnx-l128-b20-int8-operating-grid-x7b47b796c60af9e0eb18 | 6821190bd05bf317 | 2026-10-31T15:03:41Z |
| L7-distilled-s3-original-hybrid-aug-onnx-l128-b50-fp32-operating-grid-x7b47b796c60af9e0eb18 | f5e1d5b423e5b3a3 | 2026-10-31T15:38:55Z |
| L7-distilled-s3-original-hybrid-aug-onnx-l128-b50-int8-operating-grid-x7b47b796c60af9e0eb18 | 5b5c75d01f90f5ef | 2026-10-31T15:43:48Z |
| L7-distilled-s3-original-hybrid-aug-onnx-l32-b10-fp32-operating-grid-x831425e930e676481ce4 | a37222526f74afe0 | 2026-10-31T12:59:05Z |
| L7-distilled-s3-original-hybrid-aug-onnx-l32-b10-int8-operating-grid-x831425e930e676481ce4 | 4c63728d4ce044df | 2026-10-31T13:00:01Z |
| L7-distilled-s3-original-hybrid-aug-onnx-l32-b20-fp32-operating-grid-x831425e930e676481ce4 | a37222526f74afe0 | 2026-10-31T13:46:25Z |
| L7-distilled-s3-original-hybrid-aug-onnx-l32-b20-int8-operating-grid-x831425e930e676481ce4 | 1456afc53543f269 | 2026-10-31T13:49:25Z |
| L7-distilled-s3-original-hybrid-aug-onnx-l32-b50-fp32-operating-grid-x831425e930e676481ce4 | a37222526f74afe0 | 2026-10-31T15:13:10Z |
| L7-distilled-s3-original-hybrid-aug-onnx-l32-b50-int8-operating-grid-x831425e930e676481ce4 | 52cc09a1fff68162 | 2026-10-31T15:13:35Z |
| L7-distilled-s3-original-hybrid-aug-onnx-l64-b10-fp32-operating-grid-x1b00d91b1dc4affd7ee3 | bde64fccc222a419 | 2026-10-31T13:10:23Z |
| L7-distilled-s3-original-hybrid-aug-onnx-l64-b10-int8-operating-grid-x1b00d91b1dc4affd7ee3 | ac64d4c1b46bb9d3 | 2026-10-31T13:14:54Z |
| L7-distilled-s3-original-hybrid-aug-onnx-l64-b20-fp32-operating-grid-x1b00d91b1dc4affd7ee3 | bde64fccc222a419 | 2026-10-31T14:06:57Z |
| L7-distilled-s3-original-hybrid-aug-onnx-l64-b20-int8-operating-grid-x1b00d91b1dc4affd7ee3 | ada3c9bf68fd7693 | 2026-10-31T14:11:38Z |
| L7-distilled-s3-original-hybrid-aug-onnx-l64-b50-fp32-operating-grid-x1b00d91b1dc4affd7ee3 | bde64fccc222a419 | 2026-10-31T15:23:27Z |
| L7-distilled-s3-original-hybrid-aug-onnx-l64-b50-int8-operating-grid-x1b00d91b1dc4affd7ee3 | 5240faf1bf9f0a60 | 2026-10-31T15:28:01Z |
| L7-distilled-s3-original-hybrid-tbcb-cuda-fp32 | 485d16e12429b05d | 2026-11-17T10:41:09Z |
| L7-distilled-s3-original-hybrid-tbcd-cuda-fp32 | 5de5d7843e260392 | 2026-11-17T12:24:30Z |
| L7-distilled-s3-original-judged-cuda-fp32 | 26a657a4fc338164 | 2026-10-31T11:35:34Z |
| L7-label-twin-s1-original-hybrid-aug-cuda-fp32 | 9863d4cd04a00d01 | 2026-10-31T11:08:41Z |
| L7-label-twin-s1-original-hybrid-binary-bce-cuda-fp32 | 8bbc56046dd7755b | 2026-10-31T11:39:11Z |
| L7-label-twin-s1-original-hybrid-class-ce-cuda-fp32 | 441b0c2acac6d985 | 2026-10-31T13:04:33Z |
| L7-label-twin-s1-original-hybrid-gain-mse-cuda-fp32 | 6b8291307fd2beaf | 2026-10-31T12:03:23Z |
| L7-label-twin-s2-original-hybrid-aug-cuda-fp32 | ca64d6f77244fbc1 | 2026-10-31T11:11:58Z |
| L7-label-twin-s2-original-hybrid-binary-bce-cuda-fp32 | 99069b9fc0896174 | 2026-10-31T11:42:27Z |
| L7-label-twin-s2-original-hybrid-class-ce-cuda-fp32 | 98b2e31a524825fb | 2026-10-31T23:03:00Z |
| L7-label-twin-s2-original-hybrid-gain-mse-cuda-fp32 | 1fea8b095a4bd892 | 2026-10-31T12:22:26Z |
| L7-label-twin-s3-original-hybrid-aug-cuda-fp32 | 8fbc27bf1dcf7ac6 | 2026-10-31T11:15:07Z |
| L7-label-twin-s3-original-hybrid-binary-bce-cuda-fp32 | c101cdf54a4e00cc | 2026-10-31T11:45:37Z |
| L7-label-twin-s3-original-hybrid-class-ce-cuda-fp32 | 01949b099081780a | 2026-10-31T23:26:45Z |
| L7-label-twin-s3-original-hybrid-gain-mse-cuda-fp32 | e5ef72a90de2dad4 | 2026-10-31T12:41:53Z |
