# Development evidence

4,068 dev queries; corrected linear gains. These are descriptive results on data used for development. Test access is tracked separately in the access ledger.

| System | Full nDCG [95% CI] | Exact-P@4 | Irrelevant@4 | Δ nDCG vs tuned BM25 |
|---|---:|---:|---:|---:|
| L0-expected-random | 0.7432 [0.7390, 0.7474] | 0.4279 | 0.3540 | -0.0887 |
| L1-bm25-tuned | 0.8318 [0.8270, 0.8365] | 0.5807 | 0.2505 | +0.0000 |
| L1-bm25-untuned | 0.8201 [0.8152, 0.8249] | 0.5626 | 0.2620 | -0.0117 |
| L2-bge-small-zs | 0.8364 [0.8318, 0.8409] | 0.5861 | 0.2381 | +0.0045 |
| L2-minilm-l12-zs | 0.8244 [0.8197, 0.8290] | 0.5616 | 0.2478 | -0.0074 |
| L3-bge-reranker-v2-m3 | 0.8558 [0.8513, 0.8602] | 0.6244 | 0.2320 | +0.0239 |
| L3-minilm-l6-tbc-l128-onnx-fp32 | 0.8329 [0.8283, 0.8375] | 0.5780 | 0.2519 | +0.0010 |
| L3-minilm-l6-tbc-l128-onnx-int8 | 0.8322 [0.8277, 0.8369] | 0.5782 | 0.2528 | +0.0004 |
| L3-minilm-l6-tbc-l32-onnx-fp32 | 0.8315 [0.8270, 0.8361] | 0.5740 | 0.2489 | -0.0003 |
| L3-minilm-l6-tbc-l32-onnx-int8 | 0.8316 [0.8270, 0.8363] | 0.5746 | 0.2491 | -0.0002 |
| L3-minilm-l6-tbc-l64-onnx-fp32 | 0.8329 [0.8283, 0.8375] | 0.5781 | 0.2514 | +0.0011 |
| L3-minilm-l6-tbc-l64-onnx-int8 | 0.8321 [0.8275, 0.8367] | 0.5770 | 0.2516 | +0.0003 |
| L3-msmarco-minilm-l12 | 0.8310 [0.8264, 0.8356] | 0.5741 | 0.2525 | -0.0008 |
| L3-msmarco-minilm-l6 | 0.8329 [0.8283, 0.8375] | 0.5780 | 0.2519 | +0.0010 |
| L4-readme-h400-s1 | 0.8514 [0.8470, 0.8559] | 0.6171 | 0.2293 | +0.0196 |
| L4-readme-h400-s2 | 0.8516 [0.8471, 0.8561] | 0.6186 | 0.2277 | +0.0198 |
| L4-readme-h400-s3 | 0.8514 [0.8470, 0.8559] | 0.6160 | 0.2304 | +0.0196 |
| L4-readme-s1 | 0.8519 [0.8474, 0.8563] | 0.6193 | 0.2292 | +0.0201 |
| L4-readme-s2 | 0.8528 [0.8483, 0.8573] | 0.6180 | 0.2264 | +0.0210 |
| L4-readme-s3 | 0.8529 [0.8485, 0.8574] | 0.6200 | 0.2287 | +0.0211 |
| L5-fused-lambdamart-s1 | 0.8269 [0.8220, 0.8319] | 0.5771 | 0.2749 | -0.0049 |
| L5-fused-lambdamart-s2 | 0.8265 [0.8215, 0.8314] | 0.5733 | 0.2750 | -0.0053 |
| L5-fused-lambdamart-s3 | 0.8263 [0.8213, 0.8312] | 0.5745 | 0.2767 | -0.0056 |
| L5-lambdamart-cosine-s1 | 0.8534 [0.8488, 0.8579] | 0.6192 | 0.2236 | +0.0216 |
| L5-lambdamart-cosine-s2 | 0.8544 [0.8498, 0.8588] | 0.6188 | 0.2243 | +0.0225 |
| L5-lambdamart-cosine-s3 | 0.8538 [0.8492, 0.8582] | 0.6185 | 0.2227 | +0.0219 |
| L5-lambdamart-noneg-s1 | 0.8374 [0.8327, 0.8420] | 0.5914 | 0.2535 | +0.0056 |
| L5-lambdamart-noneg-s2 | 0.8371 [0.8324, 0.8417] | 0.5920 | 0.2550 | +0.0053 |
| L5-lambdamart-noneg-s3 | 0.8373 [0.8326, 0.8419] | 0.5905 | 0.2553 | +0.0055 |
| L5-lambdamart-s1 | 0.8421 [0.8374, 0.8468] | 0.6037 | 0.2465 | +0.0103 |
| L5-lambdamart-s2 | 0.8424 [0.8377, 0.8469] | 0.6030 | 0.2465 | +0.0105 |
| L5-lambdamart-s3 | 0.8417 [0.8370, 0.8463] | 0.6022 | 0.2478 | +0.0099 |
| L5-train-b-ltr-ce343cba2671764dda2b-s1 | 0.8251 [0.8201, 0.8300] | 0.5716 | 0.2857 | -0.0067 |
| L5-train-b-ltr-ce343cba2671764dda2b-s2 | 0.8256 [0.8206, 0.8306] | 0.5728 | 0.2850 | -0.0062 |
| L5-train-b-ltr-ce343cba2671764dda2b-s3 | 0.8253 [0.8203, 0.8303] | 0.5718 | 0.2820 | -0.0065 |
| L6-teacher-f0 | 0.8786 [0.8743, 0.8828] | 0.6719 | 0.1973 | +0.0468 |
| L6-teacher-f1 | 0.8779 [0.8737, 0.8821] | 0.6673 | 0.2048 | +0.0461 |
| L6-teacher | 0.8807 [0.8764, 0.8849] | 0.6721 | 0.1983 | +0.0488 |
| L7-distilled-s1-original-hybrid-aug-cuda-fp32 | 0.8634 [0.8590, 0.8678] | 0.6433 | 0.2069 | +0.0316 |
| L7-distilled-s1-original-hybrid-tbcb-cuda-fp32 | 0.8657 [0.8612, 0.8701] | 0.6476 | 0.2097 | +0.0339 |
| L7-distilled-s1-original-hybrid-tbcd-cuda-fp32 | 0.8643 [0.8599, 0.8687] | 0.6446 | 0.2071 | +0.0324 |
| L7-distilled-s1-original-judged-cuda-fp32 | 0.8622 [0.8578, 0.8667] | 0.6401 | 0.2181 | +0.0304 |
| L7-distilled-s2-original-hybrid-aug-cuda-fp32 | 0.8624 [0.8579, 0.8669] | 0.6413 | 0.2113 | +0.0306 |
| L7-distilled-s2-original-hybrid-tbcb-cuda-fp32 | 0.8653 [0.8609, 0.8698] | 0.6473 | 0.2061 | +0.0335 |
| L7-distilled-s2-original-hybrid-tbcd-cuda-fp32 | 0.8640 [0.8595, 0.8684] | 0.6446 | 0.2048 | +0.0321 |
| L7-distilled-s2-original-judged-cuda-fp32 | 0.8634 [0.8589, 0.8678] | 0.6400 | 0.2173 | +0.0315 |
| L7-distilled-s3-original-hybrid-aug-cuda-fp32 | 0.8629 [0.8585, 0.8674] | 0.6432 | 0.2074 | +0.0311 |
| L7-distilled-s3-original-hybrid-aug-onnx-l128-b10-fp32-operating-grid-x7b47b796c60af9e0eb18 | 0.8630 [0.8585, 0.8675] | 0.6435 | 0.2074 | +0.0312 |
| L7-distilled-s3-original-hybrid-aug-onnx-l128-b10-int8-operating-grid-x7b47b796c60af9e0eb18 | 0.8627 [0.8583, 0.8672] | 0.6411 | 0.2128 | +0.0309 |
| L7-distilled-s3-original-hybrid-aug-onnx-l128-b20-fp32-operating-grid-x7b47b796c60af9e0eb18 | 0.8630 [0.8585, 0.8675] | 0.6435 | 0.2074 | +0.0312 |
| L7-distilled-s3-original-hybrid-aug-onnx-l128-b20-int8-operating-grid-x7b47b796c60af9e0eb18 | 0.8624 [0.8580, 0.8669] | 0.6402 | 0.2093 | +0.0306 |
| L7-distilled-s3-original-hybrid-aug-onnx-l128-b50-fp32-operating-grid-x7b47b796c60af9e0eb18 | 0.8630 [0.8585, 0.8675] | 0.6435 | 0.2074 | +0.0312 |
| L7-distilled-s3-original-hybrid-aug-onnx-l128-b50-int8-operating-grid-x7b47b796c60af9e0eb18 | 0.8625 [0.8580, 0.8669] | 0.6399 | 0.2093 | +0.0307 |
| L7-distilled-s3-original-hybrid-aug-onnx-l32-b10-fp32-operating-grid-x831425e930e676481ce4 | 0.8584 [0.8538, 0.8629] | 0.6327 | 0.2152 | +0.0266 |
| L7-distilled-s3-original-hybrid-aug-onnx-l32-b10-int8-operating-grid-x831425e930e676481ce4 | 0.8587 [0.8542, 0.8632] | 0.6307 | 0.2135 | +0.0269 |
| L7-distilled-s3-original-hybrid-aug-onnx-l32-b20-fp32-operating-grid-x831425e930e676481ce4 | 0.8584 [0.8538, 0.8629] | 0.6327 | 0.2152 | +0.0266 |
| L7-distilled-s3-original-hybrid-aug-onnx-l32-b20-int8-operating-grid-x831425e930e676481ce4 | 0.8590 [0.8544, 0.8634] | 0.6330 | 0.2143 | +0.0271 |
| L7-distilled-s3-original-hybrid-aug-onnx-l32-b50-fp32-operating-grid-x831425e930e676481ce4 | 0.8584 [0.8538, 0.8629] | 0.6327 | 0.2152 | +0.0266 |
| L7-distilled-s3-original-hybrid-aug-onnx-l32-b50-int8-operating-grid-x831425e930e676481ce4 | 0.8590 [0.8545, 0.8634] | 0.6325 | 0.2143 | +0.0272 |
| L7-distilled-s3-original-hybrid-aug-onnx-l64-b10-fp32-operating-grid-x1b00d91b1dc4affd7ee3 | 0.8629 [0.8585, 0.8674] | 0.6432 | 0.2074 | +0.0311 |
| L7-distilled-s3-original-hybrid-aug-onnx-l64-b10-int8-operating-grid-x1b00d91b1dc4affd7ee3 | 0.8624 [0.8580, 0.8669] | 0.6413 | 0.2113 | +0.0306 |
| L7-distilled-s3-original-hybrid-aug-onnx-l64-b20-fp32-operating-grid-x1b00d91b1dc4affd7ee3 | 0.8629 [0.8585, 0.8674] | 0.6432 | 0.2074 | +0.0311 |
| L7-distilled-s3-original-hybrid-aug-onnx-l64-b20-int8-operating-grid-x1b00d91b1dc4affd7ee3 | 0.8625 [0.8580, 0.8670] | 0.6420 | 0.2076 | +0.0307 |
| L7-distilled-s3-original-hybrid-aug-onnx-l64-b50-fp32-operating-grid-x1b00d91b1dc4affd7ee3 | 0.8629 [0.8585, 0.8674] | 0.6432 | 0.2074 | +0.0311 |
| L7-distilled-s3-original-hybrid-aug-onnx-l64-b50-int8-operating-grid-x1b00d91b1dc4affd7ee3 | 0.8626 [0.8582, 0.8671] | 0.6417 | 0.2093 | +0.0308 |
| L7-distilled-s3-original-hybrid-tbcb-cuda-fp32 | 0.8652 [0.8607, 0.8696] | 0.6464 | 0.2106 | +0.0333 |
| L7-distilled-s3-original-hybrid-tbcd-cuda-fp32 | 0.8637 [0.8593, 0.8682] | 0.6443 | 0.2075 | +0.0319 |
| L7-distilled-s3-original-judged-cuda-fp32 | 0.8618 [0.8573, 0.8662] | 0.6390 | 0.2170 | +0.0299 |
| L7-label-twin-s1-original-hybrid-aug-cuda-fp32 | 0.8459 [0.8412, 0.8505] | 0.6079 | 0.2421 | +0.0140 |
| L7-label-twin-s1-original-hybrid-binary-bce-cuda-fp32 | 0.8515 [0.8469, 0.8561] | 0.6195 | 0.2313 | +0.0197 |
| L7-label-twin-s1-original-hybrid-class-ce-cuda-fp32 | 0.8440 [0.8394, 0.8487] | 0.6063 | 0.2383 | +0.0122 |
| L7-label-twin-s1-original-hybrid-gain-mse-cuda-fp32 | 0.8490 [0.8444, 0.8536] | 0.6163 | 0.2351 | +0.0172 |
| L7-label-twin-s2-original-hybrid-aug-cuda-fp32 | 0.8446 [0.8399, 0.8492] | 0.6068 | 0.2470 | +0.0127 |
| L7-label-twin-s2-original-hybrid-binary-bce-cuda-fp32 | 0.8517 [0.8471, 0.8563] | 0.6187 | 0.2366 | +0.0199 |
| L7-label-twin-s2-original-hybrid-class-ce-cuda-fp32 | 0.8447 [0.8401, 0.8494] | 0.6053 | 0.2435 | +0.0129 |
| L7-label-twin-s2-original-hybrid-gain-mse-cuda-fp32 | 0.8477 [0.8431, 0.8524] | 0.6152 | 0.2345 | +0.0159 |
| L7-label-twin-s3-original-hybrid-aug-cuda-fp32 | 0.8449 [0.8403, 0.8496] | 0.6043 | 0.2499 | +0.0131 |
| L7-label-twin-s3-original-hybrid-binary-bce-cuda-fp32 | 0.8509 [0.8462, 0.8555] | 0.6190 | 0.2359 | +0.0190 |
| L7-label-twin-s3-original-hybrid-class-ce-cuda-fp32 | 0.8433 [0.8387, 0.8479] | 0.6046 | 0.2473 | +0.0115 |
| L7-label-twin-s3-original-hybrid-gain-mse-cuda-fp32 | 0.8486 [0.8439, 0.8531] | 0.6135 | 0.2374 | +0.0167 |

Irrelevant@4 is the probability of at least one judged Irrelevant in the first four. Lower is better. Exact-P@4 excludes queries with no judged Exact.

Intervals resample normalized-query clusters (10,000 replicates). Multi-seed procedure variability is recorded separately in evaluation.json.

## Full-catalog retrieval

Unjudged products remain unjudged. DCG bounds reflect the incomplete judgment pool; this table is separate from Protocol A.

| System | Pool Exact recall@500 | DCG@10 lower | DCG@10 upper | Judged@10 |
|---|---:|---:|---:|---:|
| B-bm25 | 0.6709 | 0.9470 | 4.0284 | 0.2826 |
| B-dense | 0.6676 | 0.9033 | 4.1385 | 0.2561 |
| B-final-v1-0c0a26f9a7e8c7c3d928061f | 0.3581 | 1.1230 | 4.1085 | 0.3055 |
| B-final-v2-8b8a2e35563449f890e547da | 0.3425 | 1.0960 | 4.1627 | 0.2847 |
| B-fused-ltr-s1 | 0.4387 | 1.0221 | 4.1134 | 0.2786 |
| B-fused-ltr-s2 | 0.4382 | 1.0244 | 4.1133 | 0.2793 |
| B-fused-ltr-s3 | 0.4375 | 1.0220 | 4.1134 | 0.2785 |
| B-hybrid-rrf-w0.25-dedup | 0.7038 | 1.0199 | 4.0413 | 0.2990 |
| B-hybrid-rrf-w0.25-keep | 0.7081 | 1.0207 | 4.0408 | 0.2994 |
| B-hybrid-rrf-w0.5-dedup | 0.7190 | 1.0332 | 4.0398 | 0.3034 |
| B-hybrid-rrf-w0.5-keep | 0.7231 | 1.0341 | 4.0397 | 0.3037 |
| B-hybrid-rrf-w1-dedup | 0.7249 | 1.0300 | 4.0497 | 0.3002 |
| B-hybrid-rrf-w1-keep | 0.7286 | 1.0313 | 4.0493 | 0.3007 |
| B-hybrid-rrf-w2-dedup | 0.7214 | 1.0094 | 4.0726 | 0.2892 |
| B-hybrid-rrf-w2-keep | 0.7249 | 1.0119 | 4.0721 | 0.2900 |
| B-hybrid-rrf-w4-dedup | 0.7080 | 0.9895 | 4.0924 | 0.2790 |
| B-hybrid-rrf-w4-keep | 0.7116 | 0.9917 | 4.0918 | 0.2797 |
| B-hybrid-rrf | 0.7190 | 1.0332 | 4.0398 | 0.3034 |
| B-ltr-lexical-s1 | 0.4331 | 1.0108 | 4.1074 | 0.2732 |
| B-train-b-ltr-ce343cba2671764dda2b-s1 | 0.4430 | 1.0336 | 4.0993 | 0.2850 |
| B-train-b-ltr-ce343cba2671764dda2b-s2 | 0.4423 | 1.0363 | 4.0991 | 0.2852 |
| B-train-b-ltr-ce343cba2671764dda2b-s3 | 0.4429 | 1.0354 | 4.1012 | 0.2846 |
| B-trained-dense-in-batch-s1-0483ec954c04439b | 0.6947 | 0.9374 | 4.1502 | 0.2608 |
| B-trained-dense-in-batch-s2-ddd7e5c4352e29bc | 0.6957 | 0.9363 | 4.1519 | 0.2602 |
| B-trained-dense-in-batch-s3-77b953e178808cfb | 0.6951 | 0.9481 | 4.1506 | 0.2625 |
| B-trained-dense-labeled-i-s1-05664f8ba9a67a0e | 0.6718 | 0.8946 | 4.1986 | 0.2427 |
| B-trained-dense-labeled-i-s2-2a2fdd07c85469e6 | 0.6743 | 0.8930 | 4.2037 | 0.2412 |
| B-trained-dense-labeled-i-s3-c62f429e06df1de1 | 0.6733 | 0.8984 | 4.2025 | 0.2421 |
| B-trained-dense-mined-s1-182ce824c7ed1ccc | 0.6906 | 0.9558 | 4.1795 | 0.2582 |
| B-trained-dense-mined-s2-22d20f3e7faad9bf | 0.6926 | 0.9588 | 4.1815 | 0.2581 |
| B-trained-dense-mined-s3-85b8776a427b05bf | 0.6919 | 0.9590 | 4.1785 | 0.2591 |
| B-trained-hybrid-in-batch-s1-0483ec954c04439b | 0.7351 | 1.0698 | 4.0448 | 0.3101 |
| B-trained-hybrid-in-batch-s2-ddd7e5c4352e29bc | 0.7357 | 1.0698 | 4.0460 | 0.3102 |
| B-trained-hybrid-in-batch-s3-77b953e178808cfb | 0.7351 | 1.0702 | 4.0431 | 0.3109 |
| B-trained-hybrid-labeled-i-s1-05664f8ba9a67a0e | 0.7327 | 1.0826 | 4.0502 | 0.3121 |
| B-trained-hybrid-labeled-i-s2-2a2fdd07c85469e6 | 0.7340 | 1.0780 | 4.0525 | 0.3109 |
| B-trained-hybrid-labeled-i-s3-c62f429e06df1de1 | 0.7327 | 1.0832 | 4.0514 | 0.3124 |
| B-trained-hybrid-mined-s1-182ce824c7ed1ccc | 0.7384 | 1.0872 | 4.0479 | 0.3134 |
| B-trained-hybrid-mined-s2-22d20f3e7faad9bf | 0.7376 | 1.0916 | 4.0494 | 0.3139 |
| B-trained-hybrid-mined-s3-85b8776a427b05bf | 0.7387 | 1.0886 | 4.0475 | 0.3140 |

## Stage survival

| Run | Maximum returned depth | Exact recall@20 | Exact recall@50 | Exact recall@200 | Exact recall@500 |
|---|---:|---:|---:|---:|---:|
| B-bm25 | 500 | 0.3328 | 0.4347 | 0.5829 | 0.6709 |
| B-dense | 500 | 0.3118 | 0.4176 | 0.5739 | 0.6676 |
| B-final-v1-0c0a26f9a7e8c7c3d928061f | 20 | 0.3581 | 0.3581 | 0.3581 | 0.3581 |
| B-final-v2-8b8a2e35563449f890e547da | 20 | 0.3425 | 0.3425 | 0.3425 | 0.3425 |
| B-fused-ltr-s1 | 50 | 0.3389 | 0.4387 | 0.4387 | 0.4387 |
| B-fused-ltr-s2 | 50 | 0.3375 | 0.4382 | 0.4382 | 0.4382 |
| B-fused-ltr-s3 | 50 | 0.3377 | 0.4375 | 0.4375 | 0.4375 |
| B-hybrid-rrf-w0.25-dedup | 500 | 0.3484 | 0.4549 | 0.6068 | 0.7038 |
| B-hybrid-rrf-w0.25-keep | 500 | 0.3493 | 0.4561 | 0.6095 | 0.7081 |
| B-hybrid-rrf-w0.5-dedup | 500 | 0.3581 | 0.4710 | 0.6324 | 0.7190 |
| B-hybrid-rrf-w0.5-keep | 500 | 0.3594 | 0.4731 | 0.6357 | 0.7231 |
| B-hybrid-rrf-w1-dedup | 500 | 0.3629 | 0.4864 | 0.6418 | 0.7249 |
| B-hybrid-rrf-w1-keep | 500 | 0.3647 | 0.4887 | 0.6450 | 0.7286 |
| B-hybrid-rrf-w2-dedup | 500 | 0.3442 | 0.4579 | 0.6354 | 0.7214 |
| B-hybrid-rrf-w2-keep | 500 | 0.3458 | 0.4603 | 0.6388 | 0.7249 |
| B-hybrid-rrf-w4-dedup | 500 | 0.3316 | 0.4392 | 0.6036 | 0.7080 |
| B-hybrid-rrf-w4-keep | 500 | 0.3330 | 0.4414 | 0.6063 | 0.7116 |
| B-hybrid-rrf | 500 | 0.3581 | 0.4710 | 0.6324 | 0.7190 |
| B-ltr-lexical-s1 | 50 | 0.3361 | 0.4331 | 0.4331 | 0.4331 |
| B-train-b-ltr-ce343cba2671764dda2b-s1 | 50 | 0.3424 | 0.4430 | 0.4430 | 0.4430 |
| B-train-b-ltr-ce343cba2671764dda2b-s2 | 50 | 0.3431 | 0.4423 | 0.4423 | 0.4423 |
| B-train-b-ltr-ce343cba2671764dda2b-s3 | 50 | 0.3425 | 0.4429 | 0.4429 | 0.4429 |
| B-trained-dense-in-batch-s1-0483ec954c04439b | 500 | 0.3185 | 0.4274 | 0.5928 | 0.6947 |
| B-trained-dense-in-batch-s2-ddd7e5c4352e29bc | 500 | 0.3212 | 0.4279 | 0.5944 | 0.6957 |
| B-trained-dense-in-batch-s3-77b953e178808cfb | 500 | 0.3216 | 0.4297 | 0.5978 | 0.6951 |
| B-trained-dense-labeled-i-s1-05664f8ba9a67a0e | 500 | 0.3063 | 0.4098 | 0.5734 | 0.6718 |
| B-trained-dense-labeled-i-s2-2a2fdd07c85469e6 | 500 | 0.3069 | 0.4106 | 0.5733 | 0.6743 |
| B-trained-dense-labeled-i-s3-c62f429e06df1de1 | 500 | 0.3060 | 0.4117 | 0.5724 | 0.6733 |
| B-trained-dense-mined-s1-182ce824c7ed1ccc | 500 | 0.3247 | 0.4316 | 0.5948 | 0.6906 |
| B-trained-dense-mined-s2-22d20f3e7faad9bf | 500 | 0.3246 | 0.4340 | 0.5959 | 0.6926 |
| B-trained-dense-mined-s3-85b8776a427b05bf | 500 | 0.3256 | 0.4330 | 0.5952 | 0.6919 |
| B-trained-hybrid-in-batch-s1-0483ec954c04439b | 500 | 0.3696 | 0.4760 | 0.6476 | 0.7351 |
| B-trained-hybrid-in-batch-s2-ddd7e5c4352e29bc | 500 | 0.3697 | 0.4760 | 0.6479 | 0.7357 |
| B-trained-hybrid-in-batch-s3-77b953e178808cfb | 500 | 0.3688 | 0.4768 | 0.6489 | 0.7351 |
| B-trained-hybrid-labeled-i-s1-05664f8ba9a67a0e | 500 | 0.3715 | 0.4778 | 0.6464 | 0.7327 |
| B-trained-hybrid-labeled-i-s2-2a2fdd07c85469e6 | 500 | 0.3713 | 0.4786 | 0.6470 | 0.7340 |
| B-trained-hybrid-labeled-i-s3-c62f429e06df1de1 | 500 | 0.3714 | 0.4783 | 0.6469 | 0.7327 |
| B-trained-hybrid-mined-s1-182ce824c7ed1ccc | 500 | 0.3730 | 0.4813 | 0.6518 | 0.7384 |
| B-trained-hybrid-mined-s2-22d20f3e7faad9bf | 500 | 0.3734 | 0.4819 | 0.6521 | 0.7376 |
| B-trained-hybrid-mined-s3-85b8776a427b05bf | 500 | 0.3727 | 0.4816 | 0.6511 | 0.7387 |

Recall is against the judged Exact pool, including queries with empty retrieval. Teacher-top-10 survival and cross-encoder stage survival are not measured.

## Matched ablations (dev)

| Ablation | Seed | Population | Δ full nDCG [paired 95% CI] |
|---|---:|---:|---:|
| negation | 1 | all_dev, n=4068 | +0.0047 [+0.0034, +0.0062] |
| negation | 1 | negation_slice, n=320 | +0.0537 [+0.0428, +0.0647] |
| cosines | 1 | all_dev, n=4068 | +0.0113 [+0.0088, +0.0138] |
| negation | 2 | all_dev, n=4068 | +0.0053 [+0.0039, +0.0067] |
| negation | 2 | negation_slice, n=320 | +0.0571 [+0.0461, +0.0682] |
| cosines | 2 | all_dev, n=4068 | +0.0120 [+0.0094, +0.0146] |
| negation | 3 | all_dev, n=4068 | +0.0044 [+0.0031, +0.0058] |
| negation | 3 | negation_slice, n=320 | +0.0554 [+0.0447, +0.0662] |
| cosines | 3 | all_dev, n=4068 | +0.0121 [+0.0095, +0.0147] |

These are descriptive paired dev comparisons; no multiplicity-adjusted held-out claim is made.
