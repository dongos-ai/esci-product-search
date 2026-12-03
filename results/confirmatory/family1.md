# family1: frozen comparison family

Primary n=8956; corrected linear gains. Intervals are conditional on the frozen checkpoints.

| Comparison | Difference | Simultaneous interval | Holm p | Reject |
|---|---:|---:|---:|---|
| F1.1 | -0.04540 | [-0.0563, -0.0345] | 0.001400 | True |
| F1.2 | +0.03013 | [+0.0264, +0.0340] | 0.001400 | True |
| F1.3 | +0.02196 | [+0.0186, +0.0254] | 0.001400 | True |
| F1.4 | -0.01512 | [-0.0180, -0.0121] | 1.000000 | False |
| F1.5 | +0.01206 | [+0.0095, +0.0147] | 0.000800 | True |
| F1.6 | +0.01841 | [+0.0157, +0.0212] | 0.001400 | True |
| F1.7 | -0.00033 | [-0.0011, +0.0005] | 0.002400 | True |
| F1.8 | +0.08287 | [+0.0709, +0.0949] | 0.001400 | True |

## Corroborating endpoints

Descriptive paired endpoints. A catalog ordering requires both bounds to agree; these endpoint comparisons do not identify the unobserved true-gain ordering.

| Comparison | Endpoint | Difference | Direction agrees with primary |
|---|---|---:|---|
| F1.8 | dcg@10_upper | +0.02323 | True |

## Prospectively frozen secondary slice family

Separate Holm adjustment within the declared slice family; not pooled with primary comparisons.

| Comparison | n | Difference | Simultaneous interval | Holm p | Reject |
|---|---:|---:|---:|---:|---|
| S1 | 633 | +0.08246 | [+0.0689, +0.0965] | 0.000400 | True |
| S2 | 781 | +0.01517 | [+0.0082, +0.0223] | 0.000400 | True |
| S3 | 223 | +0.01314 | [+0.0001, +0.0273] | 0.000400 | True |
| S4 | 617 | -0.35008 | [-0.3989, -0.3027] | 0.000400 | True |

## Gain sensitivity on the primary population

Descriptive full-list nDCG; the corrected linear table alone defines the registered hypotheses.

| System | linear_corrected | linear_swapped | exp_corrected | exp_swapped |
|---|---:|---:|---:|---:|
| A/L0-expected-random | 0.74665 | 0.71413 | 0.73603 | 0.71131 |
| A/L1-bm25-tuned | 0.83653 | 0.81827 | 0.83016 | 0.81623 |
| A/L1-bm25-untuned | 0.82569 | 0.80607 | 0.81880 | 0.80384 |
| A/L2-bge-small-zs | 0.83961 | 0.81854 | 0.83278 | 0.81670 |
| A/L2-minilm-l12-zs | 0.82945 | 0.80639 | 0.82204 | 0.80448 |
| A/L3-bge-reranker-v2-m3 | 0.85982 | 0.84297 | 0.85422 | 0.84137 |
| A/L3-msmarco-minilm-l12 | 0.83873 | 0.81910 | 0.83216 | 0.81718 |
| A/L3-msmarco-minilm-l6 | 0.83960 | 0.82003 | 0.83307 | 0.81812 |
| A/L4-readme-h400-s1 | 0.85266 | 0.83357 | 0.84654 | 0.83195 |
| A/L4-readme-h400-s2 | 0.85394 | 0.83489 | 0.84784 | 0.83328 |
| A/L4-readme-h400-s3 | 0.85313 | 0.83399 | 0.84700 | 0.83237 |
| A/L4-readme-s1 | 0.85364 | 0.83469 | 0.84758 | 0.83309 |
| A/L4-readme-s2 | 0.85460 | 0.83563 | 0.84853 | 0.83403 |
| A/L4-readme-s3 | 0.85415 | 0.83529 | 0.84811 | 0.83369 |
| A/L5-fused-lambdamart-s1 | 0.82817 | 0.80875 | 0.82155 | 0.80673 |
| A/L5-fused-lambdamart-s2 | 0.82887 | 0.80955 | 0.82228 | 0.80754 |
| A/L5-fused-lambdamart-s3 | 0.82828 | 0.80899 | 0.82169 | 0.80698 |
| A/L5-lambdamart-cosine-s3 | 0.85465 | 0.83705 | 0.84877 | 0.83533 |
| A/L5-lambdamart-noneg-s1 | 0.84113 | 0.82328 | 0.83499 | 0.82138 |
| A/L5-lambdamart-noneg-s2 | 0.84148 | 0.82366 | 0.83535 | 0.82177 |
| A/L5-lambdamart-noneg-s3 | 0.84145 | 0.82360 | 0.83531 | 0.82170 |
| A/L5-lambdamart-s1 | 0.84501 | 0.82760 | 0.83900 | 0.82571 |
| A/L5-lambdamart-s2 | 0.84536 | 0.82797 | 0.83935 | 0.82608 |
| A/L5-lambdamart-s3 | 0.84525 | 0.82780 | 0.83922 | 0.82591 |
| A/L5-train-b-ltr-ce343cba2671764dda2b-s3 | 0.82751 | 0.80828 | 0.82093 | 0.80625 |
| A/L6-teacher | 0.88179 | 0.86584 | 0.87688 | 0.86472 |
| A/L7-distilled-s1-original-hybrid-aug-cuda-fp32 | 0.86620 | 0.84763 | 0.86047 | 0.84630 |
| A/L7-distilled-s1-original-hybrid-tbcb-cuda-fp32 | 0.86906 | 0.85083 | 0.86346 | 0.84954 |
| A/L7-distilled-s1-original-hybrid-tbcd-cuda-fp32 | 0.86758 | 0.84908 | 0.86190 | 0.84777 |
| A/L7-distilled-s1-original-judged-cuda-fp32 | 0.86592 | 0.84819 | 0.86037 | 0.84683 |
| A/L7-distilled-s2-original-hybrid-aug-cuda-fp32 | 0.86672 | 0.84824 | 0.86103 | 0.84693 |
| A/L7-distilled-s2-original-hybrid-tbcb-cuda-fp32 | 0.86898 | 0.85085 | 0.86340 | 0.84956 |
| A/L7-distilled-s2-original-hybrid-tbcd-cuda-fp32 | 0.86770 | 0.84934 | 0.86204 | 0.84803 |
| A/L7-distilled-s2-original-judged-cuda-fp32 | 0.86504 | 0.84729 | 0.85946 | 0.84591 |
| A/L7-distilled-s3-original-hybrid-aug-cuda-fp32 | 0.86637 | 0.84793 | 0.86068 | 0.84661 |
| A/L7-distilled-s3-original-hybrid-aug-onnx-l128-b20-fp32-operating-grid-x7b47b796c60af9e0eb18 | 0.86666 | 0.84830 | 0.86099 | 0.84697 |
| A/L7-distilled-s3-original-hybrid-aug-onnx-l128-b20-int8-operating-grid-x7b47b796c60af9e0eb18 | 0.86634 | 0.84788 | 0.86064 | 0.84656 |
| A/L7-distilled-s3-original-hybrid-tbcb-cuda-fp32 | 0.86835 | 0.85015 | 0.86274 | 0.84885 |
| A/L7-distilled-s3-original-hybrid-tbcd-cuda-fp32 | 0.86777 | 0.84939 | 0.86211 | 0.84808 |
| A/L7-distilled-s3-original-judged-cuda-fp32 | 0.86500 | 0.84716 | 0.85940 | 0.84580 |
| A/L7-label-twin-s1-original-hybrid-aug-cuda-fp32 | 0.84859 | 0.82957 | 0.84248 | 0.82796 |
| A/L7-label-twin-s1-original-hybrid-binary-bce-cuda-fp32 | 0.85357 | 0.83459 | 0.84754 | 0.83305 |
| A/L7-label-twin-s1-original-hybrid-class-ce-cuda-fp32 | 0.84882 | 0.82857 | 0.84249 | 0.82704 |
| A/L7-label-twin-s1-original-hybrid-gain-mse-cuda-fp32 | 0.85212 | 0.83262 | 0.84599 | 0.83110 |
| A/L7-label-twin-s2-original-hybrid-aug-cuda-fp32 | 0.84830 | 0.82925 | 0.84219 | 0.82765 |
| A/L7-label-twin-s2-original-hybrid-binary-bce-cuda-fp32 | 0.85485 | 0.83595 | 0.84887 | 0.83444 |
| A/L7-label-twin-s2-original-hybrid-class-ce-cuda-fp32 | 0.84858 | 0.82833 | 0.84225 | 0.82680 |
| A/L7-label-twin-s2-original-hybrid-gain-mse-cuda-fp32 | 0.85253 | 0.83309 | 0.84643 | 0.83160 |
| A/L7-label-twin-s3-original-hybrid-aug-cuda-fp32 | 0.84796 | 0.82890 | 0.84184 | 0.82728 |
| A/L7-label-twin-s3-original-hybrid-binary-bce-cuda-fp32 | 0.85454 | 0.83589 | 0.84860 | 0.83436 |
| A/L7-label-twin-s3-original-hybrid-class-ce-cuda-fp32 | 0.84832 | 0.82827 | 0.84200 | 0.82670 |
| A/L7-label-twin-s3-original-hybrid-gain-mse-cuda-fp32 | 0.85231 | 0.83303 | 0.84621 | 0.83149 |

## Retained teacher gain

descriptive paired ratio conditional on frozen checkpoints; primary NI/TOST decisions remain separate

Ratio 0.6658; conditional 95% interval [0.6221, 0.7095].
