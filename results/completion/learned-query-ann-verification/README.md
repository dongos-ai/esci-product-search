# Learned-query ANN helper preparation evidence

These files transcribe already-returned tool outputs from the preparation session. Saving this receipt did not rerun the tests, lint, helper preflight, or any empirical job. The test output is the complete seven-test unittest output retained by the original `Select-Object -Last 13` invocation; stderr was redirected into stdout. Its source SHA is the frozen helper's current SHA below.

The actual command used PowerShell from the original `esci-search` directory:

```powershell
& '.venv/Scripts/python.exe' -B -P results/completion/learned-query-ann.py --self-test 2>&1 | Select-Object -Last 13; & '.venv/Scripts/ruff.exe' check results/completion/learned-query-ann.py --output-format concise; Get-FileHash -Algorithm SHA256 -LiteralPath results/completion/learned-query-ann.py,results/completion/execution-checklists/learned-query-ann.md
```

The tool returned exit code 0, seven tests OK in 0.032s, and Ruff `All checks passed!`. The failed-validation exit-status regression had first been observed RED (`AssertionError: 0 != 1`); the subsequent return-condition fix produced this seven-test green output. The recorded native tool wall time was 0.3972579 seconds for the combined shell invocation, not a controlled performance measurement.

These are tiny stdlib tests using temporary metadata and mocked resource/runtime boundaries. They perform no model, NumPy, index, Parquet, qrels, CUDA, or network job. The real native cap/RAM gate and actual learned ANN recall have not been exercised by this evidence. The resource test uses a fake helper; it verifies requested settings and refusal paths rather than measuring a native memory cap.

The student agent independently read-reviewed helper SHA `816fa89936a08c1aa48601f4ac2ae206efa99fbe6a7f4e5f2533f614efc3a06f` and reported no blocker. The review covered request/source closure, selected full-fit and original HF-parent bindings, learned ONNX/index contract, checked parity NPZ statistics, the fixed 256-query ANN grid, fresh RAM checks, no HF-calibration writes, final hashes and atomic new output. No tests, models, data or GPU job ran during that review.

After that review, only the guide gained a clarification: `paired_hf_recall` means the new ONNX-query recall at the original HF-paired efSearch, not the historical HF-query recall. The helper remained byte-identical. See `verification.json` for final source/guide and retained-output hashes. The raw guide SHA returned by the earlier test invocation was `3565ae463cab347b60ceaa916348d628264f51df0c0fc3df0c921f9cfcc245cb`; the receipt records its later clarified bytes separately. No exact test start timestamp was retained, so none is invented here.
