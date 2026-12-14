# Build the local evidence report

## Inspect the public snapshot

Open [the offline report](../../report/index.html) in a local browser. On a narrow screen, press Tab until a chart receives focus, then use the horizontal arrow keys to scroll. A visible outline marks the focused chart.

The [historical evidence index](../../report/assets/evidence-index.json) describes the original research build. This repository contains anonymized artifacts. Of its 54 evidence snapshots, 27 have different bytes from their historical digests. The chart markup and report generator also changed for keyboard accessibility. The original index and study measurements are preserved. The historical source hashes should not be used to authenticate the edited files.

The [public checksums](../../report/SHA256SUMS) cover the distributed report, its assets and the current generator. From the repository root on Linux, run `sha256sum -c report/SHA256SUMS`. On macOS, run `shasum -a 256 -c report/SHA256SUMS`. This verifies the local files against the public manifest. It cannot reproduce the private training run.

## Generate a new report

Install the full project extras using the [repository setup instructions](../../README.md) first. The commands below write to a separate directory. A fresh build reflects the inputs available in this checkout. It can include fewer sources and show different verification statuses because the public snapshot omits local artifacts. Keep the distributed report to inspect the original study results.

Agent-written. The static page is a research report, not a live search demo. It reads only
small aggregate JSON: the dev ladder, hybrid/fused-pool results, campaign status, the selected
HTTP aggregate, cost snapshot, catalog audit and optional pretrained compression aggregates.
It never loads models, raw query/label rows or request logs.

```powershell
uv run --no-sync python scripts/build_results_page.py --out report-local
uv run --no-sync python -m http.server 8001 --bind 127.0.0.1
```

Open `http://127.0.0.1:8001/report-local/`. Serving from the repository root keeps the source and
method links usable. No JavaScript, tracking, external fonts or network data fetch is needed.

With `report/SHA256SUMS` present, the generator defaults to `report-local/` so that a rebuild keeps the published evidence intact. In a research checkout without that manifest the default remains `report/`. An explicit `--out` overrides the default.

The generator accepts `--root`, `--out` and `--data-root`. ESCI_DATA supplies the default data
root, otherwise `~/esci-data`. Optional compression reports come from
`artifacts/student/baseline-quality/len{32,64,128}/`; absence produces an explicit missing state.
Do not replace those pretrained aggregates with trained-student results under the same names.

Refresh upstream aggregates first, then rerun the page generator. Campaign fit counts come
from `results/research_campaign.json`; they are not inferred from arbitrary model folders.
Final confirmatory-family status is kept separate from declared reference-anchor reads.
The HTTP table pairs acceptance and rejection with success-conditioned latency and retains
the measured baseline bundle/host scope. Missing financial prices are never rendered as zero.

Every included JSON is copied byte-for-byte into `report/assets/evidence/`. The evidence index
records its original logical path, SHA-256 and snapshot path, plus the generator and font
checksums. On regeneration, only stale generator-named snapshots inside report/assets/evidence are removed; other files are preserved. Original aggregate sources are never changed.

DejaVu Sans regular/bold are converted from the installed Matplotlib TTFs to WOFF with
fontTools, preserving name-table metadata. `report/assets/FONT-LICENSE.txt` includes the full
embedded copyright (nameID0) and license (nameID13) for both faces. No font download is used.

Focused checks:

```powershell
uv run --no-sync pytest tests/test_results_page.py -q
uv run --no-sync ruff check scripts/build_results_page.py tests/test_results_page.py
```

Browser review should check desktop/mobile reading order, keyboard navigation, table scrolling,
local font loading and the distinction between Protocol A, catalog bounds and conditional
HTTP latency. This page does not establish completion of the ongoing research campaign.

Assistant browser QA (2026-10-30, local) passed on desktop and a 390×844 mobile override.
The effective mobile content viewport and document were both 375 pixels wide; horizontal
overflow remained inside the focusable tables/figure. Keyboard ArrowRight scrolled a focused
table and the focus ring remained visible. The final content pass verified tbc/max128 labels,
the MiniLM-L12 reference, explicit seed-mean captions, expected-random L0 and the recorded
teacher dev gate. The preview viewport was reset and its hidden tab closed. Later builds
refresh data only; they do not convert historical/pilot evidence into final-bundle claims.
