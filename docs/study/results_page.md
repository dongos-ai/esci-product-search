# Build the local evidence report

Agent-written. The static page is a research report, not a live search demo. It reads only
small aggregate JSON: the dev ladder, hybrid/fused-pool results, campaign status, the selected
HTTP aggregate, cost snapshot, catalog audit and optional pretrained compression aggregates.
It never loads models, raw query/label rows or request logs.

```powershell
uv run python scripts/build_results_page.py
uv run python -m http.server 8001 --bind 127.0.0.1
```

Open `http://127.0.0.1:8001/report/`. Serving from the repository root keeps the source and
method links usable. No JavaScript, tracking, external fonts or network data fetch is needed.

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
uv run pytest tests/test_results_page.py -q
uv run ruff check scripts/build_results_page.py tests/test_results_page.py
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
