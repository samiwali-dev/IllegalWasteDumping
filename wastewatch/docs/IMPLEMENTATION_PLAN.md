# Implementation plan and acceptance criteria

Status words used in all docs: **Done (verified)** = implemented and checked by tests or in the running app;
**Implemented, not verified** = code exists but was not exercised end to end; **In progress**; **Not started**;
**Blocked** (with reason); **Optional**; **Removed**.

| Phase | Scope | Acceptance criteria | Status |
|---|---|---|---|
| 1 Foundation | SQLite schema + migrations, settings store, accounts/roles, audit log, signed media | Migrations idempotent; role checks enforced on every route; invalid settings rejected without partial writes | Done (verified: `tests/test_platform_api.py`) |
| 2 Temporal engine | Single-pass streaming decode, Fast/Balanced/High modes, bounded memory, timestamps preserved | Every decoded frame counted; High mode puts every frame in a window; corrupted file refused; cancel works | Done (verified: `tests/test_engine.py`, benchmark on 80 videos) |
| 3 Hybrid decision | Logistic stacker over 4 model scores, honest CV numbers | Stacker trained on validation scores with LOO/10-fold; falls back to validated averaging | Done (verified) |
| 4 Events & evidence | Segmentation, locator per event, interpretation, verdict, evidence package, privacy masking, duplicate linking | Events merge when they locate the same object; evidence files written; heads pixelated | Done (verified) |
| 5 Jobs | Background queue, progress, cancel, restart recovery | Real analysis job passes in tests; queued job can be cancelled | Done (verified) |
| 6 Incidents | Search/filter/sort/paginate, review with corrections, history, delete, retention | Review history recorded; viewer cannot review; retention deletes old evidence | Done (verified) |
| 7 Analytics & reports | Stored-data analytics, CSV/JSON/PDF exports | No demo data; exports download in the UI | Done (verified) |
| 8 Live | Browser camera WebSocket with backpressure; server streams (recorded simulation / authorised RTSP) | Metrics reported; alerts delivered even at the end of a recording | Done for simulation (verified in browser); browser camera and RTSP: Implemented, not verified (no camera / no authorised host available) |
| 9 Front end | One Expo codebase, design system, light/dark, Arabic RTL, all pages | Web build passes; every page renders without missing keys; review/seek/download/settings work in the browser | Done (verified on web) |
| 10 Mobile | Android/iOS builds | Native JS bundles compile; app runs on a device | JS bundles compile (verified); device builds Blocked (see KNOWN_LIMITATIONS) |
| 11 Evaluation docs | Model reports, mode benchmark, datasets, limitations | All numbers traceable to files in `reports/` | Done |
| 12 Locator evaluation | Label 200 dumping videos, train/evaluate locator | hit@1 / time error on validation | Blocked: needs human labelling |
| 13 v4 final test | One-time run on the 100 official test videos | Report written once | Not started (deliberate; needs owner decision) |
