# Tasks

Updated 2026-12-06. Status words are defined in IMPLEMENTATION_PLAN.md.

## Backend
| Task | Status |
|---|---|
| SQLite (WAL) + versioned migrations | Done (verified) |
| Accounts, PBKDF2, sessions, roles viewer < reviewer < admin, audit log | Done (verified) |
| Validated settings store (16 settings) | Done (verified) |
| Streaming timeline scan, 3 modes, cancel, bounded memory | Done (verified) |
| Logistic hybrid stacker (`training/train_hybrid.py`) | Done (verified) |
| Event segmentation, merge of proposals locating the same object | Done (verified) |
| Evidence package (snapshot, annotated, crop, trajectory, clip, manifest) | Done (verified) |
| Head-region privacy masking | Done (verified) |
| YuNet face detector layer | Optional: code ready, weights not installed (download needs approval) |
| Background job queue with restart recovery | Done (verified) |
| Incidents: search, review, corrections, history, duplicates, delete, retention | Done (verified) |
| Analytics from stored incidents | Done (verified) |
| PDF/CSV/JSON exports | Done (verified) |
| Live browser camera WebSocket with backpressure and metrics | Implemented, not verified end to end (no camera in the test browser) |
| Server streams: recorded simulation | Done (verified in browser, alert + incident) |
| Server streams: authorised RTSP/HTTP host | Implemented, not verified (no authorised camera available) |
| Late-alert flush and sequence-numbered stream delivery | Done (verified: `tests/test_live_stream.py`) |
| Training center (whitelisted subprocess jobs, live log) | Implemented, not verified (no job launched in this session, to keep the GPU free) |
| AI Lab feature view | Done (verified via API) |
| Mode benchmark | Done (`reports/benchmark_modes.json`) |

## Front end (`wastewatch/web`)
| Task | Status |
|---|---|
| Design system: tokens, light/dark, components | Done (verified on web) |
| Auth gate, role-aware actions | Done (verified on web) |
| Arabic RTL / English, key parity tests | Done (verified) |
| Home, Hajj & Umrah | Done (verified on web) |
| Analyze: submit, progress, cancel, history, player overlay, seekable timeline, events, exports | Done (verified on web, except the file-picker upload which was not driven in the test browser) |
| Live: camera, server streams, metrics, alerts | Streams verified; camera not verified |
| Incidents: filters, detail, review, history, PDF | Done (verified on web) |
| Analytics, Reports, Models, Lab, Datasets & training, Settings & system, Waste | Done (pages render, downloads and settings save verified) |
| Phone layout (menu sheet) | Done (verified at 375 px) |
| Native Android/iOS JS bundles | Done (Hermes bundles compile) |
| Native device run | Blocked (no Android SDK/JDK 17; iOS needs macOS) |

## Open
| Task | Status |
|---|---|
| Label object boxes for 200 dumping videos (`/label/`) | Blocked: human labelling |
| Train and evaluate the locator | Blocked by the task above |
| v4 one-time final test | Not started (owner decision) |
| Bin-fullness / overflow detection | Blocked: no data |
| Action sub-classes (throw / drop / pick up) | Blocked: no labels |
