# Project audit (before the platform rebuild)

Audit date: 2026-12-05. The state before any change is preserved as git tag `baseline-v4` (commit `e4ae41a`).

## What existed
| Part | State found |
|---|---|
| v3 (repository root: `api.py`, `common.py`, `src/`, `expo-app/`) | Legacy plain HTTP server (port 8000), one folder per model, Docker/tunnel deployment files. Kept untouched. |
| v4 (`wastewatch/`) | FastAPI server (port 8100) answering whether / when / where / what for one video per request, synchronously. Live camera over WebSocket, labelling page, Expo web app with 5 screens, pytest tests. |
| Models | SVM (optical flow), MLP (motion features), MoViNet-A0 whole-video, MoViNet-A0 3 s windows, YOLOv8s waste detector (TACO), YOLO-World, YOLOv8n actors, rule-based release locator. |
| Data protocol | MIVIA-IWDD 400 training videos split fit 320 / validation 80 (seed 42); 100 official test videos blocked in code. |

## Findings
| # | Finding | Severity | Resolution |
|---|---|---|---|
| A1 | `.claude/launch.json` pointed at a non-existent interpreter (`Downloads/I/I/.venv`) | Blocking for preview | Fixed: points at the project `.venv`. |
| A2 | Fusion headline macro-F1 0.875 was chosen and measured on the same 80 videos (in-sample) | Misleading metric | Re-measured with nested 10-fold CV (0.837); replaced by a logistic stacker measured by LOO and 10-fold CV (0.85). Both numbers shown in the UI. |
| A3 | Locator decoded the whole video into RAM | Memory risk on long videos | Bounded decoding around each proposal (`video.sample(start, end)`). |
| A4 | Analysis ran synchronously inside the HTTP request; no persistence of results | Timeouts, lost results | Persistent job queue (SQLite) with a GPU worker thread, progress, cancel, restart recovery. |
| A5 | Only the strongest window was reported; one event per video | Missed multiple events | Hysteresis segmentation over the whole timeline; several events per video. |
| A6 | No accounts, roles or audit trail; media served publicly | Security / privacy | PBKDF2 accounts, bearer sessions, viewer/reviewer/admin roles, audit log, HMAC-signed short-lived media URLs. |
| A7 | No privacy masking of stored images | Privacy | Head-region pixelation from person boxes in every stored image/clip; optional YuNet face detector if its weights are installed. |
| A8 | Object boxes never labelled (`datasets/labels_v4` empty) | Locator accuracy unknown | Still open; shown as "Not evaluated" everywhere. |
| A9 | v4 one-time test run never executed | No held-out v4 result | Still open by design (runs once, needs a deliberate decision). |
| A10 | Waste detector mAP50 0.29 | Weak naming | Low-confidence names reported as "Unidentified"; detector limits shown in the Models page. |

## Kept
All working v4 models, the labelling page, the protocol guard (`protocol.require()`), the request size limits, and the v3 code in the repository root.
