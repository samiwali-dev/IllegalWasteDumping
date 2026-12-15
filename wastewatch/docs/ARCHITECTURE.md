# Architecture

One FastAPI backend serves the API and the built web app; one Expo codebase builds the web app and the
iOS/Android apps. Everything runs on one machine with one GPU; no external services.

```mermaid
flowchart LR
  subgraph Clients
    W[Web app<br/>Expo / react-native-web]
    M[iOS / Android app<br/>same codebase]
  end
  subgraph Server[FastAPI server :8100]
    API[REST + WebSocket API<br/>auth, roles, signed media]
    Q[(SQLite WAL<br/>users, sessions, settings,<br/>analyses, incidents,<br/>reviews, audit_log)]
    JOB[Job worker thread<br/>one GPU job at a time]
    LIVE[Live sessions<br/>camera WS / server streams]
    TR[Training jobs<br/>whitelisted subprocesses]
  end
  subgraph Engine
    TL[timeline.scan<br/>single-pass decode,<br/>3 s windows, 3 modes]
    HY[hybrid stacker<br/>SVM, MLP, MoViNet clip,<br/>MoViNet window]
    EV[events.segment<br/>hysteresis + merge]
    LOC[locator<br/>object tracks, release time]
    WD[waste detector<br/>YOLOv8s TACO + YOLO-World]
    PR[privacy.mask<br/>head pixelation]
    EVD[evidence.build<br/>images, clip, manifest]
  end
  FS[(data/<br/>uploads, incidents/ evidence)]
  W & M -->|HTTPS / WS, bearer token| API
  API --> Q
  API -->|submit| JOB --> TL --> HY --> EV --> LOC --> WD --> EVD
  EVD --> PR
  EVD --> FS
  JOB --> Q
  API --> LIVE --> TL
  LIVE --> LOC
  API --> TR
```

## Request flow: video analysis
1. `POST /api/analyses` (reviewer) streams the upload to `data/uploads/<job>/`, checks that it decodes, and queues a row in `analyses`.
2. The worker thread runs `engine/analysis.run`:
   - `timeline.scan` decodes every frame once. It collects the whole-video clip and slides 3 s windows (24 frames at 8 fps) at the mode's hop. Windows are batched to the GPU, and progress goes to the database.
   - The SVM, MLP and MoViNet clip models score the clip; the logistic stacker gives the video probability.
   - `events.segment` turns window scores into event spans (on 0.35, off 0.26, merge gap 1.5 s).
   - Each probable event goes through the locator, interpretation, waste naming and verdict.
   - Events that located the same object are merged.
3. For each candidate or uncertain event, `evidence.build` writes the privacy-masked evidence and `incidents.create` stores the incident, linking duplicates.
4. The upload is deleted unless `privacy.keep_uploaded_videos` is on. The client polls `GET /api/analyses/{id}`.

## Key decisions
| Decision | Why |
|---|---|
| SQLite (WAL) instead of PostgreSQL | Single machine, single GPU; zero administration; versioned migrations in `db.py`. |
| In-process worker thread instead of Redis/Celery | One GPU can only run one heavy job at a time; the job table makes the queue persistent and restart-safe. |
| Local private storage + HMAC-signed short-lived URLs | Evidence and uploads never public; `<video>`/`<img>` can still load them without headers. |
| One Expo codebase | Same screens on web, iOS, Android; SVG charts on web, View-based fallbacks on native. |
| Logistic stacker instead of hand-picked averaging | Calibrated, measured honestly with LOO / 10-fold CV. |
| Rule-based interpretation | MIVIA has no labels for left-behind / retrieved / pre-existing, so nothing can be trained or measured; the UI says so. |
| PDF via matplotlib | Already installed (no new dependency); English only because matplotlib cannot shape Arabic. |

## Security and privacy
- Passwords: PBKDF2-SHA256, 240 000 rounds. Session tokens are stored as SHA-256 hashes and expire after 12 h.
- Roles: viewer (read), reviewer (analyse, live, review), admin (settings, users, training, delete). Every route declares its role.
- Media URLs carry `exp` and an HMAC `sig`; keys come from `WASTEWATCH_SECRET` or `data/secret.key` (not in git).
- The official MIVIA test videos are refused by every route (403).
- Stored images and clips have head regions pixelated. There is no face recognition, identification or cross-camera tracking of people.
- API responses are `Cache-Control: no-store`; the app shell is revalidated.

## Code map (`wastewatch/backend/wastewatch`)
| Module | Role |
|---|---|
| `api/app.py` | Routes, auth dependencies, WebSockets, static app |
| `db.py`, `security.py`, `settings_store.py` | Storage, accounts/sessions/signing, validated settings |
| `jobs.py`, `incidents.py`, `analytics.py`, `system.py` | Queue, incident store, analytics, diagnostics |
| `engine/timeline.py`, `events.py`, `analysis.py`, `evidence.py`, `privacy.py` | Temporal engine and evidence |
| `detect/locator.py`, `detect/waste.py` | Object tracks / release, waste detection |
| `live.py` | Camera sessions and server streams |
| `reporting/exports.py`, `evaluation_store.py`, `training_jobs.py`, `lab.py` | Exports, model reports, training center, AI Lab |
