# WasteWatch · رصد المخلفات (platform 4.1)

AI-assisted littering monitoring with one FastAPI backend, a web app, and iOS/Android apps built from the same Expo codebase. It is bilingual (Arabic RTL and English).

For every video or camera stream it answers four questions:
- **Whether** littering happened: four models (optical flow + SVM, motion MLP, MoViNet-A0 on the whole video, MoViNet-A0 on 3 s windows), combined by a logistic stacker. Validation macro-F1 is 0.85; this is optimistic, see `docs/MODEL_EVALUATION.md`.
- **When** it happened: dense 3 s windows over the whole timeline, segmented into events.
- **Where** the object is: the release locator. It has not been evaluated yet because no labels exist.
- **What** the object is: a YOLOv8s trained on TACO, plus YOLO-World. Each item maps to one of 4 bins.

Each candidate becomes an **incident** with a privacy-masked evidence package (heads pixelated) for **human review**.

Results are review candidates for staff, not proof of an offence. Nothing is enforced automatically. There is no face recognition and no tracking of people. The platform is **not** deployed in Makkah and not approved by, or partnered with, any authority.

## Documentation (`docs/`)
| File | Content |
|---|---|
| [ARCHITECTURE.md](docs/ARCHITECTURE.md) | Components, data flow, security |
| [MODEL_EVALUATION.md](docs/MODEL_EVALUATION.md) | All measured metrics, mode benchmark, what is not evaluated |
| [DATASET_REPORT.md](docs/DATASET_REPORT.md) | MIVIA / TACO / labels, gaps |
| [TEST_REPORT.md](docs/TEST_REPORT.md) | Automated and manual test results, what was not verified |
| [KNOWN_LIMITATIONS.md](docs/KNOWN_LIMITATIONS.md) | Blockers (mobile device builds, locator labels, …) and weaknesses |
| [TASKS.md](docs/TASKS.md), [IMPLEMENTATION_PLAN.md](docs/IMPLEMENTATION_PLAN.md) | Status of every task, acceptance criteria |
| [PROJECT_AUDIT.md](docs/PROJECT_AUDIT.md), [AI_RESEARCH.md](docs/AI_RESEARCH.md), [CHANGELOG.md](docs/CHANGELOG.md) | Starting point, technique choices, changes |

## First start and accounts
- On first start the server creates the database and the first **admin** account under `wastewatch/data/` (override the folder with `WASTEWATCH_HOME`).
- The admin password comes from the `WASTEWATCH_ADMIN_PASSWORD` environment variable. If it is not set, the server generates one and writes it to `data/initial_admin.txt`. Change it after signing in, then delete that file.
- **No sign-in on this computer:** a request made on the server's own computer (`http://localhost:8000`) acts as the first admin without signing in. A request counts as local only if it comes from loopback, carries no proxy headers (`X-Forwarded-For`, `Cf-Connecting-IP`, ...), uses a `localhost` Host header and, when it has an Origin, a `localhost` one. Requests from the network, the Cloudflare tunnel, or another website in the same browser still need a sign-in. Turn it off with `WASTEWATCH_LOCAL_NO_LOGIN=0`.
- Roles:
  - **viewer**: read only;
  - **reviewer**: analyse, live monitoring, review incidents;
  - **admin**: settings, users, training, delete.
- `data/` (database, evidence, uploads, secret key) is private and never committed.

## Data rules
- MIVIA-IWDD has 400 official training videos. They are split into **fit 320** and **validation 80**, stratified with seed 42; this is the same split as v1–v3.
- The **100 official test videos** are never used for training, tuning, debugging or visual checks:
  - `protocol.require()` refuses them in code;
  - every API route returns 403 for them;
  - the website's sample videos are the validation set.
- `evaluation/final_test.py` is the only code that reads test labels. It runs once and writes a report. A second run needs the explicit flag `--i-understand-this-is-a-second-look`, and nothing may be tuned on its numbers.

## Release locator (`algorithms/locator/locator.py`)
1. Decode the video at 10 fps. Detect people and vehicles in every frame, add moving figures no detector named (often blurred or small people), and link them across frames with short IDs that exist only inside that clip.
2. Build a background of the scene with people and vehicles removed, so they never enter it.
3. In each frame, a new region or a waste-detector box becomes a candidate.
4. Candidates are linked over time into **object tracks**. A track survives short gaps, for example while a person blocks the view.
5. Each track is described by interpretable features:
   - a person (or, weighted less, a vehicle) was next to it when it first appeared, with distance measured in that actor's height;
   - the actor moved away afterwards;
   - it stays still;
   - it persists until the end;
   - it is not inside a person or vehicle box;
   - it is not a privacy-mosaic block;
   - waste-detector confidence;
   - closeness to the window model's dumping time.
6. Each object gets an owner, the actor it came from. A drop is an owned object that stays while its owner walks away, classed by rule as littering (small, from a person) or dumping (bulky, several, or from a vehicle).
7. A logistic model scores the tracks. It is trained on **user-made labels** from fit videos and measured on labelled validation videos with `training/train_locator.py`. Without labels it uses default weights.

## Labelling
Start the server. On the server's own computer no sign-in is needed; from another device, sign in to the platform first with a reviewer or admin account (the page uses that session). Then open `http://localhost:8100/label/`, and for each fit or validation dumping video:
1. Pause where the act begins (the person takes the item or turns to throw it) and press **B**.
2. Pause at the moment of release and press **M**.
3. Pause where the act ends (the person moves away) and press **E**.
4. Drag a box around the object (or tick "Object not visible").
5. Choose littering or dumping (or "Not sure") and press **S**.

Start, end and kind are optional; the release moment and the box are required. When several items are thrown, mark the first, press **A** ("Another item") and mark the next; click an item in the list to edit or delete it. Validation videos come first. Labels are stored in `datasets/labels_v4/`.

**Outside test set (ABODA).** Choose "ABODA (test only)" at the top of the page. For each of the 11 videos, mark when the item is left behind (M) and draw its box, optionally with start (B) and end (E). If several items are left, press "Another item" (A) and label each; if nothing is left, tick "Nothing is left behind". These labels go to `datasets/labels_external/aboda/`, apart from the training labels, and are never trained on. Before the first use, make the browser copies once (the page cannot play AVI; the original files are not changed):
```
python wastewatch/evaluation/prepare_external.py
```
Then measure the drop rule and the box against your labels: `python wastewatch/evaluation/external_drop_eval.py` writes `reports/external_aboda.json`. Do not change thresholds after looking at these numbers and still call them an outside test.

## Run
```powershell
# once after cloning: .venv + PyTorch (CUDA if an NVIDIA GPU is found, else CPU) + requirements
powershell -ExecutionPolicy Bypass -File .\wastewatch\setup.ps1
# server + website + labelling page (http://localhost:8100)
powershell -ExecutionPolicy Bypass -File .\wastewatch\run.ps1
# or directly
.venv\Scripts\python -m uvicorn wastewatch.api.app:app --app-dir wastewatch/backend --host 127.0.0.1 --port 8100
# public link through a Cloudflare tunnel (port 8000)
powershell -ExecutionPolicy Bypass -File .\wastewatch\start-public.ps1
# Docker (from wastewatch/)
docker compose --profile gpu up -d --build
```
Build the website after changing it:
```powershell
cd wastewatch\web; node node_modules/expo/bin/cli export -p web
```

## Train and evaluate
```powershell
.venv\Scripts\python wastewatch\training\prepare_taco.py           # download TACO and build the YOLO dataset
.venv\Scripts\python wastewatch\training\train_waste_yolo.py        # waste detector
.venv\Scripts\python wastewatch\training\train_whether.py classic   # SVM + MLP
.venv\Scripts\python wastewatch\training\train_whether.py clip      # MoViNet clip model
.venv\Scripts\python wastewatch\training\train_whether.py window    # MoViNet window model
.venv\Scripts\python wastewatch\training\train_whether.py fusion    # score combination (validation)
.venv\Scripts\python wastewatch\training\train_hybrid.py            # hybrid stacker (validation CV)
.venv\Scripts\python wastewatch\evaluation\benchmark_modes.py       # Fast / Balanced / High on validation
.venv\Scripts\python wastewatch\training\train_locator.py           # needs labels
.venv\Scripts\python wastewatch\evaluation\final_test.py            # ONCE, report only
```
Run only one GPU job at a time: two jobs at once overflow the 8 GB GPU and both slow down about 40×.

## Tests
```powershell
cd wastewatch; ..\.venv\Scripts\python -m pytest tests
cd web; node --test tests/*.test.mjs
```

## Phone apps
The same code runs on iOS and Android through Expo. Device builds have **not** been run here; see `docs/KNOWN_LIMITATIONS.md` (B1).
- With Android Studio installed: `cd wastewatch\web; npx expo run:android`.
- With a Mac: `npx expo run:ios`.
- In the app, enter the server address on the sign-in screen, for example `http://<pc-ip>:8100`.

## Layout
- `algorithms/`: one folder per algorithm, holding its code AND its model files
  - `svm/`: Optical Flow + SVM (`svm.py`, `svm.joblib`)
  - `mlp/`: motion-feature neural network (`mlp.py`, `mlp.pt`)
  - `movinet/`: MoViNet A0, whole-video and 3 s window models (`movinet.py`, `movinet_clip.pt`, `movinet_window.pt`, `movinet_a0_kinetics600.pt` backbone)
  - `hybrid/`: event segmentation, hybrid decision and verdict (`hybrid.py`, `hybrid_stacker.json`, fallback `fusion.json`)
  - `people_detector/`: YOLOv8n people/vehicles + ByteTrack (`actors.py`, `actors_yolov8n.pt`, `bytetrack.yaml`)
  - `locator/`: which object was dropped and where (`locator.py`, `tracks.py`, `locator.json`)
  - `waste_detector/`: waste type, YOLOv8s on TACO + YOLO-World (`waste.py`, `waste_yolo.pt`, `yolov8s-worldv2.pt`)
  - `common/`: shared helpers (`features`, `clips`, `metrics`, `geometry`)
- `backend/wastewatch/`: `config`, `protocol`, `video`, `labels`, `live`
  - platform: `db`, `security`, `settings_store`, `jobs`, `incidents`, `analytics`, `system`, `training_jobs`, `lab`, `evaluation_store`, `reporting/`
  - `engine/`: `timeline` (streaming scan), `analysis`, `evidence`, `privacy`
  - `waste/`: `catalog`, `taco_map`
  - `api/`: FastAPI app and size limits
- `training/`, `evaluation/`: scripts; their reports are written to `reports/` (a training run saves its model into the algorithm's folder)
- `web/`: Expo app for web, iOS and Android (`App.js`, `src/screens` with 12 pages, `src/components`, `src/ui.js` design system, `src/i18n.js`, `src/auth.js`) and `label/` (labelling page)
- `docs/`: project documentation
