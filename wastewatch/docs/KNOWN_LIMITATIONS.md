# Known limitations and blockers

## Blocked items
Each entry gives what is blocked, why, what was attempted, what is needed, an alternative, and what can still proceed.

### B1: Android / iOS apps not run on a device
- **Why:** No Android SDK is installed and Java is version 8 (React Native 0.79 needs JDK 17 and the SDK). iOS builds need macOS and Xcode.
- **Attempted:** The native JS bundles for both platforms were compiled (`expo export -p android -p ios`, Hermes bytecode). This proves the code compiles for those platforms, not that the apps work.
- **Needed:**
  - Android: Android Studio (SDK + JDK 17, a multi-GB download, not started without approval), then `npx expo run:android`; or an Expo Go phone on the same network.
  - iOS: a Mac with Xcode, or EAS Build (a cloud service, not started).
- **Alternative:** The web app works in phone browsers; the phone layout was verified at 375 px.
- **Can proceed:** All web and backend work.
- Known native gaps in code:
  - Video playback is web-only (no `expo-video` installed), and so is the browser camera (`getUserMedia`).
  - Stream picture previews are web-only (no Blob URLs on native); stream metrics and alerts work.
  - Downloads are web-only.
  - The native session token is kept in memory only (no secure-storage module), so the app asks you to sign in again after a restart.

### B2: Locator ("where") accuracy unknown
- **Why:** There are no object-box labels.
- **Needed:** About 200 labelled dumping videos via `/label/`, then `training/train_locator.py`.
- **Note:** from the 4.1 rebuild until 4.3.0 the labelling page sent no sign-in token, so the label routes (reviewer only) refused it and no video list loaded. Fixed in 4.3.0; checked in the browser.
- **Alternative:** The locator runs with default weights. The UI and the incident page say it is not evaluated.
- **Can proceed:** Everything else.

### B3: v4 held-out test result
- **Why:** `evaluation/final_test.py` runs once by design.
- **Needed:** The owner's decision to spend the one-time run.
- **Until then:** Only validation (optimistic) numbers exist for v4.

### B4: Action sub-classes, bin fullness/overflow, Hajj footage
- **Why:** No data or labels exist (see DATASET_REPORT.md).
- **Status:** Features that need them are absent, not simulated.

### B5: Face detector layer
- **Why:** The YuNet weights (`weights/face_detection_yunet_2023mar.onnx`) are not present, and downloading them needs approval.
- **Alternative:** Head-region pixelation from person boxes and moving figures. It is on by default (admin setting `privacy.mask_faces`) and misses heads of people neither finds. If the person detector fails, evidence images are not stored at all (fail closed) and the incident says why.

## Measured weaknesses
- The window model's median time error is 2.0–2.5 s, and only 50% of events fall within 2 s.
- High temporal-accuracy mode raises false alarms (validation F1 0.749 against 0.825 for Balanced).
- Waste detector mAP50 is 0.29; small items (cigarettes) and food are poorly detected.
- The locator could pick distant objects instead of what the person dropped. Two causes were fixed on 2026-12-06 (see CHANGELOG): nearness was measured in frame pixels, and the background could absorb an object dropped where someone stood. When nobody is detected (9 of 40 validation dumping videos have no person in 5 frames around the event even at 1280 px, `reports/person_detector_check.json`; for example vid0004, where the dumping is from a car), the locator still has no anchor: its box is then marked "No person near the object" and must not be trusted. It can also label a dropped bottle as "already there". Interpretations are rules and must be checked by a reviewer.
- The drop rule alone false-alarms on about 21 of 40 non-dumping validation videos (people carrying, placing or moving things, reflections, a shaking camera, vegetation picked up as moving figures), so it only explains window-model events and never triggers on its own. Stricter checks tried in the review (silhouette, camera shake, always 2 s alone) removed as many real drops as false alarms (`reports/drop_detector.json`).
- When people are missed in the dark, people and what they carry can form one moving region. Its settled end is now checked as an object on its own (`tracks.split_settled`), but its release time is when it settled, which can be seconds after the real dumping began (vid0290: 6.6 s against 4.0 s).
- People are detected from confidence 0.10, so some static things (posters, lamp posts) count as people. They cannot walk away, so they cannot cause a drop, but they can make a nearby object look "near a person".
- Littering vs dumping is a size/owner rule with no labels behind it.
- All validation numbers come from the same 80 videos used for model selection, so they are optimistic.

## Engineering limits
- One GPU job runs at a time; at most two server streams.
- The Docker image has never been built or run here (Docker is not installed). In 4.3.0 the platform data folder was moved onto the mounted volume (`WASTEWATCH_HOME=/app/wastewatch/runtime`); before that the database would have been written to a folder the container user cannot write and that is not persisted.
- **Local no-login (4.3.0):** anyone with a shell or browser on the server's own computer acts as the admin, and their actions are recorded under the first admin account. This trusts the computer, not the person. Any program on that computer that sends plain localhost requests is admin too. Turn it off with `WASTEWATCH_LOCAL_NO_LOGIN=0` on a shared computer. A reverse proxy that strips the forwarding headers would make every visitor look local; the bundled Cloudflare tunnel sends them (checked with the headers, not through a real tunnel).
- SQLite: a single machine. Moving to multi-node needs PostgreSQL and a shared object store.
- Video evidence clips are VP8 WebM: OpenCV here has no H.264 encoder (OpenH264 DLL missing). Safari has limited WebM support.
- PDF reports are English-only (matplotlib cannot shape Arabic).
- Analytics hours are in UTC; there are no camera coordinates, so there is no map.
- The live preview from server streams is not privacy-masked. It is visible only to signed-in users and never stored; stored evidence is masked.
- Text from the server (model architecture and limitations, dataset gaps, setting help) is in English in both UI languages.
