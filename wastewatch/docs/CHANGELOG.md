# Changelog

## 4.3.0 (2026-12-06): cleanup, labelling page, local no-login, tracker option
- **Cleanup:** removed the legacy `pipeline.py` (it wrote to a route that no longer exists); `fusion_rule` moved to `engine/events.py`. The weights the platform uses now live in `wastewatch/artifacts` and `wastewatch/weights`, not in the old `src/`.
- **Labelling page:**
  - It now sends the platform session token. From 4.1 until now the label routes needed a reviewer but the page sent no token, so the list never loaded.
  - New fields: action start and end (keys B / E) and kind (littering / dumping / not sure). The server checks start < release < end. Old labels without these fields stay valid.
  - Shortcuts work with an Arabic keyboard layout (matched by physical key); a "Next without saving" button was added; a stale error no longer stays after the values are fixed.
- **No sign-in on this computer:** requests from the server's own computer act as the first admin. Network, tunnel and cross-site requests still need a token (`tests/test_local_no_login.py`, 15 tests). It can be turned off with `WASTEWATCH_LOCAL_NO_LOGIN=0`.
- **Docker:** `WASTEWATCH_HOME` now points at the persisted volume. Not built: Docker is not installed on the development machine.
- **Tracker option:** `WASTEWATCH_TRACKER=iou|bytetrack` (default `iou`). The ByteTrack settings were fixed before measuring. Measured on the same 80 validation videos, and ByteTrack was worse, so the default stays `iou`:
  - drop rule (`reports/tracker_drop_*.json`, rule "base+late"): F1 0.681 (IoU) vs 0.659 (ByteTrack); drop time median error 1.55 vs 1.98 s; within 2 s 62.5% vs 53.3%;
  - locator on the 40 dumping videos (`reports/locator_diag_tracker_*`, proxy against the annotated time): release within 2 s 57.5% vs 55%; median error 1.74 vs 1.81 s; objects born next to a person 45% vs 35%.
  - ByteTrack splits people into fewer IDs, but at these low thresholds it also loses boxes that the IoU tracker keeps (e.g. vid0481). These are validation numbers, so they are optimistic; the option is kept for later tests.
- **Outside test set ABODA** (11 abandoned-object videos, downloaded at the user's request; test only, never tuned on):
  - `external.py` lists the videos (only names in the listing are accepted) and makes WebM copies for the browser; `evaluation/prepare_external.py` makes them once.
  - The labelling page has a set selector (MIVIA / ABODA). ABODA labels have `abandoned` (or "nothing left behind") and are saved in `datasets/labels_external/aboda/`, apart from the training labels.
  - `evaluation/external_drop_eval.py` runs the production drop rule over each labelled video and compares it with the labelled box (IoU >= 0.3) and moment. No numbers yet: the videos are not labelled.
- **Several items per video:** a label now holds an `objects` list (MIVIA and outside sets). On the page: "Another item" (A), a list of items to select or delete, and the other items' boxes drawn in orange. Older one-item labels stay valid (`labels.objects()` reads them as one item). Locator training counts a track as positive when it matches any labelled item; the outside evaluation pairs each item with at most one drop, taking drops by score as detection benchmarks do (`--rejudge` re-scores saved drops without running the detector again).
- **First outside test (ABODA, 11 labelled videos, `reports/external_aboda.json`):** 6 of 11 left items found (box IoU >= 0.3); for 5 of them the highest-scoring drop was the right one; median time error 4.9 s; 73 false drops (3.5 per minute), 44 of them in the crowded hall (video11). Not found: video4 (box covered only part of the bag, IoU 0.19), video6 (night camera: 18 drops, none on the bag), video7 and video8 (the videos with strong lighting changes: no drop at all; the cause is not yet checked), video11 (crowd). These are honest outside numbers: nothing was tuned on ABODA.
- Tests: 133 passed.

## 4.2.2 (2026-12-06): settled objects, objects picked up again rank last
Found with vid0290 (validation), where two people unload bags at night next to an existing pile. The window model raised the event, but the verdict was "uncertain", because the locator chose a street lamp.
- **Cause:** the person detector missed the people in the dark. Their bodies and the bags formed one region that drifted from 2.1 s and settled on the bags at 6.5 s. That track "moved", so it never looked like an object left behind.
- **`tracks.split_settled`:** the settled end of a drifting track (the same box for at least 1 s) becomes a track of its own. On 80 validation videos (`reports/settled_split.json`):
  - drop rule: dumping videos with a drop 29 → 31, non-dumping videos with a drop 21 → 22, F1 0.644 → 0.667;
  - locator on the 40 dumping videos: release within 2 s unchanged (60%), median error 1.74 → 1.43 s.
- **Ranking:**
  - Objects that were picked up again now rank after objects left behind (`reports/settled_split_ranking.json`). This changed 2 of 40 videos. In vid0290 the box is now on the dumped bags (visually checked); its release time is 6.6 s, when the bags settled, against an annotated 4.0 s, so the timing proxy counts it as worse (within 2 s: 60% → 57.5%). In vid0071 both choices are wrong.
  - Ranking every drop first was also measured, and was worse (55% within 2 s), so it is not used.
- **vid0290 through the full engine:** a littering candidate, kind dumping, left behind by a person.
- These choices were made on validation videos, so the numbers are optimistic.

## 4.2.1 (2026-12-06): review by four agents, fixes
Four review agents checked the work in parallel: AI engine code, end-to-end API tests on the running server, honesty/privacy/docs, and security. Their findings were verified in code before fixing.
- **Seeing the person:** people are now detected at 1280 px from confidence 0.10 (vehicles stay at 0.25). Videos with no person around the event went from 20 to 9 of 40 (`evaluation/person_detector_check.py`). Owners are now people in 23 of 40 videos (was 16), and drop timing improved: median 1.5 s, over 60% within 2 s (was 2.7–3.0 s, about 40%).
- **Drop rule:** must appear after the opening second, and be seen alone for 2 s or until the clip ends. The evaluation now saves every candidate and compares rule variants on the same candidates. The silhouette and camera-shake checks were measured and left out.
- **Engine fixes:**
  - A live camera stopped processing frames after a reconnect (time restarted at 0); camera frame rates outside 1–240 are replaced by 25.
  - Stream metrics could crash while frames arrived (deque mutated during iteration).
  - A resolution change mid-stream broke the locator.
  - Frame buffers are freed when a stream ends.
  - One object split into two tracks no longer counts as "several items" (dumping).
  - Merging two events never drops a littering candidate.
  - Time windows (owner look-back, contact, linking, ID gaps, moving figures) follow the real frame rate, not 10 fps.
  - Event ends are clamped to the video length.
  - `located.kind` is empty when there is no drop.
  - Live incidents store the alert's model score, not the threshold, and their span contains the release moment.
- **Security:**
  - Incident delete validates the ID and only removes that incident's folder (a crafted ID could delete other folders).
  - Uploads are checked by content signature (a playlist renamed .mp4 could make the decoder read other local files).
  - Sign-in is limited to 5 failures per 10 minutes per user and per client, and unknown users cost the same hashing time.
  - CSV cells cannot start a formula.
  - The unauthenticated legacy `/api/evidence/` route is removed (it could serve old unmasked frames).
  - Decoded photo size is capped.
- **Privacy:** if the person detector fails, evidence images are not stored and the incident says why. Before, it silently stored unmasked images marked "masked". Still images also mask the moving figures found in the clip.
- **Honesty:**
  - Masking texts now say "heads of detected people", not "faces masked in all evidence".
  - YOLO-World names show "open vocabulary".
  - Live alerts show the littering/dumping rule note.
  - The "not evaluated" list includes the drop rule, owner and kind.
  - The README states the final-test second-run flag.
  - `start-public.ps1` descriptions are corrected.
  - Wrong or unsourced numbers are fixed (mAP50-95 label, locator summaries recomputed, person-detector claim measured).
- **Exports:** the analysis CSV has `kind` and `dropped_by` columns. Docker builds no longer copy diagnostic JPGs.

## 4.2.0 (2026-12-06): watch the person, find what they drop
The user asked for the system to see the person, follow them, and flag littering or dumping when they drop something.
- **Moving figures** (`actors.add_movers`): a region that travels across the scene (at least its own size, over 0.8 s or more) and that no detector named counts as an actor. In MIVIA many people are blurred by the dataset or sit in cars. (A first manual check on 9 hard videos suggested higher resolution did not help; the saved check on all 40 dumping videos in 4.2.1 showed it does.) Swaying vegetation is excluded by the travel rule, though not always.
- **Steady short-lived IDs** (`actors.assign_ids`): built from overlap and position only, and kept through gaps of up to 0.8 s. They live only inside one analysed clip: no appearance features, no face, no identity, no cross-camera tracking.
- **Owner of each object** (`locator.owner`): the specific actor it appeared from, with a 1.5 s look-back. "Walked away" and the release time are now measured against that owner, so other passers-by do not count. Objects that came from an actor always rank before objects nobody was near.
- **Drop and kind:** a drop is an owned object that stays still while its owner moves away (`is_drop`). Each drop gets a rule-based kind (`drop_kind`, not evaluated):
  - **littering:** a small item left by a person;
  - **dumping:** a bulky item, a load at least 0.3 of the person's height, several objects from the same owner, or an object from a vehicle.
- Events, incidents and live alerts carry `owner` and `kind`. The app shows a Littering/Dumping chip and "Dropped by", with a note that the rule is not evaluated.
- Privacy: evidence images also pixelate the top of moving figures' boxes, because they are often people the detector missed.
- **Measured: the drop rule cannot raise alerts on its own** (`evaluation/drop_detector_eval.py`, `reports/drop_detector.json`, whole videos, no window model, 80 validation videos):
  - drops were found in 31 of 40 dumping videos, but also in 22 of 40 videos with no dumping;
  - precision 0.585, recall 0.775, F1 0.667, AUC 0.639;
  - the median time error is 3.0 s.

  The window/hybrid models stay the trigger (validation F1 0.825 for the window model, 0.85 for the hybrid), and the drop rule explains the event: who dropped what, and whether it looks like littering or dumping.

## 4.1.1 (2026-12-06): locator picks what the person dropped
A user reported that the locator focused on distant things and missed the object that fell from the person. Diagnosed on the 40 validation dumping videos (`evaluation/locator_diagnostics.py`, pictures in `reports/locator_diag_*`):
- **Nearness was measured in frame pixels.** Anything within about 6% of the frame width of any actor counted as touching, so next to a small distant person or a passing car most of the scene was "near". Nearness is now measured in the actor's own height. A vehicle counts for at most 0.6 of a person, and the look-back before the object first appears is 1.5 s, because a dropped object hides inside the person's box until they step away. Release contact and the retrieval check use the same measure.
- **The background could swallow the dropped object.** The early-background window compared absolute times with 1.5 s, so mid-video spans used only 6 frames. Pixels covered by a person at the start were filled from the whole-clip median, which contains the object if it was left there. They now use the first actor-free frames.
- Closeness to the window model's time weighs more (weight 1.2 → 2.0, scale 3 s → 2.5 s).
- New interpretation `no_actor_nearby`: no detected person or vehicle was near the chosen object. Its verdict is never "littering candidate".
- Proxy result: release within 2 s 50% → 60%, median error 2.0 → 1.33 s, chosen object beside a person 22.5% → 32.5%. These are not accuracy figures; there are still no object labels.

## 4.1.0 (2026-12-06): platform rebuild
Baseline before the rebuild: tag `baseline-v4` (commit `e4ae41a`).

### Backend (commit `d04f3e8`)
- Added a SQLite database with migrations, plus accounts, sessions and the viewer/reviewer/admin roles. Every action is written to an audit log, and evidence links are signed and expire.
- Added a validated settings store.
- Added a streaming temporal engine that decodes each frame once and scans the whole video. It has three modes (Fast, Balanced, High temporal accuracy), uses bounded memory, can be cancelled, and keeps original timestamps.
- Added a hybrid logistic stacker (`training/train_hybrid.py`), measured honestly; the averaging rule is kept as a fallback.
- One video can now have several events. Each event gets the locator (now with bounded decoding), retrieval detection, an interpretation and a verdict.
- Added evidence packages: snapshot, annotated frame, crop, trajectory, clip and manifest, all with head regions pixelated.
- Added a persistent background job queue. Jobs report progress, can be cancelled, and recover after a restart.
- Added an incident store: search, filters, sorting, pages, review with corrections, review history, duplicate linking, delete and retention.
- Added analytics, CSV/JSON/PDF exports, diagnostics, a training center, AI Lab feature views, and server streams (recorded simulation or an authorised RTSP camera).

### Front end and fixes (commit `1fcf25f`)
- Rebuilt the Expo app with a new design system: sign-in, role-aware navigation, light/dark theme, Arabic RTL and English, and a phone menu.
- It has 13 pages: Home, Video analysis, Live monitor, Incidents, Analytics, Reports, Waste sorting, Models & evaluation, AI Lab, Data & training, Hajj & Umrah, Settings & system, and Login.
- The analysis view has a video player that draws a box on the located object, a timeline you can click to seek, event cards with evidence, and exports.
- Engine: events whose locator found the same object are merged into one. Before, one dropped object could show up as two candidates.
- Live streams: an alert raised after the last frame of a recording was never delivered. It is now flushed when the recording ends.
- Live streams: the stream socket stopped delivering after about 200 messages because it read positions in a ring buffer. Messages are now tracked by sequence number.
- API: the app's start page is always re-checked so a new build loads, and API responses are never cached.
- Jobs: the stage "requeued after restart" is renamed to `requeued` so the app can translate it.
- Added a benchmark of the three scan modes on the 80 validation videos (`evaluation/benchmark_modes.py`).
- `.claude/launch.json` now points at the project `.venv`.
- Removed the old Evaluation and Connection screens. Models & evaluation replaces Evaluation; the server address is now set on the login and settings pages.
