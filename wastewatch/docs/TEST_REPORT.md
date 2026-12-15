# Test report

Run on 2026-12-06: Windows 11, Python 3.13.13, torch 2.11.0+cu130, RTX 3070 8 GB, Node 24.15.0.

## Automated
| Suite | Command | Result |
|---|---|---|
| Backend (pytest) | `.venv/Scripts/python -m pytest -q` in `wastewatch/` | **97 passed** in 28.0 s (1 deprecation warning from starlette's test client) |
| Web (node:test) | `npm test` in `wastewatch/web` | **9 passed** |
| Web build | `node node_modules/expo/bin/cli export -p web` | Bundled, 212 modules |
| Native JS bundles | `expo export -p android -p ios` | Android 596 modules / iOS 593 modules compiled to Hermes bytecode (build check only, not a runtime test) |

Coverage of the backend tests:
- Hysteresis segmentation; verdict table; stacker monotonicity and fallback; merging of events that locate the same object.
- Timeline scan on a synthetic video: every frame decoded, regular hop, High mode uses every frame, short video padded, corrupted file refused, cancellation.
- Privacy masking: head pixelated, the rest untouched, input not modified.
- API:
  - access: role enforcement, signed media;
  - incidents: review flow and history, duplicates, search and pagination, delete;
  - settings validation; exports and PDFs; analytics; retention;
  - uploads: validation, a real analysis job end to end, cancelling a queued job.
- Live streams: delivery past the 200-message ring buffer, and an alert produced after the last frame is flushed.
- Review fixes (`tests/test_review_fixes.py`, `test_platform_api.py`):
  - drop rule: 2 s alone, opening second, one object split in two counts once;
  - silhouette detection, camera shake detection, merge keeps the candidate;
  - the settled end of a drifting track becomes its own track (`split_settled`);
  - evidence fails closed without the person detector;
  - stream time keeps increasing across reconnects, with bogus fps replaced;
  - frame windows follow real time;
  - upload content signatures (playlist named .mp4 refused);
  - sign-in limit, CSV formula escaping, incident delete refuses odd IDs.

## Review agents (2026-12-06)
Four agents reviewed the platform in parallel: engine code, end-to-end API on the running server, honesty/privacy/docs, and security. The end-to-end agent ran 4 analyses, the incident review flow, all exports, a live stream simulation and error cases. Everything passed except the inconsistencies now fixed (see CHANGELOG 4.2.1). Not covered: role checks with real viewer/reviewer accounts through the running server (covered by automated tests only), and RTSP cameras.

The web tests cover:
- evidence circle geometry, timeline geometry, player overlay box selection;
- URL helpers;
- Arabic/English key parity, Arabic text in Arabic strings, and every used key existing, including runtime keys and a label for every server setting;
- no hard-coded Arabic in screens.

## Manual, in the browser (built app served by the server)
| Check | Result |
|---|---|
| Sign-in gate, Arabic RTL login, dark theme following the system | Pass |
| Home with real counts and recent incidents | Pass |
| Analysis result: video plays, "Jump to moment" seeks to 9.31 s, overlay box follows the object, timeline shows event spans and playhead | Pass |
| All 13 pages render without missing translation keys, `undefined` or console errors | Pass |
| Incident review: note + Verify → status Verified, history shows reviewer, note, transition | Pass |
| Server stream simulation (vid0081): preview frames, metrics (16 fps in / 8 processed, 20–46 ms latency), alert "Plastic bottle · Recyclable" delivered after the fix, live incident stored | Pass (failed before the late-alert fix, see CHANGELOG) |
| Downloads: period PDF (33 kB), incidents CSV, evaluation PDF | Pass |
| Settings: out-of-range value rejected with the server message; valid value saved | Pass |
| Phone width 375 px: menu sheet, RTL layout | Pass |

## Not verified
- Browser camera live mode (`getUserMedia`): the test browser has no camera.
- Uploading through the file picker in the UI. The upload endpoint itself is covered by the tests.
- An RTSP/HTTP camera from an authorised host: none available.
- Training-center jobs launched from the UI: not started, to keep the GPU free.
- Running on an Android or iOS device: blocked, see KNOWN_LIMITATIONS.
- The v4 one-time test-set evaluation: not run.
