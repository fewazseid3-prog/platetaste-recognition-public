# ANPR capture (Python)

Lightweight local app that listens to Dahua ANPR cameras, saves plate numbers and vehicle photos, and shows them in a browser page with CSV export.

This is capture-only. It does not open barriers or talk to the Laravel parking app.
PaddleOCR analyzes camera photos and uploads by default. It marks detected text
and creates a plate crop when possible. Optional Qwen analysis through local
Ollama checks the full photo and any crop PaddleOCR provides. The app keeps
camera readings authoritative and flags disagreements for review.

You can also:
- **Upload photos** directly in the browser (single or multiple images) using the configured recognition engines.
- **Connect multiple cameras** at once to capture multiple vehicles simultaneously — set each camera's gate role (Entry, Exit, or Both), add/edit/enable/disable/remove cameras in the UI (persisted to `captures/cameras.json`, gitignored), or configure `ANPR_CAMERA_1_*`, `ANPR_CAMERA_2_*`, or `ANPR_CAMERAS` in `.env`.
- **Link entry and exit visits** by exact normalized plate when the Dahua plate is unconflicted or PaddleOCR and Qwen agree. When enabled, Qwen can compare up to three recent unmatched entry photos where plate evidence needs review. An operator must confirm a visual suggestion to link visits.
- **Refresh / restart cameras** with the header **Refresh Cameras** button, **Restart All**, or per-camera **Restart** buttons.
- **Live Video Feeds** panel shows every enabled camera side-by-side in real time (proxied through the server so passwords stay private) via Dahua MJPEG (`/api/cameras/<id>/stream`), automatic snapshot-loop fallback, or `rtsp://` streams via OpenCV. Includes **Smooth/HD/Snapshot Loop** quality selector, **Pause/Resume**, **Reload Streams**, **Fullscreen**, and **Capture & Read** (`POST /api/cameras/<id>/capture`) to grab and analyze a live frame with the configured engines.
- **Per-camera vehicle zones and burst OCR**: use **Draw zone** on each camera card to mark its lane; local YOLO vehicle detection ignores OCR outside a configured zone. Each Dahua trigger samples three frames, compares the plate readings, selects the clearest vehicle/plate image, and reports disagreement and movement estimate for review. The first run downloads the local YOLO model weights; inference defaults to CPU.
- **Focused Ethiopian plate OCR** via `ethiopian_plates.py` and the **Plate Guide (ET)** modal (`/api/ethiopian-plates`): recognizes only recent regional plates (2002–2025) and unified plates introduced by Directive No. 1050/2025 (3 letters + 4 digits; motorcycles 3+3). Older, diplomatic, and special-purpose plate formats are rejected. Regional OCR reads stacked Latin region letters top-to-bottom, maps Amharic `ኦሮ` to Oromia/`OR`, and treats an `O`/`0` at the circled category position as private code 2 only when the rest forms a valid regional plate. The marked photo now includes a prominent OCR result banner. On IR/monochrome images, visual color is not guessed; a clear category code is the primary vehicle-type clue.
- **Filtered camera-photo cleanup**: camera frames rejected as `no_vehicle` or `outside_zone` have their original, marked, and plate-crop images deleted while the capture record remains. Frames with a detected vehicle but an unreadable plate are retained for review.

The camera is read over HTTP events, not RTSP `:554`. Run this on a PC that can reach `192.168.18.20`.
When adding a Dahua camera in the UI, enter its IP address; the app adds `http://` and the default `/cgi-bin/eventManager.cgi?action=attach&codes=[All]` event path automatically. Full HTTP/RTSP URLs remain supported.

## Setup

1. Install 64-bit Python 3.10 on Windows for the OCR dependencies.
2. Open a terminal in this folder:

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
if (!(Test-Path .env)) { Copy-Item .env.example .env }
```

3. Edit `.env` and set `ANPR_CAMERA_PASSWORD` to the camera password. PaddleOCR
   and YOLO model files are downloaded the first time their models are needed;
   camera images are analyzed locally and are not uploaded.

## Run

```powershell
.\.venv\Scripts\python.exe app.py
```

Then open [http://127.0.0.1:8080](http://127.0.0.1:8080).

Pass a vehicle in front of the camera. The page lists plate numbers, marked crops, original vehicle photos, and entry/exit match status. If the event stream does not include a JPEG, the app downloads a snapshot from the camera. Use **Download CSV** to export `captures/captures.csv`.

Saved files:

- `captures/captures.csv` — camera/OCR/Qwen readings, entry/exit visit links, confidence, and image filenames
- `captures/images/` — original, marked, and cropped JPEG images

Set `ANPR_CAMERA_1_ROLE=entry` and `ANPR_CAMERA_2_ROLE=exit` (or edit each
camera's Gate Role in the UI) so snapshots without a Dahua lane value still
receive the right direction. The default role for camera 1 is Entry and camera
2 is Exit; configured lane codes take precedence. Set
`VEHICLE_MATCH_WINDOW_HOURS=72` to change how long an unmatched entry remains
eligible for a plate or photo comparison (0 means unlimited).

Stop the app with `Ctrl+C`.

## Optional Qwen analysis

`PLATE_VISION_ENABLED=false` uses PaddleOCR alone and requires no Ollama service.
To use both engines, run Ollama with the model configured in `PLATE_VISION_MODEL`,
set `PLATE_VISION_ENABLED=true` in `.env`, and restart the app. Use **Check Qwen AI**
on the dashboard to verify the connection. Keep `PLATE_OCR_ENABLED=true` for
PaddleOCR. Verify readings and visual-match suggestions against the saved photos.

## Notes

- Pause `php artisan anpr:listen` while testing if you want only this app listening to the camera.
- Same plate within 15 seconds is treated as one capture. A follow-up event can fill in the lane.
- Camera password stays in `.env` and should not be committed.
