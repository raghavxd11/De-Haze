"""Local web UI for the dehazing models.

    python ui/server.py                 # opens http://127.0.0.1:8000
    python ui/server.py --port 9000 --no-browser

All dehazing goes through the project's own code (preprocess.py, infer.py,
evaluate.py, detect.py, baselines/dcp.py). Uploads and results live in a temporary
folder that is deleted when the server stops.
"""
import argparse
import csv
import shutil
import sys
import tempfile
import threading
import time
import uuid
import webbrowser
from collections import OrderedDict
from contextlib import asynccontextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import cv2
import imageio_ffmpeg
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

import config
import infer
from baselines import dcp
from detect import hog_human_detection
from evaluate import model_runner, score
from preprocess import prepare_input, preprocess

MODEL_PATHS = {
    "unet": config.MODELS_DIR / "unet" / "unet_best.keras",
    "pix2pix": config.MODELS_DIR / "pix2pix" / "p2p_best.keras",
}
METHODS = ["unet", "pix2pix", "dcp"]
RESULTS_CSV = ROOT / "results" / "results_test_2026-11-11.csv"

# Test-split images, never seen in training, so their scores are fair
SAMPLES = {
    "103": "Office",
    "63": "Shelf and ladder",
    "56": "White doors",
    "936": "Open office",
    "1212": "Cabinet",
    "06": "Mini golf",
    "28": "Telescope",
}
EXTRA_SAMPLES = {"dining": ("Dining room", ROOT / "sample_test_files" / "hazed_img.jpg")}
SAMPLE_VIDEO = ROOT / "sample_test_files" / "test_vid.mp4"

MAX_IMAGE_BYTES = 40 * 1024 * 1024
MAX_IMAGE_PIXELS = 50_000_000
MAX_VIDEO_BYTES = 300 * 1024 * 1024
VIEW_SIDE = 1600        # longest side of images shown in the page; downloads are full size
KEEP_RUNS = 60          # older results are deleted

WORK = Path(tempfile.mkdtemp(prefix="dehaze_ui_"))
MODEL_LOCK = threading.Lock()
RUNS_LOCK = threading.Lock()
MODELS = {}
RUNS = OrderedDict()    # run id -> folder
JOBS = {}               # video job id -> state


# ---------- models ----------

def get_model(name):
    """Load a model once. Returns (model, preprocess mode)."""
    with MODEL_LOCK:
        if name not in MODELS:
            path = MODEL_PATHS[name]
            if not path.exists():
                raise HTTPException(503, f"Weights not found: {path.relative_to(ROOT).as_posix()}. "
                                         "See 'Download weights' in the README.")
            try:
                model = infer.load_model(path)
            except SystemExit:      # infer.py exits on a bad file; the server must not
                raise HTTPException(500, f"Could not load {path.name}. See the terminal for details.")
            mode = infer.preprocess_mode(path)
            model_runner(model)(np.zeros(config.INPUT_SHAPE, np.uint8))     # warm up
            MODELS[name] = (model, mode)
        return MODELS[name]


# ---------- files ----------

def new_run():
    run_id = uuid.uuid4().hex
    folder = WORK / run_id
    folder.mkdir()
    with RUNS_LOCK:
        RUNS[run_id] = folder
        busy = {j["id"] for j in JOBS.values() if j["state"] == "running"}
        for old in [r for r in RUNS if r not in busy][:max(0, len(RUNS) - KEEP_RUNS)]:
            shutil.rmtree(RUNS.pop(old), ignore_errors=True)
            JOBS.pop(old, None)
    return run_id, folder


def save_view(folder, name, img):
    """Save a JPEG for the page, shrunk to VIEW_SIDE. Returns its URL."""
    scale = VIEW_SIDE / max(img.shape[:2])
    if scale < 1:
        img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    # Write then rename, so the page never loads a half-written preview
    tmp = folder / f"{name}.tmp.jpg"
    cv2.imwrite(str(tmp), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
    tmp.replace(folder / f"{name}.jpg")
    return f"/files/{folder.name}/{name}.jpg"


def sample_path(sample_id):
    if sample_id in EXTRA_SAMPLES:
        return EXTRA_SAMPLES[sample_id][1]
    if sample_id in SAMPLES:
        return config.HAZY_FULL_DIR / f"{sample_id}_hazy.png"
    raise HTTPException(404, "Unknown sample")


def truth_path(sample_id):
    path = config.GT_FULL_DIR / f"{sample_id}_GT.png"
    return path if sample_id in SAMPLES and path.exists() else None


def read_upload(file, limit):
    data = file.file.read(limit + 1)
    if len(data) > limit:
        raise HTTPException(413, f"File is larger than {limit // 1024 // 1024} MB")
    return data


def decode_image(data):
    try:
        img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR) if data else None
    except cv2.error:
        img = None
    if img is None:
        raise HTTPException(415, "That file could not be read as an image. Use JPG, PNG, WebP, BMP or TIFF.")
    if img.shape[0] * img.shape[1] > MAX_IMAGE_PIXELS:
        raise HTTPException(413, "Image is larger than 50 megapixels")
    return img


# ---------- dehazing ----------

def small(img):
    return cv2.resize(img, config.IMG_SIZE, interpolation=cv2.INTER_AREA)


def run_model(name, img):
    """Returns (256x256 output, ms, [(stage key, image)])."""
    model, mode = get_model(name)
    with MODEL_LOCK:
        t0 = time.perf_counter()
        x = prepare_input(img, mode)
        out = model_runner(model)(x)
        ms = (time.perf_counter() - t0) * 1000
    stages = []
    if mode != "none":
        stages.append(("clahe", preprocess(img, "clahe")))
    if mode == "clahe_hls":
        stages.append(("hls", preprocess(img, "clahe_hls")))
    return out, ms, stages + [("input", x), ("output", out)]


def run_dcp(img):
    x = small(img)
    t0 = time.perf_counter()
    out = dcp.dehaze(x)
    ms = (time.perf_counter() - t0) * 1000
    # The same intermediate maps dcp.dehaze() computes, only for display
    f = x.astype(np.float64) / 255.0
    dark = dcp.dark_channel(f)
    light = dcp.atmospheric_light(f, dark)
    t = 1.0 - dcp.OMEGA * dcp.dark_channel(f / np.maximum(light, 1e-6))
    gray = cv2.cvtColor(x, cv2.COLOR_BGR2GRAY).astype(np.float64) / 255.0
    t = np.clip(dcp.guided_filter(gray, t), dcp.T0, 1.0)
    as_image = lambda m: (np.clip(m, 0, 1) * 255).astype(np.uint8)
    return out, ms, [("input", x), ("dark", as_image(dark)), ("transmission", as_image(t)), ("output", out)]


def people(img):
    """HOG boxes as fractions of the image size."""
    h, w = img.shape[:2]
    if h < 128 or w < 64:       # smaller than HOG's window
        return []
    return [[float(x / w), float(y / h), float(bw / w), float(bh / h)]
            for x, y, bw, bh in hog_human_detection(img)]


# ---------- video ----------

def video_writer(path, size, fps):
    # Browsers cannot play OpenCV's mp4v, so encode H.264
    writer = imageio_ffmpeg.write_frames(str(path), size, pix_fmt_in="bgr24", fps=fps, codec="libx264",
                                         quality=8, macro_block_size=2, ffmpeg_log_level="error",
                                         output_params=["-movflags", "+faststart"])
    writer.send(None)
    return writer


def run_video(job, source, folder, method, detect):
    cap = cv2.VideoCapture(str(source))
    writers = []
    try:
        model, mode = get_model(method)
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not 0 < fps < 1000:
            fps = 25.0
        started = time.perf_counter()
        while not job["stop"]:
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            if not writers:
                size = (frame.shape[1], frame.shape[0])
                writers = [video_writer(folder / n, size, fps) for n in ("hazy.mp4", "dehazed.mp4")]
            with MODEL_LOCK:
                out, rects = infer.dehaze_frame(model, frame, mode, detect=detect)
            writers[0].send(np.ascontiguousarray(frame))
            writers[1].send(np.ascontiguousarray(out))
            if job["done"] % 3 == 0:
                n = job["done"]
                job["preview"] = [save_view(folder, f"p{n}_hazy", frame), save_view(folder, f"p{n}_out", out)]
                for old in folder.glob(f"p{n - 9}_*.jpg"):
                    old.unlink(missing_ok=True)
            job["done"] += 1
            job["people"].append(len(rects))
            job["ms"] = (time.perf_counter() - started) * 1000 / job["done"]
        for w in writers:
            w.close()
        writers = []
        if not job["done"]:
            raise RuntimeError("No frames could be read")
        job["videos"] = [f"/files/{folder.name}/hazy.mp4", f"/files/{folder.name}/dehazed.mp4"]
        job["state"] = "stopped" if job["stop"] else "done"
    except Exception as e:
        job["error"] = str(getattr(e, "detail", e))
        job["state"] = "error"
    finally:
        cap.release()
        for w in writers:
            w.close()


# ---------- API ----------

@asynccontextmanager
async def lifespan(_app):
    yield
    for job in JOBS.values():
        job["stop"] = True
    shutil.rmtree(WORK, ignore_errors=True)


app = FastAPI(title="De-Haze", lifespan=lifespan)


@app.get("/api/info")
def info():
    samples = [{"id": i, "name": n, "scored": truth_path(i) is not None}
               for i, n in SAMPLES.items() if sample_path(i).exists()]
    samples += [{"id": i, "name": n, "scored": False} for i, (n, p) in EXTRA_SAMPLES.items() if p.exists()]
    results = []
    if RESULTS_CSV.exists():
        with RESULTS_CSV.open(encoding="utf-8", newline="") as f:
            results = list(csv.DictReader(f))
    return {
        "methods": {m: m == "dcp" or MODEL_PATHS[m].exists() for m in METHODS},
        "samples": samples,
        "sample_video": SAMPLE_VIDEO.exists(),
        "results": results,
    }


@app.get("/api/samples/{sample_id}/{kind}")
def sample_image(sample_id: str, kind: str):
    path = truth_path(sample_id) if kind == "truth" else sample_path(sample_id)
    if kind not in {"thumb", "view", "truth"} or path is None or not path.exists():
        raise HTTPException(404, "Not found")
    out = WORK / f"sample_{sample_id}_{kind}.jpg"
    if not out.exists():
        img = cv2.imread(str(path))
        side = 320 if kind == "thumb" else VIEW_SIDE
        scale = min(1, side / max(img.shape[:2]))
        img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        tmp = WORK / f"{uuid.uuid4().hex}.jpg"
        cv2.imwrite(str(tmp), img, [cv2.IMWRITE_JPEG_QUALITY, 90])
        tmp.replace(out)
    return FileResponse(out)


@app.get("/api/sample-video")
def sample_video():
    if not SAMPLE_VIDEO.exists():
        raise HTTPException(404, "Not found")
    return FileResponse(SAMPLE_VIDEO)


@app.post("/api/dehaze")
def dehaze(method: str = Form("unet"), sample: str = Form(""), file: UploadFile | None = File(None)):
    if method not in METHODS:
        raise HTTPException(422, "Unknown method")
    truth = None
    if file is not None:
        img = decode_image(read_upload(file, MAX_IMAGE_BYTES))
    else:
        img = cv2.imread(str(sample_path(sample)))
        if img is None:
            raise HTTPException(404, "Sample image is missing")
        truth = truth_path(sample)

    out, ms, stages = run_dcp(img) if method == "dcp" else run_model(method, img)
    h, w = img.shape[:2]
    full = cv2.resize(out, (w, h), interpolation=cv2.INTER_LINEAR)     # same as infer.py

    run_id, folder = new_run()
    cv2.imwrite(str(folder / "dehazed.png"), full, [cv2.IMWRITE_PNG_COMPRESSION, 1])
    scores = None
    if truth is not None:
        psnr, ssim = score(out, small(cv2.imread(str(truth))))         # same as evaluate.py
        scores = {"psnr": psnr, "ssim": ssim}
    return {
        "method": method, "width": w, "height": h, "ms": ms, "scores": scores,
        "hazy": save_view(folder, "hazy", img),
        "dehazed": save_view(folder, "dehazed", full),
        "download": f"/files/{run_id}/dehazed.png",
        "stages": [{"key": k, "url": save_view(folder, f"stage_{k}", s)} for k, s in stages],
        "people": {"hazy": people(img), "dehazed": people(full)},
    }


@app.post("/api/video")
def start_video(method: str = Form("unet"), detect: bool = Form(False), file: UploadFile | None = File(None)):
    if method not in MODEL_PATHS:
        raise HTTPException(422, "Video works with U-Net or Pix2Pix")
    if any(j["state"] == "running" for j in JOBS.values()):
        raise HTTPException(409, "Another video is still being processed")
    if file is None and not SAMPLE_VIDEO.exists():
        raise HTTPException(404, "Sample video is missing")
    data = read_upload(file, MAX_VIDEO_BYTES) if file is not None else None
    run_id, folder = new_run()
    source = SAMPLE_VIDEO
    if data is not None:
        source = folder / "upload.bin"
        source.write_bytes(data)
    cap = cv2.VideoCapture(str(source))
    total, readable = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), cap.isOpened()
    size = [int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))]
    cap.release()
    if not readable or not all(size):
        raise HTTPException(415, "That file could not be read as a video")
    job = {"id": run_id, "state": "running", "method": method, "detect": detect, "done": 0,
           "total": max(total, 0), "width": size[0], "height": size[1], "ms": None, "people": [],
           "preview": None, "videos": None, "error": None, "stop": False}
    JOBS[run_id] = job
    threading.Thread(target=run_video, args=(job, source, folder, method, detect), daemon=True).start()
    return job


@app.get("/api/video/{job_id}")
def video_status(job_id: str):
    if job_id not in JOBS:
        raise HTTPException(404, "Unknown video job")
    return JOBS[job_id]


@app.post("/api/video/{job_id}/stop")
def stop_video(job_id: str):
    video_status(job_id)["stop"] = True
    return {"ok": True}


@app.get("/files/{run_id}/{name}")
def files(run_id: str, name: str):
    folder = RUNS.get(run_id)
    if folder is None or name not in {p.name for p in folder.iterdir()}:
        raise HTTPException(404, "Not found")
    return FileResponse(folder / name)


app.mount("/", StaticFiles(directory=Path(__file__).parent / "static", html=True), name="static")


def main():
    import uvicorn

    parser = argparse.ArgumentParser(description="Local web UI for the dehazing models.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--no-browser", action="store_true", help="do not open a browser window")
    args = parser.parse_args()
    url = f"http://{args.host}:{args.port}"
    if not args.no_browser:
        threading.Timer(1.5, webbrowser.open, [url]).start()
    print(f"[UI] {url}  (Ctrl+C to stop)")
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
