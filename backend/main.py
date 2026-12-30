"""FastAPI backend for Neo3D 3D Gaussian Splatting reconstruction jobs."""

from __future__ import annotations

from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
import json
import asyncio
import os
from pathlib import Path
import queue
import re
import shutil
import subprocess
import sys
import threading
from typing import Any
from uuid import uuid4

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, JSONResponse


REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_JOBS_DIR = REPO_ROOT / "scratch" / "jobs"
PIPELINE_SCRIPT = REPO_ROOT / "worker" / "pipeline.py"

sys.path.insert(0, str(REPO_ROOT))
from backend import visitors
from worker.queue_lock import exclusive_jobs_directory
from worker.pipeline import complete_gaussian_ply

ALLOWED_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}
MIN_IMAGE_COUNT = 3
JOB_ID_PATTERN = re.compile(r"^[A-Za-z0-9_-]+$")


@dataclass(frozen=True)
class QueuedJob:
    job_id: str
    input_dir: Path
    output_dir: Path
    iterations: int
    resolution: int
    sh_degree: int | None
    mode: str = "object"


_job_queue: queue.Queue[QueuedJob] = queue.Queue()
_worker_thread: threading.Thread | None = None
_worker_lock = threading.Lock()


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def get_jobs_dir() -> Path:
    raw = os.environ.get("REPIX_JOBS_DIR")
    jobs_dir = Path(raw).expanduser().resolve() if raw else DEFAULT_JOBS_DIR.resolve()
    jobs_dir.mkdir(parents=True, exist_ok=True)
    return jobs_dir


def write_status_atomic(status_path: Path, payload: dict[str, Any]) -> None:
    tmp_path = status_path.with_suffix(".json.tmp")
    tmp_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp_path, status_path)


def read_status(job_dir: Path) -> dict[str, Any] | None:
    return read_metadata(job_dir / "status.json")


def read_metadata(status_path: Path) -> dict[str, Any] | None:
    if not status_path.exists():
        return None
    try:
        result = json.loads(status_path.read_text(encoding="utf-8"))
        return result if isinstance(result, dict) else None
    except (OSError, ValueError):
        return None


GALLERY = REPO_ROOT / "scratch" / "gallery"
GALLERY_IDS = ("job_Lego", "job_Chair", "job_Mic", "job_Buddha", "job_Truck")

def job_folder(job_id: str) -> Path:
    if job_id in GALLERY_IDS and (GALLERY / job_id / "status.json").is_file():
        return GALLERY / job_id
    return get_jobs_dir() / job_id


def validate_job_id(job_id: str) -> Path:
    if not JOB_ID_PATTERN.fullmatch(job_id) or (job_id not in GALLERY_IDS and not visitors.owns(job_id)):
        raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found.")
    job_dir = job_folder(job_id)
    if not job_dir.is_dir():
        raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found.")
    return job_dir


def original_scene(directory, state):
    step = state.get("training_steps")
    if not isinstance(step, int) or step <= 0:
        return None
    model = directory / "gs_output" / "point_cloud" / f"iteration_{step}" / "point_cloud.ply"
    return model if model.is_file() else None


def format_job_response(job_id: str, status_data: dict[str, Any]) -> dict[str, Any]:
    is_completed = status_data.get("status") == "completed"
    status_data = dict(status_data)
    directory = job_folder(job_id)
    for file in ("settings.json","title.json"):
        src = directory/file
        if src.exists():
            extra = read_metadata(src) or {}
            if is_completed and status_data.get("mode") in ("scene","object"):
                extra.pop("mode", None)
            for key in ("mode","title","duplicates","flagged","resized","total"):
                if key in extra:
                    status_data[key] = extra[key]
            if "iterations" in extra:
                status_data["quality"] = {4000:"Balanced",7000:"High Quality"}.get(extra["iterations"],"Custom")
    if "quality" not in status_data and status_data.get("training_target") in (4000,7000):
        status_data["quality"] = {4000:"Balanced",7000:"High Quality"}[status_data["training_target"]]
    if is_completed:
        status_data["web_ready"] = (directory / "web.zip").is_file()
        if "registered" not in status_data:
            try:
                status_data["registered"] = json.loads((directory / "coverage.json").read_text())["registered"]
            except (OSError, ValueError, KeyError):
                pass
    if status_data.get("status") in ("completed","failed","cancelled"):
        status_data["original_available"] = original_scene(directory, status_data) is not None
    if is_completed:
        status_data["viewer_ready"] = all((directory/"web"/f).is_file() for f in
            ("index.html","scene.splat","view.json","three.module.js","three.core.js","splats.js"))
    status_data.pop("output_ply", None)
    status_data["retryable"] = (directory/"settings.json").is_file() and (directory/"input").is_dir()
    if is_completed:
        for name, key in (("model.ply","model_bytes"),("web/scene.splat","splat_bytes")):
            if (directory/name).is_file():
                status_data[key]=(directory/name).stat().st_size
        status_data["thumbnail"]=(directory/"preview.jpg").is_file()
        if (directory/"training-report.json").exists():
            report=read_metadata(directory/"training-report.json") or {}
            status_data["training_steps"]=report.get("steps",status_data.get("training_steps"))
            status_data["training_seconds"]=report.get("seconds")
        if (directory/"gpu.json").exists():
            status_data.update(read_metadata((directory/"gpu.json")) or {})
        advice=directory/"isolated/coverage-advice.json"
        if advice.is_file() and status_data.get("mode")=="object":
            status_data.update(read_metadata(advice) or {})
    if status_data.get("status") in ("running","queued"):
        for flag in ("paused","pause.request","cancel.request"):
            if (directory/flag).exists():
                status_data["control"]=flag
        if (directory/"cancel.request").exists():
            status_data["control"]="cancel.request"
        elif (directory/"paused").exists():
            status_data["control"]="paused"
    if status_data.get("stage") == "training" and status_data.get("status") == "running":
        try:
            with (get_jobs_dir() / job_id / "pipeline.log").open("rb") as log:
                log.seek(max(0, os.fstat(log.fileno()).st_size - 8192))
                steps = re.findall(rb"(\d+)/(\d+) \[", log.read())
            if steps:
                step, target = map(int, steps[-1])
                if target:
                    status_data.update(step=step, target=target,
                                       progress_percent=75 + min(14, 14 * step // target))
        except OSError:
            pass
    if status_data.get("status")=="running" and not status_data.get("control"):
        try:
            elapsed=(datetime.now(timezone.utc)-datetime.fromisoformat(status_data["updated_at"])).total_seconds()
            fraction=status_data.get("step",0)/max(1,status_data.get("target",1))
            if not fraction:
                with (directory/"pipeline.log").open("rb") as f:
                    f.seek(max(0,os.fstat(f.fileno()).st_size-4096))
                    tail=f.read().split(b"=== STAGE:")[-1]
                pattern={"colmap_features":rb"Processed file \[(\d+)/(\d+)", "colmap_undistort":rb"Undistorting image \[(\d+)/(\d+)"}.get(status_data["stage"])
                if pattern and (found:=re.findall(pattern,tail)):
                    a,b=map(int,found[-1])
                    fraction=a/max(1,b)
                if status_data["stage"]=="isolating" and (seen:=re.findall(rb"masks (\d+)",tail)):
                    fraction=int(seen[-1])/max(1,status_data.get("registered",1))
            if .02<fraction<1:
                status_data["eta_seconds"]=max(1,round(elapsed*(1/fraction-1)))
        except (ValueError,KeyError,OSError,TypeError):
            pass
    return {
        "job_id": job_id,
        **status_data,
        "model_url": f"/api/jobs/{job_id}/model.ply" if is_completed else None,
    }


def _run_worker_loop() -> None:
    """Single-GPU FIFO worker loop executing one reconstruction job at a time."""
    while True:
        job = _job_queue.get()
        try:
            cmd = [
                sys.executable,
                str(PIPELINE_SCRIPT),
                "--input-dir",
                str(job.input_dir),
                "--output-dir",
                str(job.output_dir),
                "--iterations",
                str(job.iterations),
                "--resolution",
                str(job.resolution),
            ]
            if job.mode == "object":
                cmd.append("--object")
            if job.sh_degree is not None:
                cmd.extend(["--sh-degree", str(job.sh_degree)])

            proc = subprocess.run(cmd, cwd=str(REPO_ROOT), check=False)

            # Safety fallback if the subprocess crashed before writing failed status.
            current = read_status(job.output_dir) or {}
            if current.get("status") not in {"completed", "failed", "cancelled"}:
                current.update(
                    {
                        "status": "failed",
                        "stage": current.get("stage", "worker"),
                        "updated_at": utc_now_iso(),
                        "output_ply": None,
                        "error": f"Pipeline runner exited unexpectedly with code {proc.returncode}.",
                    }
                )
                write_status_atomic(job.output_dir / "status.json", current)
        except Exception as exc:  # noqa: BLE001
            current = read_status(job.output_dir) or {
                "started_at": utc_now_iso(),
                "input_image_count": 0,
                "progress_percent": 0,
            }
            current.update(
                {
                    "status": "failed",
                    "stage": current.get("stage", "worker"),
                    "updated_at": utc_now_iso(),
                    "output_ply": None,
                    "error": f"Worker execution error: {exc}",
                }
            )
            write_status_atomic(job.output_dir / "status.json", current)
        finally:
            _job_queue.task_done()


def ensure_worker_started() -> None:
    global _worker_thread
    with _worker_lock:
        if _worker_thread is None or not _worker_thread.is_alive():
            _worker_thread = threading.Thread(
                target=_run_worker_loop,
                name="repix-gpu-worker",
                daemon=True,
            )
            _worker_thread.start()


def recover_jobs(root: Path) -> None:
    for folder in root.glob("job_*"):
        if not folder.is_dir() or folder.is_symlink():
            continue
        state = read_status(folder)
        if not state or state.get("status") not in {"queued", "running"}:
            continue
        # If a pipeline outlives its server, let it finish and keep the GPU reserved.
        try:
            with exclusive_jobs_directory(folder):
                state = read_status(folder)
                if not state or state.get("status") not in {"queued", "running"}:
                    continue
                state.update(status="failed", updated_at=utc_now_iso(), output_ply=None,
                             error="Interrupted before export. Select the photos and start again.")
                write_status_atomic(folder / "status.json", state)
        except RuntimeError as exc:
            raise RuntimeError("A previous pipeline is still running. Retry after it finishes.") from exc


@asynccontextmanager
async def lifespan(_app: FastAPI):
    root = get_jobs_dir()
    with exclusive_jobs_directory(root):
        recover_jobs(root)
        ensure_worker_started()
        try:
            yield
        finally:
            await asyncio.to_thread(_job_queue.join)


app = FastAPI(
    title="Neo3D Reconstruction API",
    version="0.1.0",
    lifespan=lifespan,
)

# Only a local launch can read the fixed, optional, ignored browser checkpoint.
# Never serve arbitrary scratch files or expose the model via the visitor proxy.
@app.api_route("/gallery/try/object.gguf", methods=["GET", "HEAD"], include_in_schema=False)
def browser_model():
    model = REPO_ROOT / "scratch/browser-ml/object.gguf"
    if (os.getenv("NEO3D_VISITOR_ORIGIN") or not os.getenv("NEO3D_NATIVE_GPU")
            or not model.is_file() or model.is_symlink() or model.stat().st_size != 624785280):
        raise HTTPException(status_code=404)
    return FileResponse(model, media_type="application/octet-stream",
                        headers={"Cache-Control": "no-store"})


# A fresh clone includes compact viewer assets without training checkpoints.
if (REPO_ROOT/"docs/viewer/index.html").is_file():
    app.mount("/gallery", StaticFiles(directory=REPO_ROOT/"docs", html=True), name="gallery")

app.add_middleware(
    CORSMiddleware,
    allow_origins=[f"http://127.0.0.1:{int(os.getenv('NEO3D_PORT', '3010'))}", "http://127.0.0.1:3010", "http://localhost:3010", "http://localhost:3001", "http://localhost:3000", "http://127.0.0.1:3001"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def local_studio(request, call_next):
    if origin := os.getenv("NEO3D_VISITOR_ORIGIN"):
        return await visitors.visitor(request, call_next, origin)
    if "NEO3D_NATIVE_GPU" in os.environ:
        port = int(os.getenv("NEO3D_PORT", "3010"))
        hosts = ("127.0.0.1", "localhost")
        if request.headers.get("host") not in {f"{host}:{port+5000}" for host in hosts}:
            return JSONResponse({"detail": "Local studio only"}, status_code=403)
        origin = request.headers.get("origin")
        if origin and origin not in {f"http://{host}:{p}" for host in hosts for p in (port, port+5000)}:
            return JSONResponse({"detail": "Open the local studio first"}, status_code=403)
    return await call_next(request)


@app.get("/api/device")
def device():
    raw = os.getenv("NEO3D_NATIVE_GPU")
    return JSONResponse(json.loads(raw) if raw else {"ready": None},
                        headers={"Cache-Control": "no-store"})


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/api/jobs", status_code=202)
async def create_job(
    files: list[UploadFile] = File(...),
    iterations: int = Form(7000),
    resolution: int = Form(4),
    sh_degree: int | None = Form(None),
    mode: str = Form("object"),
) -> JSONResponse:
    if not isinstance(mode, str):
        mode = "object"
    if mode not in {"object", "scene"}:
        raise HTTPException(status_code=422, detail="Choose object or scene.")
    if not 1 <= iterations <= 30000 or resolution not in {1, 2, 4, 8} or sh_degree not in {None, 0, 1, 2, 3}:
        raise HTTPException(400, "Invalid training settings. Check iterations, resolution and SH degree.")
    if len(files) > 300:
        raise HTTPException(413, "Choose up to 300 photos per job.")
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    job_id = f"job_{timestamp}_{uuid4().hex[:8]}"
    job_dir = get_jobs_dir() / job_id
    input_dir = job_dir / "input"
    input_dir.mkdir(parents=True)
    count = total = 0
    try:
        for idx, upload in enumerate(files):
            suffix = Path(upload.filename or "").suffix.lower()
            if suffix not in ALLOWED_IMAGE_EXTENSIONS:
                continue
            first = await upload.read(1024 * 1024)
            magic = b"\x89PNG\r\n\x1a\n" if suffix == ".png" else b"\xff\xd8\xff"
            if not first.startswith(magic):
                raise HTTPException(400, f"Photo {idx+1} has invalid {suffix} data.")
            # Generated names avoid Windows reserved names, path traversal and collisions.
            with (input_dir / f"{idx:05d}{suffix}").open("xb") as dest:
                block = first
                while block:
                    total += len(block)
                    if total > 2 * 1024**3 or dest.tell() + len(block) > 40 * 1024**2:
                        raise HTTPException(413, "Limit each photo to 40 MiB and each job to 2 GiB.")
                    dest.write(block)
                    block = await upload.read(1024 * 1024)
            count += 1
        if count < MIN_IMAGE_COUNT:
            raise HTTPException(400, "Select at least three JPEG or PNG images.")
    except BaseException:
        shutil.rmtree(job_dir, ignore_errors=True)
        raise
    finally:
        for upload in files:
            await upload.close()
    ensure_worker_started()

    now_iso = utc_now_iso()
    initial_status: dict[str, Any] = {
        "status": "queued",
        "stage": "queued",
        "mode": mode,
        "progress_percent": 0,
        "started_at": now_iso,
        "updated_at": now_iso,
        "input_image_count": count,
        "output_ply": None,
        "error": None,
    }
    write_status_atomic(job_dir / "settings.json", dict(mode=mode,iterations=iterations,resolution=resolution,sh_degree=sh_degree))
    write_status_atomic(job_dir / "status.json", initial_status)

    _job_queue.put(
        QueuedJob(
            job_id=job_id,
            input_dir=input_dir,
            output_dir=job_dir,
            iterations=iterations,
            resolution=resolution,
            sh_degree=sh_degree,
            mode=mode,
        )
    )

    return JSONResponse(
        status_code=202,
        content=format_job_response(job_id, initial_status),
    )


@app.get("/api/jobs")
def list_jobs() -> dict[str, list[dict[str, Any]]]:
    jobs_dir = get_jobs_dir()
    items: list[dict[str, Any]] = []

    demos = [GALLERY / k for k in GALLERY_IDS if k != "job_Truck" and (GALLERY / k / "status.json").is_file()]
    for entry in [*jobs_dir.iterdir(), *demos]:
        if entry not in demos and not visitors.owns(entry.name):
            continue
        if entry.name == "job_20261228_191059_27b66ad4" or entry != job_folder(entry.name):
            continue
        if not entry.is_dir() or not entry.name.startswith("job_"):
            continue
        status_data = read_status(entry)
        if status_data is None:
            continue
        items.append(format_job_response(entry.name, status_data))

    items.sort(key=lambda item: str(item.get("started_at") or ""), reverse=True)
    return {"jobs": items}


@app.get("/api/jobs/{job_id}")
def get_job(job_id: str) -> dict[str, Any]:
    job_dir = validate_job_id(job_id)
    status_data = read_status(job_dir)
    if status_data is None:
        raise HTTPException(status_code=404, detail=f"Status for job '{job_id}' not found.")
    return format_job_response(job_id, status_data)


@app.get("/api/jobs/{job_id}/original.ply")
def download_original(job_id: str):
    directory = validate_job_id(job_id)
    state = read_status(directory) or {}
    model = original_scene(directory, state)
    if state.get("status") not in ("completed","failed","cancelled") or not model or not complete_gaussian_ply(model):
        raise HTTPException(404, "No verified original model available.")
    return FileResponse(model, media_type="application/octet-stream", filename=f"{job_id}_full_scene.ply")


@app.get("/api/jobs/{job_id}/model.ply")
def get_job_model(job_id: str) -> FileResponse:
    job_dir = validate_job_id(job_id)
    status_data = read_status(job_dir)
    if status_data is None:
        raise HTTPException(status_code=404, detail=f"Status for job '{job_id}' not found.")

    job_status = status_data.get("status")
    if job_status != "completed":
        raise HTTPException(
            status_code=409,
            detail=f"Job '{job_id}' is not yet completed (current status: {job_status}).",
        )

    model_path = job_dir / "model.ply"
    if not model_path.is_file():
        raise HTTPException(status_code=404, detail=f"Model file for job '{job_id}' not found.")

    return FileResponse(
        path=model_path,
        media_type="application/octet-stream",
        filename=f"{job_id}_model.ply",
    )

@app.get("/api/jobs/{job_id}/cameras")
def get_cameras(job_id: str):
    folder = validate_job_id(job_id)
    if (read_status(folder) or {}).get("status") != "completed":
        raise HTTPException(409, "Scene is not ready.")
    path = folder / "gs_output" / "cameras.json"
    if not path.is_file():
        return []
    cameras = json.loads(path.read_text(encoding="utf-8"))
    return [{key: c[key] for key in ("position", "rotation", "fy", "height", "width")}
            for c in sorted(cameras, key=lambda c: c["img_name"])]

@app.get("/api/jobs/{job_id}/web.zip")
def get_job_web(job_id: str) -> FileResponse:
    folder = validate_job_id(job_id)
    if (read_status(folder) or {}).get("status") != "completed":
        raise HTTPException(409, "Scene is not ready.")
    archive = folder / "web.zip"
    if not archive.is_file():
        raise HTTPException(404, "Web export unavailable for this job.")
    return FileResponse(archive, media_type="application/zip", filename=f"Neo3D-{job_id}.zip")

WEB_TYPES = {"index.html": "text/html", "view.json": "application/json",
             "scene.splat": "application/octet-stream",
             **{name: "text/javascript" for name in
                ("three.module.js", "three.core.js", "marching.js", "splats.js")}}


@app.get("/api/jobs/{job_id}/web/{filename}")
def object_asset(job_id: str, filename: str) -> FileResponse:
    root = validate_job_id(job_id)
    state = read_status(root) or {}
    if filename in {"GLTFExporter.js","OBJExporter.js"} and state.get("status")=="completed":
        return FileResponse(REPO_ROOT/"frontend/node_modules/three/examples/jsm/exporters"/filename,media_type="text/javascript")
    if (filename not in WEB_TYPES or state.get("status") != "completed"
            or not (root / "web" / filename).is_file()):
        raise HTTPException(status_code=404, detail="Object asset unavailable.")
    asset = REPO_ROOT / "worker/object_viewer.html" if filename == "index.html" else root / "web" / filename
    return FileResponse(asset, media_type=WEB_TYPES[filename],
                        headers={"Cache-Control": "no-store", "X-Content-Type-Options": "nosniff"})

# Private staging folders are invisible to the job queue until finalization.
_batch_lock = threading.Lock()


def upload_paths(token):
    if not re.fullmatch("[0-9a-f]{32}", token):
        raise HTTPException(400, "Invalid upload ID.")
    root = get_jobs_dir()
    token = visitors.scoped(token)
    return root / (".upload_" + token), root / ("job_" + token)


@app.put("/api/uploads/{token}/{start}")
def receive_batch(token: str, start: int, files: list[UploadFile] = File(...),
                  total: int = Form(...), mode: str = Form(...), iterations: int = Form(...)):
    import tempfile
    stage, job = upload_paths(token)
    if (not 3 <= total <= 300 or not 1 <= len(files) <= 8 or start < 0 or
            start + len(files) > total or mode not in ("object","scene") or iterations not in (4000,7000)):
        raise HTTPException(400, "Invalid batch or reconstruction settings.")
    settings = dict(total=total, mode=mode, iterations=iterations)
    with _batch_lock:
        if job.exists():
            raise HTTPException(409, "This upload has already been submitted.")
        stage.mkdir(exist_ok=True)
        index = stage / "manifest.json"
        data = json.loads(index.read_text()) if index.exists() else dict(settings=settings, photos=[])
        photos = data["photos"]
        if data["settings"] != settings or start > len(photos):
            raise HTTPException(409, "Upload order or settings changed. Start a new upload.")
        if start < len(photos):
            if start + len(files) > len(photos):
                raise HTTPException(409, "Overlapping batch.")
            return {"received": len(photos)}
        with tempfile.TemporaryDirectory(dir=stage) as temp:
            for n, file in enumerate(files,start):
                ext = Path(file.filename or "").suffix.lower()
                if ext not in ALLOWED_IMAGE_EXTENSIONS:
                    raise HTTPException(400, "Choose JPEG or PNG photos.")
                with (Path(temp)/f"{n:05d}{ext}").open("wb") as f:
                    if shutil.disk_usage(stage).free < 512*1024**2:
                        raise HTTPException(507,"Low disk space. Free space before retrying.")
                    while block := file.file.read(1024**2):
                        if f.tell()+len(block)>128*1024**2:
                            raise HTTPException(413, f"Photo {n+1} exceeds 128 MiB.")
                        f.write(block)
            result = subprocess.run([os.environ["REPIX_GS_PYTHON"], str(REPO_ROOT/"worker/prepare_batch.py"),
                                    temp, "1920" if iterations==7000 else "1600"],
                                    capture_output=True,text=True)
            if result.returncode:
                raise HTTPException(422, result.stderr.strip()[-240:] or "Unable to prepare photos.")
            target = stage/"input"
            target.mkdir(exist_ok=True)
            seen = {item["sha"] for item in photos}
            for item in json.loads(result.stdout):
                item["duplicate"] = item["sha"] in seen
                if not item["duplicate"]:
                    (Path(temp)/item["file"]).replace(target/item["file"])
                    seen.add(item["sha"])
                photos.append(item)
            write_status_atomic(index,data)
        return {"received":len(photos)}


@app.delete("/api/uploads/{token}")
def discard_upload(token: str):
    stage, _ = upload_paths(token)
    with _batch_lock:
        if stage.is_dir() and not stage.is_symlink():
            shutil.rmtree(stage)
    return {"discarded":True}


@app.post("/api/uploads/{token}/finish")
def finish_upload(token: str):
    stage, job = upload_paths(token)
    with _batch_lock:
        if job.exists():
            return format_job_response(job.name,read_status(job) or {})
        if not (stage/"manifest.json").exists():
            raise HTTPException(404,"Upload not found.")
        data = json.loads((stage/"manifest.json").read_text())
        settings, photos = data["settings"],data["photos"]
        if len(photos)!=settings["total"]:
            raise HTTPException(409,"Upload incomplete. Retry the missing batch.")
        valid = [p for p in photos if not p["duplicate"]]
        if len(valid)<3:
            raise HTTPException(400,"At least three distinct photos are needed after removing exact duplicates.")
        if shutil.disk_usage(stage).free < 1024**3 + sum(p.stat().st_size for p in (stage/"input").iterdir()):
            raise HTTPException(507,"Free space for reconstruction and retry.")
        warnings = [str(i+1) for i,p in enumerate(photos) if p["flags"] and not p["duplicate"]]
        settings.update(resolution=2 if max(valid[0]["size"]) > (960 if settings["iterations"]==7000 else 800) else 1,
                        sh_degree=3, duplicates=len(photos)-len(valid), flagged=warnings,
                        resized=sum(p["original"]!=p["size"] for p in valid))
        write_status_atomic(stage/"settings.json",settings)
        now = utc_now_iso()
        state = dict(status="queued",stage="queued",progress_percent=0,input_image_count=len(valid),
                     started_at=now,updated_at=now)
        write_status_atomic(stage/"status.json",state)
        stage.rename(job)
        ensure_worker_started()
        _job_queue.put(QueuedJob(job.name,job/"input",job,settings["iterations"],settings["resolution"],3,settings["mode"]))
        return format_job_response(job.name,state)


@app.patch("/api/jobs/{job_id}/title")
def rename_job(job_id: str, title: str = Form(...)):
    folder = validate_job_id(job_id)
    if job_id in GALLERY_IDS or not job_id.startswith("job_") or not read_status(folder):
        raise HTTPException(400,"Select a studio reconstruction.")
    if not 1 <= len(title.strip()) <= 72:
        raise HTTPException(400,"Enter a title of 1–72 characters.")
    with _batch_lock:
        write_status_atomic(folder/"title.json",dict(title=title.strip()))
    return {"title":title.strip()}

@app.post("/api/jobs/{job_id}/control/{action}")
def control_job(job_id: str, action: str):
    folder=validate_job_id(job_id)
    if not job_id.startswith("job_") or job_id in GALLERY_IDS:
        raise HTTPException(400,"Choose a studio job.")
    with _batch_lock:
        state=read_status(folder) or {}
        if action=="retry":
            if state.get("status") not in {"cancelled","failed"} or not (folder/"settings.json").exists() or not (folder/"input").is_dir():
                raise HTTPException(409,"This job has no reusable input. Select the photos again.")
            settings=json.loads((folder/"settings.json").read_text())
            for name in ("cancel.request","pause.request","paused"):
                (folder/name).unlink(missing_ok=True)
            state.update(status="queued",stage="queued",error=None,progress_percent=0,updated_at=utc_now_iso(),started_at=utc_now_iso())
            write_status_atomic(folder/"status.json",state)
            ensure_worker_started()
            _job_queue.put(QueuedJob(job_id,folder/"input",folder,settings["iterations"],settings["resolution"],settings["sh_degree"],settings["mode"]))
        elif state.get("status") in ("running","queued") and action in ("pause","resume","cancel"):
            if action=="resume":
                (folder/"pause.request").unlink(missing_ok=True)
                (folder/"paused").unlink(missing_ok=True)
            else:
                (folder/(action+".request")).touch()
        else:
            raise HTTPException(409,"This job is no longer active.")
        return format_job_response(job_id,state)


@app.get("/api/jobs/{job_id}/thumbnail")
def thumbnail(job_id: str):
    folder=validate_job_id(job_id)
    if (read_status(folder) or {}).get("status")!="completed":
        raise HTTPException(404,"Preview unavailable.")
    preview=folder/"preview.jpg"
    if not preview.exists():
        raise HTTPException(404,"Preview unavailable.")
    return FileResponse(preview,media_type="image/jpeg")
