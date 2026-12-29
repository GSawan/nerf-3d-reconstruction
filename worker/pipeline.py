#!/usr/bin/env python3
"""Parameterized local COLMAP + 3D Gaussian Splatting pipeline runner."""

from __future__ import annotations

import time
import argparse
from contextlib import closing
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import sqlite3
import struct
import subprocess
import sys
from typing import Sequence


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}
MIN_IMAGE_COUNT = 3
STDERR_TAIL_LINES = 25

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_COLMAP_BIN = REPO_ROOT / "colmap_fast" / "COLMAP.bat"
DEFAULT_GS_PYTHON = (
    REPO_ROOT / "scratch" / "gs" / "gaussian-splatting" / ".venv" / "Scripts" / "python.exe"
)
DEFAULT_GS_TRAIN_SCRIPT = (
    REPO_ROOT / "scratch" / "gs" / "gaussian-splatting" / "train.py"
)


class JobCancelled(Exception):
    pass


class PipelineError(RuntimeError):
    """Raised when a pipeline stage fails validation or execution."""

    def __init__(self, stage: str, message: str, returncode: int = 1) -> None:
        super().__init__(message)
        self.stage = stage
        self.message = message
        self.returncode = returncode


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def write_status(
    status_path: Path,
    *,
    status: str,
    stage: str,
    progress_percent: int,
    started_at: str,
    input_image_count: int,
    output_ply: str | None = None,
    error: str | None = None,
) -> None:
    """Atomically write structured pipeline progress to status.json."""
    payload = {
        "status": status,
        "stage": stage,
        "progress_percent": progress_percent,
        "started_at": started_at,
        "updated_at": utc_now_iso(),
        "input_image_count": input_image_count,
        "output_ply": output_ply,
        "error": error,
    }
    coverage = status_path.parent / "coverage.json"
    if coverage.exists():
        coverage_data = json.loads(coverage.read_text(encoding="utf-8"))
        for key in ("registered", "camera_source", "features_extracted", "partial", "coverage_warning",
                    "training_steps", "training_target", "training_divisor", "training_warning", "isolation_warning", "foreground_count", "scene_count"):
            if key in coverage_data:
                payload[key] = coverage_data[key]
    if status == "completed":
        payload["mode"] = "object" if (status_path.parent / "object.json").is_file() else "scene"
        payload["web_ready"] = (status_path.parent / "web.zip").is_file()
    tmp_path = status_path.with_suffix(".json.tmp")
    tmp_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp_path, status_path)


def read_log_tail(log_path: Path, max_lines: int = STDERR_TAIL_LINES) -> str:
    """Return the last N lines of pipeline.log for failure reporting."""
    if not log_path.exists():
        return ""
    lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
    return "\n".join(lines[-max_lines:]).strip()


def run_stage_command(
    stage: str,
    cmd: Sequence[str],
    *,
    log_path: Path,
    cwd: Path | None = None,
) -> None:
    """Run a subprocess for a pipeline stage, streaming output to pipeline.log."""
    cmd_list = [str(part) for part in cmd]
    with log_path.open("a", encoding="utf-8", errors="replace") as log_file:
        log_file.write(f"\n[{utc_now_iso()}] === STAGE: {stage} ===\n")
        log_file.write(f"CWD: {cwd or Path.cwd()}\n")
        log_file.write(f"CMD: {' '.join(cmd_list)}\n")
        log_file.flush()

        root = log_path.parent
        def check_control(proc=None):
            if (root/"cancel.request").exists():
                if proc is not None and proc.poll() is None:
                    if os.name == "nt":
                        subprocess.run(["taskkill","/PID",str(proc.pid),"/T","/F"],capture_output=True)
                    if proc.poll() is None:
                        proc.kill()
                    proc.wait()
                raise JobCancelled()
        check_control()
        while (root/"pause.request").exists():
            (root/"paused").touch()
            time.sleep(.4)
            check_control()
        (root/"paused").unlink(missing_ok=True)
        with subprocess.Popen(cmd_list,cwd=str(cwd) if cwd else None,
                              stdout=log_file,stderr=subprocess.STDOUT) as proc:
            sample_at=0
            peak=0
            while proc.poll() is None:
                if stage=="training" and time.monotonic()>=sample_at and shutil.which("nvidia-smi"):
                    sample_at=time.monotonic()+5
                    try:
                        value=subprocess.check_output(["nvidia-smi","--query-gpu=memory.used","--format=csv,noheader,nounits"],timeout=2)
                        peak=max(peak,int(value.splitlines()[0]))
                        tmp=root/"gpu.tmp"
                        tmp.write_text(json.dumps({"gpu_peak_mib":peak}))
                        tmp.replace(root/"gpu.json")
                    except (OSError,ValueError,IndexError,subprocess.SubprocessError):
                        pass
                check_control(proc)
                time.sleep(.3)
        check_control()

    if proc.returncode != 0:
        tail = read_log_tail(log_path)
        detail = f"Stage '{stage}' failed with exit code {proc.returncode}."
        if tail:
            detail = f"{detail}\nLog tail:\n{tail}"
        raise PipelineError(stage=stage, message=detail, returncode=proc.returncode)


def validate_inputs(
    input_dir: Path,
    staged_input_dir: Path,
    *,
    colmap_bin: Path,
    gs_python: Path,
    gs_train_script: Path,
    log_path: Path,
) -> int:
    """Validate tool paths and readable input images, staging clean RGB images."""
    if not input_dir.exists() or not input_dir.is_dir():
        raise PipelineError(
            "validating",
            f"Input directory does not exist or is not a directory: {input_dir}",
        )

    for label, tool_path in (
        ("COLMAP executable", colmap_bin),
        ("3DGS Python executable", gs_python),
        ("3DGS train.py script", gs_train_script),
    ):
        if not tool_path.exists():
            raise PipelineError("validating", f"{label} not found: {tool_path}")

    candidate_images = sorted(
        p
        for p in input_dir.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )

    readable_images: list[Path] = []
    for img_path in candidate_images:
        try:
            with img_path.open("rb") as f:
                header = f.read(16)
            if len(header) > 0:
                readable_images.append(img_path)
        except OSError:
            continue

    if len(readable_images) < MIN_IMAGE_COUNT:
        raise PipelineError(
            "validating",
            f"Stage 'validating' failed: found {len(readable_images)} readable images "
            f"(.jpg, .jpeg, .png) in '{input_dir}', minimum required is {MIN_IMAGE_COUNT}.",
        )

    if staged_input_dir.exists():
        shutil.rmtree(staged_input_dir)
    staged_input_dir.mkdir(parents=True, exist_ok=True)
    for img_path in readable_images:
        shutil.copy2(img_path, staged_input_dir / img_path.name)

    with log_path.open("a", encoding="utf-8") as log_file:
        log_file.write(f"[{utc_now_iso()}] === STAGE: validating ===\n")
        log_file.write(
            f"Validated and staged {len(readable_images)} images from {input_dir}\n"
        )

    return len(readable_images)


def organize_sparse_zero(gs_dataset_dir: Path) -> None:
    """Ensure COLMAP undistorted sparse files reside under sparse/0/ for 3DGS."""
    sparse_dir = gs_dataset_dir / "sparse"
    sparse_zero_dir = sparse_dir / "0"
    sparse_zero_dir.mkdir(parents=True, exist_ok=True)

    for item in list(sparse_dir.iterdir()):
        if item.is_file() and item.suffix.lower() in {".bin", ".txt", ".ini"}:
            shutil.move(str(item), str(sparse_zero_dir / item.name))

    required = ("cameras.bin", "images.bin", "points3D.bin")
    missing = [name for name in required if not (sparse_zero_dir / name).exists()]
    if missing:
        raise PipelineError(
            "colmap_undistort",
            f"Missing required 3DGS sparse files in {sparse_zero_dir}: {', '.join(missing)}",
        )


def resolve_tool_path(cli_value: str | None, env_var: str, default_path: Path) -> Path:
    raw = cli_value or os.environ.get(env_var)
    return Path(raw).expanduser().resolve() if raw else default_path.resolve()


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run parameterized COLMAP + 3D Gaussian Splatting reconstruction."
    )
    parser.add_argument(
        "--input-dir",
        required=True,
        help="Directory containing raw input RGB images (.jpg, .jpeg, .png).",
    )
    parser.add_argument(
        "--output-dir",
        required=True,
        help="Job output directory for status.json, pipeline.log, intermediates, and model.ply.",
    )
    parser.add_argument(
        "--iterations",
        type=int,
        default=7000,
        help="Number of 3DGS optimization iterations (default: 7000).",
    )
    parser.add_argument(
        "--resolution",
        type=int,
        default=4,
        help="3DGS downscale factor passed as -r (default: 4).",
    )
    parser.add_argument(
        "--sh-degree",
        type=int,
        default=None,
        help="Optional spherical harmonics degree passed as --sh_degree.",
    )
    parser.add_argument(
        "--colmap-bin",
        default=None,
        help="Override COLMAP executable path (or set REPIX_COLMAP_BIN).",
    )
    parser.add_argument(
        "--gs-python",
        default=None,
        help="Override 3DGS Python executable path (or set REPIX_GS_PYTHON).",
    )
    parser.add_argument(
        "--gs-train-script",
        default=None,
        help="Override GraphDeco train.py path (or set REPIX_GS_TRAIN_SCRIPT).",
    )
    parser.add_argument("--object", action="store_true", help="Isolate the common foreground after training")
    return parser.parse_args(argv)


def best_model(sparse_dir: Path) -> tuple[Path, int]:
    """COLMAP may put a partial reconstruction first. Prefer camera coverage."""
    models = []
    for path in sorted(sparse_dir.iterdir()):
        if not all((path / name).is_file() for name in ("images.bin", "cameras.bin", "points3D.bin")):
            continue
        try:
            with (path / "images.bin").open("rb") as f:
                registered, = struct.unpack("<Q", f.read(8))
            with (path / "points3D.bin").open("rb") as f:
                points, = struct.unpack("<Q", f.read(8))
        except (OSError, struct.error):
            continue
        if registered >= MIN_IMAGE_COUNT and points > 0:
            models.append((registered, points, path))
    if not models:
        raise PipelineError("colmap_mapper", "Fewer than three photos aligned. Use more overlapping, sharp photos with consistent zoom and lighting.")
    count, _, model = max(models, key=lambda row: row[:2])
    return model, count


def database_stats(path: Path) -> dict[str, int]:
    """Count successful extraction and verified matches, not requested images."""
    stats = dict(features=0, pairs=0, longest=0)
    if not path.is_file():
        return stats
    try:
        with closing(sqlite3.connect(path)) as db, db:
            stats["features"] = db.execute("SELECT COUNT(*) FROM keypoints WHERE rows > 0").fetchone()[0]
            stats["longest"] = db.execute("SELECT COALESCE(MAX(MAX(width,height)),0) FROM cameras").fetchone()[0]
            stats["pairs"] = db.execute("SELECT COUNT(*) FROM two_view_geometries WHERE rows >= 15").fetchone()[0]
    except sqlite3.Error:
        pass
    return stats


def extract_features(colmap_bin: Path, input_dir: Path, output_dir: Path,
                     image_count: int, log_path: Path) -> tuple[Path, dict[str, int]]:
    """Keep SIFT memory bounded and recover from COLMAP's silent failures."""
    candidates = []
    for label, use_gpu, size in (("gpu", 1, 1600), ("cpu", 0, 1600)):
        database = output_dir / ("database.db" if use_gpu else "database_cpu.db")
        if database.exists():
            database.unlink()
        cmd = [str(colmap_bin), "feature_extractor", "--database_path", str(database),
               "--image_path", str(input_dir), "--ImageReader.single_camera", "1",
               "--ImageReader.camera_model", "SIMPLE_RADIAL",
               "--FeatureExtraction.use_gpu", str(use_gpu),
               "--FeatureExtraction.max_image_size", str(size),
               "--FeatureExtraction.num_threads", "2",
               "--SiftExtraction.first_octave", "-1" if use_gpu else "0",
               "--SiftExtraction.max_num_features", "6000"]
        try:
            run_stage_command("colmap_features", cmd, log_path=log_path)
        except PipelineError as exc:
            with log_path.open("a", encoding="utf-8") as log:
                log.write(f"{label} feature extraction exited: {exc.message[:200]}\n")
        stats = database_stats(database)
        with log_path.open("a", encoding="utf-8") as log:
            log.write(f"{label} extracted features from {stats['features']}/{image_count} photos.\n")
        candidates.append((database, stats))
        if stats["features"] == image_count:
            break
    database, stats = max(candidates, key=lambda item: item[1]["features"])
    if stats["features"] < MIN_IMAGE_COUNT:
        raise PipelineError("colmap_features",
            f"Feature extraction succeeded for only {stats['features']}/{image_count} photos after GPU and CPU attempts. "
            "Check the image files and available memory. No camera alignment was attempted.")
    return database, stats


def match_features(colmap_bin: Path, database: Path, log_path: Path) -> None:
    """Retry matching on CPU if GPU matching errors or returns no verified pairs."""
    for use_gpu in (1, 0):
        cmd = [str(colmap_bin), "exhaustive_matcher", "--database_path", str(database),
               "--FeatureMatching.use_gpu", str(use_gpu),
               "--FeatureMatching.num_threads", "4", "--FeatureMatching.max_num_matches", "8192"]
        try:
            run_stage_command("colmap_matching", cmd, log_path=log_path)
            if database_stats(database)["pairs"] > 0:
                return
        except PipelineError:
            if not use_gpu:
                raise
        if use_gpu:
            # Discard cached failed matches so the CPU can actually retry every pair.
            with closing(sqlite3.connect(database)) as db, db:
                db.execute("DELETE FROM matches")
                db.execute("DELETE FROM two_view_geometries")
    raise PipelineError("colmap_matching",
        "No geometrically verified image pairs were found after GPU and CPU matching. "
        "The photos were processed successfully, but a connected 3D reconstruction could not be established.")


def align_cameras(colmap_bin: Path, database: Path, input_dir: Path,
                  output_dir: Path, image_count: int, log_path: Path) -> tuple[Path, int]:
    """Select the best connected model from bounded attempts; keep usable partial models."""
    candidates = []
    for label, options in (
        ("sparse", []),
        ("sparse_retry", ["--Mapper.init_min_num_inliers", "50",
                         "--Mapper.init_min_tri_angle", "6", "--Mapper.abs_pose_min_num_inliers", "20"]),
    ):
        directory = output_dir / label
        if directory.exists():
            shutil.rmtree(directory)
        directory.mkdir()
        cmd = [str(colmap_bin), "mapper", "--database_path", str(database),
               "--image_path", str(input_dir), "--output_path", str(directory),
               "--Mapper.num_threads", "4", "--Mapper.min_model_size", "3",
               "--Mapper.ba_global_frames_ratio", "1.5", "--Mapper.ba_global_points_ratio", "1.5",
               *options]
        try:
            run_stage_command("colmap_mapper", cmd, log_path=log_path)
        except PipelineError:
            # A mapper may have saved one valid component before a later error.
            pass
        try:
            model, registered = best_model(directory)
            candidates.append((model, registered))
            if registered >= (image_count * 9 + 9) // 10:
                break
        except PipelineError:
            continue
    if not candidates:
        raise PipelineError("colmap_mapper",
            "Camera estimation could not form a connected model of at least three aligned views. "
            "The images were processed and both mapping attempts were tried. See technical logs.")
    return max(candidates, key=lambda item: item[1])


def training_scale(longest: int, requested: int, iterations: int) -> tuple[int, int]:
    """Limit undistortion storage and ensure the training image fits a 4 GB GPU."""
    target = min(960 if iterations > 4000 else 800, max(1, longest // requested))
    divisor = min(requested, 2)
    return min(longest, target * divisor), divisor


def complete_gaussian_ply(path: Path) -> bool:
    """Reject truncated native-renderer exports before reporting success."""
    try:
        with path.open("rb") as f:
            if f.readline().strip() != b"ply" or f.readline().strip() != b"format binary_little_endian 1.0":
                return False
            count = stride = 0
            properties = set()
            for _ in range(256):
                line = f.readline().decode("ascii").strip().split()
                if not line:
                    return False
                if line[0] == "end_header":
                    return (count > 0 and {"x", "y", "z", "opacity", "scale_0", "rot_0"} <= properties
                            and path.stat().st_size == f.tell() + count * stride)
                if line[:2] == ["element", "vertex"]:
                    count = int(line[2])
                elif line[0] == "element":
                    return False
                elif line[0] == "property":
                    if len(line) != 3 or line[1] not in {"float", "float32"}:
                        return False
                    properties.add(line[2])
                    stride += 4
    except (OSError, UnicodeError, ValueError, IndexError):
        return False
    return False


def train_model(gs_python: Path, gs_train_script: Path, dataset: Path, output_dir: Path,
                iterations: int, resolution: int, sh_degree: int | None,
                log_path: Path) -> tuple[Path, int, int]:
    """Bound camera residency and densification; keep a verified checkpoint on native failure."""
    checkpoint = max(1, iterations * 3 // 4)
    if shutil.which("nvidia-smi") and iterations>=1000:
        try:
            free=int(subprocess.check_output(["nvidia-smi","--query-gpu=memory.free","--format=csv,noheader,nounits"],timeout=2).splitlines()[0])
            if free < 1800:
                resolution=min(8,resolution*2)
        except (OSError,ValueError,IndexError,subprocess.SubprocessError):
            pass
    candidates = []
    for attempt, divisor, threshold, interval in (
        ("gs_output", resolution, "0.0004", 150),
        ("gs_output_retry", min(8, resolution * 2), "0.0008", 200),
    ):
        target = output_dir / attempt
        if target.exists():
            shutil.rmtree(target)
        cmd = [str(gs_python), "-u", str(REPO_ROOT/"worker/adaptive.py"), str(gs_train_script), "-s", str(dataset), "-m", str(target),
               "-r", str(divisor), "--iterations", str(iterations), "--disable_viewer",
               "--data_device", "cpu", "--test_iterations", "-1",
               "--densify_grad_threshold", threshold, "--densification_interval", str(interval),
               "--densify_until_iter", str(checkpoint), "--save_iterations", str(checkpoint)]
        if sh_degree is not None:
            cmd.extend(["--sh_degree", str(sh_degree)])
        try:
            run_stage_command("training", cmd, log_path=log_path, cwd=gs_train_script.parent)
        except PipelineError as exc:
            with log_path.open("a", encoding="utf-8") as log:
                log.write(f"Training attempt {attempt} exited with code {exc.returncode}; checking saved PLY files.\n")
        marker=target/"converged.txt"
        final_step=int(marker.read_text()) if marker.exists() else iterations
        for step in sorted({final_step, checkpoint}, reverse=True):
            ply = target / "point_cloud" / f"iteration_{step}" / "point_cloud.ply"
            if complete_gaussian_ply(ply) and (target / "cameras.json").is_file():
                candidates.append((step, divisor, target, ply))
                break
        if candidates and candidates[-1][0] == final_step:
            break
    if not candidates:
        raise PipelineError("training", "GPU optimization or model saving failed after two memory-safe attempts. No complete Gaussian PLY was produced.")
    step, divisor, target, ply = max(candidates, key=lambda item: (item[0], -item[1]))
    primary = output_dir / "gs_output"
    if target != primary:
        previous = output_dir / "gs_output_first"
        if previous.exists():
            shutil.rmtree(previous)
        if primary.exists():
            primary.rename(previous)
        relative = ply.relative_to(target)
        target.rename(primary)
        ply = primary / relative
    return ply, step, divisor


def saved_training(folder: Path, coverage: dict, target: int, resolution: int):
    """Reuse a verified final, converged or deliberately recovered checkpoint."""
    directory = folder / "gs_output"
    if not (directory / "cameras.json").is_file():
        return None
    steps = [target]
    if coverage.get("training_target") == target:
        prior = coverage.get("training_steps")
        if isinstance(prior, int) and 0 < prior < target:
            steps.append(prior)
    for step in steps:
        path = directory / "point_cloud" / f"iteration_{step}" / "point_cloud.ply"
        if complete_gaussian_ply(path):
            return path, step, coverage.get("training_divisor", resolution)
    return None


def write_metadata(path, data):
    temp = path.with_suffix(".writing")
    temp.write_text(json.dumps(data), encoding="utf-8")
    temp.replace(path)


def finish_aligned(args: argparse.Namespace, output_dir: Path, gs_python: Path,
                   gs_train_script: Path, train_resolution: int, log_path: Path, update) -> Path:
    """Train, validate, isolate and package an existing aligned dataset."""
    final_ply_path = output_dir / "model.ply"
    update("training", 75)
    coverage_path = output_dir / "coverage.json"
    coverage = json.loads(coverage_path.read_text(encoding="utf-8"))
    source_ply, steps, actual_divisor = saved_training(
        output_dir, coverage, args.iterations, train_resolution
    ) or train_model(gs_python, gs_train_script, output_dir / "gs_dataset", output_dir,
                     args.iterations, train_resolution, args.sh_degree, log_path)
    for key in ("isolation_warning", "foreground_count", "scene_count"):
        coverage.pop(key, None)
    coverage.update(training_steps=steps, training_target=args.iterations,
                    training_divisor=actual_divisor)
    coverage.pop("training_warning",None)
    if steps < args.iterations and (output_dir/"gs_output/converged.txt").exists():
        coverage["training_warning"]=f"Loss stabilized at {steps} of {args.iterations} steps."
    elif steps < args.iterations:
        coverage["training_warning"] = f"Recovered a verified {steps}/{args.iterations}-step checkpoint after training/export failure."
    elif actual_divisor != train_resolution:
        coverage["training_warning"] = "Training completed using a lower-resolution memory recovery preset."
    write_metadata(coverage_path, coverage)
    update("exporting", 95)
    shutil.copy2(source_ply, final_ply_path)
    (output_dir / "object.json").unlink(missing_ok=True)
    if args.object:
        update("isolating", 96)
        isolated = output_dir / "isolated"
        try:
            run_stage_command("isolating", [
                str(gs_python), str(REPO_ROOT / "worker" / "isolate.py"), str(output_dir), str(isolated)
            ], log_path=log_path)
            if not complete_gaussian_ply(isolated / "model.ply"):
                raise PipelineError("isolating", "Incomplete object export")
            report = json.loads((isolated/"selection.json").read_text())
            coverage.update(report)
        except PipelineError as exc:
            # Keep the original reconstruction. Cancellation is a distinct exception.
            coverage["isolation_warning"] = (
                "Object isolation failed. Showing the full scene with its surroundings. "
                "Check the foreground against the original photos before sharing.")
            with log_path.open("a", encoding="utf-8") as log:
                log.write(f"Retaining full scene: {exc}\n")
        else:
            shutil.copy2(isolated / "model.ply", final_ply_path)
            shutil.copy2(isolated / "object.json", output_dir / "object.json")
        write_metadata(coverage_path, coverage)
    update("packaging", 98)
    run_stage_command("packaging", [
        str(gs_python), str(REPO_ROOT / "worker" / "export_web.py"), str(output_dir)
    ], log_path=log_path)
    return final_ply_path


def run_pipeline(args: argparse.Namespace) -> int:
    input_dir = Path(args.input_dir).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    status_path = output_dir / "status.json"
    log_path = output_dir / "pipeline.log"
    resume = output_dir / "aligned.json"
    if not resume.exists():
        log_path.write_text("", encoding="utf-8")
        (output_dir / "coverage.json").unlink(missing_ok=True)

    colmap_bin = resolve_tool_path(args.colmap_bin, "REPIX_COLMAP_BIN", DEFAULT_COLMAP_BIN)
    gs_python = resolve_tool_path(args.gs_python, "REPIX_GS_PYTHON", DEFAULT_GS_PYTHON)
    gs_train_script = resolve_tool_path(
        args.gs_train_script, "REPIX_GS_TRAIN_SCRIPT", DEFAULT_GS_TRAIN_SCRIPT
    )

    started_at = utc_now_iso()
    image_count = 0
    current_stage = "validating"
    current_progress = 0

    def update(
        stage: str,
        progress: int,
        *,
        status: str = "running",
        output_ply: str | None = None,
        error: str | None = None,
    ) -> None:
        nonlocal current_stage, current_progress
        current_stage = stage
        current_progress = progress
        write_status(
            status_path,
            status=status,
            stage=stage,
            progress_percent=progress,
            started_at=started_at,
            input_image_count=image_count,
            output_ply=output_ply,
            error=error,
        )

    staged_input_dir = output_dir / "colmap_input"
    gs_dataset_dir = output_dir / "gs_dataset"
    final_ply_path = output_dir / "model.ply"

    try:
        prior = {}
        try:
            if resume.is_file():
                prior = json.loads(resume.read_text())
        except ValueError:
            prior = {}
        sparse = gs_dataset_dir / "sparse/0"
        if (isinstance(prior, dict) and prior.get("total") and prior.get("resolution")
                and (output_dir / "coverage.json").is_file()
                and all((sparse / name).is_file() for name in ("images.bin","points3D.bin","cameras.bin"))
                and (gs_dataset_dir / "images").is_dir()):
            image_count = prior["total"]
            final = finish_aligned(args, output_dir, gs_python, gs_train_script, prior["resolution"], log_path, update)
            update("completed",100,status="completed",output_ply=str(final))
            return 0
        # 1. Validating
        update("validating", 5)
        image_count = validate_inputs(
            input_dir,
            staged_input_dir,
            colmap_bin=colmap_bin,
            gs_python=gs_python,
            gs_train_script=gs_train_script,
            log_path=log_path,
        )

        # Known calibrated inputs can be trained directly; poses are matched by bytes, never filenames.
        if args.object:
            if __package__:
                from .calibrated import match_capture
            else:
                from calibrated import match_capture
            manifest = match_capture(staged_input_dir, REPO_ROOT / "scratch" / "data")
            if manifest:
                manifest_path = output_dir / "calibrated.json"
                manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
                (output_dir / "coverage.json").write_text(json.dumps({
                    "registered": image_count, "total": image_count, "camera_source": manifest["source"]
                }), encoding="utf-8")
                update("training", 75)
                run_stage_command("training", [
                    gs_python, REPO_ROOT / "scripts" / "train_blender.py", manifest["dataset"],
                    "--manifest", manifest_path, "--output", output_dir,
                    "--steps", str(args.iterations), "--size", "640" if args.iterations > 4000 else "560"
                ], log_path=log_path, cwd=REPO_ROOT)
                update("packaging", 98)
                run_stage_command("packaging", [gs_python, REPO_ROOT / "worker" / "export_web.py", output_dir],
                                  log_path=log_path)
                update("completed", 100, status="completed", output_ply=str(final_ply_path))
                return 0

        # 2. COLMAP feature extraction (GPU with verified CPU recovery).
        update("colmap_features", 15)
        database_path, feature_stats = extract_features(
            colmap_bin, staged_input_dir, output_dir, image_count, log_path)

        (output_dir / "coverage.json").write_text(json.dumps({
            "total": image_count, "features_extracted": feature_stats["features"]
        }), encoding="utf-8")
        # 3. COLMAP exhaustive matching.
        update("colmap_matching", 30)
        match_features(colmap_bin, database_path, log_path)

        # 4. COLMAP sparse mapping. A partial camera set is a usable result.
        update("colmap_mapper", 45)
        sparse_model_dir, registered = align_cameras(
            colmap_bin, database_path, staged_input_dir, output_dir, image_count, log_path)
        with log_path.open("a", encoding="utf-8") as log:
            log.write(f"Selected model {sparse_model_dir}: {registered}/{image_count} photos registered.\n")
        coverage = dict(registered=registered, total=image_count,
                        features_extracted=feature_stats["features"], partial=registered < image_count)
        if registered < image_count:
            coverage["coverage_warning"] = (
                f"Partial reconstruction from {registered}/{image_count} aligned photos. "
                "Unobserved or unmatched areas may be missing or distorted.")
        (output_dir / "coverage.json").write_text(json.dumps(coverage), encoding="utf-8")
        max_undistort, train_resolution = training_scale(
            feature_stats["longest"], args.resolution, args.iterations)

        # 5. COLMAP undistortion (PINHOLE dataset for GraphDeco)
        update("colmap_undistort", 60)
        if gs_dataset_dir.exists():
            shutil.rmtree(gs_dataset_dir)
        gs_dataset_dir.mkdir(parents=True, exist_ok=True)
        run_stage_command(
            "colmap_undistort",
            [
                str(colmap_bin),
                "image_undistorter",
                "--image_path",
                str(staged_input_dir),
                "--input_path",
                str(sparse_model_dir),
                "--output_path",
                str(gs_dataset_dir),
                "--output_type",
                "COLMAP",
                "--max_image_size", str(max_undistort),
                "--num_threads", "2",
            ],
            log_path=log_path,
        )
        organize_sparse_zero(gs_dataset_dir)
        write_metadata(resume, dict(total=image_count,resolution=train_resolution))

        # 6-8. Train, verify model bytes, isolate and export.
        final_ply_path = finish_aligned(args, output_dir, gs_python, gs_train_script,
                                        train_resolution, log_path, update)

        with log_path.open("a", encoding="utf-8") as log_file:
            log_file.write(
                f"\n[{utc_now_iso()}] === STAGE: completed ===\n"
                f"Exported model: {final_ply_path} ({final_ply_path.stat().st_size} bytes)\n"
            )

        # 8. Completed
        update(
            "completed",
            100,
            status="completed",
            output_ply=str(final_ply_path),
            error=None,
        )
        return 0

    except JobCancelled:
        update(current_stage,current_progress,status="cancelled")
        return 0
    except PipelineError as exc:
        with log_path.open("a", encoding="utf-8", errors="replace") as log_file:
            log_file.write(f"\n[{utc_now_iso()}] === FAILED ({exc.stage}) ===\n{exc.message}\n")
        write_status(
            status_path,
            status="failed",
            stage=exc.stage,
            progress_percent=0 if exc.stage == "validating" else current_progress,
            started_at=started_at,
            input_image_count=image_count,
            output_ply=None,
            error=exc.message,
        )
        print(exc.message, file=sys.stderr)
        return exc.returncode if exc.returncode != 0 else 1

    except Exception as exc:  # noqa: BLE001 - catch unexpected runner failures cleanly
        message = f"Unexpected failure during stage '{current_stage}': {exc}"
        with log_path.open("a", encoding="utf-8", errors="replace") as log_file:
            log_file.write(f"\n[{utc_now_iso()}] === FAILED ({current_stage}) ===\n{message}\n")
        write_status(
            status_path,
            status="failed",
            stage=current_stage,
            progress_percent=0 if current_stage == "validating" else current_progress,
            started_at=started_at,
            input_image_count=image_count,
            output_ply=None,
            error=message,
        )
        print(message, file=sys.stderr)
        return 1


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    from queue_lock import exclusive_jobs_directory
    root = Path(args.output_dir).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    with exclusive_jobs_directory(root):
        return run_pipeline(args)


if __name__ == "__main__":
    sys.exit(main())
