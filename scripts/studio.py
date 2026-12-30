"""Start the local Neo3D studio, with the GPU worker bound to loopback only."""
import os
import json
from pathlib import Path
import subprocess
import sys
import time
import urllib.request
import webbrowser

ROOT = Path(__file__).resolve().parents[1]
UI = ROOT / "frontend"
PREVIEW = "--preview" in sys.argv
PORT = int(os.getenv("NEO3D_PORT","3020" if PREVIEW else "3010"))
API_PORT = PORT+5000
URL = f"http://127.0.0.1:{PORT}/upload"
API = f"http://127.0.0.1:{API_PORT}"

def ready(url):
    try:
        with urllib.request.urlopen(url, timeout=2) as response:
            return response.status == 200
    except OSError:
        return False

def main():
    tools = Path(os.getenv("NEO3D_TOOLS", Path.home() / "Downloads" / "EPIC"))
    gs = tools / "scratch" / "gs" / "gaussian-splatting"
    env = os.environ.copy()
    env.update(NEO3D_BUILD_DIR="build-studio" if PORT==3010 else f"build-studio-{PORT}", OPENBLAS_NUM_THREADS="1", OPENCV_OPENCL_RUNTIME="disabled",
               VSCMD_SKIP_SENDTELEMETRY="1", DOTNET_CLI_TELEMETRY_OPTOUT="1",
               REPIX_GS_TRAIN_SCRIPT=str(gs / "train.py"),
               REPIX_GS_PYTHON=str(gs / ".venv/Scripts/python.exe"),
               REPIX_COLMAP_BIN=str(tools / "colmap_fast/COLMAP.bat"),
               REPIX_JOBS_DIR=str(ROOT / ("scratch/scenes" if PORT==3010 else f"scratch/scenes-{PORT}")),
               NEXT_PUBLIC_API_URL=API, NEXT_TELEMETRY_DISABLED="1",
               PYTHONDONTWRITEBYTECODE="1", PYTHONUTF8="1")
    env.pop("NEO3D_VISITOR_ORIGIN", None)
    env.pop("NEO3D_PROXY_API", None)
    if PREVIEW:
        env.update(NEO3D_VISITOR_ORIGIN=f"http://127.0.0.1:{PORT}", NEO3D_PROXY_API=API,
                   NEXT_PUBLIC_API_URL="", NEO3D_BUILD_DIR=f"build-studio-preview-{PORT}",
                   REPIX_JOBS_DIR=str(ROOT / f"scratch/visitor-{PORT}"))
    for key in ("REPIX_GS_PYTHON", "REPIX_GS_TRAIN_SCRIPT", "REPIX_COLMAP_BIN"):
        if not Path(env[key]).is_file():
            raise FileNotFoundError(env[key])
    if not ready(API + "/health"):
        print("Checking PyTorch and CUDA on this computer...", flush=True)
        try:
            output = subprocess.check_output([env["REPIX_GS_PYTHON"], "-B", str(ROOT / "scripts/gpu_check.py")],
                                             env=env, cwd=ROOT, text=True, timeout=60)
            report = json.loads(output.strip().splitlines()[-1])
        except (subprocess.SubprocessError, OSError, ValueError, IndexError):
            report = dict(ready=False, error="GPU check did not finish. Restart the studio and check the training environment.")
        print(report, flush=True)
        env["NEO3D_NATIVE_GPU"] = json.dumps(report)
    elif not ready(API + "/api/device"):
        raise RuntimeError("An older server is running. Close its launcher before opening this studio.")
    node = ["node", "node_modules/next/dist/bin/next"]
    node_env = dict(env, NODE_OPTIONS='--require="' + (ROOT / "scripts/loopback.cjs").as_posix() + '"')
    services = []
    try:
        if not ready(API + "/health"):
            services.append(subprocess.Popen([sys.executable, "-m", "uvicorn", "backend.main:app",
                            "--host", "127.0.0.1", "--port", str(API_PORT)], env=env, cwd=ROOT))
        if not ready(URL):
            manifest = UI / env["NEO3D_BUILD_DIR"] / "prerender-manifest.json"
            sources = [UI / "next.config.ts", UI / "package.json", *(UI / "src").rglob("*")]
            if ("--build" in sys.argv or not manifest.exists() or
                    any(f.is_file() and f.stat().st_mtime > manifest.stat().st_mtime for f in sources)):
                subprocess.run(node + ["build", "--webpack"], env=node_env, cwd=UI, check=True)
            services.append(subprocess.Popen(node + ["start", "-H", "127.0.0.1", "-p", str(PORT)], env=node_env, cwd=UI))
        for _ in range(90):
            if any(p.poll() is not None for p in services):
                raise RuntimeError("Service failed to start. Check the messages above.")
            if ready(API + "/health") and ready(URL):
                break
            time.sleep(.5)
        else:
            raise RuntimeError("Studio did not answer on localhost.")
        entry = f"http://127.0.0.1:{PORT}/"
        lab = (entry if PREVIEW else API + "/") + "gallery/try/index.html"
        print(f"Browser lab - {lab}", flush=True)
        print(f"Neo3D is ready at {entry}", flush=True)
        if "--no-browser" not in sys.argv:
            webbrowser.open(entry)
        while services and all(p.poll() is None for p in services):
            time.sleep(1)
    except KeyboardInterrupt:
        pass
    finally:
        for p in services:
            if p.poll() is None:
                p.terminate()

if __name__ == "__main__":
    main()
