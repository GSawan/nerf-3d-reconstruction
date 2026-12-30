"""Build a static, GPU-free demo using only four curated exports."""
from pathlib import Path
import json
import shutil

ROOT = Path(__file__).resolve().parents[1]
SITE = ROOT / "docs"
ASSETS = SITE / "viewer"
MODELS = {"loader":"Lego", "chair":"Chair", "microphone":"Mic", "buddha":"Buddha"}


def build():
    ASSETS.mkdir(parents=True, exist_ok=True)
    for slug, key in MODELS.items():
        src = ROOT/"scratch"/"gallery"/("job_"+key)
        dest = SITE/"scenes"/slug
        dest.mkdir(parents=True, exist_ok=True)
        info = json.loads((src/"web/view.json").read_text(encoding="utf-8"))
        # Share only rendering parameters, never input filenames or camera history.
        metadata = {field:info[field] for field in ("count","object","horizontal")}
        metadata["cameras"] = []
        (dest/"view.json").write_text(json.dumps(metadata, indent=2)+"\n", encoding="utf-8")
        model = src/"web/scene.splat"
        if model.stat().st_size != metadata["count"] * 32:
            raise ValueError(f"Invalid compact scene for {slug}")
        shutil.copyfile(model,dest/"scene.splat")
        shutil.copyfile(ROOT/"frontend/public"/(key.lower()+".webp"),dest/"preview.webp")
        shutil.copyfile(src/"CREDITS.txt",dest/"CREDITS.txt")
    source = ROOT/"scratch/gallery/job_Lego/web"
    for name in ("three.module.js","three.core.js","splats.js","marching.js",
                 "GLTFExporter.js","OBJExporter.js","LICENSE-three.txt","LICENSE-splats.txt"):
        shutil.copyfile(source/name, ASSETS/name)
    html = (ROOT/"worker/object_viewer.html").read_text(encoding="utf-8")
    html = html.replace('id="standalone" href="./"', 'id="standalone" href="../"')
    html = html.replace("async function load(){",
        "const slug=new URLSearchParams(location.search).get('scene');\n"
        f"const base='../scenes/'+({json.dumps(list(MODELS))}.includes(slug)?slug:'loader')+'/';\n"
        "async function load(){")
    # Browser results are in-memory URLs owned by the same-origin lab page.
    bridge = """const local=slug==='browser' && window.parent!==window ? window.parent.neo3dResult : null;
 if(slug==='browser' && !local)throw Error('Open your reconstruction from Browser lab.');
 const infoURL=local?.infoURL ?? base+'view.json';
 const modelURL=local?.modelURL ?? base+'scene.splat';"""
    html = html.replace("async function load(){", "async function load(){\n "+bridge)
    html = html.replace("'./view.json'", "infoURL").replace("'./scene.splat'", "modelURL")
    (ASSETS/"index.html").write_text(html,encoding="utf-8")


if __name__ == "__main__":
    build()
