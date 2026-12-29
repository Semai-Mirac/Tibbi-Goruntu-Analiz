"""Kapi modelini GIZLI ve GPU'suz bir Kaggle not defterinde kurar."""
import base64, io, json, os, shutil, subprocess, sys, tempfile, zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def kaggle_user() -> str:
    if u := os.environ.get("KAGGLE_USERNAME"):
        return u.strip()
    cfg = Path(os.environ.get("KAGGLE_CONFIG_DIR", Path.home() / ".kaggle")) / "kaggle.json"
    if cfg.exists():
        if u := json.loads(cfg.read_text(encoding="utf-8")).get("username"):
            return u.strip()
    raise SystemExit(
        "Kaggle kullanici adi bulunamadi. KAGGLE_USERNAME ortam degiskenini tanimlayin "
        "veya ~/.kaggle/kaggle.json kimlik dosyasini olusturun."
    )


USER = kaggle_user()
buf = io.BytesIO()
with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
    for p in ROOT.glob("triyaj/*.py"):
        z.write(p, p.relative_to(ROOT).as_posix())
code = f'''import base64, io, os, subprocess, sys, zipfile
from pathlib import Path
# manifest yollari runner.py'nin kurdugu baglantilari kullanir
todo = dict(kermany="chest_xray", rsna="stage_2_train_labels.csv", ham="HAM10000_metadata.csv", aptos="train_images")
for root, dirs, files in os.walk("/kaggle/input"):
    for name in [n for n, m in todo.items() if m in dirs or m in files]:
        link = Path("/tmp/data/raw") / name / "x"
        link.parent.mkdir(parents=True)
        link.symlink_to(root, target_is_directory=True)
        print(name, "->", root, flush=True)
        del todo[name]
assert not todo, todo
zipfile.ZipFile(io.BytesIO(base64.b64decode("{base64.b64encode(buf.getvalue()).decode()}"))).extractall("/tmp/src")
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "onnx", "onnxruntime", "pydicom"], check=True)
subprocess.run([sys.executable, "-m", "triyaj.build_gate", "/kaggle/input", "/kaggle/working/models"], cwd="/tmp/src", check=True)
'''
d = Path(tempfile.mkdtemp())
(d / "run.py").write_text(code, encoding="utf-8")
(d / "kernel-metadata.json").write_text(json.dumps(dict(
    id=f"{USER}/triyaj-cpu-kapi", title="triyaj-cpu-kapi", code_file="run.py", language="python", kernel_type="script",
    is_private=True, enable_gpu=False, enable_internet=True,
    dataset_sources=["paultimothymooney/chest-xray-pneumonia", "kmader/skin-cancer-mnist-ham10000"],
    competition_sources=["rsna-pneumonia-detection-challenge", "aptos2019-blindness-detection"],
    kernel_sources=[f"{USER}/triyaj-cpu-{t}" for t in ("chest", "skin", "retina")], model_sources=[])))
exe = shutil.which("kaggle") or str(Path(sys.executable).parent / ("kaggle.exe" if os.name == "nt" else "kaggle"))
sys.exit(subprocess.run([exe, "kernels", "push", "-p", str(d)]).returncode)
