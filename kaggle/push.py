"""Kodu paketleyip GIZLI bir Kaggle not defteri olarak calistirir: python kaggle/push.py chest [--cpu] [--dry]"""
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
INPUTS = {
    "chest": (["paultimothymooney/chest-xray-pneumonia"], ["rsna-pneumonia-detection-challenge"]),
    "skin": (["kmader/skin-cancer-mnist-ham10000"], []),
    "retina": ([], ["aptos2019-blindness-detection"]),
}
task = sys.argv[1]
cpu = "--cpu" in sys.argv  # GPU kuyrugu beklemeden test + veri hazirligi
guclu = "--guclu" in sys.argv
name = f"triyaj-{'cpu-' if cpu else ''}{task}{'-guclu' if guclu else ''}"
buf = io.BytesIO()
with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
    for p in [*ROOT.glob("triyaj/*.py"), *ROOT.glob("triyaj/*.npz"), ROOT / "tests/test_pipeline.py"]:
        z.write(p, p.relative_to(ROOT).as_posix())
code = (ROOT / "kaggle/runner.py").read_text(encoding="utf-8")
code = code.replace("__TASK__", task).replace("__CPU__", str(int(cpu))).replace("__GUCLU__", str(int(guclu))).replace("__CODE__", base64.b64encode(buf.getvalue()).decode())
d = Path(tempfile.mkdtemp())
(d / "run.py").write_text(code, encoding="utf-8")
ds, comp = INPUTS[task]
(d / "kernel-metadata.json").write_text(json.dumps(dict(
    id=f"{USER}/{name}", title=name, code_file="run.py", language="python", kernel_type="script",
    is_private=True, enable_gpu=not cpu, enable_internet=True, dataset_sources=ds, competition_sources=comp,
    kernel_sources=[f"{USER}/triyaj-{task}"] if guclu else [], model_sources=[])))
compile(code, "run.py", "exec")
print(d, len(code))
if "--dry" not in sys.argv:
    exe = shutil.which("kaggle") or str(Path(sys.executable).parent / ("kaggle.exe" if os.name == "nt" else "kaggle"))
    sys.exit(subprocess.run([exe, "kernels", "push", "-p", str(d), *([] if cpu else ["--accelerator", "NvidiaTeslaT4"])]).returncode)
