"""Kaggle not defterinde calisir: veriyi baglar, hazirlar, egitir, degerlendirir, ciktilari toplar."""
import base64, io, json, os, shutil, subprocess, sys, zipfile
from pathlib import Path

TASK, CODE = "__TASK__", "__CODE__"
GUCLU = "__GUCLU__" == "1"  # guclu duzenlilestirme; onceki kosunun modelleriyle dogrulamada yarisir
CPU = "__CPU__" == "1"  # yalniz test + veri hazirligi, egitim yok
WORK, SRC, DATA = Path("/kaggle/working"), Path("/tmp/src"), Path("/tmp/data")
zipfile.ZipFile(io.BytesIO(base64.b64decode(CODE))).extractall(SRC)
os.environ["TRIYAJ_DATA"] = str(DATA)


def run(*cmd):
    print("$", *cmd, flush=True)
    subprocess.run([sys.executable, *cmd], cwd=SRC, check=True)


def find(marker, up=0):
    for root, dirs, files in os.walk("/kaggle/input"):
        if marker in files or marker in dirs:
            return Path(root)
    raise SystemExit(f"Girdi bulunamadi: {marker}")


def link(name, target):
    (DATA / "raw" / name).mkdir(parents=True, exist_ok=True)
    (DATA / "raw" / name / "x").symlink_to(target, target_is_directory=True)
    print(name, "->", target)


if not CPU:
    subprocess.run(["nvidia-smi", "-L"])
if TASK == "chest":
    link("kermany", find("chest_xray"))
    link("rsna", find("stage_2_train_labels.csv"))
elif TASK == "skin":
    link("ham", find("HAM10000_metadata.csv"))
else:
    link("aptos", find("train_images"))

run("-m", "pip", "install", "-q", "onnx", "onnxruntime", "pydicom")
if not CPU:
    run("-m", "pytest", "-q", "tests/test_pipeline.py")
run("-m", "triyaj.prepare", TASK)
run("-m", "pytest", "-q", "tests/test_pipeline.py", "-k", f"manifest and {TASK}")
if CPU:
    os.environ["TRIYAJ_PROVA"] = "1"
else:
    run("-m", "triyaj.train", TASK, "--smoke")
for arch in ("effnetv2s", "convnext_tiny"):
    run("-m", "triyaj.train", TASK, "--arch", arch, *(["--guclu", "--epochs", "24", "--patience", "7"] if GUCLU else []))
    arch += "_guclu" if GUCLU else ""
    out = WORK / "runs" / f"{TASK}_{arch}"
    out.mkdir(parents=True, exist_ok=True)
    shutil.copytree(DATA / "runs" / f"{TASK}_{arch}", out, dirs_exist_ok=True)
if GUCLU:
    import pandas as pd
    old = find(f"{TASK}_effnetv2s")  # onceki not defterinin ciktisi: .../runs
    a, b = (pd.read_csv(q / "processed" / TASK / "manifest.csv")[["md5", "split"]] for q in (old.parent, DATA))
    assert a.equals(b), "bolme onceki kosuyla ayni degil"
    for arch in ("effnetv2s", "convnext_tiny"):
        shutil.copytree(old / f"{TASK}_{arch}", DATA / "runs" / f"{TASK}_{arch}")
run("-m", "triyaj.evaluate", TASK)
for d in ("models", "reports"):
    shutil.copytree(SRC / d, WORK / ("prova" if CPU else "") / d, dirs_exist_ok=True)
p = DATA / "processed" / TASK
(WORK / "processed" / TASK).mkdir(parents=True, exist_ok=True)
for f in p.iterdir():
    if f.name not in ("images.npy", "hash.npy"):
        shutil.copy(f, WORK / "processed" / TASK)

# Uygulama testi icin test setinden birkac ozgun goruntu
import pandas as pd
df = pd.read_csv(p / "manifest.csv")
df = df[df.split == "test"].groupby(["source", "label"], group_keys=False)[df.columns.tolist()].apply(lambda g: g.sample(4, random_state=3))
s = WORK / "samples" / TASK
s.mkdir(parents=True)
for r in df.itertuples():
    shutil.copy(r.path, s / f"{r.source}_{r.label}_{Path(r.path).name}")
if CPU:  # veri raporlari test hatasindan etkilenmesin diye en sonda
    run("-m", "pytest", "-q", "tests/test_pipeline.py")
print("TAMAM")
