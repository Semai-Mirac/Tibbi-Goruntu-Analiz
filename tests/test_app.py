import io

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app.main import app
from triyaj.config import MODELS, SAMPLES, TASKS


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def png(arr):
    b = io.BytesIO()
    Image.fromarray(arr).save(b, "PNG")
    return b.getvalue()


def post(client, data, **form):
    return client.post("/api/analyze", files={"file": ("x.png", data)}, data=form)


def need(name):
    if not (MODELS / f"{name}.onnx").exists():
        pytest.skip("model yok")


def test_index_has_disclaimer(client):
    assert "Tanı aracı değildir" in client.get("/").text


def test_rejects_bad_input(client):
    need("chest")
    assert post(client, b"not an image", task="chest", group="adult").status_code == 422
    assert post(client, png(np.zeros((20, 20, 3), np.uint8)), task="chest", group="adult").status_code == 422
    assert post(client, b"0" * (20 * 1024 * 1024 + 1), task="chest", group="adult").status_code == 413
    assert post(client, b"x", task="brain").status_code == 422
    ok = png(np.full((200, 200, 3), 90, np.uint8))
    assert post(client, ok, task="chest").status_code == 422  # hasta grubu zorunlu


@pytest.mark.parametrize("name", TASKS)
def test_noise_is_out_of_domain(client, name):
    noise = png(np.random.default_rng(0).integers(0, 255, (400, 400, 3), np.uint8))
    need(name)
    r = post(client, noise, task=name, group="adult" if name == "chest" else "default").json()
    assert r["level"] == "invalid" and "risk" not in r and "cam" not in r


@pytest.mark.parametrize("name", TASKS)
def test_real_images_get_result(client, name):
    need(name)
    files = sorted((SAMPLES / name).glob("*"))
    if not files:
        pytest.skip("ornek goruntu yok")
    levels = []
    for f in files:
        g = {"kermany": "child", "rsna": "adult"}.get(f.name.split("_")[0], "default")
        res = post(client, f.read_bytes(), task=name, group=g)
        assert res.status_code == 200
        j = res.json()
        assert "Tanı" in j["disclaimer"] or "tanı" in j["disclaimer"]
        levels.append(j["level"])
        if j["level"] != "invalid":
            assert 0 <= j["risk"] <= 1 and j["cam"].startswith("data:image/png")
    assert levels.count("invalid") <= max(1, len(levels) // 10)


def test_16_bit_png_is_not_saturated():
    from triyaj.inference import decode
    g = np.linspace(0, 65535, 300 * 300).reshape(300, 300).astype(np.uint16)
    b = io.BytesIO()
    Image.fromarray(g).save(b, "PNG")
    out = decode(b.getvalue())
    assert out.dtype == np.uint8 and out.shape == (300, 300, 3)
    assert abs(float(out.mean()) - 127.5) < 2 and (out == 255).mean() < 0.02


def test_partial_model_files_do_not_break_startup(tmp_path, monkeypatch):
    from triyaj import inference
    (tmp_path / "chest.onnx").write_bytes(b"x")
    monkeypatch.setattr(inference, "MODELS", tmp_path)
    assert inference.Triage().models == {}


@pytest.mark.parametrize("name", TASKS)
def test_other_modalities_are_rejected(client, name):
    """Cilt fotografina pnomoni riski soylenmemeli."""
    need(name)
    files = [f for t in TASKS if t != name for f in sorted((SAMPLES / t).glob("*"))]
    if not files:
        pytest.skip("ornek goruntu yok")
    for f in files:
        j = post(client, f.read_bytes(), task=name, group="adult" if name == "chest" else "default").json()
        assert j["level"] == "invalid" and "risk" not in j, f.name


def test_no_module_opens_without_gate(tmp_path, monkeypatch):
    from triyaj import inference
    for f in ("chest.onnx", "chest.json"):
        (tmp_path / f).write_bytes(b"{}")
    monkeypatch.setattr(inference, "MODELS", tmp_path)
    assert inference.Triage().models == {}
