import cv2
import numpy as np
import pytest

pytest.importorskip("fastapi")
pytest.importorskip("imageio_ffmpeg")
from fastapi.testclient import TestClient

import config
import infer
from ui import server


@pytest.fixture(scope="module")
def client():
    with TestClient(server.app) as c:
        yield c


def png(h=200, w=300):
    img = np.random.default_rng(0).integers(0, 256, (h, w, 3), dtype=np.uint8)
    return img, cv2.imencode(".png", img)[1].tobytes()


def test_page_and_info(client):
    assert "De-Haze" in client.get("/").text
    assert client.get("/api/info").json()["methods"]["dcp"] is True


def test_dcp_upload_keeps_size(client):
    _, data = png()
    r = client.post("/api/dehaze", data={"method": "dcp"}, files={"file": ("a.png", data)}).json()
    assert (r["width"], r["height"], r["scores"]) == (300, 200, None)
    out = cv2.imdecode(np.frombuffer(client.get(r["download"]).content, np.uint8), cv2.IMREAD_COLOR)
    assert out.shape == (200, 300, 3)


def test_bad_requests(client):
    bad = {"file": ("a.txt", b"not an image")}
    assert client.post("/api/dehaze", data={"method": "dcp"}, files=bad).status_code == 415
    assert client.post("/api/dehaze", data={"method": "nope", "sample": "103"}).status_code == 422
    assert client.post("/api/dehaze", data={"method": "dcp", "sample": "../x"}).status_code == 404
    assert client.post("/api/video", data={"method": "unet"}, files=bad).status_code == 415
    assert client.get("/files/nope/x.png").status_code == 404


@pytest.mark.skipif(not server.MODEL_PATHS["unet"].exists(), reason="U-Net weights not downloaded")
def test_unet_matches_infer(client):
    img, data = png()
    r = client.post("/api/dehaze", data={"method": "unet"}, files={"file": ("a.png", data)}).json()
    out = cv2.imdecode(np.frombuffer(client.get(r["download"]).content, np.uint8), cv2.IMREAD_COLOR)
    model, mode = server.get_model("unet")
    expected, _ = infer.dehaze_frame(model, img, mode, detect=False)
    assert mode == config.PREPROCESS_MODE
    assert np.array_equal(out, expected)
