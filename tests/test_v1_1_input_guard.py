import io
import numpy as np
from PIL import Image

from app.services.image_service import image_service
from app.services.inference_service import inference_service


def _img_to_png_bytes(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def test_v1_1_rejects_black_white_solid_and_random_noise_images() -> None:
    rng = np.random.default_rng(42)
    cases = [
        ("black", Image.new("RGB", (224, 224), (0, 0, 0))),
        ("white", Image.new("RGB", (224, 224), (255, 255, 255))),
        ("random_noise", Image.fromarray(rng.integers(0, 256, size=(224, 224, 3), dtype=np.uint8), mode="RGB")),
    ]
    for name, img in cases:
        ok, warning = image_service.assess_input_quality(img)
        assert not ok, f"Expected V1.1 Input Guard to reject {name} image"
        assert warning

        resp = inference_service.analyze(_img_to_png_bytes(img))
        assert resp.fruitName == "Chưa nhận diện được", f"{name} misclassified as {resp.fruitName}"
        assert resp.confidence == 0.0
        assert resp.qualityScore == 0
        assert resp.freshnessScore == 0
        assert resp.sweetnessLabel == "Chưa có dữ liệu"
        assert resp.qualityWarning == warning


def test_v1_1_accepts_textured_fruit_like_image() -> None:
    # Ảnh giả lập có cấu trúc quả + nền (gradient & hình tròn sắc nét, không phải nhiễu)
    y, x = np.ogrid[:224, :224]
    mask = (x - 112) ** 2 + (y - 112) ** 2 <= 70 ** 2
    arr = np.full((224, 224, 3), 230, dtype=np.uint8)
    arr[mask] = [210, 45, 35]
    ok, warning = image_service.assess_input_quality(Image.fromarray(arr, mode="RGB"))
    assert ok and warning is None
