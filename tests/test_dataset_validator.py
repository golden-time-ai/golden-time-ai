"""
Unit tests toàn diện cho DatasetValidator (12 Validation Rules + Training Gate).
Golden Time AI — Model V2 Dataset Governance.
"""

import hashlib
import json
import os
from typing import Any, Dict, List
import pytest
from PIL import Image

from app.services.dataset_validator import (
    DatasetValidator,
    DatasetValidatorConfig,
    RuleScope,
    RuleSeverity,
    ValidationReport,
    ValidationStatus,
)


# =============================================================================
# FIXTURES & HELPER FUNCTIONS
# =============================================================================

@pytest.fixture
def dummy_image_dir(tmp_path):
    """Tạo thư mục ảnh mẫu với 1 ảnh JPEG hợp lệ."""
    img_dir = tmp_path / "images"
    img_dir.mkdir()

    img1 = Image.new("RGB", (200, 200), color=(255, 0, 0))
    img1_path = img_dir / "test_fruit_01.jpg"
    img1.save(img1_path, format="JPEG")

    with open(img1_path, "rb") as f:
        img1_hash = hashlib.sha256(f.read()).hexdigest()

    return {
        "dir": str(img_dir),
        "img1_name": "test_fruit_01.jpg",
        "img1_path": str(img1_path),
        "img1_hash": img1_hash,
        "img1_size": (200, 200),
    }


@pytest.fixture
def dummy_crops_dir(tmp_path):
    """Tạo thư mục chứa các tệp crop ảnh mẫu."""
    c_dir = tmp_path / "crops"
    c_dir.mkdir()

    crop1 = Image.new("RGB", (50, 50), color=(0, 255, 0))
    crop1_path = c_dir / "crop_01_50x50.jpg"
    crop1.save(crop1_path, format="JPEG")

    return {
        "dir": str(c_dir),
        "crop1_name": "crop_01_50x50.jpg",
        "crop1_path": str(crop1_path),
        "crop1_size": (50, 50),
    }


_SENTINEL = object()


def make_valid_annotation(
    ann_id: str = "ann_01",
    img_id: str = "img_01",
    review_status: str = "APPROVED",
    ann_status: str = "ANNOTATED",
    proc_status: str = "CROPPED",
    geom_type: str = "BBOX_INSTANCE",
    coord_sys: str = "NORMALIZED_XYXY",
    bbox: Any = _SENTINEL,
    pixel_bbox: Any = _SENTINEL,
    box_dims: Any = _SENTINEL,
    crop_provenance: Any = None,
    attributes: Any = _SENTINEL,
    uploader_rights_status: str = "VERIFIED_AUTHOR",
    dataset_eligibility: str = "ELIGIBLE",
    license_str: str = "CC BY 4.0",
) -> Dict[str, Any]:
    """Helper tạo bản ghi annotation hợp lệ theo Schema V3."""
    if bbox is _SENTINEL:
        bbox = [0.1, 0.1, 0.6, 0.6]
    if pixel_bbox is _SENTINEL:
        pixel_bbox = [20, 20, 120, 120]
    if box_dims is _SENTINEL:
        box_dims = {"width": 100, "height": 100, "area_pixels": 10000}
    if attributes is _SENTINEL:
        attributes = {
            "occlusion": "none",
            "truncation": "none",
            "visibility": "clear",
        }
    return {
        "annotation_id": ann_id,
        "image_id": img_id,
        "image_processing_status": proc_status,
        "annotation_status": ann_status,
        "review_status": review_status,
        "geometry_type": geom_type,
        "coordinate_system": coord_sys,
        "bbox": bbox,
        "pixel_bbox": pixel_bbox,
        "box_dimensions_px": box_dims,
        "crop_provenance": crop_provenance,
        "attributes": attributes,
        "uploader_rights_status": uploader_rights_status,
        "dataset_eligibility": dataset_eligibility,
        "license": license_str,
    }


# =============================================================================
# 1. TEST RULE R01: SCHEMA & STRUCTURE INTEGRITY
# =============================================================================

class TestRuleR01SchemaIntegrity:
    def test_r01_valid_record(self):
        v = DatasetValidator()
        rec = make_valid_annotation()
        meta = {"version": "V3", "class_id": "man", "annotations": [rec]}
        rep = v.validate(meta)
        r01 = rep.rule_summaries["R01"]
        assert r01.pass_count == 1
        assert r01.fail_count == 0

    def test_r01_missing_required_fields(self):
        v = DatasetValidator()
        rec = make_valid_annotation()
        del rec["geometry_type"]
        del rec["coordinate_system"]
        meta = {"version": "V3", "class_id": "man", "annotations": [rec]}
        rep = v.validate(meta)
        r01 = rep.rule_summaries["R01"]
        assert r01.fail_count == 1
        violations = [v for v in rep.violations if v.rule_id == "R01"]
        assert any("geometry_type" in v.message for v in violations)

    def test_r01_invalid_status_enum(self):
        v = DatasetValidator()
        rec = make_valid_annotation(proc_status="NON_EXISTENT_STATUS")
        meta = {"version": "V3", "class_id": "man", "annotations": [rec]}
        rep = v.validate(meta)
        r01 = rep.rule_summaries["R01"]
        assert r01.fail_count == 1
        violations = [v for v in rep.violations if v.rule_id == "R01"]
        assert any("image_processing_status" in v.message for v in violations)

    def test_r01_attributes_not_dict(self):
        v = DatasetValidator()
        rec = make_valid_annotation()
        rec["attributes"] = "string_is_invalid"
        meta = {"version": "V3", "class_id": "man", "annotations": [rec]}
        rep = v.validate(meta)
        r01 = rep.rule_summaries["R01"]
        assert r01.fail_count == 1
        violations = [v for v in rep.violations if v.rule_id == "R01"]
        assert any("attributes phải là kiểu dictionary" in v.message for v in violations)

    def test_r01_attributes_missing_required_key(self):
        v = DatasetValidator()
        rec = make_valid_annotation()
        rec["attributes"] = {"occlusion": "none", "truncation": "none"}  # thiếu visibility
        meta = {"version": "V3", "class_id": "man", "annotations": [rec]}
        rep = v.validate(meta)
        r01 = rep.rule_summaries["R01"]
        assert r01.fail_count == 1
        violations = [v for v in rep.violations if v.rule_id == "R01"]
        assert any("visibility" in v.message for v in violations)

    def test_r01_attributes_invalid_enum_value(self):
        v = DatasetValidator()
        rec = make_valid_annotation()
        rec["attributes"] = {
            "occlusion": "super_hidden",  # enum không hợp lệ
            "truncation": "none",
            "visibility": "clear",
        }
        meta = {"version": "V3", "class_id": "man", "annotations": [rec]}
        rep = v.validate(meta)
        r01 = rep.rule_summaries["R01"]
        assert r01.fail_count == 1
        violations = [v for v in rep.violations if v.rule_id == "R01"]
        assert any("occlusion" in v.message for v in violations)


# =============================================================================
# 2. TEST RULE R02: CLASS REGISTRY CONFORMANCE
# =============================================================================

class TestRuleR02ClassRegistry:
    def test_r02_valid_dataset_class(self):
        v = DatasetValidator()
        meta = {"version": "V3", "class_id": "xoai", "annotations": []}
        rep = v.validate(meta)
        r02 = rep.rule_summaries["R02"]
        assert r02.pass_count == 1
        assert r02.fail_count == 0

    def test_r02_invalid_dataset_class(self):
        v = DatasetValidator()
        meta = {"version": "V3", "class_id": "qua_la_khong_ton_tai", "annotations": []}
        rep = v.validate(meta)
        r02 = rep.rule_summaries["R02"]
        assert r02.fail_count == 1
        violations = [v for v in rep.violations if v.rule_id == "R02"]
        assert any("KHÔNG tồn tại" in v.message for v in violations)

    def test_r02_record_inherits_class_na(self):
        v = DatasetValidator()
        rec = make_valid_annotation()
        rec.pop("class_id", None)
        meta = {"version": "V3", "class_id": "man", "annotations": [rec]}
        rep = v.validate(meta)
        r02 = rep.rule_summaries["R02"]
        assert r02.pass_count == 1
        assert r02.na_count == 1

    def test_r02_record_override_valid_and_invalid(self):
        v = DatasetValidator()
        rec_ok = make_valid_annotation("ann_1")
        rec_ok["class_id"] = "xoai"
        rec_err = make_valid_annotation("ann_2")
        rec_err["class_id"] = "qua_rong"

        meta = {"version": "V3", "class_id": "man", "annotations": [rec_ok, rec_err]}
        rep = v.validate(meta)
        r02 = rep.rule_summaries["R02"]
        assert r02.pass_count == 2  # 1 dataset + 1 rec_ok
        assert r02.fail_count == 1  # 1 rec_err


# =============================================================================
# 3. TEST RULE R03: IMAGE FOREIGN KEY & BIT INTEGRITY
# =============================================================================

class TestRuleR03ImageForeignKeyAndHash:
    def test_r03_valid_image_and_hash(self, dummy_image_dir):
        v = DatasetValidator()
        rec = make_valid_annotation(img_id="img_uuid_123")
        manifest = {
            "records": [
                {
                    "image_id": "img_uuid_123",
                    "local_filename": dummy_image_dir["img1_name"],
                    "sha256": dummy_image_dir["img1_hash"],
                }
            ]
        }
        meta = {"version": "V3", "class_id": "man", "annotations": [rec]}
        rep = v.validate(meta, manifest=manifest, images_dir=dummy_image_dir["dir"])
        r03 = rep.rule_summaries["R03"]
        assert r03.pass_count == 1
        assert r03.fail_count == 0

    def test_r03_missing_image_file(self, dummy_image_dir):
        v = DatasetValidator()
        rec = make_valid_annotation(img_id="img_missing")
        manifest = {
            "records": [
                {
                    "image_id": "img_missing",
                    "local_filename": "non_existent_file.jpg",
                    "sha256": "abcdef123456",
                }
            ]
        }
        meta = {"version": "V3", "class_id": "man", "annotations": [rec]}
        rep = v.validate(meta, manifest=manifest, images_dir=dummy_image_dir["dir"])
        r03 = rep.rule_summaries["R03"]
        assert r03.fail_count == 1
        violations = [v for v in rep.violations if v.rule_id == "R03"]
        assert any("không tồn tại trên đĩa" in v.message for v in violations)

    def test_r03_hash_mismatch(self, dummy_image_dir):
        v = DatasetValidator()
        rec = make_valid_annotation(img_id="img_hash_err")
        manifest = {
            "records": [
                {
                    "image_id": "img_hash_err",
                    "local_filename": dummy_image_dir["img1_name"],
                    "sha256": "fake_hash_0000000000000000000000000000000000000000000000000000000000",
                }
            ]
        }
        meta = {"version": "V3", "class_id": "man", "annotations": [rec]}
        rep = v.validate(meta, manifest=manifest, images_dir=dummy_image_dir["dir"])
        r03 = rep.rule_summaries["R03"]
        assert r03.fail_count == 1
        violations = [v for v in rep.violations if v.rule_id == "R03"]
        assert any("Sai lệch mã băm" in v.message for v in violations)

    def test_r03_lookup_by_photo_id_without_pilot_prefix(self, dummy_image_dir):
        """Chứng minh R03 tìm kiếm thành công theo photo_id mà không cần prefix img_man_pilot_."""
        v = DatasetValidator()
        rec = make_valid_annotation(img_id="custom_img_999")
        rec["photo_id"] = 778899
        manifest = {
            "records": [
                {
                    "photo_id": 778899,
                    "local_filename": dummy_image_dir["img1_name"],
                    "sha256": dummy_image_dir["img1_hash"],
                }
            ]
        }
        meta = {"version": "V3", "class_id": "man", "annotations": [rec]}
        rep = v.validate(meta, manifest=manifest, images_dir=dummy_image_dir["dir"])
        r03 = rep.rule_summaries["R03"]
        assert r03.pass_count == 1
        assert r03.fail_count == 0

    def test_r03_no_manifest_returns_na(self):
        """Khi metadata chạy độc lập không có manifest -> R03 trả về N/A thay vì FAIL giả mạo."""
        v = DatasetValidator()
        rec = make_valid_annotation()
        meta = {"version": "V3", "class_id": "man", "annotations": [rec]}
        rep = v.validate(meta, manifest=None)
        r03 = rep.rule_summaries["R03"]
        assert r03.na_count == 1
        assert r03.fail_count == 0

    def test_r03_duplicate_manifest_image_id(self, dummy_image_dir):
        """Phát hiện trùng lặp image_id trong manifest: Báo lỗi DATASET level, không để ghi đè âm thầm."""
        v = DatasetValidator()
        rec = make_valid_annotation(img_id="dup_img_01")
        manifest = {
            "records": [
                {
                    "image_id": "dup_img_01",
                    "local_filename": dummy_image_dir["img1_name"],
                    "sha256": dummy_image_dir["img1_hash"],
                },
                {
                    "image_id": "dup_img_01",
                    "local_filename": "another_file.jpg",
                    "sha256": "another_hash",
                },
            ]
        }
        meta = {"version": "V3", "class_id": "man", "annotations": [rec]}
        rep = v.validate(meta, manifest=manifest, images_dir=dummy_image_dir["dir"])
        r03 = rep.rule_summaries["R03"]
        assert r03.fail_count >= 1
        assert rep.structural_valid is False
        violations = [vi for vi in rep.violations if vi.rule_id == "R03"]
        assert any("Trùng lặp image_id" in vi.message for vi in violations)

    def test_r03_duplicate_manifest_local_filename(self, dummy_image_dir):
        """Phát hiện trùng lặp local_filename trong manifest: Báo lỗi DATASET level."""
        v = DatasetValidator()
        rec = make_valid_annotation(img_id="img_a")
        manifest = {
            "records": [
                {
                    "image_id": "img_a",
                    "local_filename": dummy_image_dir["img1_name"],
                    "sha256": dummy_image_dir["img1_hash"],
                },
                {
                    "image_id": "img_b",
                    "local_filename": dummy_image_dir["img1_name"],
                    "sha256": dummy_image_dir["img1_hash"],
                },
            ]
        }
        meta = {"version": "V3", "class_id": "man", "annotations": [rec]}
        rep = v.validate(meta, manifest=manifest, images_dir=dummy_image_dir["dir"])
        r03 = rep.rule_summaries["R03"]
        assert r03.fail_count >= 1
        assert rep.structural_valid is False
        violations = [vi for vi in rep.violations if vi.rule_id == "R03"]
        assert any("Trùng lặp local_filename" in vi.message for vi in violations)

    def test_r03_duplicate_manifest_photo_id(self, dummy_image_dir):
        """Phát hiện trùng lặp photo_id trong manifest: Báo lỗi DATASET level."""
        v = DatasetValidator()
        rec = make_valid_annotation(img_id="img_01")
        manifest = {
            "records": [
                {
                    "photo_id": 999111,
                    "local_filename": dummy_image_dir["img1_name"],
                    "sha256": dummy_image_dir["img1_hash"],
                },
                {
                    "photo_id": 999111,
                    "local_filename": "photo_2.jpg",
                    "sha256": "hash_2",
                },
            ]
        }
        meta = {"version": "V3", "class_id": "man", "annotations": [rec]}
        rep = v.validate(meta, manifest=manifest, images_dir=dummy_image_dir["dir"])
        r03 = rep.rule_summaries["R03"]
        assert r03.fail_count >= 1
        violations = [vi for vi in rep.violations if vi.rule_id == "R03"]
        assert any("Trùng lặp photo_id" in vi.message for vi in violations)

    def test_r03_different_namespaces_same_string_not_duplicate(self, dummy_image_dir):
        """
        Chứng minh: Hai trường định danh khác loại (photo_id và image_id) có cùng chuỗi '12345'
        ở 2 record khác nhau KHÔNG bị coi là trùng lặp sai lệch vì thuộc namespace khác nhau.
        """
        v = DatasetValidator()
        rec1 = make_valid_annotation("ann_01", img_id="12345")
        manifest = {
            "records": [
                {
                    "image_id": "12345",
                    "local_filename": dummy_image_dir["img1_name"],
                    "sha256": dummy_image_dir["img1_hash"],
                },
                {
                    "photo_id": 12345,
                    "local_filename": "another_file.jpg",
                    "sha256": "another_hash",
                },
            ]
        }
        meta = {"version": "V3", "class_id": "man", "annotations": [rec1]}
        rep = v.validate(meta, manifest=manifest, images_dir=dummy_image_dir["dir"])
        r03 = rep.rule_summaries["R03"]
        dataset_violations = [vi for vi in rep.violations if vi.rule_id == "R03" and vi.scope == RuleScope.DATASET]
        assert len(dataset_violations) == 0
        assert r03.pass_count == 1

    def test_r03_duplicate_annotation_image_id(self, dummy_image_dir):
        """Phát hiện 2 bản ghi annotation cùng tham chiếu 1 image_id: Cả 2 đều FAIL, không thể PASS độc lập."""
        v = DatasetValidator()
        rec1 = make_valid_annotation("ann_01", img_id="shared_img_id")
        rec2 = make_valid_annotation("ann_02", img_id="shared_img_id")
        manifest = {
            "records": [
                {
                    "image_id": "shared_img_id",
                    "local_filename": dummy_image_dir["img1_name"],
                    "sha256": dummy_image_dir["img1_hash"],
                }
            ]
        }
        meta = {"version": "V3", "class_id": "man", "annotations": [rec1, rec2]}
        rep = v.validate(meta, manifest=manifest, images_dir=dummy_image_dir["dir"])
        r03 = rep.rule_summaries["R03"]
        assert r03.fail_count == 2
        assert r03.pass_count == 0
        violations = [vi for vi in rep.violations if vi.rule_id == "R03"]
        assert all("Trùng lặp image_id 'shared_img_id' trong annotations" in vi.message for vi in violations)
        assert any("ann_01" in vi.details.get("duplicate_records", []) for vi in violations)
        assert any("ann_02" in vi.details.get("duplicate_records", []) for vi in violations)

    def test_r03_missing_manifest_lookup(self, dummy_image_dir):
        """Khi manifest được cung cấp nhưng image_id không tồn tại trong manifest -> R03 FAIL."""
        v = DatasetValidator()
        rec = make_valid_annotation(img_id="non_existent_img_id")
        manifest = {
            "records": [
                {
                    "image_id": "other_img_id",
                    "local_filename": dummy_image_dir["img1_name"],
                    "sha256": dummy_image_dir["img1_hash"],
                }
            ]
        }
        meta = {"version": "V3", "class_id": "man", "annotations": [rec]}
        rep = v.validate(meta, manifest=manifest, images_dir=dummy_image_dir["dir"])
        r03 = rep.rule_summaries["R03"]
        assert r03.fail_count == 1
        violations = [vi for vi in rep.violations if vi.rule_id == "R03"]
        assert any("không tìm thấy trong manifest nguồn" in vi.message for vi in violations)


# =============================================================================
# 4. TEST RULE R04: BBOX COORDINATE INEQUALITY
# =============================================================================

class TestRuleR04BBoxCoordinateInequality:
    def test_r04_valid_coords(self):
        v = DatasetValidator()
        rec = make_valid_annotation(bbox=[0.1, 0.2, 0.8, 0.9])
        meta = {"version": "V3", "class_id": "man", "annotations": [rec]}
        rep = v.validate(meta)
        r04 = rep.rule_summaries["R04"]
        assert r04.pass_count == 1

    def test_r04_inverted_x_coords(self):
        v = DatasetValidator()
        rec = make_valid_annotation(bbox=[0.8, 0.2, 0.1, 0.9])  # x1 > x2
        meta = {"version": "V3", "class_id": "man", "annotations": [rec]}
        rep = v.validate(meta)
        r04 = rep.rule_summaries["R04"]
        assert r04.fail_count == 1
        violations = [v for v in rep.violations if v.rule_id == "R04"]
        assert any("bất đẳng thức hình học" in v.message for v in violations)

    def test_r04_inverted_y_coords(self):
        """BBox có ymin > ymax phải bị bắt lỗi bất đẳng thức hình học."""
        v = DatasetValidator()
        rec = make_valid_annotation(bbox=[0.1, 0.8, 0.5, 0.2])  # ymin=0.8 > ymax=0.2
        meta = {"version": "V3", "class_id": "man", "annotations": [rec]}
        rep = v.validate(meta)
        r04 = rep.rule_summaries["R04"]
        assert r04.fail_count == 1
        violations = [v for v in rep.violations if v.rule_id == "R04"]
        assert any("bất đẳng thức hình học" in v.message for v in violations)

    def test_r04_out_of_bounds_coords(self):
        v = DatasetValidator()
        rec = make_valid_annotation(bbox=[-0.1, 0.2, 1.2, 0.9])  # ngoài [0, 1]
        meta = {"version": "V3", "class_id": "man", "annotations": [rec]}
        rep = v.validate(meta)
        r04 = rep.rule_summaries["R04"]
        assert r04.fail_count == 1

    def test_r04_none_bbox_returns_na(self):
        v = DatasetValidator()
        rec = make_valid_annotation(
            geom_type="NONE",
            coord_sys="NONE",
            bbox=None,
            pixel_bbox=None,
            ann_status="MANUAL_BBOX_REQUIRED",
            review_status="NEEDS_CORRECTION",
            proc_status="RAW",
        )
        meta = {"version": "V3", "class_id": "man", "annotations": [rec]}
        rep = v.validate(meta)
        r04 = rep.rule_summaries["R04"]
        assert r04.na_count == 1
        assert r04.fail_count == 0


# =============================================================================
# 5. TEST RULE R05: NON-DEGENERATE BBOX DIMENSION
# =============================================================================

class TestRuleR05NonDegenerateBBoxDimension:
    def test_r05_valid_dimension_ge_16px(self):
        v = DatasetValidator()
        rec = make_valid_annotation(
            pixel_bbox=[20, 20, 60, 60],
            box_dims={"width": 40, "height": 40, "area_pixels": 1600},
        )
        meta = {"version": "V3", "class_id": "man", "annotations": [rec]}
        rep = v.validate(meta)
        r05 = rep.rule_summaries["R05"]
        assert r05.pass_count == 1

    def test_r05_degenerate_dimension_lt_16px(self):
        v = DatasetValidator()
        rec = make_valid_annotation(
            pixel_bbox=[10, 10, 20, 50],  # width = 10 < 16
            box_dims={"width": 10, "height": 40, "area_pixels": 400},
        )
        meta = {"version": "V3", "class_id": "man", "annotations": [rec]}
        rep = v.validate(meta)
        r05 = rep.rule_summaries["R05"]
        assert r05.fail_count == 1
        violations = [v for v in rep.violations if v.rule_id == "R05"]
        assert any("suy biến" in v.message for v in violations)

    def test_r05_none_bbox_returns_na(self):
        v = DatasetValidator()
        rec = make_valid_annotation(
            geom_type="NONE",
            coord_sys="NONE",
            bbox=None,
            pixel_bbox=None,
            box_dims={"width": 0, "height": 0, "area_pixels": 0},
            ann_status="MANUAL_BBOX_REQUIRED",
            review_status="NEEDS_CORRECTION",
            proc_status="RAW",
        )
        meta = {"version": "V3", "class_id": "man", "annotations": [rec]}
        rep = v.validate(meta)
        r05 = rep.rule_summaries["R05"]
        assert r05.na_count == 1


# =============================================================================
# 6. TEST RULE R06: GEOMETRY SEMANTIC CONSISTENCY
# =============================================================================

class TestRuleR06GeometrySemanticConsistency:
    def test_r06_valid_bbox_and_coords(self):
        v = DatasetValidator()
        rec = make_valid_annotation(geom_type="BBOX_INSTANCE", coord_sys="NORMALIZED_XYXY", bbox=[0.1, 0.1, 0.5, 0.5])
        meta = {"version": "V3", "class_id": "man", "annotations": [rec]}
        rep = v.validate(meta)
        r06 = rep.rule_summaries["R06"]
        assert r06.pass_count == 1

    def test_r06_valid_none_geometry_and_null_coords(self):
        v = DatasetValidator()
        rec = make_valid_annotation(
            geom_type="NONE",
            coord_sys="NONE",
            bbox=None,
            pixel_bbox=None,
            ann_status="MANUAL_BBOX_REQUIRED",
            review_status="NEEDS_CORRECTION",
            proc_status="RAW",
        )
        meta = {"version": "V3", "class_id": "man", "annotations": [rec]}
        rep = v.validate(meta)
        r06 = rep.rule_summaries["R06"]
        assert r06.pass_count == 1

    def test_r06_conflict_none_geometry_with_coords_fails(self):
        v = DatasetValidator()
        rec = make_valid_annotation(
            geom_type="NONE",
            coord_sys="NORMALIZED_XYXY",
            bbox=[0.1, 0.1, 0.5, 0.5],
            pixel_bbox=[10, 10, 50, 50],
        )
        meta = {"version": "V3", "class_id": "man", "annotations": [rec]}
        rep = v.validate(meta)
        r06 = rep.rule_summaries["R06"]
        assert r06.fail_count == 1

    def test_r06_conflict_bbox_geometry_with_null_coords_fails(self):
        v = DatasetValidator()
        rec = make_valid_annotation(
            geom_type="BBOX_INSTANCE",
            coord_sys="NORMALIZED_XYXY",
            bbox=None,
            pixel_bbox=None,
        )
        meta = {"version": "V3", "class_id": "man", "annotations": [rec]}
        rep = v.validate(meta)
        r06 = rep.rule_summaries["R06"]
        assert r06.fail_count == 1


# =============================================================================
# 7. TEST RULE R07: PIXEL BBOX BOUNDARY
# =============================================================================

class TestRuleR07PixelBBoxBoundary:
    def test_r07_valid_pixel_bbox_within_image(self, dummy_image_dir):
        v = DatasetValidator()
        rec = make_valid_annotation(
            img_id="img_p1",
            pixel_bbox=[10, 10, 150, 150],  # Trong ảnh 200x200
        )
        manifest = {
            "records": [
                {
                    "image_id": "img_p1",
                    "local_filename": dummy_image_dir["img1_name"],
                    "sha256": dummy_image_dir["img1_hash"],
                }
            ]
        }
        meta = {"version": "V3", "class_id": "man", "annotations": [rec]}
        rep = v.validate(meta, manifest=manifest, images_dir=dummy_image_dir["dir"])
        r07 = rep.rule_summaries["R07"]
        assert r07.pass_count == 1

    def test_r07_pixel_bbox_exceeds_image_width(self, dummy_image_dir):
        v = DatasetValidator()
        rec = make_valid_annotation(
            img_id="img_p2",
            pixel_bbox=[10, 10, 250, 150],  # x2=250 > image width 200
        )
        manifest = {
            "records": [
                {
                    "image_id": "img_p2",
                    "local_filename": dummy_image_dir["img1_name"],
                    "sha256": dummy_image_dir["img1_hash"],
                }
            ]
        }
        meta = {"version": "V3", "class_id": "man", "annotations": [rec]}
        rep = v.validate(meta, manifest=manifest, images_dir=dummy_image_dir["dir"])
        r07 = rep.rule_summaries["R07"]
        assert r07.fail_count == 1
        violations = [v for v in rep.violations if v.rule_id == "R07"]
        assert any("tràn ra ngoài" in v.message for v in violations)

    def test_r07_negative_pixel_coords(self, dummy_image_dir):
        """pixel_bbox có tọa độ âm (px_min < 0) phải bị báo lỗi vi phạm biên ảnh."""
        v = DatasetValidator()
        rec = make_valid_annotation(
            img_id="img_neg",
            pixel_bbox=[-10, 10, 100, 100],  # px_min < 0
        )
        manifest = {
            "records": [
                {
                    "image_id": "img_neg",
                    "local_filename": dummy_image_dir["img1_name"],
                    "sha256": dummy_image_dir["img1_hash"],
                }
            ]
        }
        meta = {"version": "V3", "class_id": "man", "annotations": [rec]}
        rep = v.validate(meta, manifest=manifest, images_dir=dummy_image_dir["dir"])
        r07 = rep.rule_summaries["R07"]
        assert r07.fail_count == 1
        violations = [v for v in rep.violations if v.rule_id == "R07"]
        assert any("tràn ra ngoài" in v.message for v in violations)


# =============================================================================
# 8. TEST RULE R08: PHYSICAL CROP PROVENANCE & VERIFICATION
# =============================================================================

class TestRuleR08CropProvenance:
    def test_r08_valid_crop_and_size(self, dummy_crops_dir):
        v = DatasetValidator()
        rec = make_valid_annotation(
            crop_provenance={
                "crop_filename": dummy_crops_dir["crop1_name"],
                "source_image_filename": "source.jpg",
            },
            box_dims={"width": 50, "height": 50, "area_pixels": 2500},
        )
        meta = {"version": "V3", "class_id": "man", "annotations": [rec]}
        rep = v.validate(meta, crops_dir=dummy_crops_dir["dir"])
        r08 = rep.rule_summaries["R08"]
        assert r08.pass_count == 1

    def test_r08_missing_crop_file(self, dummy_crops_dir):
        v = DatasetValidator()
        rec = make_valid_annotation(
            crop_provenance={
                "crop_filename": "non_existent_crop.jpg",
                "source_image_filename": "source.jpg",
            },
            box_dims={"width": 50, "height": 50, "area_pixels": 2500},
        )
        meta = {"version": "V3", "class_id": "man", "annotations": [rec]}
        rep = v.validate(meta, crops_dir=dummy_crops_dir["dir"])
        r08 = rep.rule_summaries["R08"]
        assert r08.fail_count == 1
        violations = [v for v in rep.violations if v.rule_id == "R08"]
        assert any("không tồn tại" in v.message for v in violations)

    def test_r08_crop_dimension_mismatch(self, dummy_crops_dir):
        v = DatasetValidator()
        rec = make_valid_annotation(
            crop_provenance={
                "crop_filename": dummy_crops_dir["crop1_name"],
                "source_image_filename": "source.jpg",
            },
            box_dims={"width": 100, "height": 100, "area_pixels": 10000},  # Khác ảnh thật 50x50
        )
        meta = {"version": "V3", "class_id": "man", "annotations": [rec]}
        rep = v.validate(meta, crops_dir=dummy_crops_dir["dir"])
        r08 = rep.rule_summaries["R08"]
        assert r08.fail_count == 1
        violations = [v for v in rep.violations if v.rule_id == "R08"]
        assert any("không khớp" in v.message for v in violations)

    def test_r08_none_crop_provenance_returns_na(self):
        """Bản ghi ảnh gốc không crop (crop_provenance=None) phải trả về N/A, không tính vào FAIL hay PASS."""
        v = DatasetValidator()
        rec = make_valid_annotation(crop_provenance=None)
        meta = {"version": "V3", "class_id": "man", "annotations": [rec]}
        rep = v.validate(meta)
        r08 = rep.rule_summaries["R08"]
        assert r08.na_count == 1
        assert r08.fail_count == 0
        assert r08.pass_count == 0


# =============================================================================
# 9. TEST RULE R09: WORKFLOW APPROVAL CONSISTENCY
# =============================================================================

class TestRuleR09ApprovalWorkflow:
    def test_r09_approved_with_annotated_passes(self):
        v = DatasetValidator()
        rec = make_valid_annotation(review_status="APPROVED", ann_status="ANNOTATED")
        meta = {"version": "V3", "class_id": "man", "annotations": [rec]}
        rep = v.validate(meta)
        r09 = rep.rule_summaries["R09"]
        assert r09.pass_count == 1

    def test_r09_approved_with_manual_bbox_required_fails(self):
        v = DatasetValidator()
        rec = make_valid_annotation(review_status="APPROVED", ann_status="MANUAL_BBOX_REQUIRED")
        meta = {"version": "V3", "class_id": "man", "annotations": [rec]}
        rep = v.validate(meta)
        r09 = rep.rule_summaries["R09"]
        assert r09.fail_count == 1
        violations = [v for v in rep.violations if v.rule_id == "R09"]
        assert any("Vi phạm workflow" in v.message for v in violations)

    def test_r09_needs_correction_with_manual_bbox_passes(self):
        v = DatasetValidator()
        rec = make_valid_annotation(
            review_status="NEEDS_CORRECTION",
            ann_status="MANUAL_BBOX_REQUIRED",
            geom_type="NONE",
            coord_sys="NONE",
            bbox=None,
            pixel_bbox=None,
            proc_status="RAW",
        )
        meta = {"version": "V3", "class_id": "man", "annotations": [rec]}
        rep = v.validate(meta)
        r09 = rep.rule_summaries["R09"]
        assert r09.pass_count == 1


# =============================================================================
# 10. TEST RULE R10: DATA PRESERVATION
# =============================================================================

class TestRuleR10DataPreservation:
    def test_r10_needs_correction_raw_file_preserved(self, dummy_image_dir):
        v = DatasetValidator()
        rec = make_valid_annotation(
            img_id="img_nc_1",
            review_status="NEEDS_CORRECTION",
            ann_status="MANUAL_BBOX_REQUIRED",
            proc_status="RAW",
            geom_type="NONE",
            coord_sys="NONE",
            bbox=None,
            pixel_bbox=None,
        )
        manifest = {
            "records": [
                {
                    "image_id": "img_nc_1",
                    "local_filename": dummy_image_dir["img1_name"],
                    "sha256": dummy_image_dir["img1_hash"],
                }
            ]
        }
        meta = {"version": "V3", "class_id": "man", "annotations": [rec]}
        rep = v.validate(meta, manifest=manifest, images_dir=dummy_image_dir["dir"])
        r10 = rep.rule_summaries["R10"]
        assert r10.pass_count == 1

    def test_r10_needs_correction_invalid_processing_status(self):
        v = DatasetValidator()
        rec = make_valid_annotation(
            review_status="NEEDS_CORRECTION",
            ann_status="MANUAL_BBOX_REQUIRED",
            proc_status="CROPPED",  # Lỗi: Cần sửa nhưng lại ghi CROPPED
            geom_type="NONE",
            coord_sys="NONE",
            bbox=None,
            pixel_bbox=None,
        )
        meta = {"version": "V3", "class_id": "man", "annotations": [rec]}
        rep = v.validate(meta)
        r10 = rep.rule_summaries["R10"]
        assert r10.fail_count == 1
        violations = [v for v in rep.violations if v.rule_id == "R10"]
        assert any("yêu cầu RAW hoặc ARCHIVED" in v.message for v in violations)

    def test_r10_approved_record_returns_na(self):
        v = DatasetValidator()
        rec = make_valid_annotation(review_status="APPROVED", ann_status="ANNOTATED")
        meta = {"version": "V3", "class_id": "man", "annotations": [rec]}
        rep = v.validate(meta)
        r10 = rep.rule_summaries["R10"]
        assert r10.na_count == 1

    def test_r10_rejected_record_preserved_passes(self, dummy_image_dir):
        """Ảnh bị từ chối (REJECTED) ở trạng thái ARCHIVED và còn trên đĩa được xác nhận bảo tồn (PASS)."""
        v = DatasetValidator()
        rec = make_valid_annotation(
            img_id="img_rej_1",
            review_status="REJECTED",
            ann_status="REJECTED",
            proc_status="ARCHIVED",
            geom_type="NONE",
            coord_sys="NONE",
            bbox=None,
            pixel_bbox=None,
        )
        manifest = {
            "records": [
                {
                    "image_id": "img_rej_1",
                    "local_filename": dummy_image_dir["img1_name"],
                    "sha256": dummy_image_dir["img1_hash"],
                }
            ]
        }
        meta = {"version": "V3", "class_id": "man", "annotations": [rec]}
        rep = v.validate(meta, manifest=manifest, images_dir=dummy_image_dir["dir"])
        r10 = rep.rule_summaries["R10"]
        assert r10.pass_count == 1
        assert r10.fail_count == 0

    def test_r10_missing_original_image_file_fails_critical(self, dummy_image_dir):
        """Ảnh bị từ chối / cần sửa đổi nhưng file gốc bị mất trên đĩa phải FAIL với mức độ CRITICAL."""
        v = DatasetValidator()
        rec = make_valid_annotation(
            img_id="img_rej_missing",
            review_status="REJECTED",
            ann_status="REJECTED",
            proc_status="ARCHIVED",
            geom_type="NONE",
            coord_sys="NONE",
            bbox=None,
            pixel_bbox=None,
        )
        manifest = {
            "records": [
                {
                    "image_id": "img_rej_missing",
                    "local_filename": "non_existent_file.jpg",
                    "sha256": "abcdef123",
                }
            ]
        }
        meta = {"version": "V3", "class_id": "man", "annotations": [rec]}
        rep = v.validate(meta, manifest=manifest, images_dir=dummy_image_dir["dir"])
        r10 = rep.rule_summaries["R10"]
        assert r10.fail_count == 1
        violations = [vi for vi in rep.violations if vi.rule_id == "R10"]
        assert any(vi.severity == RuleSeverity.CRITICAL for vi in violations)
        assert any("Tệp ảnh gốc bị thiếu trên đĩa" in vi.message for vi in violations)


# =============================================================================
# 11. TEST RULE R11: ELIGIBILITY & LICENSE GOVERNANCE GATE
# =============================================================================

class TestRuleR11EligibilityAndLicenseGate:
    def test_r11_cc_by_verified_uploader_passes_with_verified_rights(self):
        v = DatasetValidator()
        rec = make_valid_annotation(
            license_str="CC BY 4.0",
            uploader_rights_status="VERIFIED_AUTHOR",
            dataset_eligibility="ELIGIBLE",
        )
        meta = {"version": "V3", "class_id": "man", "annotations": [rec]}
        rep = v.validate(meta)
        r11 = rep.rule_summaries["R11"]
        assert r11.pass_count == 1
        assert r11.fail_count == 0
        r11_res = [res for res in rep.results if res.rule_id == "R11"][0]
        assert r11_res.details["rights_verified"] is True

    def test_r11_disputed_uploader_fails(self):
        v = DatasetValidator()
        rec = make_valid_annotation(
            license_str="CC0",
            uploader_rights_status="DISPUTED",
        )
        meta = {"version": "V3", "class_id": "man", "annotations": [rec]}
        rep = v.validate(meta)
        r11 = rep.rule_summaries["R11"]
        assert r11.fail_count == 1
        violations = [v for v in rep.violations if v.rule_id == "R11"]
        assert any("DISPUTED" in v.message for v in violations)

    def test_r11_cc_by_nc_with_commercial_eligible_fails(self):
        v = DatasetValidator()
        rec = make_valid_annotation(
            license_str="CC BY-NC 4.0",
            dataset_eligibility="ELIGIBLE",
        )
        meta = {"version": "V3", "class_id": "man", "annotations": [rec]}
        rep = v.validate(meta)
        r11 = rep.rule_summaries["R11"]
        assert r11.fail_count == 1
        violations = [v for v in rep.violations if v.rule_id == "R11"]
        assert any("cấm sử dụng thương mại" in v.message for v in violations)

    def test_r11_cc_by_nd_with_bbox_crop_fails(self):
        v = DatasetValidator()
        rec = make_valid_annotation(
            license_str="CC BY-ND 4.0",
            geom_type="BBOX_INSTANCE",
        )
        meta = {"version": "V3", "class_id": "man", "annotations": [rec]}
        rep = v.validate(meta)
        r11 = rep.rule_summaries["R11"]
        assert r11.fail_count == 1
        violations = [v for v in rep.violations if v.rule_id == "R11"]
        assert any("cấm tạo sản phẩm phái sinh (ND)" in v.message for v in violations)

    def test_r11_unverified_uploader_pending_review_passes_with_reservation(self):
        """
        Chứng minh: R11 PASS tính toàn vẹn metadata nhưng bảo lưu quyền:
        rights_verified=False, không cấp quyền huấn luyện hay thương mại.
        """
        v = DatasetValidator()
        rec = make_valid_annotation(
            license_str="CC BY 4.0",
            uploader_rights_status="UNVERIFIED",
            dataset_eligibility="PENDING_REVIEW",
        )
        meta = {"version": "V3", "class_id": "man", "annotations": [rec]}
        rep = v.validate(meta)
        r11 = rep.rule_summaries["R11"]
        assert r11.pass_count == 1
        assert r11.fail_count == 0
        last_res = [res for res in rep.results if res.rule_id == "R11"][0]
        assert last_res.details["rights_verified"] is False
        assert last_res.details["metadata_valid"] is True
        assert "Bảo lưu quyền" in last_res.message

    def test_r11_unknown_uploader_with_commercial_eligible_fails(self):
        """Uploader UNKNOWN khi gắn nhãn ELIGIBLE / COMMERCIAL_ELIGIBLE phải FAIL."""
        v = DatasetValidator()
        rec = make_valid_annotation(
            license_str="CC BY 4.0",
            uploader_rights_status="UNKNOWN",
            dataset_eligibility="ELIGIBLE",
        )
        meta = {"version": "V3", "class_id": "man", "annotations": [rec]}
        rep = v.validate(meta)
        r11 = rep.rule_summaries["R11"]
        assert r11.fail_count == 1
        violations = [v for v in rep.violations if v.rule_id == "R11"]
        assert any("chưa được xác minh danh tính" in v.message for v in violations)

    def test_r11_unknown_uploader_with_pending_review_passes_with_reservation(self):
        """Uploader UNKNOWN với PENDING_REVIEW PASS tính toàn vẹn metadata nhưng bảo lưu quyền (rights_verified=False)."""
        v = DatasetValidator()
        rec = make_valid_annotation(
            license_str="CC BY 4.0",
            uploader_rights_status="UNKNOWN",
            dataset_eligibility="PENDING_REVIEW",
        )
        meta = {"version": "V3", "class_id": "man", "annotations": [rec]}
        rep = v.validate(meta)
        r11 = rep.rule_summaries["R11"]
        assert r11.pass_count == 1
        assert r11.fail_count == 0
        res = [r for r in rep.results if r.rule_id == "R11"][0]
        assert res.details["rights_verified"] is False
        assert "Bảo lưu quyền" in res.message


# =============================================================================
# 12. TEST RULE R12: SPLIT ISOLATION & LEAKAGE PREVENTION
# =============================================================================

class TestRuleR12SplitIsolation:
    def test_r12_unassigned_split_returns_na(self):
        v = DatasetValidator()
        meta = {"version": "V3", "class_id": "man", "dataset_split": None, "annotations": []}
        rep = v.validate(meta)
        r12 = rep.rule_summaries["R12"]
        assert r12.na_count == 1
        assert r12.pass_count == 0

    def test_r12_clean_splits_passes(self):
        v = DatasetValidator()
        manifest = {
            "records": [
                {"split_group_id": "grp_01", "dataset_split": "TRAIN"},
                {"split_group_id": "grp_02", "dataset_split": "VAL"},
            ]
        }
        meta = {"version": "V3", "class_id": "man", "dataset_split": "TRAIN", "annotations": []}
        rep = v.validate(meta, manifest=manifest)
        r12 = rep.rule_summaries["R12"]
        assert r12.pass_count == 1

    def test_r12_split_group_leakage_across_splits_fails(self):
        v = DatasetValidator()
        manifest = {
            "records": [
                {"split_group_id": "grp_same_tree", "dataset_split": "TRAIN"},
                {"split_group_id": "grp_same_tree", "dataset_split": "VAL"},  # Cùng nhóm ở 2 split -> Rò rỉ!
            ]
        }
        meta = {"version": "V3", "class_id": "man", "dataset_split": "TRAIN", "annotations": []}
        rep = v.validate(meta, manifest=manifest)
        r12 = rep.rule_summaries["R12"]
        assert r12.fail_count == 1
        violations = [v for v in rep.violations if v.rule_id == "R12"]
        assert any("Phát hiện rò rỉ dữ liệu" in v.message for v in violations)


# =============================================================================
# 13. TEST TRAINING GATE SECURITY
# =============================================================================

class TestTrainingGate:
    def test_training_gate_blocks_when_dataset_split_none(self):
        v = DatasetValidator()
        rec = make_valid_annotation(review_status="APPROVED", uploader_rights_status="VERIFIED_AUTHOR")
        meta = {"version": "V3", "class_id": "man", "dataset_split": None, "annotations": [rec]}
        rep = v.validate(meta)
        assert rep.structural_valid is True
        assert rep.training_blocked is True
        assert rep.training_ready is False
        assert any("dataset_split=null" in r for r in rep.training_block_reasons)

    def test_training_gate_blocks_when_records_unapproved(self):
        v = DatasetValidator()
        rec = make_valid_annotation(
            review_status="NEEDS_CORRECTION",
            ann_status="MANUAL_BBOX_REQUIRED",
            geom_type="NONE",
            coord_sys="NONE",
            bbox=None,
            pixel_bbox=None,
            proc_status="RAW",
            uploader_rights_status="VERIFIED_AUTHOR",
        )
        meta = {"version": "V3", "class_id": "man", "dataset_split": "TRAIN", "annotations": [rec]}
        rep = v.validate(meta)
        assert rep.structural_valid is True
        assert rep.training_blocked is True
        assert rep.training_ready is False
        assert any("chưa được phê duyệt hoàn tất" in r for r in rep.training_block_reasons)

    def test_training_gate_blocks_when_uploader_unverified(self):
        v = DatasetValidator()
        rec = make_valid_annotation(
            review_status="APPROVED",
            ann_status="ANNOTATED",
            uploader_rights_status="UNVERIFIED",
            dataset_eligibility="PENDING_REVIEW",
        )
        meta = {"version": "V3", "class_id": "man", "dataset_split": "TRAIN", "annotations": [rec]}
        rep = v.validate(meta)
        assert rep.structural_valid is True
        assert rep.training_blocked is True
        assert rep.training_ready is False
        assert any("UNVERIFIED/UNKNOWN/DISPUTED" in r for r in rep.training_block_reasons)

    def test_training_gate_blocks_when_validation_errors_exist(self):
        v = DatasetValidator()
        rec = make_valid_annotation(proc_status="INVALID_STATUS")
        meta = {"version": "V3", "class_id": "man", "dataset_split": "TRAIN", "annotations": [rec]}
        rep = v.validate(meta)
        assert rep.structural_valid is False
        assert rep.training_blocked is True
        assert rep.training_ready is False

    def test_training_gate_passes_when_all_conditions_met(self):
        v = DatasetValidator()
        rec = make_valid_annotation(
            review_status="APPROVED",
            ann_status="ANNOTATED",
            uploader_rights_status="VERIFIED_AUTHOR",
            dataset_eligibility="ELIGIBLE",
        )
        meta = {"version": "V3", "class_id": "man", "dataset_split": "TRAIN", "annotations": [rec]}
        rep = v.validate(meta)
        assert rep.structural_valid is True
        assert rep.training_blocked is False
        assert rep.training_ready is True
        assert len(rep.training_block_reasons) == 0

    def test_training_gate_blocks_when_license_unsuitable(self):
        """Training Gate chặn huấn luyện khi license không phù hợp (NC, ND, ALL RIGHTS RESERVED, UNKNOWN)."""
        v = DatasetValidator()
        rec = make_valid_annotation(
            review_status="APPROVED",
            ann_status="ANNOTATED",
            uploader_rights_status="VERIFIED_AUTHOR",
            dataset_eligibility="PENDING_REVIEW",
            license_str="ALL_RIGHTS_RESERVED",
        )
        meta = {"version": "V3", "class_id": "man", "dataset_split": "TRAIN", "annotations": [rec]}
        rep = v.validate(meta)
        assert rep.training_blocked is True
        assert rep.training_ready is False
        assert any("giấy phép không phù hợp cho huấn luyện/phát hành" in r for r in rep.training_block_reasons)

    def test_training_gate_blocks_when_uploader_unknown(self):
        """Training Gate chặn huấn luyện khi uploader_rights_status là UNKNOWN."""
        v = DatasetValidator()
        rec = make_valid_annotation(
            review_status="APPROVED",
            ann_status="ANNOTATED",
            uploader_rights_status="UNKNOWN",
            dataset_eligibility="PENDING_REVIEW",
            license_str="CC BY 4.0",
        )
        meta = {"version": "V3", "class_id": "man", "dataset_split": "TRAIN", "annotations": [rec]}
        rep = v.validate(meta)
        assert rep.training_blocked is True
        assert rep.training_ready is False
        assert any("UNVERIFIED/UNKNOWN/DISPUTED" in r for r in rep.training_block_reasons)


# =============================================================================
# 14. TEST MATH INVARIANTS & REPORT SEMANTICS
# =============================================================================

class TestMathInvariantsAndReportSemantics:
    def test_math_invariants_pass_fail_na_sum(self):
        v = DatasetValidator()
        rec1 = make_valid_annotation("ann_1")
        rec2 = make_valid_annotation(
            "ann_2",
            geom_type="NONE",
            coord_sys="NONE",
            bbox=None,
            pixel_bbox=None,
            ann_status="MANUAL_BBOX_REQUIRED",
            review_status="NEEDS_CORRECTION",
            proc_status="RAW",
        )
        meta = {"version": "V3", "class_id": "man", "annotations": [rec1, rec2]}
        rep = v.validate(meta)

        # Định lý bảo toàn: total_checks = pass_count + fail_count + na_count
        assert rep.total_checks == (rep.pass_count + rep.fail_count + rep.na_count)
        assert rep.active_checks == (rep.pass_count + rep.fail_count)

        # Kiểm tra từng rule cũng phải tuân thủ
        for rid, summary in rep.rule_summaries.items():
            assert summary.total_checks == (summary.pass_count + summary.fail_count + summary.na_count)
            assert summary.active_checks == (summary.pass_count + summary.fail_count)

    def test_structural_valid_vs_training_ready_distinction(self):
        """
        Chứng minh cốt lõi CP2: Một dataset có thể STRUCTURAL_VALID nhưng
        hoàn toàn KHÔNG ĐƯỢC PHÉP huấn luyện (TRAINING_BLOCKED / NOT_READY).
        """
        v = DatasetValidator()
        # Pilot data scenario: Hợp lệ cấu trúc nhưng chưa chia split, chưa duyệt hết, uploader unverified
        rec = make_valid_annotation(
            review_status="NEEDS_CORRECTION",
            ann_status="MANUAL_BBOX_REQUIRED",
            geom_type="NONE",
            coord_sys="NONE",
            bbox=None,
            pixel_bbox=None,
            proc_status="RAW",
            uploader_rights_status="UNVERIFIED",
            dataset_eligibility="PENDING_REVIEW",
        )
        meta = {"version": "V3", "class_id": "man", "dataset_split": None, "annotations": [rec]}
        rep = v.validate(meta)

        assert rep.structural_valid is True
        assert rep.is_valid is True
        assert rep.training_blocked is True
        assert rep.training_ready is False

        # Markdown output phải thể hiện rõ 2 trạng thái độc lập
        md = rep.to_markdown_summary()
        assert "STRUCTURAL_VALID" in md
        assert "TRAINING_BLOCKED / NOT_READY" in md
