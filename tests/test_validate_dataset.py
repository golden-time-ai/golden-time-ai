"""
Unit tests cho Dataset Validation CLI (`scripts/validate_dataset.py`).
Golden Time AI — Model V2 Dataset Governance.
"""

import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict
import pytest
from PIL import Image

# Đảm bảo đường dẫn import cho scripts và app
CURRENT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = CURRENT_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.services.dataset_validator import (
    DatasetValidator,
    DatasetValidatorConfig,
    ValidationReport,
    ValidationStatus,
)
from scripts.validate_dataset import (
    EXIT_SUCCESS,
    EXIT_VALIDATION_FAILED,
    EXIT_TRAINING_BLOCKED,
    EXIT_INPUT_ERROR,
    EXIT_INTERNAL_ERROR,
    run_cli,
    validate_inputs,
    export_reports,
)


# =============================================================================
# FIXTURES DỮ LIỆU CÁCH LY
# =============================================================================

@pytest.fixture
def isolated_dataset_fixture(tmp_path):
    """
    Tạo bộ dữ liệu giả lập hoàn chỉnh, hợp lệ cả cấu trúc lẫn Training Gate.
    Toàn bộ file nằm trong tmp_path, không tác động đến pilot data thật.
    """
    data_dir = tmp_path / "data"
    data_dir.mkdir()

    img_dir = data_dir / "images"
    img_dir.mkdir()
    crops_dir = data_dir / "crops"
    crops_dir.mkdir()

    # 1. Tạo 1 ảnh gốc 200x200
    img_name = "sample_fruit_01.jpg"
    img_path = img_dir / img_name
    img = Image.new("RGB", (200, 200), color=(200, 100, 50))
    img.save(img_path, format="JPEG")

    with open(img_path, "rb") as f:
        img_sha256 = hashlib.sha256(f.read()).hexdigest()

    # 2. Tạo 1 crop 100x100
    crop_name = "crop_sample_01_100x100.jpg"
    crop_path = crops_dir / crop_name
    crop_img = Image.new("RGB", (100, 100), color=(100, 200, 50))
    crop_img.save(crop_path, format="JPEG")

    # 3. Tạo manifest
    manifest_path = data_dir / "manifest.json"
    manifest_data = {
        "version": "Manifest_V2",
        "records": [
            {
                "image_id": "img_001",
                "local_filename": img_name,
                "sha256": img_sha256,
                "width": 200,
                "height": 200,
                "license": "CC BY 4.0",
                "uploader_rights_status": "VERIFIED_AUTHOR",
                "dataset_split": "TRAIN",
            }
        ]
    }
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest_data, f, indent=2)

    # 4. Tạo metadata annotation
    metadata_path = data_dir / "annotations.json"
    metadata_data = {
        "version": "AnnotationMetadata_V3",
        "class_id": "man",
        "dataset_split": "TRAIN",
        "annotations": [
            {
                "annotation_id": "ann_001",
                "image_id": "img_001",
                "image_processing_status": "CROPPED",
                "annotation_status": "ANNOTATED",
                "review_status": "APPROVED",
                "geometry_type": "BBOX_INSTANCE",
                "coordinate_system": "NORMALIZED_XYXY",
                "bbox": [0.1, 0.1, 0.6, 0.6],
                "pixel_bbox": [20, 20, 120, 120],
                "box_dimensions_px": {"width": 100, "height": 100, "area_pixels": 10000},
                "crop_provenance": {
                    "crop_filename": crop_name,
                    "source_image_filename": img_name,
                },
                "attributes": {
                    "occlusion": "none",
                    "truncation": "none",
                    "visibility": "clear",
                },
                "uploader_rights_status": "VERIFIED_AUTHOR",
                "dataset_eligibility": "ELIGIBLE",
                "license": "CC BY 4.0",
            }
        ]
    }
    with open(metadata_path, "w", encoding="utf-8") as f:
        json.dump(metadata_data, f, indent=2)

    return {
        "data_dir": str(data_dir),
        "metadata_path": str(metadata_path),
        "manifest_path": str(manifest_path),
        "images_dir": str(img_dir),
        "crops_dir": str(crops_dir),
        "img_path": str(img_path),
        "crop_path": str(crop_path),
    }


# =============================================================================
# TEST CASES CHO CLI RUNNER
# =============================================================================

class TestDatasetValidatorCLI:

    def test_01_cli_displays_help(self, capsys):
        """1. CLI hiển thị trợ giúp khi truyền --help."""
        exit_code = run_cli(["--help"])
        assert exit_code == EXIT_SUCCESS
        captured = capsys.readouterr()
        assert "usage: validate_dataset" in captured.out
        assert "Exit codes:" in captured.out
        assert "--metadata" in captured.out

    def test_02_cli_missing_required_arguments(self, capsys):
        """2. Thiếu tham số bắt buộc (--metadata) phải trả về EXIT_INPUT_ERROR."""
        exit_code = run_cli([])
        assert exit_code == EXIT_INPUT_ERROR

    def test_03_metadata_path_not_found(self, tmp_path, capsys):
        """3. Đường dẫn metadata không tồn tại phải báo lỗi rõ ràng và trả EXIT_INPUT_ERROR."""
        fake_path = str(tmp_path / "non_existent_metadata.json")
        exit_code = run_cli(["-m", fake_path])
        assert exit_code == EXIT_INPUT_ERROR
        captured = capsys.readouterr()
        assert "Tệp metadata không tồn tại" in captured.err

    def test_04_manifest_path_not_found(self, isolated_dataset_fixture, tmp_path, capsys):
        """4. Đường dẫn manifest chỉ định nhưng không tồn tại phải trả EXIT_INPUT_ERROR."""
        fake_manifest = str(tmp_path / "non_existent_manifest.json")
        exit_code = run_cli([
            "-m", isolated_dataset_fixture["metadata_path"],
            "--manifest", fake_manifest,
        ])
        assert exit_code == EXIT_INPUT_ERROR
        captured = capsys.readouterr()
        assert "Tệp manifest được chỉ định nhưng không tồn tại" in captured.err

    def test_05_images_directory_not_found(self, isolated_dataset_fixture, tmp_path, capsys):
        """5. Đường dẫn images-dir không tồn tại phải trả EXIT_INPUT_ERROR."""
        fake_images = str(tmp_path / "non_existent_images_dir")
        exit_code = run_cli([
            "-m", isolated_dataset_fixture["metadata_path"],
            "--images-dir", fake_images,
        ])
        assert exit_code == EXIT_INPUT_ERROR
        captured = capsys.readouterr()
        assert "Thư mục images-dir không tồn tại" in captured.err

    def test_05b_crops_directory_not_found(self, isolated_dataset_fixture, tmp_path, capsys):
        """5b. Đường dẫn crops-dir không tồn tại phải trả EXIT_INPUT_ERROR."""
        fake_crops = str(tmp_path / "non_existent_crops_dir")
        exit_code = run_cli([
            "-m", isolated_dataset_fixture["metadata_path"],
            "--crops-dir", fake_crops,
        ])
        assert exit_code == EXIT_INPUT_ERROR
        captured = capsys.readouterr()
        assert "Thư mục crops-dir không tồn tại" in captured.err

    def test_06_validation_success(self, isolated_dataset_fixture, tmp_path, capsys):
        """6. Dữ liệu chuẩn mực hoàn chỉnh -> Validation thành công (EXIT_SUCCESS = 0)."""
        out_dir = str(tmp_path / "reports_success")
        exit_code = run_cli([
            "-m", isolated_dataset_fixture["metadata_path"],
            "--manifest", isolated_dataset_fixture["manifest_path"],
            "--images-dir", isolated_dataset_fixture["images_dir"],
            "--crops-dir", isolated_dataset_fixture["crops_dir"],
            "-o", out_dir,
            "-f", "both",
        ])
        assert exit_code == EXIT_SUCCESS
        captured = capsys.readouterr()
        assert "KẾT QUẢ KIỂM ĐỊNH DATASET" in captured.out
        assert "Exit code: 0" in captured.out

    def test_07_validation_failed_with_appropriate_exit_code(self, tmp_path, capsys):
        """7. Dữ liệu vi phạm quy tắc (vd: BBox nghịch đảo xmin > xmax) -> Trả về EXIT_VALIDATION_FAILED (1)."""
        err_meta = tmp_path / "bad_annotations.json"
        bad_data = {
            "version": "AnnotationMetadata_V3",
            "class_id": "man",
            "annotations": [
                {
                    "annotation_id": "ann_err_01",
                    "image_id": "img_001",
                    "image_processing_status": "PREPROCESSED",
                    "annotation_status": "ANNOTATED",
                    "review_status": "APPROVED",
                    "geometry_type": "BBOX_INSTANCE",
                    "coordinate_system": "NORMALIZED_XYXY",
                    "bbox": [0.8, 0.2, 0.1, 0.9],  # xmin=0.8 > xmax=0.1 -> R04 FAIL!
                    "pixel_bbox": [80, 20, 10, 90],
                    "box_dimensions_px": {"width": 10, "height": 10, "area_pixels": 100},
                    "attributes": {"occlusion": "none", "truncation": "none", "visibility": "clear"},
                    "uploader_rights_status": "VERIFIED_AUTHOR",
                    "dataset_eligibility": "ELIGIBLE",
                    "license": "CC BY 4.0",
                }
            ]
        }
        with open(err_meta, "w", encoding="utf-8") as f:
            json.dump(bad_data, f)

        exit_code = run_cli(["-m", str(err_meta)])
        assert exit_code == EXIT_VALIDATION_FAILED
        captured = capsys.readouterr()
        assert "KHÔNG HỢP LỆ" in captured.out
        assert "Exit code: 1" in captured.out

    def test_08_training_gate_blocked_exit_code(self, tmp_path, capsys):
        """8. Cấu trúc hợp lệ nhưng Training Gate bị chặn (dataset_split=None) -> Trả về EXIT_TRAINING_BLOCKED (2)."""
        staging_meta = tmp_path / "staging_annotations.json"
        staging_data = {
            "version": "AnnotationMetadata_V3",
            "class_id": "man",
            "dataset_split": None,  # Chưa phân chia split (staging) -> Training Gate chặn!
            "annotations": [
                {
                    "annotation_id": "ann_staging_01",
                    "image_id": "img_001",
                    "image_processing_status": "PREPROCESSED",
                    "annotation_status": "ANNOTATED",
                    "review_status": "APPROVED",
                    "geometry_type": "BBOX_INSTANCE",
                    "coordinate_system": "NORMALIZED_XYXY",
                    "bbox": [0.1, 0.1, 0.5, 0.5],
                    "pixel_bbox": [10, 10, 50, 50],
                    "box_dimensions_px": {"width": 40, "height": 40, "area_pixels": 1600},
                    "attributes": {"occlusion": "none", "truncation": "none", "visibility": "clear"},
                    "uploader_rights_status": "VERIFIED_AUTHOR",
                    "dataset_eligibility": "ELIGIBLE",
                    "license": "CC BY 4.0",
                }
            ]
        }
        with open(staging_meta, "w", encoding="utf-8") as f:
            json.dump(staging_data, f)

        exit_code = run_cli(["-m", str(staging_meta)])
        assert exit_code == EXIT_TRAINING_BLOCKED
        captured = capsys.readouterr()
        assert "Cấu trúc: HỢP LỆ" in captured.out
        assert "Training Gate: BỊ CHẶN" in captured.out
        assert "dataset_split=null" in captured.out
        assert "Exit code: 2" in captured.out

    def test_09_exports_json_successfully(self, isolated_dataset_fixture, tmp_path):
        """9. Xuất báo cáo định dạng JSON thành công, cấu trúc đúng chuẩn."""
        out_dir = tmp_path / "reports_json_only"
        exit_code = run_cli([
            "-m", isolated_dataset_fixture["metadata_path"],
            "-o", str(out_dir),
            "-f", "json",
            "-q",
        ])
        assert exit_code == EXIT_TRAINING_BLOCKED or exit_code == EXIT_SUCCESS

        json_file = out_dir / "annotations_validation_report.json"
        md_file = out_dir / "annotations_validation_report.md"

        assert json_file.exists()
        assert not md_file.exists()

        with open(json_file, "r", encoding="utf-8") as f:
            content = json.load(f)

        assert "execution_metadata" in content
        assert "validation_summary" in content
        assert "rule_summaries" in content
        assert "violations" in content
        assert content["validation_summary"]["dataset_name"] == "AnnotationMetadata_V3"

    def test_10_exports_markdown_successfully(self, isolated_dataset_fixture, tmp_path):
        """10. Xuất báo cáo định dạng Markdown thành công, chứa bảng tổng kết và phân biệt 3 tiêu chí."""
        out_dir = tmp_path / "reports_md_only"
        exit_code = run_cli([
            "-m", isolated_dataset_fixture["metadata_path"],
            "-o", str(out_dir),
            "-f", "markdown",
            "-q",
        ])
        json_file = out_dir / "annotations_validation_report.json"
        md_file = out_dir / "annotations_validation_report.md"

        assert md_file.exists()
        assert not json_file.exists()

        with open(md_file, "r", encoding="utf-8") as f:
            md_text = f.read()

        assert "PHÂN BIỆT 3 TIÊU CHÍ KIỂM ĐỊNH ĐỘC LẬP" in md_text
        assert "BÁO CÁO KIỂM ĐỊNH DATASET" in md_text
        assert "STRUCTURAL_VALID" in md_text
        assert "| Mã Rule | Tên Quy tắc |" in md_text

    def test_11_output_directory_auto_created(self, isolated_dataset_fixture, tmp_path):
        """11. Thư mục output lồng nhau chưa tồn tại phải được tự động tạo."""
        nested_out_dir = tmp_path / "deep" / "nested" / "reports_dir"
        assert not nested_out_dir.exists()

        exit_code = run_cli([
            "-m", isolated_dataset_fixture["metadata_path"],
            "-o", str(nested_out_dir),
            "-f", "both",
            "-q",
        ])
        assert nested_out_dir.exists()
        assert (nested_out_dir / "annotations_validation_report.json").exists()
        assert (nested_out_dir / "annotations_validation_report.md").exists()

    def test_12_cli_does_not_modify_source_data(self, isolated_dataset_fixture, tmp_path):
        """12. CLI tuyệt đối READ-ONLY đối với dữ liệu nguồn (metadata, manifest, ảnh gốc, crops)."""
        # Ghi nhận mã băm SHA-256 ban đầu của tất cả các file nguồn
        def get_sha256(fpath: str) -> str:
            with open(fpath, "rb") as f:
                return hashlib.sha256(f.read()).hexdigest()

        meta_hash_before = get_sha256(isolated_dataset_fixture["metadata_path"])
        man_hash_before = get_sha256(isolated_dataset_fixture["manifest_path"])
        img_hash_before = get_sha256(isolated_dataset_fixture["img_path"])
        crop_hash_before = get_sha256(isolated_dataset_fixture["crop_path"])

        # Chạy CLI nhiều lần với các options khác nhau
        out_dir = str(tmp_path / "read_only_test_out")
        run_cli([
            "-m", isolated_dataset_fixture["metadata_path"],
            "--manifest", isolated_dataset_fixture["manifest_path"],
            "--images-dir", isolated_dataset_fixture["images_dir"],
            "--crops-dir", isolated_dataset_fixture["crops_dir"],
            "-o", out_dir,
            "-f", "both",
            "-v",
        ])

        # Xác nhận mã băm sau khi chạy hoàn toàn giống hệt 100%
        assert get_sha256(isolated_dataset_fixture["metadata_path"]) == meta_hash_before
        assert get_sha256(isolated_dataset_fixture["manifest_path"]) == man_hash_before
        assert get_sha256(isolated_dataset_fixture["img_path"]) == img_hash_before
        assert get_sha256(isolated_dataset_fixture["crop_path"]) == crop_hash_before

    def test_13_does_not_alter_validator_report_or_miss_violations(self, tmp_path):
        """13. CLI phản ánh chính xác 100% kết quả từ DatasetValidator, không bỏ sót vi phạm nào."""
        # Tạo metadata có đúng 2 vi phạm: R01 (geometry_type thiếu) và R04 (ymin > ymax)
        ann_meta = tmp_path / "two_violations_meta.json"
        data = {
            "version": "AnnotationMetadata_V3",
            "class_id": "man",
            "dataset_split": "TRAIN",
            "annotations": [
                {
                    "annotation_id": "rec_01",
                    "image_id": "img_01",
                    "image_processing_status": "PREPROCESSED",
                    "annotation_status": "ANNOTATED",
                    "review_status": "APPROVED",
                    # Thiếu geometry_type và coordinate_system -> R01 FAIL
                    "bbox": [0.1, 0.8, 0.5, 0.2],  # ymin=0.8 > ymax=0.2 -> R04 FAIL
                    "pixel_bbox": [10, 80, 50, 20],
                    "box_dimensions_px": {"width": 40, "height": 40, "area_pixels": 1600},
                    "attributes": {"occlusion": "none", "truncation": "none", "visibility": "clear"},
                    "uploader_rights_status": "VERIFIED_AUTHOR",
                    "dataset_eligibility": "ELIGIBLE",
                    "license": "CC BY 4.0",
                }
            ]
        }
        with open(ann_meta, "w", encoding="utf-8") as f:
            json.dump(data, f)

        # 1. Chạy trực tiếp qua DatasetValidator
        validator = DatasetValidator()
        direct_report = validator.validate(data)

        # 2. Chạy qua CLI và xuất JSON
        out_dir = tmp_path / "report_audit"
        exit_code = run_cli(["-m", str(ann_meta), "-o", str(out_dir), "-f", "json", "-q"])
        assert exit_code == EXIT_VALIDATION_FAILED

        # 3. Đọc lại JSON báo cáo của CLI
        json_file = out_dir / "two_violations_meta_validation_report.json"
        with open(json_file, "r", encoding="utf-8") as f:
            cli_report_json = json.load(f)

        # 4. Đối chiếu từng trường
        summary = cli_report_json["validation_summary"]
        assert summary["total_checks"] == direct_report.total_checks
        assert summary["pass_count"] == direct_report.pass_count
        assert summary["fail_count"] == direct_report.fail_count
        assert summary["na_count"] == direct_report.na_count
        assert summary["structural_valid"] == direct_report.structural_valid
        assert summary["training_ready"] == direct_report.training_ready
        assert summary["training_blocked"] == direct_report.training_blocked
        assert len(cli_report_json["violations"]) == len(direct_report.violations)

        direct_viol_rules = {v.rule_id for v in direct_report.violations}
        cli_viol_rules = {v["rule_id"] for v in cli_report_json["violations"]}
        assert direct_viol_rules == cli_viol_rules
        assert "R01" in cli_viol_rules
        assert "R04" in cli_viol_rules
