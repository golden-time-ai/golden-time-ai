"""
Hệ sinh thái Golden Time AI — Module Dataset Validation & Governance Safety.
Triển khai bộ 12 quy tắc kiểm định toàn diện (12 Validation Rules) phân định rạch ròi
giữa các trạng thái PASS, FAIL và N/A (Not Applicable).

Đảm bảo nguyên tắc bảo toàn dữ liệu, chống rò rỉ (Data Leakage) và kiểm soát bản quyền
chặt chẽ trước khi nạp dữ liệu vào pipeline huấn luyện Mô hình V2.
"""

from dataclasses import dataclass, field
from enum import Enum
import hashlib
import json
import logging
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

from PIL import Image
from pydantic import BaseModel, Field as PydanticField

from app.core.registry import fruit_registry

logger = logging.getLogger(__name__)


class ValidationStatus(str, Enum):
    """Trạng thái kết quả của một quy tắc validation."""
    PASS = "PASS"
    FAIL = "FAIL"
    NA = "N/A"


class RuleSeverity(str, Enum):
    """Mức độ nghiêm trọng của vi phạm."""
    INFO = "INFO"
    WARNING = "WARNING"
    ERROR = "ERROR"
    CRITICAL = "CRITICAL"


class RuleScope(str, Enum):
    """Phạm vi đánh giá của quy tắc."""
    DATASET = "DATASET"
    RECORD = "RECORD"


class RuleResult(BaseModel):
    """Kết quả kiểm định của một quy tắc đơn lẻ trên một thực thể."""
    rule_id: str = PydanticField(..., description="Mã định danh quy tắc (R01..R12)")
    rule_name: str = PydanticField(..., description="Tên chính thức của quy tắc")
    status: ValidationStatus = PydanticField(..., description="Trạng thái PASS / FAIL / N/A")
    scope: RuleScope = PydanticField(..., description="Phạm vi DATASET hoặc RECORD")
    record_id: Optional[str] = PydanticField(None, description="Mã bản ghi hoặc tệp ảnh được kiểm tra")
    message: str = PydanticField(..., description="Thông điệp mô tả chi tiết kết quả")
    details: Dict[str, Any] = PydanticField(default_factory=dict, description="Dữ liệu chi tiết phục vụ debug")
    severity: RuleSeverity = PydanticField(RuleSeverity.INFO, description="Mức độ nghiêm trọng")


class RuleSummary(BaseModel):
    """Thống kê tổng hợp số lượng kiểm tra của từng quy tắc."""
    rule_id: str
    rule_name: str
    total_checks: int = 0
    pass_count: int = 0
    fail_count: int = 0
    na_count: int = 0
    active_checks: int = 0

    def add_result(self, status: ValidationStatus) -> None:
        self.total_checks += 1
        if status == ValidationStatus.PASS:
            self.pass_count += 1
            self.active_checks += 1
        elif status == ValidationStatus.FAIL:
            self.fail_count += 1
            self.active_checks += 1
        elif status == ValidationStatus.NA:
            self.na_count += 1


class ValidationReport(BaseModel):
    """Báo cáo tổng kết toàn diện quá trình kiểm định dataset."""
    dataset_name: str
    class_id: Optional[str] = None
    total_records: int = 0
    total_checks: int = 0
    pass_count: int = 0
    fail_count: int = 0
    na_count: int = 0
    active_checks: int = 0
    is_valid: bool = True
    structural_valid: bool = True
    training_ready: bool = False
    training_blocked: bool = False
    training_block_reasons: List[str] = PydanticField(default_factory=list)
    rule_summaries: Dict[str, RuleSummary] = PydanticField(default_factory=dict)
    violations: List[RuleResult] = PydanticField(default_factory=list)
    results: List[RuleResult] = PydanticField(default_factory=list)

    def to_markdown_summary(self) -> str:
        """Xuất bản tóm tắt báo cáo dưới định dạng bảng Markdown chuẩn."""
        lines = [
            f"# BÁO CÁO KIỂM ĐỊNH DATASET: {self.dataset_name}",
            f"- **Lớp mục tiêu:** `{self.class_id or 'ALL'}`",
            f"- **Tổng số bản ghi:** {self.total_records}",
            f"- **Tính toàn vẹn Cấu trúc & Quy chuẩn:** **{'STRUCTURAL_VALID' if self.structural_valid else 'STRUCTURAL_INVALID'}**",
            f"- **Tính sẵn sàng Huấn luyện (Training Readiness):** **{'TRAINING_READY' if self.training_ready else 'TRAINING_BLOCKED / NOT_READY'}**",
            "",
            "## 1. Thống kê Chi tiết 12 Quy tắc Validation",
            "",
            "| Mã Rule | Tên Quy tắc | Tổng Checks | PASS | FAIL | N/A | Active Checks | Đánh giá |",
            "|:---:|---|:---:|:---:|:---:|:---:|:---:|:---:|",
        ]
        for rid, s in sorted(self.rule_summaries.items()):
            verdict = "✅ PASS" if s.fail_count == 0 else f"❌ {s.fail_count} FAILS"
            lines.append(
                f"| **{rid}** | {s.rule_name} | {s.total_checks} | {s.pass_count} | {s.fail_count} | {s.na_count} | {s.active_checks} | {verdict} |"
            )

        lines.extend([
            "",
            f"**Tổng kết:** {self.total_checks} checks = {self.pass_count} PASS + {self.fail_count} FAIL + {self.na_count} N/A (Active: {self.active_checks}).",
        ])

        if self.violations:
            lines.extend([
                "",
                "## 2. Danh sách Vi phạm Cần xử lý",
                "",
                "| Mã Rule | Record ID | Mức độ | Mô tả vi phạm |",
                "|:---:|---|:---:|---|",
            ])
            for v in self.violations:
                lines.append(f"| **{v.rule_id}** | `{v.record_id or 'DATASET'}` | `{v.severity.value}` | {v.message} |")

        if self.training_block_reasons:
            lines.extend([
                "",
                "## 3. Lý do Chặn Nạp vào Training Pipeline",
                "",
            ])
            for r in self.training_block_reasons:
                lines.append(f"- ⛔ {r}")

        return "\n".join(lines)


@dataclass
class DatasetValidatorConfig:
    """Cấu hình các tham số vận hành của Validator."""
    min_bbox_pixels: int = 16
    require_all_crops: bool = True
    verify_image_hashes: bool = True
    strict_provenance: bool = True
    check_duplicate_hashes: bool = True
    custom_classes_path: Optional[str] = None


class DatasetValidator:
    """
    Bộ kiểm định chất lượng dữ liệu và tuân thủ bản quyền Golden Time AI.
    Triển khai độc lập 12 quy tắc bắt buộc với cơ chế PASS / FAIL / N/A nghiêm ngặt.
    """

    RULE_NAMES = {
        "R01": "Schema & Structure Integrity",
        "R02": "Class Registry Conformance",
        "R03": "Image Foreign Key & SHA-256 Bit-Integrity",
        "R04": "BBox Coordinate Inequality",
        "R05": "Non-Degenerate BBox Dimension",
        "R06": "Geometry Semantic Consistency",
        "R07": "Pixel BBox Boundary & Within-Image Invariance",
        "R08": "Physical Crop Provenance & Verification",
        "R09": "Workflow Approval Consistency",
        "R10": "Data Preservation for Corrections/Rejections",
        "R11": "Eligibility & License Governance Gate",
        "R12": "Split Isolation & Leakage Prevention",
    }

    # Bảng tập hợp các enum chuẩn theo Schema V3
    VALID_PROCESSING_STATUSES = {"RAW", "PREPROCESSED", "CROPPED", "ARCHIVED"}
    VALID_ANNOTATION_STATUSES = {
        "UNANNOTATED",
        "WHOLE_IMAGE",
        "MANUAL_BBOX_REQUIRED",
        "AUTO_BBOX_REVIEW_REQUIRED",
        "ANNOTATED",
        "REJECTED",
    }
    VALID_REVIEW_STATUSES = {"PENDING_REVIEW", "APPROVED", "REJECTED", "NEEDS_CORRECTION"}
    VALID_GEOMETRY_TYPES = {"NONE", "BBOX_INSTANCE", "BBOX_CLUSTER"}
    VALID_COORDINATE_SYSTEMS = {"NORMALIZED_XYXY", "NONE"}

    # Bảng enum cho thuộc tính (attributes)
    VALID_OCCLUSIONS = {"none", "partial", "heavy", "uncertain"}
    VALID_TRUNCATIONS = {"none", "truncated", "uncertain"}
    VALID_VISIBILITIES = {"clear", "blurred", "glare", "uncertain"}

    def __init__(self, config: Optional[DatasetValidatorConfig] = None):
        self.config = config or DatasetValidatorConfig()
        if self.config.custom_classes_path:
            self._classes = fruit_registry.get_class_ids()
        else:
            self._classes = fruit_registry.get_class_ids()

    def validate(
        self,
        metadata: Dict[str, Any],
        manifest: Optional[Dict[str, Any]] = None,
        images_dir: Optional[str] = None,
        crops_dir: Optional[str] = None,
    ) -> ValidationReport:
        """
        Thực thi toàn bộ 12 quy tắc kiểm định trên bộ dữ liệu metadata và manifest nguồn.
        """
        dataset_name = metadata.get("version", "Unknown_Dataset_V3")
        dataset_class_id = metadata.get("class_id")
        annotations = metadata.get("annotations", [])

        report = ValidationReport(
            dataset_name=dataset_name,
            class_id=dataset_class_id,
            total_records=len(annotations),
        )

        # Khởi tạo bảng tóm tắt 12 rules
        for rid, rname in self.RULE_NAMES.items():
            report.rule_summaries[rid] = RuleSummary(rule_id=rid, rule_name=rname)

        # Chuẩn bị lookup manifest theo các namespace riêng biệt (tránh xung đột giữa các loại ID)
        manifest_records: List[Dict[str, Any]] = []
        manifest_by_image_id: Dict[str, Dict[str, Any]] = {}
        manifest_by_filename: Dict[str, Dict[str, Any]] = {}
        manifest_by_photo_id: Dict[str, Dict[str, Any]] = {}
        manifest_by_source_id: Dict[str, Dict[str, Any]] = {}
        manifest_by_index: Dict[str, Dict[str, Any]] = {}

        dup_manifest_image_ids: Dict[str, List[int]] = {}
        dup_manifest_filenames: Dict[str, List[int]] = {}
        dup_manifest_photo_ids: Dict[str, List[int]] = {}

        if manifest and "records" in manifest:
            manifest_records = manifest["records"]
            for idx, r in enumerate(manifest_records):
                # 1. image_id
                if "image_id" in r and r["image_id"]:
                    k_img = str(r["image_id"])
                    dup_manifest_image_ids.setdefault(k_img, []).append(idx)

                # 2. local_filename
                if "local_filename" in r and r["local_filename"]:
                    fn = r["local_filename"]
                    dup_manifest_filenames.setdefault(fn, []).append(idx)

                # 3. photo_id
                if "photo_id" in r and r["photo_id"] is not None:
                    k_pid = str(r["photo_id"])
                    dup_manifest_photo_ids.setdefault(k_pid, []).append(idx)

                # 4. source_image_id
                if "source_image_id" in r and r["source_image_id"] is not None:
                    manifest_by_source_id[str(r["source_image_id"])] = r

                # 5. index_{idx+1} (1-based index)
                manifest_by_index[f"index_{idx+1}"] = r

            # Đánh giá duplicate keys trong manifest và gán lookup maps an toàn
            for k_img, indices in dup_manifest_image_ids.items():
                if len(indices) > 1:
                    self._add_result(
                        report,
                        "R03",
                        ValidationStatus.FAIL,
                        RuleScope.DATASET,
                        f"Trùng lặp image_id '{k_img}' trong manifest nguồn tại các bản ghi index: {indices}.",
                        details={"duplicate_field": "image_id", "key": k_img, "record_indices": indices},
                        severity=RuleSeverity.CRITICAL,
                    )
                    manifest_by_image_id[k_img] = {
                        "__duplicate__": True,
                        "field": "image_id",
                        "key": k_img,
                        "record_indices": indices,
                    }
                else:
                    manifest_by_image_id[k_img] = manifest_records[indices[0]]

            for fn, indices in dup_manifest_filenames.items():
                if len(indices) > 1:
                    self._add_result(
                        report,
                        "R03",
                        ValidationStatus.FAIL,
                        RuleScope.DATASET,
                        f"Trùng lặp local_filename '{fn}' trong manifest nguồn tại các bản ghi index: {indices}.",
                        details={"duplicate_field": "local_filename", "key": fn, "record_indices": indices},
                        severity=RuleSeverity.CRITICAL,
                    )
                    manifest_by_filename[fn] = {
                        "__duplicate__": True,
                        "field": "local_filename",
                        "key": fn,
                        "record_indices": indices,
                    }
                else:
                    rec_item = manifest_records[indices[0]]
                    manifest_by_filename[fn] = rec_item
                    base_fn = os.path.basename(fn)
                    if base_fn != fn and base_fn not in manifest_by_filename:
                        manifest_by_filename[base_fn] = rec_item

            for k_pid, indices in dup_manifest_photo_ids.items():
                if len(indices) > 1:
                    self._add_result(
                        report,
                        "R03",
                        ValidationStatus.FAIL,
                        RuleScope.DATASET,
                        f"Trùng lặp photo_id '{k_pid}' trong manifest nguồn tại các bản ghi index: {indices}.",
                        details={"duplicate_field": "photo_id", "key": k_pid, "record_indices": indices},
                        severity=RuleSeverity.CRITICAL,
                    )
                    manifest_by_photo_id[k_pid] = {
                        "__duplicate__": True,
                        "field": "photo_id",
                        "key": k_pid,
                        "record_indices": indices,
                    }
                else:
                    manifest_by_photo_id[k_pid] = manifest_records[indices[0]]

        # =========================================================================
        # TẦNG 1: DATASET LEVEL CHECKS (R02 Dataset, R12 Leakage)
        # =========================================================================

        # R02: Cấp Dataset
        self._check_r02_dataset_level(dataset_class_id, report)

        # R12: Cấp Dataset (Split Isolation & Leakage)
        self._check_r12_dataset_split_isolation(metadata, manifest_records, report)

        # =========================================================================
        # TẦNG 2 & 3: RECORD LEVEL CHECKS (R01..R11)
        # =========================================================================
        matched_manifest_by_rec: Dict[str, Optional[Dict[str, Any]]] = {}

        # Thu thập các image_id trong annotations để phát hiện trùng lặp
        dup_annotation_image_ids: Dict[str, List[str]] = {}
        for idx, rec in enumerate(annotations):
            r_id = rec.get("annotation_id", f"record_{idx+1}")
            img_id = rec.get("image_id", "")
            if img_id:
                dup_annotation_image_ids.setdefault(str(img_id), []).append(r_id)

        for idx, rec in enumerate(annotations):
            rec_id = rec.get("annotation_id", f"record_{idx+1}")
            image_id = rec.get("image_id", "")

            # Kiểm tra xem image_id này có bị xuất hiện ở nhiều annotation khác không
            is_dup_ann_image_id = (
                bool(image_id) and len(dup_annotation_image_ids.get(str(image_id), [])) > 1
            )
            dup_ann_records = dup_annotation_image_ids.get(str(image_id), []) if is_dup_ann_image_id else []

            # Tìm manifest record tương ứng qua các trường định danh chính xác (không phụ thuộc prefix cứng)
            m_rec = None
            if manifest_records:
                # 1. Tra cứu trực tiếp theo image_id chính xác
                if image_id and str(image_id) in manifest_by_image_id:
                    m_rec = manifest_by_image_id[str(image_id)]
                # 2. Tra cứu theo photo_id nếu có trong rec
                if not m_rec and "photo_id" in rec and rec["photo_id"] is not None:
                    m_rec = manifest_by_photo_id.get(str(rec["photo_id"]))
                # 3. Tra cứu theo crop_provenance
                if not m_rec and "crop_provenance" in rec and rec["crop_provenance"]:
                    src_name = rec["crop_provenance"].get("source_image_filename")
                    if src_name and src_name in manifest_by_filename:
                        m_rec = manifest_by_filename[src_name]
                    src_id = rec["crop_provenance"].get("source_image_id")
                    if not m_rec and src_id and str(src_id) in manifest_by_image_id:
                        m_rec = manifest_by_image_id[str(src_id)]
                # 4. Tra cứu theo local_filename hoặc source_filename nếu có trong rec
                if not m_rec and "local_filename" in rec and rec["local_filename"] in manifest_by_filename:
                    m_rec = manifest_by_filename[rec["local_filename"]]
                # 5. Fallback pilot convention (img_man_pilot_XX -> index_XX)
                if not m_rec and image_id.startswith("img_man_pilot_"):
                    try:
                        num = int(image_id.split("_")[-1])
                        m_rec = manifest_by_index.get(f"index_{num}")
                    except ValueError:
                        pass

            valid_m_rec = m_rec if (m_rec and not m_rec.get("__duplicate__")) else None
            matched_manifest_by_rec[rec_id] = valid_m_rec

            # R01: Schema Integrity
            self._check_r01_schema_integrity(rec, rec_id, report)

            # R02: Class Registry cấp Record
            self._check_r02_record_level(rec, rec_id, dataset_class_id, report)

            # R03: Image Foreign Key & Hash
            self._check_r03_image_foreign_key_and_hash(
                rec,
                rec_id,
                m_rec,
                images_dir,
                report,
                has_manifest=(manifest is not None),
                is_dup_ann_image_id=is_dup_ann_image_id,
                dup_ann_records=dup_ann_records,
            )

            # R04: BBox Coordinate Inequality
            self._check_r04_bbox_inequality(rec, rec_id, report)

            # R05: Non-Degenerate BBox Dimension
            self._check_r05_non_degenerate_bbox(rec, rec_id, m_rec, images_dir, report)

            # R06: Geometry Semantic Consistency
            self._check_r06_geometry_semantic_consistency(rec, rec_id, report)

            # R07: Pixel BBox Boundary
            self._check_r07_pixel_bbox_boundary(rec, rec_id, m_rec, images_dir, report)

            # R08: Physical Crop Provenance & Verification
            self._check_r08_crop_provenance(rec, rec_id, crops_dir, report)

            # R09: Workflow Approval Consistency
            self._check_r09_approval_workflow(rec, rec_id, report)

            # R10: Data Preservation
            self._check_r10_data_preservation(rec, rec_id, m_rec, images_dir, report)

            # R11: Eligibility & License Gate
            self._check_r11_eligibility_and_license_gate(rec, rec_id, m_rec, report)

        # Tổng hợp kết quả
        report.total_checks = sum(s.total_checks for s in report.rule_summaries.values())
        report.pass_count = sum(s.pass_count for s in report.rule_summaries.values())
        report.fail_count = sum(s.fail_count for s in report.rule_summaries.values())
        report.na_count = sum(s.na_count for s in report.rule_summaries.values())
        report.active_checks = sum(s.active_checks for s in report.rule_summaries.values())
        report.structural_valid = (report.fail_count == 0)
        report.is_valid = report.structural_valid

        # Kiểm tra cơ chế chặn training (Training Gate)
        training_blocked = False
        reasons = []

        if not report.structural_valid:
            training_blocked = True
            reasons.append(f"Phát hiện {report.fail_count} vi phạm validation cấu trúc/quy tắc chưa được khắc phục.")

        # Quy tắc an toàn: Dữ liệu chưa gán split an toàn (dataset_split is None) không được phép nạp vào huấn luyện
        if metadata.get("dataset_split") is None:
            training_blocked = True
            reasons.append("Tập dữ liệu chưa phân chia Split chính thức (dataset_split=null, đang ở giai đoạn staging/pilot).")

        # Quy tắc an toàn: Nếu có bản ghi chưa được duyệt (NEEDS_CORRECTION hoặc PENDING_REVIEW)
        unapproved = [
            r.get("annotation_id", f"rec_{i}")
            for i, r in enumerate(annotations)
            if r.get("review_status") != "APPROVED"
        ]
        if unapproved:
            training_blocked = True
            reasons.append(f"Còn {len(unapproved)} bản ghi chưa được phê duyệt hoàn tất (review_status != APPROVED).")

        # Quy tắc an toàn: Bắt buộc thẩm định quyền dữ liệu trước khi huấn luyện (không thể vô hiệu hóa bằng cờ config)
        unverified_uploaders = []
        for i, r in enumerate(annotations):
            r_id = r.get("annotation_id", f"rec_{i}")
            matched_m = matched_manifest_by_rec.get(r_id)
            up_status = (matched_m.get("uploader_rights_status") if matched_m else r.get("uploader_rights_status", "UNVERIFIED")) or "UNVERIFIED"
            if up_status in {"UNVERIFIED", "UNKNOWN", "DISPUTED"}:
                unverified_uploaders.append(r_id)

        if unverified_uploaders:
            training_blocked = True
            reasons.append(
                f"Còn {len(unverified_uploaders)} bản ghi có quyền uploader chưa được thẩm định/xác minh "
                f"(UNVERIFIED/UNKNOWN/DISPUTED). Quyền sử dụng dữ liệu chưa được thẩm định cho huấn luyện."
            )

        # Quy tắc an toàn: Kiểm tra giấy phép phù hợp cho huấn luyện (Training License Suitability)
        unsuitable_licenses = []
        for i, r in enumerate(annotations):
            r_id = r.get("annotation_id", f"rec_{i}")
            matched_m = matched_manifest_by_rec.get(r_id)
            lic = (matched_m.get("license") if matched_m else r.get("license", "UNKNOWN")) or "UNKNOWN"
            lic_upper = str(lic).upper()
            lic_norm = lic_upper.replace("_", " ")
            if (
                "NC" in lic_upper
                or "ND" in lic_upper
                or "ALL RIGHTS RESERVED" in lic_norm
                or "PROPRIETARY" in lic_norm
                or lic_upper in {"UNKNOWN", "UNLICENSED", "NONE", "ARR", ""}
            ):
                unsuitable_licenses.append((r_id, lic))

        if unsuitable_licenses:
            training_blocked = True
            reasons.append(
                f"Có {len(unsuitable_licenses)} bản ghi có giấy phép không phù hợp cho huấn luyện/phát hành "
                f"(NC/ND/ALL RIGHTS RESERVED/UNKNOWN): {unsuitable_licenses[:3]}."
            )

        report.training_blocked = training_blocked
        report.training_ready = (not training_blocked) and report.structural_valid
        report.training_block_reasons = reasons

        return report

    # =========================================================================
    # TRIỂN KHAI CHI TIẾT 12 QUY TẮC
    # =========================================================================

    def _add_result(
        self,
        report: ValidationReport,
        rule_id: str,
        status: ValidationStatus,
        scope: RuleScope,
        message: str,
        record_id: Optional[str] = None,
        details: Optional[Dict[str, Any]] = None,
        severity: RuleSeverity = RuleSeverity.INFO,
    ) -> None:
        """Ghi nhận một kết quả và cập nhật thống kê tổng hợp bất biến."""
        res = RuleResult(
            rule_id=rule_id,
            rule_name=self.RULE_NAMES[rule_id],
            status=status,
            scope=scope,
            record_id=record_id,
            message=message,
            details=details or {},
            severity=severity,
        )
        report.results.append(res)
        report.rule_summaries[rule_id].add_result(status)

        if status == ValidationStatus.FAIL:
            report.violations.append(res)

    def _check_r01_schema_integrity(
        self, rec: Dict[str, Any], rec_id: str, report: ValidationReport
    ) -> None:
        """R01: Kiểm tra tính toàn vẹn cấu trúc JSON schema và các trường bắt buộc."""
        required_fields = [
            "annotation_id",
            "image_id",
            "image_processing_status",
            "annotation_status",
            "review_status",
            "geometry_type",
            "coordinate_system",
        ]
        missing = [f for f in required_fields if f not in rec]
        if missing:
            self._add_result(
                report,
                "R01",
                ValidationStatus.FAIL,
                RuleScope.RECORD,
                f"Thiếu các trường bắt buộc trong schema: {missing}",
                record_id=rec_id,
                details={"missing_fields": missing},
                severity=RuleSeverity.ERROR,
            )
            return

        # Kiểm tra kiểu dữ liệu và Enum
        proc_status = rec.get("image_processing_status")
        ann_status = rec.get("annotation_status")
        rev_status = rec.get("review_status")
        geom_type = rec.get("geometry_type")
        coord_sys = rec.get("coordinate_system")

        invalid_enums = []
        if proc_status not in self.VALID_PROCESSING_STATUSES:
            invalid_enums.append(f"image_processing_status='{proc_status}'")
        if ann_status not in self.VALID_ANNOTATION_STATUSES:
            invalid_enums.append(f"annotation_status='{ann_status}'")
        if rev_status not in self.VALID_REVIEW_STATUSES:
            invalid_enums.append(f"review_status='{rev_status}'")
        if geom_type not in self.VALID_GEOMETRY_TYPES:
            invalid_enums.append(f"geometry_type='{geom_type}'")
        if coord_sys not in self.VALID_COORDINATE_SYSTEMS:
            invalid_enums.append(f"coordinate_system='{coord_sys}'")

        # Kiểm tra thuộc tính (attributes) nếu có trong bản ghi
        if "attributes" in rec and rec["attributes"] is not None:
            attr = rec["attributes"]
            if not isinstance(attr, dict):
                invalid_enums.append("attributes phải là kiểu dictionary (object)")
            else:
                for req_key in ["occlusion", "truncation", "visibility"]:
                    if req_key not in attr:
                        invalid_enums.append(f"attributes thiếu trường bắt buộc '{req_key}'")
                if "occlusion" in attr and attr["occlusion"] not in self.VALID_OCCLUSIONS:
                    invalid_enums.append(f"attributes.occlusion='{attr['occlusion']}' không thuộc {sorted(self.VALID_OCCLUSIONS)}")
                if "truncation" in attr and attr["truncation"] not in self.VALID_TRUNCATIONS:
                    invalid_enums.append(f"attributes.truncation='{attr['truncation']}' không thuộc {sorted(self.VALID_TRUNCATIONS)}")
                if "visibility" in attr and attr["visibility"] not in self.VALID_VISIBILITIES:
                    invalid_enums.append(f"attributes.visibility='{attr['visibility']}' không thuộc {sorted(self.VALID_VISIBILITIES)}")

        if invalid_enums:
            self._add_result(
                report,
                "R01",
                ValidationStatus.FAIL,
                RuleScope.RECORD,
                f"Giá trị enum không hợp lệ: {', '.join(invalid_enums)}",
                record_id=rec_id,
                details={"invalid_enums": invalid_enums},
                severity=RuleSeverity.ERROR,
            )
        else:
            self._add_result(
                report,
                "R01",
                ValidationStatus.PASS,
                RuleScope.RECORD,
                "Cấu trúc schema và các trường enum hợp lệ.",
                record_id=rec_id,
            )

    def _check_r02_dataset_level(
        self, dataset_class_id: Optional[str], report: ValidationReport
    ) -> None:
        """R02 (Dataset Level): Kiểm tra class_id cấp dataset có trong classes.json."""
        if not dataset_class_id:
            self._add_result(
                report,
                "R02",
                ValidationStatus.FAIL,
                RuleScope.DATASET,
                "Metadata thiếu khai báo class_id cấp dataset.",
                severity=RuleSeverity.ERROR,
            )
            return

        if dataset_class_id in self._classes:
            self._add_result(
                report,
                "R02",
                ValidationStatus.PASS,
                RuleScope.DATASET,
                f"Mã class_id '{dataset_class_id}' tồn tại hợp lệ trong registry 20 lớp quả.",
                details={"class_id": dataset_class_id},
            )
        else:
            self._add_result(
                report,
                "R02",
                ValidationStatus.FAIL,
                RuleScope.DATASET,
                f"Mã class_id '{dataset_class_id}' KHÔNG tồn tại trong classes.json.",
                details={"class_id": dataset_class_id, "valid_classes": self._classes},
                severity=RuleSeverity.ERROR,
            )

    def _check_r02_record_level(
        self, rec: Dict[str, Any], rec_id: str, dataset_class_id: Optional[str], report: ValidationReport
    ) -> None:
        """R02 (Record Level): Kiểm tra class_id nếu bản ghi có khai báo riêng."""
        rec_class = rec.get("class_id")
        if rec_class is None:
            # Kế thừa từ dataset level -> Đánh dấu N/A ở cấp record để tránh nhân đôi check
            self._add_result(
                report,
                "R02",
                ValidationStatus.NA,
                RuleScope.RECORD,
                "Bản ghi không khai báo class_id riêng (kế thừa dataset level).",
                record_id=rec_id,
            )
            return

        if rec_class in self._classes:
            self._add_result(
                report,
                "R02",
                ValidationStatus.PASS,
                RuleScope.RECORD,
                f"Mã class_id '{rec_class}' hợp lệ.",
                record_id=rec_id,
            )
        else:
            self._add_result(
                report,
                "R02",
                ValidationStatus.FAIL,
                RuleScope.RECORD,
                f"Mã class_id '{rec_class}' không tồn tại trong registry.",
                record_id=rec_id,
                severity=RuleSeverity.ERROR,
            )

    def _check_r03_image_foreign_key_and_hash(
        self,
        rec: Dict[str, Any],
        rec_id: str,
        m_rec: Optional[Dict[str, Any]],
        images_dir: Optional[str],
        report: ValidationReport,
        has_manifest: bool = True,
        is_dup_ann_image_id: bool = False,
        dup_ann_records: Optional[List[str]] = None,
    ) -> None:
        """R03: Kiểm tra khóa ngoại liên kết ảnh, chống trùng lặp và tính toàn vẹn bit-level SHA-256."""
        image_id = rec.get("image_id", "")

        # 1. Kiểm tra trùng lặp image_id giữa các bản ghi annotation
        if is_dup_ann_image_id and dup_ann_records:
            self._add_result(
                report,
                "R03",
                ValidationStatus.FAIL,
                RuleScope.RECORD,
                f"Trùng lặp image_id '{image_id}' trong annotations! Được tham chiếu đồng thời bởi nhiều bản ghi: {dup_ann_records}.",
                record_id=rec_id,
                details={"image_id": image_id, "duplicate_records": dup_ann_records},
                severity=RuleSeverity.ERROR,
            )
            return

        if not has_manifest:
            self._add_result(
                report,
                "R03",
                ValidationStatus.NA,
                RuleScope.RECORD,
                "Không có manifest nguồn để đối chiếu khóa ngoại image_id.",
                record_id=rec_id,
            )
            return

        # 2. Kiểm tra bản ghi manifest bị trùng lặp (không thể xác định duy nhất)
        if m_rec and m_rec.get("__duplicate__"):
            dup_field = m_rec.get("field", "key")
            dup_key = m_rec.get("key", image_id)
            indices = m_rec.get("record_indices", [])
            self._add_result(
                report,
                "R03",
                ValidationStatus.FAIL,
                RuleScope.RECORD,
                f"Khóa ngoại tham chiếu đến bản ghi bị trùng lặp trong manifest ({dup_field}='{dup_key}' tại manifest indices {indices}). Không thể định danh duy nhất.",
                record_id=rec_id,
                details=m_rec,
                severity=RuleSeverity.CRITICAL,
            )
            return

        # 3. Kiểm tra khóa ngoại không tìm thấy trong manifest
        if not m_rec:
            self._add_result(
                report,
                "R03",
                ValidationStatus.FAIL,
                RuleScope.RECORD,
                f"Khóa ngoại image_id '{image_id}' không tìm thấy trong manifest nguồn.",
                record_id=rec_id,
                severity=RuleSeverity.ERROR,
            )
            return

        filename = m_rec.get("local_filename")
        expected_hash = m_rec.get("sha256")

        if not images_dir or not filename:
            self._add_result(
                report,
                "R03",
                ValidationStatus.NA,
                RuleScope.RECORD,
                "Không có đường dẫn images_dir để kiểm tra tệp ảnh vật lý.",
                record_id=rec_id,
            )
            return

        fpath = os.path.join(images_dir, filename)
        if not os.path.exists(fpath):
            self._add_result(
                report,
                "R03",
                ValidationStatus.FAIL,
                RuleScope.RECORD,
                f"Tệp ảnh gốc không tồn tại trên đĩa: {fpath}",
                record_id=rec_id,
                details={"file_path": fpath},
                severity=RuleSeverity.CRITICAL,
            )
            return

        # Tính toán SHA-256 nếu được cấu hình
        if self.config.verify_image_hashes and expected_hash:
            try:
                with open(fpath, "rb") as f:
                    actual_hash = hashlib.sha256(f.read()).hexdigest()
                if actual_hash == expected_hash:
                    self._add_result(
                        report,
                        "R03",
                        ValidationStatus.PASS,
                        RuleScope.RECORD,
                        "Tệp ảnh tồn tại và khớp hoàn hảo 100% mã băm SHA-256.",
                        record_id=rec_id,
                        details={"sha256": actual_hash},
                    )
                else:
                    self._add_result(
                        report,
                        "R03",
                        ValidationStatus.FAIL,
                        RuleScope.RECORD,
                        f"Sai lệch mã băm SHA-256! Kỳ vọng {expected_hash}, thực tế {actual_hash}.",
                        record_id=rec_id,
                        details={"expected": expected_hash, "actual": actual_hash},
                        severity=RuleSeverity.CRITICAL,
                    )
            except Exception as e:
                self._add_result(
                    report,
                    "R03",
                    ValidationStatus.FAIL,
                    RuleScope.RECORD,
                    f"Lỗi khi đọc tệp ảnh tính băm: {str(e)}",
                    record_id=rec_id,
                    severity=RuleSeverity.ERROR,
                )
        else:
            self._add_result(
                report,
                "R03",
                ValidationStatus.PASS,
                RuleScope.RECORD,
                "Tệp ảnh tồn tại trên đĩa cứng.",
                record_id=rec_id,
            )

    def _check_r04_bbox_inequality(
        self, rec: Dict[str, Any], rec_id: str, report: ValidationReport
    ) -> None:
        """R04: Kiểm tra bất đẳng thức tọa độ chuẩn hóa 0 <= xmin < xmax <= 1 và 0 <= ymin < ymax <= 1."""
        bbox = rec.get("bbox")
        if bbox is None:
            # Trường hợp ảnh không có BBox -> Trả về N/A (TUYỆT ĐỐI KHÔNG TÍNH VÀO PASS)
            self._add_result(
                report,
                "R04",
                ValidationStatus.NA,
                RuleScope.RECORD,
                "Bản ghi không có BBox (geometry_type=NONE). Không áp dụng kiểm tra bất đẳng thức.",
                record_id=rec_id,
            )
            return

        if not isinstance(bbox, list) or len(bbox) != 4:
            self._add_result(
                report,
                "R04",
                ValidationStatus.FAIL,
                RuleScope.RECORD,
                f"Tọa độ BBox phải là mảng 4 phần tử float, nhận được: {bbox}",
                record_id=rec_id,
                severity=RuleSeverity.ERROR,
            )
            return

        xmin, ymin, xmax, ymax = bbox
        try:
            xmin, ymin, xmax, ymax = float(xmin), float(ymin), float(xmax), float(ymax)
        except (ValueError, TypeError):
            self._add_result(
                report,
                "R04",
                ValidationStatus.FAIL,
                RuleScope.RECORD,
                f"Tọa độ BBox chứa giá trị không thể chuyển thành float: {bbox}",
                record_id=rec_id,
                severity=RuleSeverity.ERROR,
            )
            return

        if not (0.0 <= xmin < xmax <= 1.0 and 0.0 <= ymin < ymax <= 1.0):
            self._add_result(
                report,
                "R04",
                ValidationStatus.FAIL,
                RuleScope.RECORD,
                f"Tọa độ BBox vi phạm bất đẳng thức hình học: [{xmin}, {ymin}, {xmax}, {ymax}]. Yêu cầu 0 <= min < max <= 1.",
                record_id=rec_id,
                details={"bbox": [xmin, ymin, xmax, ymax]},
                severity=RuleSeverity.ERROR,
            )
        else:
            self._add_result(
                report,
                "R04",
                ValidationStatus.PASS,
                RuleScope.RECORD,
                f"Tọa độ BBox thỏa mãn bất đẳng thức chuẩn hóa: [{xmin}, {ymin}, {xmax}, {ymax}].",
                record_id=rec_id,
                details={"bbox": [xmin, ymin, xmax, ymax]},
            )

    def _check_r05_non_degenerate_bbox(
        self,
        rec: Dict[str, Any],
        rec_id: str,
        m_rec: Optional[Dict[str, Any]],
        images_dir: Optional[str],
        report: ValidationReport,
    ) -> None:
        """R05: Kiểm tra kích thước pixel thực tế của BBox không bị suy biến (< min_bbox_pixels)."""
        bbox = rec.get("bbox")
        if bbox is None:
            self._add_result(
                report,
                "R05",
                ValidationStatus.NA,
                RuleScope.RECORD,
                "Bản ghi không có BBox. Không áp dụng kiểm tra kích thước tối thiểu.",
                record_id=rec_id,
            )
            return

        # Xác định kích thước ảnh gốc
        w_orig, h_orig = None, None
        if m_rec and "width" in m_rec and "height" in m_rec:
            w_orig, h_orig = m_rec["width"], m_rec["height"]
        elif images_dir and m_rec and "local_filename" in m_rec:
            fpath = os.path.join(images_dir, m_rec["local_filename"])
            if os.path.exists(fpath):
                try:
                    with Image.open(fpath) as img:
                        w_orig, h_orig = img.size
                except Exception:
                    pass

        # Hoặc lấy từ pixel_bbox nếu có
        pixel_bbox = rec.get("pixel_bbox")
        if pixel_bbox and len(pixel_bbox) == 4:
            bw_px = pixel_bbox[2] - pixel_bbox[0]
            bh_px = pixel_bbox[3] - pixel_bbox[1]
        elif w_orig and h_orig and len(bbox) == 4:
            bw_px = round((bbox[2] - bbox[0]) * w_orig)
            bh_px = round((bbox[3] - bbox[1]) * h_orig)
        else:
            self._add_result(
                report,
                "R05",
                ValidationStatus.NA,
                RuleScope.RECORD,
                "Không đủ thông tin kích thước ảnh gốc để đo đạc pixel box.",
                record_id=rec_id,
            )
            return

        min_px = self.config.min_bbox_pixels
        if bw_px < min_px or bh_px < min_px:
            self._add_result(
                report,
                "R05",
                ValidationStatus.FAIL,
                RuleScope.RECORD,
                f"BBox bị suy biến! Kích thước {bw_px}x{bh_px} px nhỏ hơn ngưỡng tối thiểu {min_px}x{min_px} px.",
                record_id=rec_id,
                details={"width_px": bw_px, "height_px": bh_px, "min_px": min_px},
                severity=RuleSeverity.WARNING,
            )
        else:
            self._add_result(
                report,
                "R05",
                ValidationStatus.PASS,
                RuleScope.RECORD,
                f"Kích thước BBox {bw_px}x{bh_px} px đạt chuẩn trên ngưỡng tối thiểu {min_px}x{min_px} px.",
                record_id=rec_id,
                details={"width_px": bw_px, "height_px": bh_px},
            )

    def _check_r06_geometry_semantic_consistency(
        self, rec: Dict[str, Any], rec_id: str, report: ValidationReport
    ) -> None:
        """R06: Kiểm tra tính nhất quán ngữ nghĩa giữa geometry_type, coordinate_system và bbox."""
        geom_type = rec.get("geometry_type")
        coord_sys = rec.get("coordinate_system")
        bbox = rec.get("bbox")

        if geom_type == "NONE":
            if bbox is None and coord_sys == "NONE":
                self._add_result(
                    report,
                    "R06",
                    ValidationStatus.PASS,
                    RuleScope.RECORD,
                    "Ngữ nghĩa geometry_type=NONE nhất quán (bbox=null, coordinate_system=NONE).",
                    record_id=rec_id,
                )
            else:
                self._add_result(
                    report,
                    "R06",
                    ValidationStatus.FAIL,
                    RuleScope.RECORD,
                    f"Mâu thuẫn ngữ nghĩa! geometry_type=NONE nhưng bbox={bbox} hoặc coordinate_system={coord_sys}.",
                    record_id=rec_id,
                    details={"geometry_type": geom_type, "bbox": bbox, "coordinate_system": coord_sys},
                    severity=RuleSeverity.ERROR,
                )
        elif geom_type in {"BBOX_INSTANCE", "BBOX_CLUSTER"}:
            if coord_sys == "NORMALIZED_XYXY" and isinstance(bbox, list) and len(bbox) == 4:
                self._add_result(
                    report,
                    "R06",
                    ValidationStatus.PASS,
                    RuleScope.RECORD,
                    f"Ngữ nghĩa {geom_type} nhất quán (coordinate_system=NORMALIZED_XYXY, bbox mảng 4 phần tử).",
                    record_id=rec_id,
                )
            else:
                self._add_result(
                    report,
                    "R06",
                    ValidationStatus.FAIL,
                    RuleScope.RECORD,
                    f"Mâu thuẫn ngữ nghĩa! {geom_type} yêu cầu coordinate_system=NORMALIZED_XYXY và bbox mảng 4 float, nhận được coord={coord_sys}, bbox={bbox}.",
                    record_id=rec_id,
                    details={"geometry_type": geom_type, "bbox": bbox, "coordinate_system": coord_sys},
                    severity=RuleSeverity.ERROR,
                )
        else:
            self._add_result(
                report,
                "R06",
                ValidationStatus.FAIL,
                RuleScope.RECORD,
                f"geometry_type '{geom_type}' không được nhận diện.",
                record_id=rec_id,
                severity=RuleSeverity.ERROR,
            )

    def _check_r07_pixel_bbox_boundary(
        self,
        rec: Dict[str, Any],
        rec_id: str,
        m_rec: Optional[Dict[str, Any]],
        images_dir: Optional[str],
        report: ValidationReport,
    ) -> None:
        """R07: Kiểm tra pixel_bbox nằm hoàn toàn bên trong kích thước thực tế của ảnh gốc."""
        pixel_bbox = rec.get("pixel_bbox")
        if pixel_bbox is None:
            self._add_result(
                report,
                "R07",
                ValidationStatus.NA,
                RuleScope.RECORD,
                "Bản ghi không có pixel_bbox. Không áp dụng kiểm tra tràn biên.",
                record_id=rec_id,
            )
            return

        if not isinstance(pixel_bbox, list) or len(pixel_bbox) != 4:
            self._add_result(
                report,
                "R07",
                ValidationStatus.FAIL,
                RuleScope.RECORD,
                f"pixel_bbox phải là mảng 4 số nguyên [px_min, py_min, px_max, py_max], nhận được: {pixel_bbox}",
                record_id=rec_id,
                severity=RuleSeverity.ERROR,
            )
            return

        # Xác định kích thước ảnh gốc
        w_orig, h_orig = None, None
        if m_rec and "width" in m_rec and "height" in m_rec:
            w_orig, h_orig = m_rec["width"], m_rec["height"]
        elif images_dir and m_rec and "local_filename" in m_rec:
            fpath = os.path.join(images_dir, m_rec["local_filename"])
            if os.path.exists(fpath):
                try:
                    with Image.open(fpath) as img:
                        w_orig, h_orig = img.size
                except Exception:
                    pass

        if w_orig is None or h_orig is None:
            self._add_result(
                report,
                "R07",
                ValidationStatus.NA,
                RuleScope.RECORD,
                "Không đủ thông tin kích thước ảnh gốc để kiểm tra tràn biên.",
                record_id=rec_id,
            )
            return

        px_min, py_min, px_max, py_max = pixel_bbox
        if px_min < 0 or py_min < 0 or px_max > w_orig or py_max > h_orig or px_min >= px_max or py_min >= py_max:
            self._add_result(
                report,
                "R07",
                ValidationStatus.FAIL,
                RuleScope.RECORD,
                f"pixel_bbox [{px_min}, {py_min}, {px_max}, {py_max}] tràn ra ngoài kích thước ảnh gốc {w_orig}x{h_orig}!",
                record_id=rec_id,
                details={"pixel_bbox": pixel_bbox, "orig_size": [w_orig, h_orig]},
                severity=RuleSeverity.ERROR,
            )
        else:
            self._add_result(
                report,
                "R07",
                ValidationStatus.PASS,
                RuleScope.RECORD,
                f"pixel_bbox [{px_min}, {py_min}, {px_max}, {py_max}] nằm trọn vẹn trong ảnh {w_orig}x{h_orig}.",
                record_id=rec_id,
            )

    def _check_r08_crop_provenance(
        self,
        rec: Dict[str, Any],
        rec_id: str,
        crops_dir: Optional[str],
        report: ValidationReport,
    ) -> None:
        """R08: Kiểm tra tệp crop vật lý trên đĩa và tính nhất quán với crop_provenance."""
        crop_prov = rec.get("crop_provenance")
        if not crop_prov:
            self._add_result(
                report,
                "R08",
                ValidationStatus.NA,
                RuleScope.RECORD,
                "Bản ghi không khai báo crop (không có crop_provenance).",
                record_id=rec_id,
            )
            return

        crop_fname = crop_prov.get("crop_filename")
        if not crop_fname:
            self._add_result(
                report,
                "R08",
                ValidationStatus.FAIL,
                RuleScope.RECORD,
                "crop_provenance thiếu trường crop_filename.",
                record_id=rec_id,
                severity=RuleSeverity.ERROR,
            )
            return

        if not crops_dir:
            self._add_result(
                report,
                "R08",
                ValidationStatus.NA,
                RuleScope.RECORD,
                "Không có đường dẫn crops_dir để kiểm tra tệp crop vật lý.",
                record_id=rec_id,
            )
            return

        crop_fpath = os.path.join(crops_dir, crop_fname)
        if not os.path.exists(crop_fpath):
            self._add_result(
                report,
                "R08",
                ValidationStatus.FAIL,
                RuleScope.RECORD,
                f"Tệp crop được khai báo nhưng không tồn tại trên đĩa: {crop_fpath}",
                record_id=rec_id,
                details={"crop_path": crop_fpath},
                severity=RuleSeverity.ERROR,
            )
            return

        # Kiểm tra kích thước pixel thực của tệp crop
        try:
            with Image.open(crop_fpath) as c_img:
                cw, ch = c_img.size

            expected_dim = rec.get("box_dimensions_px")
            if expected_dim:
                ew, eh = expected_dim.get("width"), expected_dim.get("height")
                if ew and eh and (cw != ew or ch != eh):
                    self._add_result(
                        report,
                        "R08",
                        ValidationStatus.FAIL,
                        RuleScope.RECORD,
                        f"Kích thước tệp crop thực tế ({cw}x{ch}) không khớp với box_dimensions_px ({ew}x{eh}).",
                        record_id=rec_id,
                        details={"actual_crop": [cw, ch], "expected_box": [ew, eh]},
                        severity=RuleSeverity.ERROR,
                    )
                    return

            self._add_result(
                report,
                "R08",
                ValidationStatus.PASS,
                RuleScope.RECORD,
                f"Tệp crop '{crop_fname}' tồn tại và khớp chính xác kích thước pixel {cw}x{ch}.",
                record_id=rec_id,
                details={"crop_size": [cw, ch]},
            )
        except Exception as e:
            self._add_result(
                report,
                "R08",
                ValidationStatus.FAIL,
                RuleScope.RECORD,
                f"Lỗi khi đọc tệp crop bằng Pillow: {str(e)}",
                record_id=rec_id,
                severity=RuleSeverity.ERROR,
            )

    def _check_r09_approval_workflow(
        self, rec: Dict[str, Any], rec_id: str, report: ValidationReport
    ) -> None:
        """R09: Kiểm tra tính nhất quán giữa workflow phê duyệt (review_status) và trạng thái gán nhãn."""
        rev_status = rec.get("review_status")
        ann_status = rec.get("annotation_status")

        if rev_status == "APPROVED":
            if ann_status in {"WHOLE_IMAGE", "ANNOTATED"}:
                self._add_result(
                    report,
                    "R09",
                    ValidationStatus.PASS,
                    RuleScope.RECORD,
                    f"Workflow phê duyệt hợp lệ: review_status=APPROVED đi kèm annotation_status={ann_status}.",
                    record_id=rec_id,
                )
            else:
                self._add_result(
                    report,
                    "R09",
                    ValidationStatus.FAIL,
                    RuleScope.RECORD,
                    f"Vi phạm workflow! review_status=APPROVED nhưng annotation_status={ann_status} chưa hoàn tất.",
                    record_id=rec_id,
                    details={"review_status": rev_status, "annotation_status": ann_status},
                    severity=RuleSeverity.ERROR,
                )
        elif rev_status == "NEEDS_CORRECTION":
            if ann_status in {"MANUAL_BBOX_REQUIRED", "AUTO_BBOX_REVIEW_REQUIRED", "REJECTED"}:
                self._add_result(
                    report,
                    "R09",
                    ValidationStatus.PASS,
                    RuleScope.RECORD,
                    f"Trạng thái yêu cầu sửa đổi hợp lệ: review_status=NEEDS_CORRECTION đi kèm annotation_status={ann_status}.",
                    record_id=rec_id,
                )
            else:
                self._add_result(
                    report,
                    "R09",
                    ValidationStatus.FAIL,
                    RuleScope.RECORD,
                    f"review_status=NEEDS_CORRECTION nhưng annotation_status={ann_status} không phản ánh nhu cầu hiệu chỉnh.",
                    record_id=rec_id,
                    severity=RuleSeverity.WARNING,
                )
        else:
            self._add_result(
                report,
                "R09",
                ValidationStatus.PASS,
                RuleScope.RECORD,
                f"Workflow hợp lệ: review_status={rev_status}, annotation_status={ann_status}.",
                record_id=rec_id,
            )

    def _check_r10_data_preservation(
        self,
        rec: Dict[str, Any],
        rec_id: str,
        m_rec: Optional[Dict[str, Any]],
        images_dir: Optional[str],
        report: ValidationReport,
    ) -> None:
        """R10: Bảo tồn dữ liệu: Ảnh bị từ chối hoặc cần sửa đổi tuyệt đối không bị xóa khỏi đĩa."""
        rev_status = rec.get("review_status")
        ann_status = rec.get("annotation_status")

        # Chỉ áp dụng cho bản ghi bị từ chối hoặc cần hiệu chỉnh
        if rev_status not in {"REJECTED", "NEEDS_CORRECTION"} and ann_status not in {"REJECTED", "MANUAL_BBOX_REQUIRED"}:
            self._add_result(
                report,
                "R10",
                ValidationStatus.NA,
                RuleScope.RECORD,
                "Bản ghi đã được duyệt bình thường. Không áp dụng kiểm tra bảo tồn dữ liệu từ chối.",
                record_id=rec_id,
            )
            return

        # Kiểm tra trạng thái xử lý ảnh phải là RAW hoặc ARCHIVED
        proc_status = rec.get("image_processing_status")
        if proc_status not in {"RAW", "ARCHIVED"}:
            self._add_result(
                report,
                "R10",
                ValidationStatus.FAIL,
                RuleScope.RECORD,
                f"Ảnh cần sửa/từ chối nhưng image_processing_status={proc_status} (yêu cầu RAW hoặc ARCHIVED).",
                record_id=rec_id,
                severity=RuleSeverity.ERROR,
            )
            return

        # Kiểm tra tệp gốc trên đĩa vẫn còn
        filename = (m_rec.get("local_filename") if m_rec else rec.get("local_filename"))
        if images_dir and filename:
            fpath = os.path.join(images_dir, filename)
            if not os.path.exists(fpath):
                self._add_result(
                    report,
                    "R10",
                    ValidationStatus.FAIL,
                    RuleScope.RECORD,
                    f"Vi phạm bảo tồn dữ liệu! Tệp ảnh gốc bị thiếu trên đĩa: {fpath}",
                    record_id=rec_id,
                    details={"file_path": fpath},
                    severity=RuleSeverity.CRITICAL,
                )
                return

        self._add_result(
            report,
            "R10",
            ValidationStatus.PASS,
            RuleScope.RECORD,
            "Dữ liệu cần hiệu chỉnh được bảo toàn nguyên vẹn trên đĩa ở trạng thái RAW/ARCHIVED.",
            record_id=rec_id,
        )

    def _check_r11_eligibility_and_license_gate(
        self,
        rec: Dict[str, Any],
        rec_id: str,
        m_rec: Optional[Dict[str, Any]],
        report: ValidationReport,
    ) -> None:
        """R11: Kiểm soát cổng bản quyền và điều kiện đủ (3 quyền độc lập: Training, Commercial, Weights)."""
        # Trích xuất thông tin bản quyền từ manifest hoặc record
        license_str = (m_rec.get("license") if m_rec else rec.get("license", "UNKNOWN")) or "UNKNOWN"
        uploader_rights = (m_rec.get("uploader_rights_status") if m_rec else rec.get("uploader_rights_status", "UNVERIFIED")) or "UNVERIFIED"
        dataset_eligibility = rec.get("dataset_eligibility", "PENDING_REVIEW")

        # 1. Kiểm tra quyền uploader
        if uploader_rights == "DISPUTED":
            self._add_result(
                report,
                "R11",
                ValidationStatus.FAIL,
                RuleScope.RECORD,
                "Quyền uploader đang bị tranh chấp (DISPUTED). Cấm nạp vào bất kỳ dataset nào!",
                record_id=rec_id,
                severity=RuleSeverity.CRITICAL,
            )
            return

        # 2. Kiểm tra giấy phép cấm thương mại
        if "NC" in license_str.upper() and dataset_eligibility == "ELIGIBLE":
            self._add_result(
                report,
                "R11",
                ValidationStatus.FAIL,
                RuleScope.RECORD,
                f"Giấy phép {license_str} cấm sử dụng thương mại, không thể gắn cờ dataset_eligibility=ELIGIBLE.",
                record_id=rec_id,
                severity=RuleSeverity.ERROR,
            )
            return

        # 3. Kiểm tra giấy phép cấm phái sinh (No-Derivatives)
        if "ND" in license_str.upper() and rec.get("geometry_type") in {"BBOX_INSTANCE", "BBOX_CLUSTER"}:
            self._add_result(
                report,
                "R11",
                ValidationStatus.FAIL,
                RuleScope.RECORD,
                f"Giấy phép {license_str} cấm tạo sản phẩm phái sinh (ND), không được phép cắt crop BBox!",
                record_id=rec_id,
                severity=RuleSeverity.ERROR,
            )
            return

        # 4. Kiểm tra uploader unverified / unknown với thương mại
        if uploader_rights in {"UNVERIFIED", "UNKNOWN"} and dataset_eligibility in {"COMMERCIAL_ELIGIBLE", "ELIGIBLE"}:
            self._add_result(
                report,
                "R11",
                ValidationStatus.FAIL,
                RuleScope.RECORD,
                f"Uploader chưa được xác minh danh tính ({uploader_rights}), không thể gắn nhãn {dataset_eligibility}.",
                record_id=rec_id,
                details={"license": license_str, "uploader_rights": uploader_rights, "rights_verified": False},
                severity=RuleSeverity.WARNING,
            )
            return

        # 4b. Kiểm tra giấy phép không xác định khi gắn nhãn ELIGIBLE / COMMERCIAL_ELIGIBLE
        if license_str.upper() in {"UNKNOWN", "UNLICENSED", "NONE", ""} and dataset_eligibility in {"COMMERCIAL_ELIGIBLE", "ELIGIBLE"}:
            self._add_result(
                report,
                "R11",
                ValidationStatus.FAIL,
                RuleScope.RECORD,
                f"Giấy phép '{license_str}' chưa được xác định, không thể gắn nhãn {dataset_eligibility}.",
                record_id=rec_id,
                details={"license": license_str, "dataset_eligibility": dataset_eligibility},
                severity=RuleSeverity.ERROR,
            )
            return

        # 5. Phân định quyền sử dụng: PASS về mặt kiểm tra tính toàn vẹn metadata,
        # nhưng khẳng định rõ dữ liệu có được giải phóng quyền sở hữu hay chưa.
        is_rights_verified = uploader_rights in {"VERIFIED_AUTHOR", "VERIFIED_PUBLIC_DOMAIN", "VERIFIED_HOLDER"}
        if is_rights_verified:
            msg = f"Metadata giấy phép ({license_str}) hợp lệ. Quyền sử dụng dữ liệu đã được xác minh ({uploader_rights})."
        else:
            msg = (
                f"Metadata bản quyền hợp lệ (Bảo lưu quyền: Dữ liệu chưa đủ điều kiện thương mại/huấn luyện do "
                f"uploader {uploader_rights}; quyền sử dụng chưa được thẩm định)."
            )

        self._add_result(
            report,
            "R11",
            ValidationStatus.PASS,
            RuleScope.RECORD,
            msg,
            record_id=rec_id,
            details={
                "license": license_str,
                "uploader_rights": uploader_rights,
                "dataset_eligibility": dataset_eligibility,
                "metadata_valid": True,
                "rights_verified": is_rights_verified,
            },
        )

    def _check_r12_dataset_split_isolation(
        self,
        metadata: Dict[str, Any],
        manifest_records: List[Dict[str, Any]],
        report: ValidationReport,
    ) -> None:
        """R12: Kiểm tra cách ly Split và chống rò rỉ dữ liệu (Data Leakage) cấp Dataset."""
        dataset_split = metadata.get("dataset_split")

        # Khi dataset_split chưa được gán (ví dụ tập pilot giai đoạn 2B) -> Trả về N/A
        if dataset_split is None:
            self._add_result(
                report,
                "R12",
                ValidationStatus.NA,
                RuleScope.DATASET,
                "Dataset chưa phân chia Split (dataset_split=null). Không áp dụng kiểm tra cách ly Train/Val/Test.",
            )
            return

        # Nếu có gán split, kiểm tra xem có quan hệ split_group_id nào bị rò rỉ không
        seen_groups: Dict[str, str] = {}
        leakage_detected = False

        for r in manifest_records:
            gid = r.get("split_group_id")
            split = r.get("dataset_split")
            if gid and split:
                if gid in seen_groups and seen_groups[gid] != split:
                    leakage_detected = True
                    self._add_result(
                        report,
                        "R12",
                        ValidationStatus.FAIL,
                        RuleScope.DATASET,
                        f"Phát hiện rò rỉ dữ liệu! Nhóm {gid} xuất hiện đồng thời ở split '{seen_groups[gid]}' và '{split}'.",
                        details={"split_group_id": gid, "splits": [seen_groups[gid], split]},
                        severity=RuleSeverity.CRITICAL,
                    )
                    break
                seen_groups[gid] = split

        if not leakage_detected:
            self._add_result(
                report,
                "R12",
                ValidationStatus.PASS,
                RuleScope.DATASET,
                f"Phân chia split '{dataset_split}' hoàn toàn độc lập, không có rò rỉ nhóm.",
            )
