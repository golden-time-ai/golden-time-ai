#!/usr/bin/env python3
"""
CLI Runner cho Dataset Validator — Golden Time AI.
Thực thi kiểm định chất lượng bộ dữ liệu và cổng bản quyền (Rules R01..R12 + Training Gate).

Usage:
    python scripts/validate_dataset.py --metadata path/to/annotations.json [options]
"""

import argparse
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# Đảm bảo import được module app từ root directory của golden-time-ai
CURRENT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = CURRENT_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.services.dataset_validator import (
    DatasetValidator,
    DatasetValidatorConfig,
    RuleSeverity,
    ValidationReport,
    ValidationStatus,
)

# =============================================================================
# ĐỊNH NGHĨA EXIT CODES CHUẨN CHO TỰ ĐỘNG HÓA VÀ CI/CD
# =============================================================================
EXIT_SUCCESS = 0             # 0: Dữ liệu hợp lệ cấu trúc VÀ sẵn sàng huấn luyện (Training Ready)
EXIT_VALIDATION_FAILED = 1   # 1: Dữ liệu có vi phạm quy tắc validation (fail_count > 0)
EXIT_TRAINING_BLOCKED = 2    # 2: Cấu trúc hợp lệ nhưng bị chặn ở Training Gate (chưa duyệt, staging, uploader unverified)
EXIT_INPUT_ERROR = 3         # 3: Lỗi tham số đầu vào, file/thư mục không tồn tại hoặc JSON không hợp lệ
EXIT_INTERNAL_ERROR = 4      # 4: Lỗi ngoại lệ runtime không mong muốn


def parse_args(args: Optional[List[str]] = None) -> argparse.Namespace:
    """Thiết lập và phân tích tham số dòng lệnh."""
    parser = argparse.ArgumentParser(
        prog="validate_dataset",
        description="CLI kiểm định chất lượng và tuân thủ bản quyền dữ liệu — Golden Time AI.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Exit codes:
  0 : Thành công — Dữ liệu hợp lệ cấu trúc và sẵn sàng huấn luyện (Training Ready).
  1 : Vi phạm quy tắc — Dữ liệu có lỗi vi phạm validation (fail_count > 0).
  2 : Chặn huấn luyện — Cấu trúc hợp lệ nhưng Training Gate bị chặn (chưa duyệt, staging, uploader unverified).
  3 : Lỗi đầu vào — Thiếu tham số, đường dẫn không tồn tại hoặc JSON không hợp lệ.
  4 : Lỗi nội bộ — Ngoại lệ không mong muốn trong quá trình thực thi.
        """,
    )

    parser.add_argument(
        "-m", "--metadata",
        required=True,
        type=str,
        help="Đường dẫn đến tệp metadata/annotation JSON cần kiểm định (bắt buộc).",
    )
    parser.add_argument(
        "--manifest",
        type=str,
        default=None,
        help="Đường dẫn đến tệp manifest JSON nguồn (tùy chọn, dùng cho R03, R10, R11, R12).",
    )
    parser.add_argument(
        "--images-dir",
        type=str,
        default=None,
        help="Đường dẫn đến thư mục chứa ảnh gốc vật lý (tùy chọn, dùng kiểm tra file và SHA-256).",
    )
    parser.add_argument(
        "--crops-dir",
        type=str,
        default=None,
        help="Đường dẫn đến thư mục chứa tệp crop vật lý (tùy chọn, dùng cho R08).",
    )
    parser.add_argument(
        "-o", "--output-dir",
        type=str,
        default=None,
        help="Thư mục lưu trữ báo cáo xuất ra (JSON và/hoặc Markdown). Mặc định không ghi tệp nếu không chỉ định.",
    )
    parser.add_argument(
        "-f", "--format",
        choices=["json", "markdown", "both"],
        default="both",
        help="Định dạng báo cáo xuất ra: 'json', 'markdown' hoặc 'both' (mặc định: 'both').",
    )
    parser.add_argument(
        "--min-bbox-pixels",
        type=int,
        default=16,
        help="Kích thước tối thiểu (px) cho chiều rộng/cao của BBox (mặc định: 16).",
    )
    parser.add_argument(
        "--skip-hashes",
        action="store_true",
        help="Bỏ qua kiểm tra mã băm SHA-256 của tệp ảnh gốc trong R03 (tăng tốc độ).",
    )
    parser.add_argument(
        "--custom-classes",
        type=str,
        default=None,
        help="Đường dẫn đến tệp classes.json tùy chỉnh (mặc định sử dụng registry 20 lớp quả).",
    )
    parser.add_argument(
        "-v", "--verbose",
        action="store_true",
        help="Hiển thị chi tiết bảng thống kê 12 rules và các vi phạm ra màn hình console.",
    )
    parser.add_argument(
        "-q", "--quiet",
        action="store_true",
        help="Chế độ yên lặng: Không in nội dung báo cáo ra console, chỉ trả về exit code và ghi tệp.",
    )

    return parser.parse_args(args)


def validate_inputs(args: argparse.Namespace) -> Tuple[bool, str]:
    """Kiểm tra tính tồn tại và hợp lệ của các đường dẫn đầu vào."""
    # 1. Metadata bắt buộc
    if not os.path.exists(args.metadata):
        return False, f"Tệp metadata không tồn tại: {args.metadata}"
    if not os.path.isfile(args.metadata):
        return False, f"Đường dẫn metadata không phải là một tệp hợp lệ: {args.metadata}"

    # 2. Manifest nếu truyền
    if args.manifest is not None:
        if not os.path.exists(args.manifest):
            return False, f"Tệp manifest được chỉ định nhưng không tồn tại: {args.manifest}"
        if not os.path.isfile(args.manifest):
            return False, f"Đường dẫn manifest không phải là tệp: {args.manifest}"

    # 3. Images dir nếu truyền
    if args.images_dir is not None:
        if not os.path.exists(args.images_dir):
            return False, f"Thư mục images-dir không tồn tại: {args.images_dir}"
        if not os.path.isdir(args.images_dir):
            return False, f"Đường dẫn images-dir không phải là thư mục: {args.images_dir}"

    # 4. Crops dir nếu truyền
    if args.crops_dir is not None:
        if not os.path.exists(args.crops_dir):
            return False, f"Thư mục crops-dir không tồn tại: {args.crops_dir}"
        if not os.path.isdir(args.crops_dir):
            return False, f"Đường dẫn crops-dir không phải là thư mục: {args.crops_dir}"

    # 5. Custom classes nếu truyền
    if args.custom_classes is not None:
        if not os.path.exists(args.custom_classes):
            return False, f"Tệp custom-classes không tồn tại: {args.custom_classes}"

    return True, ""


def load_json_file(file_path: str, label: str = "Tệp") -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    """Đọc và phân tích cú pháp tệp JSON an toàn."""
    try:
        with open(file_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, dict):
            return None, f"{label} '{file_path}' phải là một JSON Object (dictionary), nhận được: {type(data).__name__}"
        return data, None
    except json.JSONDecodeError as e:
        return None, f"Lỗi cú pháp JSON trong {label.lower()} '{file_path}': {str(e)}"
    except Exception as e:
        return None, f"Không thể đọc {label.lower()} '{file_path}': {str(e)}"


def export_reports(
    report: ValidationReport,
    output_dir: str,
    base_name: str,
    formats: str,
    metadata_path: str,
    manifest_path: Optional[str] = None,
    images_dir: Optional[str] = None,
    crops_dir: Optional[str] = None,
    exit_code: int = 0,
) -> Tuple[List[str], Optional[str]]:
    """Ghi báo cáo ra đĩa theo định dạng JSON và/hoặc Markdown."""
    created_files = []
    try:
        os.makedirs(output_dir, exist_ok=True)
    except Exception as e:
        return [], f"Không thể tạo hoặc truy cập thư mục output '{output_dir}': {str(e)}"

    ts = datetime.now(timezone.utc).isoformat()

    # 1. JSON Report
    if formats in ["json", "both"]:
        json_path = os.path.join(output_dir, f"{base_name}_validation_report.json")
        try:
            report_dict = report.model_dump() if hasattr(report, "model_dump") else report.dict()
            payload = {
                "execution_metadata": {
                    "timestamp": ts,
                    "metadata_path": os.path.abspath(metadata_path),
                    "manifest_path": os.path.abspath(manifest_path) if manifest_path else None,
                    "images_dir": os.path.abspath(images_dir) if images_dir else None,
                    "crops_dir": os.path.abspath(crops_dir) if crops_dir else None,
                    "exit_code": exit_code,
                },
                "validation_summary": {
                    "dataset_name": report.dataset_name,
                    "class_id": report.class_id,
                    "total_records": report.total_records,
                    "total_checks": report.total_checks,
                    "pass_count": report.pass_count,
                    "fail_count": report.fail_count,
                    "na_count": report.na_count,
                    "active_checks": report.active_checks,
                    "structural_valid": report.structural_valid,
                    "training_ready": report.training_ready,
                    "training_blocked": report.training_blocked,
                    "training_block_reasons": report.training_block_reasons,
                },
                "rule_summaries": report_dict.get("rule_summaries", {}),
                "violations": report_dict.get("violations", []),
            }
            with open(json_path, "w", encoding="utf-8") as f:
                json.dump(payload, f, indent=2, ensure_ascii=False)
            created_files.append(json_path)
        except Exception as e:
            return created_files, f"Lỗi khi ghi báo cáo JSON ra '{json_path}': {str(e)}"

    # 2. Markdown Report
    if formats in ["markdown", "both"]:
        md_path = os.path.join(output_dir, f"{base_name}_validation_report.md")
        try:
            md_content = report.to_markdown_summary()
            header_lines = [
                f"> **Thời điểm kiểm định (UTC):** `{ts}`",
                f"> **Metadata nguồn:** `{os.path.abspath(metadata_path)}`",
            ]
            if manifest_path:
                header_lines.append(f"> **Manifest nguồn:** `{os.path.abspath(manifest_path)}`")
            if images_dir:
                header_lines.append(f"> **Thư mục ảnh gốc:** `{os.path.abspath(images_dir)}`")
            if crops_dir:
                header_lines.append(f"> **Thư mục crops:** `{os.path.abspath(crops_dir)}`")
            header_lines.append(f"> **Exit Code:** `{exit_code}`")
            header_lines.append("")

            # Phân định rõ 3 khái niệm theo yêu cầu đề bài
            concepts_box = [
                "> [!IMPORTANT]",
                "> **PHÂN BIỆT 3 TIÊU CHÍ KIỂM ĐỊNH ĐỘC LẬP:**",
                "> 1. **Cấu trúc dữ liệu (Structural Validity):** Dữ liệu có đúng schema và cú pháp hay không (`structural_valid`).",
                "> 2. **Kiểm định Quy tắc (Rule Validation):** Không có vi phạm thuộc 12 quy tắc bắt buộc (`fail_count == 0`).",
                "> 3. **Cổng Phê duyệt Huấn luyện (Training Gate):** Quyền tác giả, trạng thái duyệt và phân chia Split đủ điều kiện nạp vào model (`training_ready`).",
                "",
            ]

            full_md = "\n".join(header_lines) + "\n" + "\n".join(concepts_box) + md_content
            with open(md_path, "w", encoding="utf-8") as f:
                f.write(full_md)
            created_files.append(md_path)
        except Exception as e:
            return created_files, f"Lỗi khi ghi báo cáo Markdown ra '{md_path}': {str(e)}"

    return created_files, None


def run_cli(args: Optional[List[str]] = None) -> int:
    """
    Điểm thực thi chính của CLI (trả về mã exit code).
    Cho phép gọi trực tiếp từ Python code hoặc qua dòng lệnh.
    """
    try:
        parsed_args = parse_args(args)
    except SystemExit as e:
        # Khi argparse gặp --help (exit code 0) hoặc thiếu tham số bắt buộc
        return EXIT_SUCCESS if e.code == 0 else EXIT_INPUT_ERROR
    except Exception as e:
        print(f"Lỗi phân tích tham số dòng lệnh: {e}", file=sys.stderr)
        return EXIT_INPUT_ERROR

    # 1. Kiểm tra tính tồn tại của các đường dẫn
    valid, err_msg = validate_inputs(parsed_args)
    if not valid:
        print(f"LỖI ĐẦU VÀO: {err_msg}", file=sys.stderr)
        return EXIT_INPUT_ERROR

    # 2. Đọc file metadata
    metadata_data, err_meta = load_json_file(parsed_args.metadata, "Metadata")
    if err_meta:
        print(f"LỖI ĐẦU VÀO: {err_meta}", file=sys.stderr)
        return EXIT_INPUT_ERROR

    # 3. Đọc file manifest nếu có
    manifest_data = None
    if parsed_args.manifest:
        manifest_data, err_man = load_json_file(parsed_args.manifest, "Manifest")
        if err_man:
            print(f"LỖI ĐẦU VÀO: {err_man}", file=sys.stderr)
            return EXIT_INPUT_ERROR

    # 4. Khởi tạo cấu hình và validator
    config = DatasetValidatorConfig(
        min_bbox_pixels=parsed_args.min_bbox_pixels,
        verify_image_hashes=not parsed_args.skip_hashes,
        custom_classes_path=parsed_args.custom_classes,
    )
    validator = DatasetValidator(config=config)

    # 5. Thực thi validate
    try:
        report = validator.validate(
            metadata=metadata_data,
            manifest=manifest_data,
            images_dir=parsed_args.images_dir,
            crops_dir=parsed_args.crops_dir,
        )
    except Exception as e:
        print(f"LỖI NỘI BỘ TRONG QUÁ TRÌNH VALIDATE: {str(e)}", file=sys.stderr)
        return EXIT_INTERNAL_ERROR

    # 6. Xác định exit code theo kết quả
    if not report.structural_valid:
        exit_code = EXIT_VALIDATION_FAILED
    elif report.training_blocked:
        exit_code = EXIT_TRAINING_BLOCKED
    else:
        exit_code = EXIT_SUCCESS

    # 7. Xuất báo cáo nếu có output_dir
    if parsed_args.output_dir:
        base_name = Path(parsed_args.metadata).stem
        created_files, err_export = export_reports(
            report=report,
            output_dir=parsed_args.output_dir,
            base_name=base_name,
            formats=parsed_args.format,
            metadata_path=parsed_args.metadata,
            manifest_path=parsed_args.manifest,
            images_dir=parsed_args.images_dir,
            crops_dir=parsed_args.crops_dir,
            exit_code=exit_code,
        )
        if err_export:
            print(f"CẢNH BÁO / LỖI XUẤT BÁO CÁO: {err_export}", file=sys.stderr)
            return EXIT_INPUT_ERROR
        if not parsed_args.quiet:
            print(f"Đã xuất báo cáo thành công vào: {parsed_args.output_dir}")
            for cf in created_files:
                print(f"  - {cf}")

    # 8. In kết quả console nếu không bật quiet
    if not parsed_args.quiet:
        if parsed_args.verbose:
            print(report.to_markdown_summary())
        else:
            status_str = "HỢP LỆ" if report.structural_valid else "KHÔNG HỢP LỆ"
            train_str = "SẴN SÀNG" if report.training_ready else "BỊ CHẶN"
            print("=" * 60)
            print(f"KẾT QUẢ KIỂM ĐỊNH DATASET: {report.dataset_name}")
            print(f"  - Tổng số bản ghi: {report.total_records}")
            print(f"  - Cấu trúc: {status_str} ({report.pass_count} PASS, {report.fail_count} FAIL, {report.na_count} N/A)")
            print(f"  - Training Gate: {train_str}")
            if report.training_block_reasons:
                print("  - Lý do chặn huấn luyện:")
                for r in report.training_block_reasons:
                    print(f"      * {r}")
            print(f"  - Exit code: {exit_code}")
            print("=" * 60)

    return exit_code


if __name__ == "__main__":
    sys.exit(run_cli())
