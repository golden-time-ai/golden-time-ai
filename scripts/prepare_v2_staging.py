"""Prepare Golden Time AI V2 dataset staging directory cleanly from V1.

Usage:
    python scripts/prepare_v2_staging.py
    python scripts/prepare_v2_staging.py --verify-only

Rules enforced:
    - Copy-only from datasets/fruits/ to datasets/fruits_v2/.
    - Never modify, overwrite, move, or delete datasets/fruits/ or D:\\Downloads.
    - Fail-closed if target files already exist in non-verify runs.
    - Quarantine ONLY the two Owner-approved quality defect groups:
      1) exact 10 grayscale images in 'dua'
      2) exact 3 images with min(width, height) < 150 in 'mit'
    - Taxonomy exclusions / manual review per Owner Checkpoint 2 conditions:
      - Never use 'rejected' for taxonomy_status; allowed values:
        'accepted', 'needs_manual_review', 'excluded_from_class'
      - Verified Opuntia (Cactus fruit) in thanh_long -> excluded_from_class,
        reason='wrong_class_taxonomy_opuntia_not_dragon_fruit', quality_status='accepted'
      - Verified Clementine / Mandarine in cam_sanh -> excluded_from_class,
        quality_status='accepted'
      - Verified Mendeley dragonfruit (80/80 visually verified Hylocereus) -> accepted
      - Densu341 cam_sanh (300 images lacking per-file source manifest & suspected
        Citrus look-alike mix / salt-and-pepper noise) -> needs_manual_review
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
import shutil
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
from PIL import Image

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ALLOWED_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp"}
ALLOWED_TAXONOMY_STATUS = {"accepted", "needs_manual_review", "excluded_from_class"}
ALLOWED_QUALITY_STATUS = {"accepted", "quarantined"}
MANIFEST_COLUMNS = [
    "image_id",
    "class_name",
    "source_name",
    "source_filename",
    "source_path",
    "staging_path",
    "sha256",
    "width",
    "height",
    "image_mode",
    "taxonomy_status",
    "quality_status",
    "reason",
]

REASON_OPUNTIA = "wrong_class_taxonomy_opuntia_not_dragon_fruit"
REASON_CLEMENTINE_MANDARINE = "wrong_class_taxonomy_clementine_or_mandarine_not_orange"
REASON_DENSU341_CAM_SANH = "densu341_unverified_per_file_source_suspected_citrus_mix_or_noise"
REASON_DUA_GRAYSCALE = "grayscale_image_in_rgb_dataset"
REASON_MIT_UNDER_RES = "under_resolution_min_dim_lt_150px"

DEFAULT_RAW_DOWNLOADS = Path(r"D:\Downloads\fruit_dataset_raw")

RAW_DIR_FOR_CLASS = {
    "mit": "jackfruit",
    "mang_cau": "custard_apple",
    "du_du": "papaya",
    "oi": "guava",
    "vai": "lychee",
    "thanh_long": "dragonfruit",
    "dua": "pineapple",
}

V1_15_CLASSES = [
    "tao",
    "cam_sanh",
    "chuoi",
    "xoai",
    "nho",
    "dau_tay",
    "thanh_long",
    "dua",
    "bo",
    "du_du",
    "oi",
    "vai",
    "mit",
    "mang_cau",
    "sau_rieng",
]


@dataclass(frozen=True)
class SourceInfo:
    source_name: str
    source_filename: str
    sub_label: str | None = None


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    return sha256_bytes(path.read_bytes())


def to_posix_rel(path: Path, base: Path) -> str:
    return path.relative_to(base).as_posix()


def load_hf_parquet_hash_map() -> dict[str, SourceInfo]:
    """Recover exact HuggingFace Fruits-360 / Darthraider sub-labels via SHA-256."""
    hub_dir = Path.home() / ".cache" / "huggingface" / "hub"
    specs = [
        (
            "PedroSampaio/fruits-360",
            "F360",
            "datasets--PedroSampaio--fruits-360",
            "test-00000-of-00001-*.parquet",
        ),
        (
            "darthraider/fruit-ripeness-detection-dataset",
            "DARTH",
            "datasets--darthraider--fruit-ripeness-detection-dataset",
            "train-00000-of-00001*.parquet",
        ),
    ]
    hash_map: dict[str, SourceInfo] = {}
    for repo_id, tag, folder, pattern in specs:
        ds_dir = hub_dir / folder / "snapshots"
        if not ds_dir.exists():
            continue
        parquets = sorted(ds_dir.glob(f"*/data/{pattern}"))
        if not parquets:
            continue
        table = pq.read_table(parquets[-1])
        meta_raw = (
            table.schema.metadata.get(b"huggingface", b"{}")
            if table.schema.metadata
            else b"{}"
        )
        meta = json.loads(meta_raw.decode("utf-8"))
        names = meta.get("info", {}).get("features", {}).get("label", {}).get("names", [])
        labels = table["label"].to_pylist()
        images = table["image"].to_pylist()
        for idx, (im_dict, lbl) in enumerate(zip(images, labels)):
            raw = im_dict["bytes"]
            with Image.open(io.BytesIO(raw)) as im:
                im_rgb = im.convert("RGB").resize((224, 224), Image.BILINEAR)
                buf = io.BytesIO()
                im_rgb.save(buf, format="JPEG", quality=90)
                h = sha256_bytes(buf.getvalue())
            lbl_name = names[lbl] if isinstance(lbl, int) and lbl < len(names) else str(lbl)
            hash_map[h] = SourceInfo(
                source_name=f"hf:{repo_id}",
                source_filename=f"{tag}:{lbl_name}#{idx:05d}",
                sub_label=lbl_name,
            )
    return hash_map


def load_raw_url_lookup(raw_downloads_dir: Path) -> dict[tuple[str, str], str]:
    """Read D:\\Downloads\\fruit_dataset_raw\\*\\src.csv in read-only mode."""
    lookup: dict[tuple[str, str], str] = {}
    if not raw_downloads_dir.exists():
        return lookup
    for folder in sorted(raw_downloads_dir.iterdir()):
        sc = folder / "src.csv"
        if not (folder.is_dir() and sc.exists()):
            continue
        lines = sc.read_text(encoding="utf-8-sig").splitlines()
        if not lines:
            continue
        delim = "\t" if "\t" in lines[0] else ","
        reader = csv.DictReader(lines, delimiter=delim)
        for row in reader:
            fp = (row.get("file_path") or row.get("image_name") or "").strip()
            url = (row.get("url") or row.get("src_url") or "").strip()
            if fp and url:
                lookup[(folder.name, Path(fp).name.lower())] = url
    return lookup


def normalize_source_tag(url: str) -> str:
    if "data.mendeley.com/datasets/" in url:
        ds_part = url.split("data.mendeley.com/datasets/", 1)[1].strip("/")
        return f"mendeley:{ds_part}"
    if "universe.roboflow.com/" in url:
        rf_part = url.split("universe.roboflow.com/", 1)[1].split("/browse", 1)[0].strip("/")
        return f"roboflow:{rf_part}"
    if "kaggle.com/datasets/" in url:
        kg_part = url.split("kaggle.com/datasets/", 1)[1].strip("/")
        return f"kaggle:{kg_part}"
    return url


def load_manifest_lookups(
    datasets_dir: Path, raw_downloads_dir: Path
) -> tuple[dict[str, SourceInfo], dict[str, SourceInfo]]:
    """Load manifest_extracted_local.json and manifest_phase4_sau_rieng.json."""
    url_lookup = load_raw_url_lookup(raw_downloads_dir)

    ext_lookup: dict[str, SourceInfo] = {}
    ext_path = datasets_dir / "manifest_extracted_local.json"
    if ext_path.exists():
        data = json.loads(ext_path.read_text(encoding="utf-8"))
        for item in data.get("files_added", []):
            dest_key = item["dest_path"].replace("\\", "/")
            cls = item["class_id"]
            orig_path = item["original_path"]
            raw_dir = RAW_DIR_FOR_CLASS.get(cls, "")
            orig_base = Path(orig_path).name.lower()
            src_url = url_lookup.get((raw_dir, orig_base)) or item.get("source_url", "local_extracted")
            ext_lookup[dest_key] = SourceInfo(
                source_name=normalize_source_tag(src_url),
                source_filename=orig_path,
                sub_label=item.get("quality"),
            )

    durian_lookup: dict[str, SourceInfo] = {}
    dur_path = datasets_dir / "manifest_phase4_sau_rieng.json"
    if dur_path.exists():
        data = json.loads(dur_path.read_text(encoding="utf-8"))
        for item in data.get("files", []):
            dest_key = item["dest_path"].replace("\\", "/")
            durian_lookup[dest_key] = SourceInfo(
                source_name="durian_dslr_local",
                source_filename=item.get("original_path") or item.get("original_filename", ""),
                sub_label=item.get("specimen_id"),
            )

    return ext_lookup, durian_lookup


def resolve_source_info(
    rel_from_repo: str,
    class_name: str,
    filename: str,
    file_sha256: str,
    hf_map: dict[str, SourceInfo],
    ext_lookup: dict[str, SourceInfo],
    durian_lookup: dict[str, SourceInfo],
) -> SourceInfo:
    if file_sha256 in hf_map:
        return hf_map[file_sha256]
    if rel_from_repo in ext_lookup:
        return ext_lookup[rel_from_repo]
    if rel_from_repo in durian_lookup:
        return durian_lookup[rel_from_repo]
    if f"_{'fresh'}_" in filename or f"_{'rotten'}_" in filename:
        subgroup = "freshoranges" if "_fresh_" in filename else "rottenoranges"
        if class_name == "tao":
            subgroup = "freshapples" if "_fresh_" in filename else "rottenapples"
        elif class_name == "chuoi":
            subgroup = "freshbanana" if "_fresh_" in filename else "rottenbanana"
        return SourceInfo(
            source_name="kaggle_densu341_local_extracted",
            source_filename=f"UNAVAILABLE_PER_FILE_NAME({subgroup}/{rel_from_repo})",
            sub_label=subgroup,
        )
    return SourceInfo(
        source_name="unknown",
        source_filename=filename,
        sub_label=None,
    )


def analyze_image_properties(path: Path) -> dict[str, Any]:
    with Image.open(path) as im:
        width, height = im.size
        raw_mode = im.mode
        rgb = im.convert("RGB")
        arr = np.asarray(rgb, dtype=np.int16)

    channels_equal = bool(
        np.all(arr[:, :, 0] == arr[:, :, 1]) and np.all(arr[:, :, 1] == arr[:, :, 2])
    )
    is_grayscale = raw_mode in {"1", "L", "LA"} or channels_equal
    image_mode = "GRAYSCALE_RGB_CHANNELS_EQUAL" if (raw_mode == "RGB" and channels_equal) else raw_mode

    gray = arr.mean(axis=2).astype(np.float32)
    lap = (
        -4.0 * gray[1:-1, 1:-1]
        + gray[:-2, 1:-1]
        + gray[2:, 1:-1]
        + gray[1:-1, :-2]
        + gray[1:-1, 2:]
    )
    lap_var = float(lap.var())

    med = np.median(
        np.stack(
            [gray[:-2, 1:-1], gray[2:, 1:-1], gray[1:-1, :-2], gray[1:-1, 2:]],
            axis=0,
        ),
        axis=0,
    )
    impulse_ratio = float((np.abs(gray[1:-1, 1:-1] - med) > 25.0).mean())

    # 64-bit difference hash (9x8 grayscale downsample) for within-class candidate screening
    small = Image.fromarray(gray.astype(np.uint8)).resize((9, 8), Image.BILINEAR)
    s_arr = np.asarray(small, dtype=np.int16)
    diff = s_arr[:, 1:] > s_arr[:, :-1]
    dhash = 0
    for bit in diff.flatten():
        dhash = (dhash << 1) | int(bit)

    # Edge replicate / uniform border heuristic
    top_diff = float(np.mean(np.abs(gray[0, :] - gray[4, :])))
    bot_diff = float(np.mean(np.abs(gray[-1, :] - gray[-5, :])))
    left_diff = float(np.mean(np.abs(gray[:, 0] - gray[:, 4])))
    right_diff = float(np.mean(np.abs(gray[:, -1] - gray[:, -5])))
    low_edge_grad = min(top_diff, bot_diff, left_diff, right_diff) < 1.5

    return {
        "width": int(width),
        "height": int(height),
        "raw_mode": raw_mode,
        "image_mode": image_mode,
        "is_grayscale": is_grayscale,
        "lap_var": round(lap_var, 2),
        "impulse_ratio": round(impulse_ratio, 4),
        "low_edge_grad": low_edge_grad,
        "dhash": dhash,
    }


def classify_staging_decision(
    class_name: str,
    src_info: SourceInfo,
    props: dict[str, Any],
) -> tuple[str, str, str]:
    """Return (taxonomy_status, quality_status, reason)."""
    # 1. Exact quality defect groups approved in Checkpoint 1
    if class_name == "dua" and props["is_grayscale"]:
        return ("accepted", "quarantined", REASON_DUA_GRAYSCALE)
    if class_name == "mit" and min(props["width"], props["height"]) < 150:
        return ("accepted", "quarantined", REASON_MIT_UNDER_RES)

    # 2. Taxonomy exclusions / manual review
    if class_name == "thanh_long":
        if src_info.source_name == "hf:PedroSampaio/fruits-360":
            if src_info.sub_label == "Cactus fruit":
                return ("excluded_from_class", "accepted", REASON_OPUNTIA)
            if src_info.sub_label == "Pitahaya Red":
                return ("accepted", "accepted", "verified_hf_fruits360_pitahaya_red")
            return ("needs_manual_review", "accepted", "unverified_hf_thanh_long_sublabel")
        if src_info.source_name == "mendeley:cfchfdpfw5/1":
            # All 80 Mendeley images were directly visually audited as Hylocereus
            return ("accepted", "accepted", "verified_visual_mendeley_hylocereus")
        return ("needs_manual_review", "accepted", "unverified_thanh_long_source")

    if class_name == "cam_sanh":
        if src_info.source_name == "hf:PedroSampaio/fruits-360":
            if src_info.sub_label in {"Clementine", "Mandarine"}:
                return ("excluded_from_class", "accepted", REASON_CLEMENTINE_MANDARINE)
            if src_info.sub_label and "orange" in src_info.sub_label.lower():
                return ("accepted", "accepted", "verified_hf_fruits360_orange")
            return ("needs_manual_review", "accepted", "unverified_hf_cam_sanh_sublabel")
        if src_info.source_name == "kaggle_densu341_local_extracted":
            return ("needs_manual_review", "accepted", REASON_DENSU341_CAM_SANH)
        return ("needs_manual_review", "accepted", "unverified_cam_sanh_source")

    # 3. Remaining classes with verified source mapping stay accepted
    return ("accepted", "accepted", f"verified_source_class_match:{src_info.source_name}")


def compute_staging_relpath(
    taxonomy_status: str,
    quality_status: str,
    class_name: str,
    v1_split: str,
    filename: str,
) -> str:
    if quality_status == "quarantined":
        bucket = "grayscale_dua" if class_name == "dua" else "under_res_150px_mit"
        return f"datasets/fruits_v2/quarantine/{bucket}/{class_name}/{v1_split}/{filename}"
    return f"datasets/fruits_v2/{taxonomy_status}/{class_name}/{v1_split}/{filename}"


def iter_v1_images(v1_root: Path) -> list[tuple[str, str, Path]]:
    items: list[tuple[str, str, Path]] = []
    for split_dir in sorted(p for p in v1_root.iterdir() if p.is_dir()):
        v1_split = split_dir.name
        for cls_dir in sorted(p for p in split_dir.iterdir() if p.is_dir()):
            cls_name = cls_dir.name
            for img_path in sorted(cls_dir.iterdir()):
                if img_path.is_file() and img_path.suffix.lower() in ALLOWED_IMAGE_EXTS:
                    items.append((v1_split, cls_name, img_path))
    return items


def hamming64(a: int, b: int) -> int:
    return (a ^ b).bit_count()


def build_defect_review_candidates(
    records: list[dict[str, Any]], dhash_by_id: dict[str, int], extra_by_id: dict[str, dict[str, Any]]
) -> dict[str, Any]:
    """Identify Checkpoint 4C review candidates WITHOUT quarantining or deleting."""
    low_blur: list[dict[str, Any]] = []
    impulse_noise: list[dict[str, Any]] = []
    edge_border: list[dict[str, Any]] = []
    dhash_by_class: dict[str, list[tuple[str, int]]] = defaultdict(list)

    for rec in records:
        if rec["quality_status"] == "quarantined":
            continue
        img_id = rec["image_id"]
        info = extra_by_id[img_id]
        base = {
            "image_id": img_id,
            "class_name": rec["class_name"],
            "source_name": rec["source_name"],
            "taxonomy_status": rec["taxonomy_status"],
            "staging_path": rec["staging_path"],
        }
        if info["lap_var"] < 25.0:
            low_blur.append({**base, "laplacian_variance": info["lap_var"]})
        if info["impulse_ratio"] >= 0.015:
            impulse_noise.append({**base, "impulse_spike_ratio": info["impulse_ratio"]})
        if info["low_edge_grad"]:
            edge_border.append(base)
        dhash_by_class[rec["class_name"]].append((img_id, dhash_by_id[img_id]))

    near_dup_pairs: list[dict[str, Any]] = []
    for cls_name, pairs in sorted(dhash_by_class.items()):
        n = len(pairs)
        for i in range(n):
            id_a, ha = pairs[i]
            for j in range(i + 1, n):
                id_b, hb = pairs[j]
                dist = hamming64(ha, hb)
                if dist <= 4:
                    near_dup_pairs.append(
                        {
                            "class_name": cls_name,
                            "image_id_a": id_a,
                            "image_id_b": id_b,
                            "dhash_hamming_distance": dist,
                        }
                    )

    return {
        "policy": "Checkpoint 4C review candidates only — NO auto-quarantine and NO deletion performed.",
        "summary_counts": {
            "low_sharpness_blur_lt_25": len(low_blur),
            "impulse_noise_suspects_ge_0_015": len(impulse_noise),
            "low_edge_gradient_padding_or_border_suspects": len(edge_border),
            "within_class_near_duplicate_dhash_le_4_pairs": len(near_dup_pairs),
        },
        "impulse_noise_by_class": dict(Counter(x["class_name"] for x in impulse_noise)),
        "low_sharpness_by_class": dict(Counter(x["class_name"] for x in low_blur)),
        "low_edge_gradient_by_class": dict(Counter(x["class_name"] for x in edge_border)),
        "near_duplicate_pairs_by_class": dict(Counter(x["class_name"] for x in near_dup_pairs)),
        "candidates": {
            "low_sharpness_blur_lt_25": low_blur,
            "impulse_noise_suspects": impulse_noise,
            "low_edge_gradient_or_border_suspects": edge_border,
            "within_class_near_duplicate_dhash_pairs": near_dup_pairs,
        },
    }


def run_staging(repo_root: Path, raw_downloads_dir: Path) -> int:
    v1_root = repo_root / "datasets" / "fruits"
    v2_root = repo_root / "datasets" / "fruits_v2"
    manifests_dir = v2_root / "manifests"

    if not v1_root.exists():
        raise FileNotFoundError(f"V1 dataset root not found: {v1_root}")

    if v2_root.exists() and any(v2_root.iterdir()):
        raise FileExistsError(
            f"Refusing to run: staging directory '{v2_root}' already exists and is non-empty. "
            "Use --verify-only to validate existing staging without overwriting."
        )

    hf_map = load_hf_parquet_hash_map()
    ext_lookup, durian_lookup = load_manifest_lookups(repo_root / "datasets", raw_downloads_dir)

    v1_items = iter_v1_images(v1_root)
    if not v1_items:
        raise RuntimeError(f"No images found under {v1_root}")

    records: list[dict[str, Any]] = []
    dhash_by_id: dict[str, int] = {}
    extra_by_id: dict[str, dict[str, Any]] = {}
    seen_targets: set[Path] = set()

    for v1_split, cls_name, src_path in v1_items:
        rel_src = to_posix_rel(src_path, repo_root)
        file_sha = sha256_file(src_path)
        src_info = resolve_source_info(
            rel_src, cls_name, src_path.name, file_sha, hf_map, ext_lookup, durian_lookup
        )
        props = analyze_image_properties(src_path)
        tax_status, qual_status, reason = classify_staging_decision(cls_name, src_info, props)

        if tax_status not in ALLOWED_TAXONOMY_STATUS:
            raise ValueError(f"Invalid taxonomy_status {tax_status!r} for {rel_src}")
        if qual_status not in ALLOWED_QUALITY_STATUS:
            raise ValueError(f"Invalid quality_status {qual_status!r} for {rel_src}")

        rel_dst = compute_staging_relpath(tax_status, qual_status, cls_name, v1_split, src_path.name)
        abs_dst = repo_root / rel_dst

        if abs_dst in seen_targets or abs_dst.exists():
            raise FileExistsError(f"Collision or existing destination detected: {abs_dst}")
        seen_targets.add(abs_dst)

        abs_dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src_path, abs_dst)
        copied_sha = sha256_file(abs_dst)
        if copied_sha != file_sha:
            raise RuntimeError(f"SHA-256 mismatch after copy for {rel_src} -> {rel_dst}")

        img_id = f"{v1_split}/{cls_name}/{src_path.name}"
        dhash_by_id[img_id] = props["dhash"]
        extra_by_id[img_id] = props
        records.append(
            {
                "image_id": img_id,
                "class_name": cls_name,
                "source_name": src_info.source_name,
                "source_filename": src_info.source_filename,
                "source_path": rel_src,
                "staging_path": rel_dst,
                "sha256": file_sha,
                "width": props["width"],
                "height": props["height"],
                "image_mode": props["image_mode"],
                "taxonomy_status": tax_status,
                "quality_status": qual_status,
                "reason": reason,
            }
        )

    manifests_dir.mkdir(parents=True, exist_ok=True)
    manifest_csv_path = manifests_dir / "staging_manifest.csv"
    with manifest_csv_path.open("w", encoding="utf-8", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=MANIFEST_COLUMNS)
        writer.writeheader()
        writer.writerows(records)

    defect_report = build_defect_review_candidates(records, dhash_by_id, extra_by_id)
    (manifests_dir / "defect_review_candidates.json").write_text(
        json.dumps(defect_report, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    per_class: dict[str, dict[str, int]] = defaultdict(
        lambda: {
            "total": 0,
            "accepted": 0,
            "needs_manual_review": 0,
            "excluded_from_class": 0,
            "quarantined": 0,
        }
    )
    for rec in records:
        c = per_class[rec["class_name"]]
        c["total"] += 1
        if rec["quality_status"] == "quarantined":
            c["quarantined"] += 1
        else:
            c[rec["taxonomy_status"]] += 1

    summary = {
        "v1_total_images": len(v1_items),
        "v2_staged_total_images": len(records),
        "taxonomy_status_counts": dict(Counter(r["taxonomy_status"] for r in records)),
        "quality_status_counts": dict(Counter(r["quality_status"] for r in records)),
        "reason_counts": dict(Counter(r["reason"] for r in records)),
        "source_name_counts": dict(Counter(r["source_name"] for r in records)),
        "v1_15_classes_subset_total": sum(
            c["total"] for cls, c in per_class.items() if cls in V1_15_CLASSES
        ),
        "per_class": dict(sorted(per_class.items())),
        "manifest_csv": to_posix_rel(manifest_csv_path, repo_root),
        "defect_review_candidates_json": to_posix_rel(
            manifests_dir / "defect_review_candidates.json", repo_root
        ),
    }
    (manifests_dir / "staging_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary["taxonomy_status_counts"], ensure_ascii=False))
    print(json.dumps(summary["quality_status_counts"], ensure_ascii=False))
    print(f"Staging completed: {len(records)} images written cleanly to {v2_root}")
    return 0


def verify_staging(repo_root: Path) -> int:
    """Strictly READ-ONLY verification of datasets/fruits_v2 vs datasets/fruits."""
    v1_root = repo_root / "datasets" / "fruits"
    v2_root = repo_root / "datasets" / "fruits_v2"
    manifest_csv_path = v2_root / "manifests" / "staging_manifest.csv"

    if not v2_root.exists() or not manifest_csv_path.exists():
        print(f"ERROR: Missing staging directory or manifest at {manifest_csv_path}", file=sys.stderr)
        return 1

    with manifest_csv_path.open("r", encoding="utf-8", newline="") as fp:
        reader = csv.DictReader(fp)
        if reader.fieldnames != MANIFEST_COLUMNS:
            print(f"ERROR: Manifest columns mismatch: {reader.fieldnames}", file=sys.stderr)
            return 1
        rows = list(reader)

    v1_items = iter_v1_images(v1_root)
    v1_rel_set = {to_posix_rel(p, repo_root): p for _, _, p in v1_items}

    staged_files = {
        to_posix_rel(p, repo_root)
        for p in sorted(v2_root.rglob("*"))
        if p.is_file() and p.suffix.lower() in ALLOWED_IMAGE_EXTS
    }

    manifest_src_set: set[str] = set()
    manifest_dst_set: set[str] = set()
    sha_mismatches = 0
    invalid_status = 0

    for row in rows:
        src_rel = row["source_path"]
        dst_rel = row["staging_path"]
        manifest_src_set.add(src_rel)
        manifest_dst_set.add(dst_rel)

        if row["taxonomy_status"] not in ALLOWED_TAXONOMY_STATUS:
            invalid_status += 1
        if row["quality_status"] not in ALLOWED_QUALITY_STATUS:
            invalid_status += 1

        src_abs = repo_root / src_rel
        dst_abs = repo_root / dst_rel
        if not src_abs.exists() or not dst_abs.exists():
            sha_mismatches += 1
            continue
        src_sha = sha256_file(src_abs)
        dst_sha = sha256_file(dst_abs)
        if src_sha != row["sha256"] or dst_sha != row["sha256"]:
            sha_mismatches += 1

    opuntia = sum(1 for r in rows if r["reason"] == REASON_OPUNTIA and r["taxonomy_status"] == "excluded_from_class")
    citrus_ex = sum(1 for r in rows if r["reason"] == REASON_CLEMENTINE_MANDARINE and r["taxonomy_status"] == "excluded_from_class")
    dua_gray = sum(1 for r in rows if r["reason"] == REASON_DUA_GRAYSCALE and r["quality_status"] == "quarantined")
    mit_small = sum(1 for r in rows if r["reason"] == REASON_MIT_UNDER_RES and r["quality_status"] == "quarantined")
    total_quar = sum(1 for r in rows if r["quality_status"] == "quarantined")

    checks = {
        "v1_equals_manifest_count": len(v1_rel_set) == len(rows) and set(v1_rel_set) == manifest_src_set,
        "staged_files_equal_manifest": staged_files == manifest_dst_set,
        "zero_sha256_mismatch": sha_mismatches == 0,
        "zero_invalid_status": invalid_status == 0,
        "exact_166_opuntia_excluded": opuntia == 166,
        "exact_220_clementine_mandarine_excluded": citrus_ex == 220,
        "exact_10_dua_grayscale_quarantined": dua_gray == 10,
        "exact_3_mit_under_150px_quarantined": mit_small == 3,
        "zero_unapproved_quarantines": total_quar == 13,
    }
    report = {
        "v1_count": len(v1_rel_set),
        "manifest_rows": len(rows),
        "staged_image_count": len(staged_files),
        "sha_mismatches": sha_mismatches,
        "counts": {
            "opuntia_excluded": opuntia,
            "clementine_mandarine_excluded": citrus_ex,
            "dua_grayscale_quarantined": dua_gray,
            "mit_under_150px_quarantined": mit_small,
            "total_quarantined": total_quar,
        },
        "checks": checks,
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if all(checks.values()) else 1


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare and verify Golden Time AI V2 dataset staging.")
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=Path(__file__).resolve().parent.parent,
        help="Path to golden-time-ai repository root.",
    )
    parser.add_argument(
        "--raw-downloads-dir",
        type=Path,
        default=DEFAULT_RAW_DOWNLOADS,
        help="Read-only path to raw Downloads metadata directory.",
    )
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Read-only validation of existing datasets/fruits_v2 staging.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    repo_root = args.repo_root.resolve()
    if args.verify_only:
        return verify_staging(repo_root)
    return run_staging(repo_root, args.raw_downloads_dir)


if __name__ == "__main__":
    raise SystemExit(main())
