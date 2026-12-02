"""Comprehensive unit & integration tests for Golden Time AI V2 Dataset Builder."""

from __future__ import annotations

import csv
import hashlib
import json
import os
from pathlib import Path

import pytest
from PIL import Image

from app.schemas.dataset_contract_v3 import DatasetSplit
from training.v2_dataset_builder import (
    BASELINE_15_CLASSES,
    DARTHRAIDER_SOURCE_ID,
    DEFAULT_MANUAL_GROUPS_DURIAN,
    DEFAULT_PROVENANCE_REGISTRY,
    DENSU341_SOURCE_ID,
    DURIAN_LOCAL_SOURCE_ID,
    EXIT_BLOCKED,
    EXIT_FAILED,
    EXIT_SUCCESS,
    FRUITS_360_SOURCE_ID,
    MANDATORY_OWNER_REVIEW_SOURCES,
    MANUAL_GROUPS_SIDECAR_SCHEMA_VERSION,
    OUTPUT_MANIFEST_COLUMNS,
    PROVENANCE_REGISTRY_SCHEMA_VERSION,
    REQUIRED_STAGING_COLUMNS,
    STATUS_BLOCKED,
    STATUS_BUILD_PASS,
    STATUS_FAILED,
    STATUS_TRAINING_READY,
    STATUS_VALIDATION_PASS,
    atomic_write_manifest_pair,
    load_manual_group_specs,
    load_provenance_registry,
    main as builder_main,
    resolve_staging_image_path,
    run_build_manifest,
    run_training_preflight,
    run_validate,
    BuilderFailureError,
)
from training.v2_manifest_dataset import ManifestImageDataset


def _make_img(
    path: Path,
    color: tuple[int, int, int] = (200, 50, 40),
    size: tuple[int, int] = (224, 224),
    accent: tuple[int, int, int] | None = None,
) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    im = Image.new("RGB", size, color)
    if accent is not None:
        # Paint a crisp high-contrast corner block so JPEG 4:2:0 subsampling stays unique
        for x in range(16):
            for y in range(16):
                im.putpixel((x, y), accent)
    im.save(path, format="JPEG", quality=92)
    return hashlib.sha256(path.read_bytes()).hexdigest()


_REPO_PROVENANCE_TEMPLATE = (
    Path(__file__).resolve().parent.parent / DEFAULT_PROVENANCE_REGISTRY
)


def _write_companion_provenance_registry(
    manifest_path: Path, rows: list[dict]
) -> Path:
    if manifest_path.parent.name == "manifests":
        reg_path = manifest_path.parent / "source_provenance_registry.json"
    else:
        reg_path = manifest_path.parent / DEFAULT_PROVENANCE_REGISTRY
    reg_path.parent.mkdir(parents=True, exist_ok=True)

    template = json.loads(_REPO_PROVENANCE_TEMPLATE.read_text(encoding="utf-8"))
    by_id: dict[str, dict] = {
        entry["source_id"]: dict(entry) for entry in template["sources"]
    }
    if reg_path.exists():
        existing = json.loads(reg_path.read_text(encoding="utf-8"))
        for entry in existing.get("sources", []):
            by_id.setdefault(entry["source_id"], entry)

    for row in rows:
        sid = str(row.get("source_name") or "").strip()
        if sid and sid not in by_id:
            by_id[sid] = {
                "source_id": sid,
                "source_origin": "EXTERNAL_TEST_FIXTURE",
                "source_url": "UNKNOWN",
                "mirror_url": None,
                "upstream_url": "UNKNOWN",
                "mirror_license": None,
                "upstream_license": "UNKNOWN",
                "attribution": "UNKNOWN",
                "owner_decision": "STANDARD",
                "source_lock_policy": "NONE",
                "allowed_splits": ["TRAIN", "VAL", "TEST"],
                "rights_clearance_status": "UNKNOWN",
                "uploader_rights_status": "UNVERIFIED",
                "evidence_status": "TEST_FIXTURE_UNVERIFIED",
                "unresolved_questions": ["Synthetic test fixture source."],
            }

    payload = {
        "schema_version": PROVENANCE_REGISTRY_SCHEMA_VERSION,
        "governance_note": template.get("governance_note", "Test provenance fixture."),
        "sources": [by_id[k] for k in sorted(by_id)],
    }
    reg_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return reg_path


def _write_staging_csv(
    path: Path,
    rows: list[dict],
    extra_cols: tuple[str, ...] = (),
    *,
    write_registry: bool = True,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    cols = list(REQUIRED_STAGING_COLUMNS) + list(extra_cols)
    with path.open("w", encoding="utf-8", newline="") as fp:
        w = csv.DictWriter(fp, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    if write_registry:
        _write_companion_provenance_registry(path, rows)


def _make_row(
    repo: Path,
    img_id: str,
    cls_name: str,
    source_name: str = "durian_dslr_local",
    source_filename: str = "orig.jpg",
    tax_status: str = "accepted",
    qual_status: str = "accepted",
    specimen_id: str = "",
    capture_session_id: str = "",
    duplicate_group_id: str = "",
    rights_clearance: str = "",
    color: tuple[int, int, int] | None = None,
    rel_override: str | None = None,
) -> dict:
    fname = Path(img_id).name
    rel = rel_override or f"datasets/fruits_v2/accepted/{cls_name}/train/{fname}"
    accent: tuple[int, int, int] | None = None
    if color is None:
        digest = hashlib.sha256(f"{cls_name}:{img_id}:{rel}".encode("utf-8")).digest()
        color = (digest[0], digest[1], digest[2])
        accent = (digest[3], digest[4], digest[5])
    sha = _make_img(repo / rel, color=color, accent=accent)
    row = {
        "image_id": img_id,
        "class_name": cls_name,
        "source_name": source_name,
        "source_filename": source_filename,
        "source_path": f"datasets/fruits/train/{cls_name}/{fname}",
        "staging_path": rel,
        "sha256": sha,
        "width": "224",
        "height": "224",
        "image_mode": "RGB",
        "taxonomy_status": tax_status,
        "quality_status": qual_status,
        "reason": "test_fixture",
    }
    if specimen_id:
        row["specimen_id"] = specimen_id
    if capture_session_id:
        row["capture_session_id"] = capture_session_id
    if duplicate_group_id:
        row["duplicate_group_id"] = duplicate_group_id
    if rights_clearance:
        row["rights_clearance_status"] = rights_clearance
    return row


def _build_valid_subset_fixture(repo: Path, classes: tuple[str, ...] = ("tao", "chuoi")) -> Path:
    rows = []
    extra = ("specimen_id", "capture_session_id", "duplicate_group_id", "rights_clearance_status")
    for ci, cls in enumerate(classes):
        for g in range(1, 5):
            r = _make_row(
                repo,
                f"train/{cls}/{cls}_{g:02d}.jpg",
                cls,
                source_name="durian_dslr_local",
                source_filename=f"{cls}_raw_{g}.jpg",
                specimen_id=f"{cls}_spec_{g}",
            )
            r.setdefault("specimen_id", f"{cls}_spec_{g}")
            r.setdefault("capture_session_id", "")
            r.setdefault("duplicate_group_id", "")
            r.setdefault("rights_clearance_status", "")
            rows.append(r)
    manifest = repo / "datasets" / "fruits_v2" / "manifests" / "staging_manifest.csv"
    _write_staging_csv(manifest, rows, extra_cols=extra)
    return manifest


def _read_built_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as fp:
        return list(csv.DictReader(fp))


# 1. Valid manifest passes validate
def test_01_valid_manifest_passes_validate(tmp_path: Path) -> None:
    manifest = _build_valid_subset_fixture(tmp_path, ("tao", "chuoi"))
    code, payload = run_validate(tmp_path, manifest, classes=("tao", "chuoi"))
    assert code == EXIT_SUCCESS
    assert payload["status"] == STATUS_VALIDATION_PASS
    assert payload["eligible_rows"] == 8


# 2. Missing image file fails
def test_02_missing_image_file_fails(tmp_path: Path) -> None:
    manifest = _build_valid_subset_fixture(tmp_path, ("tao",))
    (tmp_path / "datasets/fruits_v2/accepted/tao/train/tao_01.jpg").unlink()
    code, payload = run_validate(tmp_path, manifest, classes=("tao",))
    assert code == EXIT_FAILED
    assert payload["status"] == STATUS_FAILED
    assert "Missing staging image file" in payload["error"]


# 3. SHA mismatch fails
def test_03_sha_mismatch_fails(tmp_path: Path) -> None:
    manifest = _build_valid_subset_fixture(tmp_path, ("tao",))
    (tmp_path / "datasets/fruits_v2/accepted/tao/train/tao_01.jpg").write_bytes(b"corrupted")
    code, payload = run_validate(tmp_path, manifest, classes=("tao",))
    assert code == EXIT_FAILED
    assert payload["status"] == STATUS_FAILED
    assert "SHA-256 mismatch" in payload["error"]


# 4 & 5 & 6. Taxonomy rejected / Quality rejected / Dual eligibility gate
def test_04_05_06_dual_eligibility_gate_excludes_partial_accepted(tmp_path: Path) -> None:
    rows = []
    extra = ("specimen_id",)
    for g in range(1, 5):
        r = _make_row(tmp_path, f"train/tao/tao_{g}.jpg", "tao", specimen_id=f"sp_{g}")
        r.setdefault("specimen_id", f"sp_{g}")
        rows.append(r)
    # 4. Taxonomy excluded/manual review even when quality is accepted
    r_tax_ex = _make_row(
        tmp_path, "train/tao/tao_ex.jpg", "tao", tax_status="excluded_from_class", qual_status="accepted",
        specimen_id="sp_ex", rel_override="datasets/fruits_v2/excluded_from_class/tao/train/tao_ex.jpg"
    )
    r_tax_rev = _make_row(
        tmp_path, "train/tao/tao_rev.jpg", "tao", tax_status="needs_manual_review", qual_status="accepted",
        specimen_id="sp_rev", rel_override="datasets/fruits_v2/needs_manual_review/tao/train/tao_rev.jpg"
    )
    # 5. Quality quarantined even when taxonomy is accepted
    r_qual_q = _make_row(
        tmp_path, "train/tao/tao_q.jpg", "tao", tax_status="accepted", qual_status="quarantined",
        specimen_id="sp_q", rel_override="datasets/fruits_v2/quarantine/tao/train/tao_q.jpg"
    )
    rows.extend([r_tax_ex, r_tax_rev, r_qual_q])
    manifest = tmp_path / "datasets/fruits_v2/manifests/staging_manifest.csv"
    _write_staging_csv(manifest, rows, extra_cols=extra)

    out_csv = tmp_path / "datasets/fruits_v2/manifests/v2_split_manifest.csv"
    out_json = tmp_path / "datasets/fruits_v2/manifests/v2_split_summary.json"
    code, payload = run_build_manifest(tmp_path, manifest, out_csv, out_json, classes=("tao",))
    assert code == EXIT_SUCCESS
    assert payload["total_assigned_rows"] == 4
    built_ids = {r["staging_image_id"] for r in _read_built_rows(out_csv)}
    assert built_ids.isdisjoint({"train/tao/tao_ex.jpg", "train/tao/tao_rev.jpg", "train/tao/tao_q.jpg"})


# 7. Same specimen grouped together
def test_07_same_specimen_shares_split_and_group(tmp_path: Path) -> None:
    rows = []
    extra = ("specimen_id",)
    for idx in (1, 2):
        r = _make_row(tmp_path, f"train/tao/tao_s1_{idx}.jpg", "tao", specimen_id="SPEC_A")
        rows.append(r)
    for g in (2, 3):
        rows.append(_make_row(tmp_path, f"train/tao/tao_s{g}.jpg", "tao", specimen_id=f"SPEC_{g}"))
    manifest = tmp_path / "datasets/fruits_v2/manifests/staging_manifest.csv"
    _write_staging_csv(manifest, rows, extra_cols=extra)
    out_csv = tmp_path / "datasets/fruits_v2/manifests/v2_split_manifest.csv"
    out_json = tmp_path / "datasets/fruits_v2/manifests/v2_split_summary.json"
    code, _ = run_build_manifest(tmp_path, manifest, out_csv, out_json, classes=("tao",))
    assert code == EXIT_SUCCESS
    built = {r["staging_image_id"]: r for r in _read_built_rows(out_csv)}
    assert built["train/tao/tao_s1_1.jpg"]["split_group_id"] == built["train/tao/tao_s1_2.jpg"]["split_group_id"]
    assert built["train/tao/tao_s1_1.jpg"]["dataset_split"] == built["train/tao/tao_s1_2.jpg"]["dataset_split"]


# 8. Same duplicate_group_id grouped together
def test_08_same_duplicate_group_id_shares_split(tmp_path: Path) -> None:
    extra = ("duplicate_group_id",)
    rows = [
        _make_row(tmp_path, "train/tao/t1.jpg", "tao", duplicate_group_id="DUP_1"),
        _make_row(tmp_path, "train/tao/t2.jpg", "tao", duplicate_group_id="DUP_1"),
        _make_row(tmp_path, "train/tao/t3.jpg", "tao", duplicate_group_id="DUP_2"),
        _make_row(tmp_path, "train/tao/t4.jpg", "tao", duplicate_group_id="DUP_3"),
    ]
    manifest = tmp_path / "datasets/fruits_v2/manifests/staging_manifest.csv"
    _write_staging_csv(manifest, rows, extra_cols=extra)
    out_csv = tmp_path / "datasets/fruits_v2/manifests/v2_split_manifest.csv"
    out_json = tmp_path / "datasets/fruits_v2/manifests/v2_split_summary.json"
    code, _ = run_build_manifest(tmp_path, manifest, out_csv, out_json, classes=("tao",))
    assert code == EXIT_SUCCESS
    built = {r["staging_image_id"]: r for r in _read_built_rows(out_csv)}
    assert built["train/tao/t1.jpg"]["split_group_id"] == built["train/tao/t2.jpg"]["split_group_id"]
    assert built["train/tao/t1.jpg"]["dataset_split"] == built["train/tao/t2.jpg"]["dataset_split"]


# 9. Manual group grouped together
def test_09_manual_group_assigned_together(tmp_path: Path) -> None:
    rows = [_make_row(tmp_path, f"train/tao/t{i}.jpg", "tao") for i in range(1, 5)]
    manifest = tmp_path / "datasets/fruits_v2/manifests/staging_manifest.csv"
    _write_staging_csv(manifest, rows)
    mg_path = tmp_path / "manual_groups.json"
    mg_path.write_text(
        json.dumps(
            {
                "clusters": [
                    {"manual_cluster_id": "mc_1", "approved_by": "owner", "image_ids": ["train/tao/t1.jpg", "train/tao/t2.jpg"]},
                    {"manual_cluster_id": "mc_2", "approved_by": "owner", "image_ids": ["train/tao/t3.jpg"]},
                    {"manual_cluster_id": "mc_3", "approved_by": "owner", "image_ids": ["train/tao/t4.jpg"]},
                ]
            }
        ),
        encoding="utf-8",
    )
    out_csv = tmp_path / "datasets/fruits_v2/manifests/v2_split_manifest.csv"
    out_json = tmp_path / "datasets/fruits_v2/manifests/v2_split_summary.json"
    code, _ = run_build_manifest(tmp_path, manifest, out_csv, out_json, manual_groups_path=mg_path, classes=("tao",))
    assert code == EXIT_SUCCESS
    built = {r["staging_image_id"]: r for r in _read_built_rows(out_csv)}
    assert built["train/tao/t1.jpg"]["group_policy_status"] == "MANUAL_GROUPED"
    assert built["train/tao/t1.jpg"]["split_group_id"] == built["train/tao/t2.jpg"]["split_group_id"]
    assert built["train/tao/t1.jpg"]["dataset_split"] == built["train/tao/t2.jpg"]["dataset_split"]


# 10 & 11. capture_session_id and source_id NEVER create automatic edges
def test_10_11_capture_session_and_source_id_never_auto_merge(tmp_path: Path) -> None:
    extra = ("specimen_id", "capture_session_id")
    rows = [
        _make_row(tmp_path, f"train/tao/t{i}.jpg", "tao", source_name="durian_dslr_local",
                  specimen_id=f"spec_{i}", capture_session_id="SAME_SESSION_27_09")
        for i in range(1, 4)
    ]
    manifest = tmp_path / "datasets/fruits_v2/manifests/staging_manifest.csv"
    _write_staging_csv(manifest, rows, extra_cols=extra)
    out_csv = tmp_path / "datasets/fruits_v2/manifests/v2_split_manifest.csv"
    out_json = tmp_path / "datasets/fruits_v2/manifests/v2_split_summary.json"
    code, _ = run_build_manifest(tmp_path, manifest, out_csv, out_json, classes=("tao",))
    assert code == EXIT_SUCCESS
    built = _read_built_rows(out_csv)
    assert len({r["split_group_id"] for r in built}) == 3
    assert {r["dataset_split"] for r in built} == {"TRAIN", "VAL", "TEST"}


# 12. Connected component transitive: A-B specimen, B-C duplicate -> A, B, C same group & split
def test_12_transitive_union_find_merges_a_b_c(tmp_path: Path) -> None:
    extra = ("specimen_id", "duplicate_group_id")
    r_a = _make_row(tmp_path, "train/tao/a.jpg", "tao", specimen_id="SPEC_AB")
    r_b = _make_row(tmp_path, "train/tao/b.jpg", "tao", specimen_id="SPEC_AB", duplicate_group_id="DUP_BC")
    r_c = _make_row(tmp_path, "train/tao/c.jpg", "tao", duplicate_group_id="DUP_BC")
    r_d = _make_row(tmp_path, "train/tao/d.jpg", "tao", specimen_id="SPEC_OTHER1")
    r_e = _make_row(tmp_path, "train/tao/e.jpg", "tao", specimen_id="SPEC_OTHER2")
    for r in (r_a, r_b, r_c, r_d, r_e):
        r.setdefault("specimen_id", "")
        r.setdefault("duplicate_group_id", "")
    manifest = tmp_path / "datasets/fruits_v2/manifests/staging_manifest.csv"
    _write_staging_csv(manifest, [r_a, r_b, r_c, r_d, r_e], extra_cols=extra)
    out_csv = tmp_path / "datasets/fruits_v2/manifests/v2_split_manifest.csv"
    out_json = tmp_path / "datasets/fruits_v2/manifests/v2_split_summary.json"
    code, _ = run_build_manifest(tmp_path, manifest, out_csv, out_json, classes=("tao",))
    assert code == EXIT_SUCCESS
    built = {r["staging_image_id"]: r for r in _read_built_rows(out_csv)}
    gids = {built[k]["split_group_id"] for k in ("train/tao/a.jpg", "train/tao/b.jpg", "train/tao/c.jpg")}
    splits = {built[k]["dataset_split"] for k in ("train/tao/a.jpg", "train/tao/b.jpg", "train/tao/c.jpg")}
    assert len(gids) == 1
    assert len(splits) == 1


# 13. Conflicting class inside component fails
def test_13_conflicting_class_inside_component_fails(tmp_path: Path) -> None:
    extra = ("specimen_id",)
    rows = [
        _make_row(tmp_path, "train/tao/a.jpg", "tao", specimen_id="SHARED_SPEC"),
        _make_row(tmp_path, "train/chuoi/b.jpg", "chuoi", specimen_id="SHARED_SPEC"),
    ]
    manifest = tmp_path / "datasets/fruits_v2/manifests/staging_manifest.csv"
    _write_staging_csv(manifest, rows, extra_cols=extra)
    code, payload = run_validate(tmp_path, manifest, classes=("tao", "chuoi"))
    assert code == EXIT_FAILED
    assert payload["status"] == STATUS_FAILED
    assert "Conflicting classes" in payload["error"]


# 14 & 15. GROUP_UNKNOWN blocked from VAL/TEST & only allowed TRAIN when Owner-approved
def test_14_15_group_unknown_blocked_unless_owner_approved_train_only(tmp_path: Path) -> None:
    extra = ("specimen_id",)
    # Verified eval groups for VAL & TEST + unapproved GROUP_UNKNOWN source
    rows = [
        _make_row(tmp_path, "train/tao/v1.jpg", "tao", source_name="verified_src", specimen_id="sp_1"),
        _make_row(tmp_path, "train/tao/v2.jpg", "tao", source_name="verified_src", specimen_id="sp_2"),
        _make_row(tmp_path, "train/tao/u1.jpg", "tao", source_name="custom_unknown_src"),
    ]
    for r in rows:
        r.setdefault("specimen_id", "")
    manifest = tmp_path / "datasets/fruits_v2/manifests/staging_manifest.csv"
    _write_staging_csv(manifest, rows, extra_cols=extra)

    # Without policy approval -> BLOCKED (Exit 2) and writes zero outputs
    out_csv = tmp_path / "datasets/fruits_v2/manifests/v2_split_manifest.csv"
    out_json = tmp_path / "datasets/fruits_v2/manifests/v2_split_summary.json"
    code, payload = run_build_manifest(tmp_path, manifest, out_csv, out_json, classes=("tao",))
    assert code == EXIT_BLOCKED
    assert payload["status"] == STATUS_BLOCKED
    assert not out_csv.exists() and not out_json.exists()

    # With explicit owner_approved_train_only_sources -> allowed ONLY in TRAIN, NEVER in VAL/TEST
    pol_path = tmp_path / "policy.json"
    pol_path.write_text(
        json.dumps({"owner_approved_train_only_sources": ["custom_unknown_src"]}),
        encoding="utf-8",
    )
    code, payload = run_build_manifest(
        tmp_path, manifest, out_csv, out_json, source_policy_path=pol_path, classes=("tao",)
    )
    assert code == EXIT_SUCCESS
    built = {r["staging_image_id"]: r for r in _read_built_rows(out_csv)}
    u_row = built["train/tao/u1.jpg"]
    assert u_row["group_policy_status"] == "GROUP_UNKNOWN"
    assert u_row["split_group_id"] == ""
    assert u_row["dataset_split"] == "TRAIN"
    assert u_row["source_lock_policy"] == "OWNER_APPROVED_TRAIN_ONLY"


# 16. Fruits-360 only in TRAIN, never VAL/TEST
def test_16_fruits_360_train_only(tmp_path: Path) -> None:
    extra = ("specimen_id",)
    rows = [
        _make_row(tmp_path, "train/nho/f1.jpg", "nho", source_name=FRUITS_360_SOURCE_ID),
        _make_row(tmp_path, "train/nho/f2.jpg", "nho", source_name=FRUITS_360_SOURCE_ID),
        _make_row(tmp_path, "train/nho/r1.jpg", "nho", source_name="real_field", specimen_id="nho_sp1"),
        _make_row(tmp_path, "train/nho/r2.jpg", "nho", source_name="real_field", specimen_id="nho_sp2"),
    ]
    for r in rows:
        r.setdefault("specimen_id", "")
    manifest = tmp_path / "datasets/fruits_v2/manifests/staging_manifest.csv"
    _write_staging_csv(manifest, rows, extra_cols=extra)
    out_csv = tmp_path / "datasets/fruits_v2/manifests/v2_split_manifest.csv"
    out_json = tmp_path / "datasets/fruits_v2/manifests/v2_split_summary.json"
    code, _ = run_build_manifest(tmp_path, manifest, out_csv, out_json, classes=("nho",))
    assert code == EXIT_SUCCESS
    for r in _read_built_rows(out_csv):
        if r["source_id"] == FRUITS_360_SOURCE_ID:
            assert r["dataset_split"] == "TRAIN"
            assert r["group_policy_status"] == "SOURCE_LOCKED"


# 17. Source-held-out policy conflict fails cleanly
def test_17_source_held_out_conflict_fails(tmp_path: Path) -> None:
    manifest = _build_valid_subset_fixture(tmp_path, ("tao",))
    pol_path = tmp_path / "bad_policy.json"
    # Assign Fruits-360 to VAL -> conflict!
    pol_path.write_text(
        json.dumps(
            {
                "source_held_out_rules": {
                    "tao": {
                        "train_sources": ["durian_dslr_local"],
                        "val_sources": [FRUITS_360_SOURCE_ID],
                        "test_sources": [],
                        "verified_independent": True,
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    code, payload = run_validate(tmp_path, manifest, source_policy_path=pol_path, classes=("tao",))
    assert code == EXIT_FAILED
    assert payload["status"] == STATUS_FAILED


# 18. Manual group with nonexistent image_id fails
def test_18_manual_group_nonexistent_image_id_fails(tmp_path: Path) -> None:
    manifest = _build_valid_subset_fixture(tmp_path, ("tao",))
    mg_path = tmp_path / "bad_mg.json"
    mg_path.write_text(
        json.dumps(
            {"clusters": [{"manual_cluster_id": "mc_x", "approved_by": "owner", "image_ids": ["train/tao/does_not_exist.jpg"]}]}
        ),
        encoding="utf-8",
    )
    code, payload = run_validate(tmp_path, manifest, manual_groups_path=mg_path, classes=("tao",))
    assert code == EXIT_FAILED
    assert "nonexistent image_id" in payload["error"]


# 19. Stable deterministic split_group_id & splits independent of row ordering
def test_19_deterministic_split_group_id_order_independent(tmp_path: Path) -> None:
    repo_a = tmp_path / "a"
    repo_b = tmp_path / "b"
    m_a = _build_valid_subset_fixture(repo_a, ("tao",))
    m_b = _build_valid_subset_fixture(repo_b, ("tao",))

    # Reverse CSV rows in repo_b
    with m_b.open("r", encoding="utf-8") as fp:
        r = csv.DictReader(fp)
        cols = tuple(r.fieldnames or ())
        rev_rows = list(reversed(list(r)))
    _write_staging_csv(m_b, rev_rows, extra_cols=cols[len(REQUIRED_STAGING_COLUMNS):])

    out_a_csv = repo_a / "datasets/fruits_v2/manifests/v2_split_manifest.csv"
    out_a_json = repo_a / "datasets/fruits_v2/manifests/v2_split_summary.json"
    out_b_csv = repo_b / "datasets/fruits_v2/manifests/v2_split_manifest.csv"
    out_b_json = repo_b / "datasets/fruits_v2/manifests/v2_split_summary.json"
    assert run_build_manifest(repo_a, m_a, out_a_csv, out_a_json, seed=42, classes=("tao",))[0] == EXIT_SUCCESS
    assert run_build_manifest(repo_b, m_b, out_b_csv, out_b_json, seed=42, classes=("tao",))[0] == EXIT_SUCCESS

    map_a = {r["staging_image_id"]: (r["split_group_id"], r["dataset_split"]) for r in _read_built_rows(out_a_csv)}
    map_b = {r["staging_image_id"]: (r["split_group_id"], r["dataset_split"]) for r in _read_built_rows(out_b_csv)}
    assert map_a == map_b


# 20, 21, 22. V3 uppercase split, staging_image_id != content_id, Rights UNKNOWN preserved
def test_20_21_22_v3_uppercase_content_id_and_rights_preserved(tmp_path: Path) -> None:
    manifest = _build_valid_subset_fixture(tmp_path, ("tao",))
    out_csv = tmp_path / "datasets/fruits_v2/manifests/v2_split_manifest.csv"
    out_json = tmp_path / "datasets/fruits_v2/manifests/v2_split_summary.json"
    code, _ = run_build_manifest(tmp_path, manifest, out_csv, out_json, classes=("tao",))
    assert code == EXIT_SUCCESS
    v3_valid_splits = {DatasetSplit.TRAIN.value, DatasetSplit.VAL.value, DatasetSplit.TEST.value}
    for r in _read_built_rows(out_csv):
        assert r["dataset_split"] in v3_valid_splits
        assert r["staging_image_id"] != r["content_id"]
        assert r["content_id"] == f"img_{r['sha256']}"
        assert r["rights_clearance_status"] == "UNKNOWN"
        assert r["uploader_rights_status"] == "UNVERIFIED"


# 23 & 24. Build blocked creates no output; default no overwrite
def test_23_24_build_blocked_no_output_and_no_default_overwrite(tmp_path: Path) -> None:
    manifest = _build_valid_subset_fixture(tmp_path, ("tao",))
    out_csv = tmp_path / "datasets/fruits_v2/manifests/v2_split_manifest.csv"
    out_json = tmp_path / "datasets/fruits_v2/manifests/v2_split_summary.json"

    # Default 15 baseline classes misses 14 classes -> BLOCKED, 0 output files
    code, payload = run_build_manifest(tmp_path, manifest, out_csv, out_json)
    assert code == EXIT_BLOCKED
    assert payload["status"] == STATUS_BLOCKED
    assert not out_csv.exists() and not out_json.exists()

    # Build valid 1-class subset
    assert run_build_manifest(tmp_path, manifest, out_csv, out_json, classes=("tao",))[0] == EXIT_SUCCESS
    # Second build without overwrite=True must FAIL
    code2, payload2 = run_build_manifest(tmp_path, manifest, out_csv, out_json, classes=("tao",), overwrite=False)
    assert code2 == EXIT_FAILED
    assert payload2["status"] == STATUS_FAILED


# 25. Atomic writer rollback when second replace fails
def test_25_atomic_writer_rollback_on_second_replace_failure(tmp_path: Path) -> None:
    out_csv = tmp_path / "v2_split_manifest.csv"
    out_json = tmp_path / "v2_split_summary.json"
    out_csv.write_text("old_csv", encoding="utf-8")
    out_json.write_text("old_json", encoding="utf-8")

    row = {col: "x" for col in OUTPUT_MANIFEST_COLUMNS}
    calls = {"count": 0}

    def fail_on_second(src, dst):
        calls["count"] += 1
        if calls["count"] == 2:
            raise OSError("Simulated replace #2 failure")
        os.replace(src, dst)

    with pytest.raises(Exception, match="rolled back cleanly"):
        atomic_write_manifest_pair(
            [row],
            {"total_assigned_rows": 1},
            out_csv,
            out_json,
            overwrite=True,
            replace_fn=fail_on_second,
        )

    assert out_csv.read_text(encoding="utf-8") == "old_csv"
    assert out_json.read_text(encoding="utf-8") == "old_json"


# 26, 27, 28, 29, 30. Preflight checks: summary hash, read-only, leakage, GROUP_UNKNOWN in VAL/TEST, V1 model protection
def test_26_to_30_training_preflight_invariants(tmp_path: Path) -> None:
    manifest = _build_valid_subset_fixture(tmp_path, ("tao",))
    out_csv = tmp_path / "datasets/fruits_v2/manifests/v2_split_manifest.csv"
    out_json = tmp_path / "datasets/fruits_v2/manifests/v2_split_summary.json"
    safe_model_dir = tmp_path / "models/releases/v2_cand"
    assert run_build_manifest(tmp_path, manifest, out_csv, out_json, classes=("tao",))[0] == EXIT_SUCCESS

    # Missing explicit threshold parameters -> BLOCKED (Exit 2)
    c_blk, p_blk = run_training_preflight(tmp_path, out_csv, out_json, classes=("tao",), output_model_dir=safe_model_dir)
    assert c_blk == EXIT_BLOCKED and p_blk["status"] == STATUS_BLOCKED

    # Valid explicit thresholds & safe model dir -> TRAINING_READY (Exit 0) and read-only
    csv_before = out_csv.read_bytes()
    json_before = out_json.read_bytes()
    c_ok, p_ok = run_training_preflight(
        tmp_path,
        out_csv,
        out_json,
        classes=("tao",),
        min_train_per_class=1,
        min_val_per_class=1,
        min_test_per_class=1,
        output_model_dir=safe_model_dir,
    )
    assert c_ok == EXIT_SUCCESS and p_ok["status"] == STATUS_TRAINING_READY
    assert out_csv.read_bytes() == csv_before
    assert out_json.read_bytes() == json_before

    # 30. V1 baseline model dir rejected
    for bad_dir in (tmp_path / "models", tmp_path / "models/releases/baseline_v1"):
        c_v1, p_v1 = run_training_preflight(
            tmp_path, out_csv, out_json, classes=("tao",),
            min_train_per_class=1, min_val_per_class=1, min_test_per_class=1,
            output_model_dir=bad_dir,
        )
        assert c_v1 == EXIT_FAILED and p_v1["status"] == STATUS_FAILED

    # 26. Summary hash mismatch rejected
    bad_summary = tmp_path / "bad_summary.json"
    s_data = json.loads(out_json.read_text(encoding="utf-8"))
    s_data["manifest_sha256"] = "0" * 64
    bad_summary.write_text(json.dumps(s_data), encoding="utf-8")
    c_sha, _ = run_training_preflight(
        tmp_path, out_csv, bad_summary, classes=("tao",),
        min_train_per_class=1, min_val_per_class=1, min_test_per_class=1,
        output_model_dir=safe_model_dir,
    )
    assert c_sha == EXIT_FAILED

    # 28. Group leakage detected by preflight
    rows = _read_built_rows(out_csv)
    rows[0]["split_group_id"] = "LEAK_GRP"
    rows[0]["dataset_split"] = "TRAIN"
    rows[1]["split_group_id"] = "LEAK_GRP"
    rows[1]["dataset_split"] = "VAL"
    leak_csv = tmp_path / "leak.csv"
    with leak_csv.open("w", encoding="utf-8", newline="") as fp:
        w = csv.DictWriter(fp, fieldnames=list(OUTPUT_MANIFEST_COLUMNS))
        w.writeheader()
        w.writerows(rows)
    s_data["manifest_sha256"] = hashlib.sha256(leak_csv.read_bytes()).hexdigest()
    leak_summary = tmp_path / "leak_summary.json"
    leak_summary.write_text(json.dumps(s_data), encoding="utf-8")
    c_leak, p_leak = run_training_preflight(
        tmp_path, leak_csv, leak_summary, classes=("tao",),
        min_train_per_class=1, min_val_per_class=1, min_test_per_class=1,
        output_model_dir=safe_model_dir,
    )
    assert c_leak == EXIT_FAILED and "leakage" in p_leak["error"].lower()

    # 29. Preflight rejects GROUP_UNKNOWN in VAL/TEST
    rows2 = _read_built_rows(out_csv)
    rows2[0]["group_policy_status"] = "GROUP_UNKNOWN"
    rows2[0]["split_group_id"] = ""
    rows2[0]["dataset_split"] = "VAL"
    unk_csv = tmp_path / "unk_val.csv"
    with unk_csv.open("w", encoding="utf-8", newline="") as fp:
        w = csv.DictWriter(fp, fieldnames=list(OUTPUT_MANIFEST_COLUMNS))
        w.writeheader()
        w.writerows(rows2)
    s_data["manifest_sha256"] = hashlib.sha256(unk_csv.read_bytes()).hexdigest()
    unk_summary = tmp_path / "unk_summary.json"
    unk_summary.write_text(json.dumps(s_data), encoding="utf-8")
    c_unk, p_unk = run_training_preflight(
        tmp_path, unk_csv, unk_summary, classes=("tao",),
        min_train_per_class=1, min_val_per_class=1, min_test_per_class=1,
        output_model_dir=safe_model_dir,
    )
    assert c_unk == EXIT_FAILED and "GROUP_UNKNOWN" in p_unk["error"]


# 31. Synthetic full 15-class dataset reaches BUILD_PASS -> TRAINING_READY + ManifestImageDataset loads cleanly
def test_31_synthetic_15_class_full_pipeline_and_cli_exit_codes(tmp_path: Path) -> None:
    staging = _build_valid_subset_fixture(tmp_path, BASELINE_15_CLASSES)
    out_csv = tmp_path / "datasets/fruits_v2/manifests/v2_split_manifest.csv"
    out_json = tmp_path / "datasets/fruits_v2/manifests/v2_split_summary.json"
    model_out = tmp_path / "models/releases/v2_candidate"

    rc_val = builder_main(["validate", "--repo-root", str(tmp_path), "--staging-manifest", str(staging)])
    assert rc_val == EXIT_SUCCESS

    rc_build = builder_main([
        "build_manifest", "--repo-root", str(tmp_path),
        "--staging-manifest", str(staging),
        "--output-manifest", str(out_csv),
        "--output-summary", str(out_json),
        "--seed", "42",
    ])
    assert rc_build == EXIT_SUCCESS

    rc_pre = builder_main([
        "training_preflight", "--repo-root", str(tmp_path),
        "--split-manifest", str(out_csv),
        "--split-summary", str(out_json),
        "--min-train-per-class", "1",
        "--min-val-per-class", "1",
        "--min-test-per-class", "1",
        "--output-model-dir", str(model_out),
    ])
    assert rc_pre == EXIT_SUCCESS

    ds_train = ManifestImageDataset(out_csv, "TRAIN", repo_root=tmp_path)
    ds_val = ManifestImageDataset(out_csv, "VAL", repo_root=tmp_path)
    ds_test = ManifestImageDataset(out_csv, "TEST", repo_root=tmp_path)
    assert len(ds_train) >= 15 and len(ds_val) >= 15 and len(ds_test) >= 15
    img, label = ds_train[0]
    assert img.size == (224, 224) and 0 <= label < 15


# 32. F4F-001 Path confinement across validate, preflight, and ManifestImageDataset
def test_32_f4f_001_path_confinement_rejects_traversal_abs_v1_and_symlink_escape(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    manifest = _build_valid_subset_fixture(tmp_path, ("tao",))
    out_csv = tmp_path / "datasets/fruits_v2/manifests/v2_split_manifest.csv"
    out_json = tmp_path / "datasets/fruits_v2/manifests/v2_split_summary.json"
    safe_model_dir = tmp_path / "models/releases/v2_cand"
    assert run_build_manifest(tmp_path, manifest, out_csv, out_json, classes=("tao",))[0] == EXIT_SUCCESS

    # Prepare outside / V1 files that would otherwise exist if confinement were missing
    (tmp_path / "outside.jpg").write_bytes(b"outside")
    (tmp_path / "datasets/fruits/train/tao").mkdir(parents=True, exist_ok=True)
    v1_sha = _make_img(tmp_path / "datasets/fruits/train/tao/v1.jpg", color=(10, 20, 30))

    bad_paths = [
        "../outside.jpg",
        "..\\outside.jpg",
        "/abs/path.jpg",
        "D:\\outside.jpg",
        "datasets/fruits/train/tao/v1.jpg",
        "datasets/fruits_v2/accepted/tao/../../outside.jpg",
    ]
    for idx, bad_rel in enumerate(bad_paths):
        with pytest.raises(BuilderFailureError):
            resolve_staging_image_path(tmp_path, bad_rel)

        # Reject in validate
        bad_manifest = tmp_path / f"bad_stage_{idx}.csv"
        with manifest.open("r", encoding="utf-8", newline="") as fp:
            r = csv.DictReader(fp)
            cols = tuple(r.fieldnames or ())
            rows = list(r)
        rows[0]["staging_path"] = bad_rel
        rows[0]["sha256"] = v1_sha
        _write_staging_csv(bad_manifest, rows, extra_cols=cols[len(REQUIRED_STAGING_COLUMNS):])
        c_val, p_val = run_validate(tmp_path, bad_manifest, classes=("tao",))
        assert c_val == EXIT_FAILED and p_val["status"] == STATUS_FAILED

        # Reject in training_preflight and ManifestImageDataset
        tampered_csv = tmp_path / f"tampered_{idx}.csv"
        built_rows = _read_built_rows(out_csv)
        built_rows[0]["staging_path"] = bad_rel
        with tampered_csv.open("w", encoding="utf-8", newline="") as fp:
            w = csv.DictWriter(fp, fieldnames=list(OUTPUT_MANIFEST_COLUMNS))
            w.writeheader()
            w.writerows(built_rows)
        s_data = json.loads(out_json.read_text(encoding="utf-8"))
        s_data["manifest_sha256"] = hashlib.sha256(tampered_csv.read_bytes()).hexdigest()
        tampered_json = tmp_path / f"tampered_{idx}.json"
        tampered_json.write_text(json.dumps(s_data), encoding="utf-8")

        c_pre, p_pre = run_training_preflight(
            tmp_path, tampered_csv, tampered_json, classes=("tao",),
            min_train_per_class=1, min_val_per_class=1, min_test_per_class=1,
            output_model_dir=safe_model_dir, verify_sha256=False,
        )
        assert c_pre == EXIT_FAILED and p_pre["status"] == STATUS_FAILED
        with pytest.raises(BuilderFailureError):
            ManifestImageDataset(tampered_csv, built_rows[0]["dataset_split"], repo_root=tmp_path, classes=("tao",), verify_sha256=False)

    # Symlink escape test (uses real symlink if permitted by OS, else deterministic resolved-escape simulation)
    escaped_file = tmp_path / "external_secret.jpg"
    _make_img(escaped_file, color=(99, 88, 77))
    link_rel = "datasets/fruits_v2/accepted/tao/train/sym_escape.jpg"
    link_path = tmp_path / link_rel
    try:
        os.symlink(escaped_file, link_path)
    except OSError:
        orig_resolve = Path.resolve
        def fake_resolve(self: Path, strict: bool = False) -> Path:
            if self.name == "sym_escape.jpg":
                return escaped_file.resolve()
            return orig_resolve(self)
        monkeypatch.setattr(Path, "resolve", fake_resolve)
    with pytest.raises(BuilderFailureError, match="confinement"):
        resolve_staging_image_path(tmp_path, link_rel)


# 33. F4F-002 Duplicate SHA-256 in staging & split manifests fails closed
def test_33_f4f_002_duplicate_sha256_fails_closed(tmp_path: Path) -> None:
    extra = ("specimen_id",)
    same_color = (12, 34, 56)
    rows = [
        _make_row(tmp_path, "train/tao/a1.jpg", "tao", specimen_id="sp1", color=same_color),
        _make_row(tmp_path, "train/tao/a2.jpg", "tao", specimen_id="sp2", color=same_color),
    ]
    m_same = tmp_path / "m_same.csv"
    _write_staging_csv(m_same, rows, extra_cols=extra)
    c1, p1 = run_validate(tmp_path, m_same, classes=("tao",))
    assert c1 == EXIT_FAILED and "Duplicate SHA-256 content" in p1["error"]

    # Cross-class identical bytes
    rows_x = [
        _make_row(tmp_path, "train/tao/x1.jpg", "tao", specimen_id="sp1", color=same_color),
        _make_row(tmp_path, "train/chuoi/x2.jpg", "chuoi", specimen_id="sp2", color=same_color),
    ]
    m_cross = tmp_path / "m_cross.csv"
    _write_staging_csv(m_cross, rows_x, extra_cols=extra)
    c2, p2 = run_validate(tmp_path, m_cross, classes=("tao", "chuoi"))
    assert c2 == EXIT_FAILED and "Cross-class duplicate SHA-256 conflict" in p2["error"]

    # Duplicate content_id / sha256 inside split manifest -> preflight & dataset fail
    valid_m = _build_valid_subset_fixture(tmp_path / "sub", ("tao",))
    out_csv = tmp_path / "sub/datasets/fruits_v2/manifests/v2_split_manifest.csv"
    out_json = tmp_path / "sub/datasets/fruits_v2/manifests/v2_split_summary.json"
    assert run_build_manifest(tmp_path / "sub", valid_m, out_csv, out_json, classes=("tao",))[0] == EXIT_SUCCESS
    built = _read_built_rows(out_csv)
    built[1]["sha256"] = built[0]["sha256"]
    built[1]["content_id"] = built[0]["content_id"]
    dup_csv = tmp_path / "sub/dup_split.csv"
    with dup_csv.open("w", encoding="utf-8", newline="") as fp:
        w = csv.DictWriter(fp, fieldnames=list(OUTPUT_MANIFEST_COLUMNS))
        w.writeheader()
        w.writerows(built)
    s_data = json.loads(out_json.read_text(encoding="utf-8"))
    s_data["manifest_sha256"] = hashlib.sha256(dup_csv.read_bytes()).hexdigest()
    dup_json = tmp_path / "sub/dup_summary.json"
    dup_json.write_text(json.dumps(s_data), encoding="utf-8")
    c_pre, p_pre = run_training_preflight(
        tmp_path / "sub", dup_csv, dup_json, classes=("tao",),
        min_train_per_class=1, min_val_per_class=1, min_test_per_class=1,
        output_model_dir=tmp_path / "sub/models/releases/v2", verify_sha256=False,
    )
    assert c_pre == EXIT_FAILED and "Duplicate sha256" in p_pre["error"]
    with pytest.raises(BuilderFailureError, match="Duplicate sha256"):
        ManifestImageDataset(dup_csv, "TRAIN", repo_root=tmp_path / "sub", classes=("tao",), verify_sha256=False)


# 34. F4F-003 Multi-class readiness isolation, forced TRAIN + 2 eval groups, and missing TEST capacity
def test_34_f4f_003_readiness_multi_class_and_forced_train_val_test_alignment(tmp_path: Path) -> None:
    # Part A: forced TRAIN + 2 unforced eval groups -> PASS in BOTH validate and build_manifest
    repo_a = tmp_path / "forced_train"
    extra = ("specimen_id",)
    rows_a = [
        _make_row(repo_a, "train/tao/tr1.jpg", "tao", source_name="src_train_only", specimen_id="sp_t1"),
        _make_row(repo_a, "train/tao/ev1.jpg", "tao", source_name="src_eval", specimen_id="sp_e1"),
        _make_row(repo_a, "train/tao/ev2.jpg", "tao", source_name="src_eval", specimen_id="sp_e2"),
    ]
    m_a = repo_a / "datasets/fruits_v2/manifests/staging_manifest.csv"
    _write_staging_csv(m_a, rows_a, extra_cols=extra)
    pol_a = repo_a / "policy.json"
    pol_a.write_text(json.dumps({
        "source_held_out_rules": {
            "tao": {
                "train_sources": ["src_train_only"],
                "val_sources": [],
                "test_sources": [],
                "verified_independent": True,
            }
        }
    }), encoding="utf-8")
    c_val_a, p_val_a = run_validate(repo_a, m_a, source_policy_path=pol_a, classes=("tao",))
    assert c_val_a == EXIT_SUCCESS and p_val_a["status"] == STATUS_VALIDATION_PASS
    out_a_csv = repo_a / "datasets/fruits_v2/manifests/v2_split_manifest.csv"
    out_a_json = repo_a / "datasets/fruits_v2/manifests/v2_split_summary.json"
    c_bld_a, _ = run_build_manifest(repo_a, m_a, out_a_csv, out_a_json, source_policy_path=pol_a, classes=("tao",))
    assert c_bld_a == EXIT_SUCCESS

    # Part B: forced VAL + 0 TEST-capable groups -> validate returns BLOCKED
    repo_b = tmp_path / "no_test"
    rows_b = [
        _make_row(repo_b, "train/tao/tr1.jpg", "tao", source_name="src_tr", specimen_id="sp1"),
        _make_row(repo_b, "train/tao/va1.jpg", "tao", source_name="src_va", specimen_id="sp2"),
    ]
    m_b = repo_b / "datasets/fruits_v2/manifests/staging_manifest.csv"
    _write_staging_csv(m_b, rows_b, extra_cols=extra)
    pol_b = repo_b / "policy.json"
    pol_b.write_text(json.dumps({
        "source_held_out_rules": {
            "tao": {"train_sources": ["src_tr"], "val_sources": ["src_va"], "test_sources": [], "verified_independent": True}
        }
    }), encoding="utf-8")
    c_val_b, p_val_b = run_validate(repo_b, m_b, source_policy_path=pol_b, classes=("tao",))
    assert c_val_b == EXIT_BLOCKED and any("TEST" in r for r in p_val_b["block_reasons"])

    # Part C: forced TRAIN + forced VAL + 1 unforced eval group -> PASS in validate & build seeds TEST cleanly
    repo_c = tmp_path / "seed_test"
    rows_c = [
        _make_row(repo_c, "train/tao/tr1.jpg", "tao", source_name="src_tr", specimen_id="sp1"),
        _make_row(repo_c, "train/tao/va1.jpg", "tao", source_name="src_va", specimen_id="sp2"),
        _make_row(repo_c, "train/tao/un1.jpg", "tao", source_name="src_un", specimen_id="sp3"),
    ]
    m_c = repo_c / "datasets/fruits_v2/manifests/staging_manifest.csv"
    _write_staging_csv(m_c, rows_c, extra_cols=extra)
    pol_c = repo_c / "policy.json"
    pol_c.write_text(json.dumps({
        "source_held_out_rules": {
            "tao": {"train_sources": ["src_tr"], "val_sources": ["src_va"], "test_sources": [], "verified_independent": True}
        }
    }), encoding="utf-8")
    assert run_validate(repo_c, m_c, source_policy_path=pol_c, classes=("tao",))[0] == EXIT_SUCCESS
    out_c_csv = repo_c / "datasets/fruits_v2/manifests/v2_split_manifest.csv"
    out_c_json = repo_c / "datasets/fruits_v2/manifests/v2_split_summary.json"
    c_bld_c, p_bld_c = run_build_manifest(repo_c, m_c, out_c_csv, out_c_json, source_policy_path=pol_c, classes=("tao",))
    assert c_bld_c == EXIT_SUCCESS
    assert p_bld_c["per_class_splits"]["tao"] == {"TRAIN": 1, "VAL": 1, "TEST": 1, "total": 3}

    # Part D: cls_1 has UNAPPROVED_UNKNOWN, cls_2 has SOURCE_LOCKED only -> cls_2 stays clean without inheriting cls_1's elig
    repo_d = tmp_path / "multi_cls"
    rows_d = [
        _make_row(repo_d, "train/tao/u1.jpg", "tao", source_name="src_unk"),
        _make_row(repo_d, "train/tao/e1.jpg", "tao", source_name="src_ev", specimen_id="sp1"),
        _make_row(repo_d, "train/tao/e2.jpg", "tao", source_name="src_ev", specimen_id="sp2"),
        _make_row(repo_d, "train/chuoi/f1.jpg", "chuoi", source_name=FRUITS_360_SOURCE_ID),
        _make_row(repo_d, "train/chuoi/e1.jpg", "chuoi", source_name="src_ev", specimen_id="sp3"),
        _make_row(repo_d, "train/chuoi/e2.jpg", "chuoi", source_name="src_ev", specimen_id="sp4"),
    ]
    for r in rows_d:
        r.setdefault("specimen_id", "")
    m_d = repo_d / "datasets/fruits_v2/manifests/staging_manifest.csv"
    _write_staging_csv(m_d, rows_d, extra_cols=extra)
    c_val_d, p_val_d = run_validate(repo_d, m_d, classes=("chuoi", "tao"))
    assert c_val_d == EXIT_BLOCKED
    assert not any("chuoi" in r for r in p_val_d["block_reasons"])


# 35. F4F-004 Owner-approved unknown forced into VAL/TEST fails; strict overrides; protected targets rejected
def test_35_f4f_004_conflicts_overrides_and_protected_targets(tmp_path: Path) -> None:
    extra = ("duplicate_group_id",)
    rows = [
        _make_row(tmp_path, "train/tao/v1.jpg", "tao", source_name="unk_approved", duplicate_group_id="dup_merged"),
        _make_row(tmp_path, "train/tao/v2.jpg", "tao", source_name="held_val_src", duplicate_group_id="dup_merged"),
    ]
    m = tmp_path / "datasets/fruits_v2/manifests/staging_manifest.csv"
    _write_staging_csv(m, rows, extra_cols=extra)
    pol = tmp_path / "pol.json"
    pol.write_text(json.dumps({
        "owner_approved_train_only_sources": ["unk_approved"],
        "source_held_out_rules": {
            "tao": {"train_sources": [], "val_sources": ["held_val_src"], "test_sources": [], "verified_independent": True}
        },
    }), encoding="utf-8")
    c_conf, p_conf = run_validate(tmp_path, m, source_policy_path=pol, classes=("tao",))
    assert c_conf == EXIT_FAILED and "VAL" in p_conf["error"]

    # Strict overrides validation
    valid_m = _build_valid_subset_fixture(tmp_path / "ovr", ("tao", "chuoi"))
    bad_ovr_cases = [
        {"override_id": "ov1", "approved_by": "owner", "reason": "test", "allow_experimental_subset": True},
        {"override_id": "ov2", "approved_by": "owner", "reason": "test", "allow_experimental_subset": True, "allowed_classes": []},
        {"override_id": "ov3", "approved_by": "owner", "reason": "test", "allow_experimental_subset": True, "allowed_classes": ["nonexistent"]},
        {"override_id": "ov4", "approved_by": "owner", "reason": "test", "allow_experimental_subset": True, "allowed_classes": ["tao", "tao"]},
        {"override_id": "ov5", "approved_by": "owner", "reason": "test", "allow_experimental_subset": True, "allowed_classes": ["nho"]},
    ]
    for i, ovr_obj in enumerate(bad_ovr_cases):
        ov_p = tmp_path / f"ovr_{i}.json"
        ov_p.write_text(json.dumps(ovr_obj), encoding="utf-8")
        c_ov, p_ov = run_validate(tmp_path / "ovr", valid_m, overrides_path=ov_p, classes=("tao", "chuoi"))
        assert c_ov == EXIT_FAILED and p_ov["status"] == STATUS_FAILED

    # Protected output target paths refused
    for protected_out in (
        tmp_path / "ovr/datasets/fruits_v2/manifests/staging_manifest.csv",
        tmp_path / "ovr/datasets/fruits_v2/manifests/staging_summary.json",
        tmp_path / "ovr/datasets/fruits_v2/manifests/defect_review_candidates.json",
        tmp_path / "ovr/datasets/fruits/train/tao/out.csv",
        tmp_path / "ovr/models/fruit_model.pt",
    ):
        c_prot, p_prot = run_build_manifest(
            tmp_path / "ovr", valid_m, protected_out, tmp_path / "ovr/other.json", classes=("tao",)
        )
        assert c_prot == EXIT_FAILED and "protected" in p_prot["error"].lower()


# 36. F4F-005 Cross-directory atomic write and zero leftover .bak_rollback after rollback
def test_36_f4f_005_cross_dir_atomic_write_and_clean_rollback_no_bak_left(tmp_path: Path) -> None:
    row = {col: "x" for col in OUTPUT_MANIFEST_COLUMNS}

    # Cross-directory commit succeeds cleanly
    out_csv_a = tmp_path / "dir_csv/v2_split_manifest.csv"
    out_json_b = tmp_path / "dir_json/v2_split_summary.json"
    summary = atomic_write_manifest_pair([row], {"total_assigned_rows": 1}, out_csv_a, out_json_b)
    assert out_csv_a.exists() and out_json_b.exists()
    assert summary["total_assigned_rows"] == 1

    # Overwrite rollback leaves ZERO .bak_rollback files
    out_csv_a.write_text("old_csv", encoding="utf-8")
    out_json_b.write_text("old_json", encoding="utf-8")
    calls = {"n": 0}

    def fail_step2(src, dst):
        calls["n"] += 1
        if calls["n"] == 2:
            raise OSError("step2 failed")
        os.replace(src, dst)

    with pytest.raises(BuilderFailureError, match="rolled back cleanly"):
        atomic_write_manifest_pair([row], {"total_assigned_rows": 1}, out_csv_a, out_json_b, overwrite=True, replace_fn=fail_step2)

    assert out_csv_a.read_text(encoding="utf-8") == "old_csv"
    assert out_json_b.read_text(encoding="utf-8") == "old_json"
    assert not out_csv_a.with_name(out_csv_a.name + ".bak_rollback").exists()
    assert not out_json_b.with_name(out_json_b.name + ".bak_rollback").exists()

    # Rollback when neither target existed before leaves no targets and no .bak_rollback
    fresh_csv = tmp_path / "fresh_a/m.csv"
    fresh_json = tmp_path / "fresh_b/s.json"
    calls2 = {"n": 0}

    def fail_step2_fresh(src, dst):
        calls2["n"] += 1
        if calls2["n"] == 2:
            raise OSError("step2 failed fresh")
        os.replace(src, dst)

    with pytest.raises(BuilderFailureError, match="rolled back cleanly"):
        atomic_write_manifest_pair([row], {"total_assigned_rows": 1}, fresh_csv, fresh_json, overwrite=False, replace_fn=fail_step2_fresh)
    assert not fresh_csv.exists() and not fresh_json.exists()
    assert not fresh_csv.with_name(fresh_csv.name + ".bak_rollback").exists()
    assert not fresh_json.with_name(fresh_json.name + ".bak_rollback").exists()


# 37. F4F-006 Source policy invalid class, nonexistent source_id, and coupled source conflicts fail closed
def test_37_f4f_006_source_policy_class_staging_and_coupled_validation(tmp_path: Path) -> None:
    manifest = _build_valid_subset_fixture(tmp_path, ("tao",))

    # Invalid class_name in source_held_out_rules
    p_bad_cls = tmp_path / "p_bad_cls.json"
    p_bad_cls.write_text(json.dumps({
        "source_held_out_rules": {"not_a_fruit": {"train_sources": ["durian_dslr_local"], "val_sources": [], "test_sources": [], "verified_independent": True}}
    }), encoding="utf-8")
    c1, out1 = run_validate(tmp_path, manifest, source_policy_path=p_bad_cls, classes=("tao",))
    assert c1 == EXIT_FAILED and "FruitRegistry" in out1["error"]

    # Nonexistent source_id in staging manifest
    p_missing_src = tmp_path / "p_missing_src.json"
    p_missing_src.write_text(json.dumps({"owner_approved_train_only_sources": ["typo_nonexistent_src"]}), encoding="utf-8")
    c2, out2 = run_validate(tmp_path, manifest, source_policy_path=p_missing_src, classes=("tao",))
    assert c2 == EXIT_FAILED and "nonexistent source_id" in out2["error"]

    # Coupled sources mismatch (one TRAIN_ONLY locked, sibling placed in VAL)
    p_coupled = tmp_path / "p_coupled.json"
    p_coupled.write_text(json.dumps({
        "owner_approved_train_only_sources": ["durian_dslr_local"],
        "coupled_sources": [["durian_dslr_local", "other_src"]],
        "source_held_out_rules": {
            "tao": {"train_sources": [], "val_sources": ["other_src"], "test_sources": [], "verified_independent": True}
        },
    }), encoding="utf-8")
    c3, out3 = run_validate(tmp_path, manifest, source_policy_path=p_coupled, classes=("tao",))
    assert c3 == EXIT_FAILED and "Coupled sources" in out3["error"]


# 38. F4F-007 ManifestImageDataset negative integrity & repo_root inference checks
def test_38_f4f_007_manifest_dataset_strict_checks_and_repo_root_inference(tmp_path: Path) -> None:
    manifest = _build_valid_subset_fixture(tmp_path, ("tao",))
    out_csv = tmp_path / "datasets/fruits_v2/manifests/v2_split_manifest.csv"
    out_json = tmp_path / "datasets/fruits_v2/manifests/v2_split_summary.json"
    assert run_build_manifest(tmp_path, manifest, out_csv, out_json, classes=("tao",))[0] == EXIT_SUCCESS

    # repo_root=None works on standard path and fails when detached outside datasets/fruits_v2
    ds_auto = ManifestImageDataset(out_csv, "TRAIN", classes=("tao",))
    assert len(ds_auto) >= 1
    detached = tmp_path / "detached/v2_split_manifest.csv"
    detached.parent.mkdir(parents=True, exist_ok=True)
    detached.write_bytes(out_csv.read_bytes())
    # Detached without ancestors having wrong root? Note tmp_path STILL has datasets/fruits_v2! So test truly isolated dir:
    isolated = tmp_path.parent / "isolated_no_fruits_v2_dir" / "v2_split_manifest.csv"
    isolated.parent.mkdir(parents=True, exist_ok=True)
    try:
        isolated.write_bytes(out_csv.read_bytes())
        with pytest.raises(BuilderFailureError, match="Cannot infer repo_root"):
            ManifestImageDataset(isolated, "TRAIN", classes=("tao",))
    finally:
        if isolated.exists():
            isolated.unlink()
        if isolated.parent.exists():
            isolated.parent.rmdir()

    def write_tampered(name: str, mutate_fn) -> Path:
        rows = _read_built_rows(out_csv)
        mutate_fn(rows)
        p = tmp_path / f"{name}.csv"
        with p.open("w", encoding="utf-8", newline="") as fp:
            w = csv.DictWriter(fp, fieldnames=list(OUTPUT_MANIFEST_COLUMNS))
            w.writeheader()
            w.writerows(rows)
        return p

    # content_id != img_{sha256}
    p_cid = write_tampered("bad_cid", lambda rs: rs[0].__setitem__("content_id", "img_" + "0" * 64))
    with pytest.raises(BuilderFailureError, match="content_id mismatch"):
        ManifestImageDataset(p_cid, "TRAIN", repo_root=tmp_path, classes=("tao",), verify_sha256=False)

    # Empty split_group_id in VAL
    val_idx = lambda rs: next(i for i, r in enumerate(rs) if r["dataset_split"] == "VAL")
    p_empty_gid = write_tampered("empty_gid_val", lambda rs: rs[val_idx(rs)].__setitem__("split_group_id", ""))
    with pytest.raises(BuilderFailureError, match="Empty split_group_id"):
        ManifestImageDataset(p_empty_gid, "VAL", repo_root=tmp_path, classes=("tao",), verify_sha256=False)

    # GROUP_UNKNOWN in VAL
    p_unk = write_tampered("unk_val_ds", lambda rs: rs[val_idx(rs)].__setitem__("group_policy_status", "GROUP_UNKNOWN"))
    with pytest.raises(BuilderFailureError, match="GROUP_UNKNOWN"):
        ManifestImageDataset(p_unk, "VAL", repo_root=tmp_path, classes=("tao",), verify_sha256=False)

    # Fruits-360 in VAL
    p_f360 = write_tampered("f360_val_ds", lambda rs: rs[val_idx(rs)].__setitem__("source_id", FRUITS_360_SOURCE_ID))
    with pytest.raises(BuilderFailureError, match="Fruits-360"):
        ManifestImageDataset(p_f360, "VAL", repo_root=tmp_path, classes=("tao",), verify_sha256=False)

    # Group leakage across splits
    def leak_fn(rs):
        rs[0]["split_group_id"] = "LEAK_X"
        rs[0]["dataset_split"] = "TRAIN"
        rs[1]["split_group_id"] = "LEAK_X"
        rs[1]["dataset_split"] = "TEST"
    p_leak = write_tampered("leak_ds", leak_fn)
    with pytest.raises(BuilderFailureError, match="leakage"):
        ManifestImageDataset(p_leak, "TRAIN", repo_root=tmp_path, classes=("tao",), verify_sha256=False)


# 39. F4F-009 specimen_id is scoped per source_id (never merged across different sources)
def test_39_f4f_009_specimen_id_scoped_by_source_id(tmp_path: Path) -> None:
    extra = ("specimen_id",)
    rows = [
        _make_row(tmp_path, "train/tao/a1.jpg", "tao", source_name="src_alpha", specimen_id="001"),
        _make_row(tmp_path, "train/tao/b1.jpg", "tao", source_name="src_beta", specimen_id="001"),
        _make_row(tmp_path, "train/tao/b2.jpg", "tao", source_name="src_gamma", specimen_id="001"),
        # Also test cross-class identical specimen_id="001" across different sources does not fail
        _make_row(tmp_path, "train/chuoi/c1.jpg", "chuoi", source_name="src_c1", specimen_id="001"),
        _make_row(tmp_path, "train/chuoi/c2.jpg", "chuoi", source_name="src_c2", specimen_id="001"),
        _make_row(tmp_path, "train/chuoi/c3.jpg", "chuoi", source_name="src_c3", specimen_id="001"),
    ]
    manifest = tmp_path / "datasets/fruits_v2/manifests/staging_manifest.csv"
    _write_staging_csv(manifest, rows, extra_cols=extra)
    out_csv = tmp_path / "datasets/fruits_v2/manifests/v2_split_manifest.csv"
    out_json = tmp_path / "datasets/fruits_v2/manifests/v2_split_summary.json"
    code, payload = run_build_manifest(tmp_path, manifest, out_csv, out_json, classes=("tao", "chuoi"))
    assert code == EXIT_SUCCESS, payload
    built = {r["staging_image_id"]: r for r in _read_built_rows(out_csv)}
    tao_groups = {built[k]["split_group_id"] for k in ("train/tao/a1.jpg", "train/tao/b1.jpg", "train/tao/b2.jpg")}
    assert len(tao_groups) == 3


# 40. Checkpoint 4I Fix 1: allowed_classes filtering consistency across validate, build_manifest & preflight
def test_40_4i_fix1_allowed_classes_consistency_across_readiness_and_assignment(tmp_path: Path) -> None:
    extra = ("specimen_id",)

    # Scenarios A, B, C: target_classes=("tao", "chuoi"), allowed_classes=["tao"],
    # while "chuoi" has only 1 verified group (insufficient for normal 3-split) ->
    # validate PASS, build_manifest PASS, and ZERO "chuoi" rows appear in built manifest or summary.
    repo_a = tmp_path / "subset_build"
    rows_a = [
        _make_row(repo_a, f"train/tao/t{i}.jpg", "tao", source_name="src_tao", specimen_id=f"sp_t{i}")
        for i in range(1, 5)
    ] + [
        # Excluded class with insufficient groups (1 group) AND another valid verified group
        _make_row(repo_a, "train/chuoi/c1.jpg", "chuoi", source_name="src_chuoi", specimen_id="sp_c1"),
    ]
    m_a = repo_a / "datasets/fruits_v2/manifests/staging_manifest.csv"
    _write_staging_csv(m_a, rows_a, extra_cols=extra)
    ovr_a = repo_a / "overrides_subset.json"
    ovr_a.write_text(json.dumps({
        "override_id": "ovr_subset_tao",
        "approved_by": "owner",
        "reason": "experimental subset",
        "allow_experimental_subset": True,
        "allowed_classes": ["tao"],
    }), encoding="utf-8")

    c_val, p_val = run_validate(repo_a, m_a, overrides_path=ovr_a, classes=("tao", "chuoi"))
    assert c_val == EXIT_SUCCESS, p_val
    assert p_val["allowed_classes"] == ["tao"]

    out_csv = repo_a / "datasets/fruits_v2/manifests/v2_split_manifest.csv"
    out_json = repo_a / "datasets/fruits_v2/manifests/v2_split_summary.json"
    c_bld, p_bld = run_build_manifest(
        repo_a, m_a, out_csv, out_json, overrides_path=ovr_a, classes=("tao", "chuoi")
    )
    assert c_bld == EXIT_SUCCESS, p_bld
    built_rows = _read_built_rows(out_csv)
    assert len(built_rows) == 4
    assert {r["class_name"] for r in built_rows} == {"tao"}
    assert "chuoi" not in p_bld["per_class_splits"]
    assert p_bld["allowed_classes"] == ["tao"]

    # Training preflight passes with the same subset overrides and target_classes
    model_dir = repo_a / "models/releases/v2_sub"
    c_pre, p_pre = run_training_preflight(
        repo_a, out_csv, out_json, classes=("tao", "chuoi"),
        min_train_per_class=1, min_val_per_class=1, min_test_per_class=1,
        output_model_dir=model_dir, overrides_path=ovr_a,
    )
    assert c_pre == EXIT_SUCCESS, p_pre

    # Preflight rejects tampered manifest if an excluded class row leaks into manifest
    leaked_chuoi_src = rows_a[4]
    leaked_row = dict(
        built_rows[0],
        staging_image_id=leaked_chuoi_src["image_id"],
        class_name="chuoi",
        staging_path=leaked_chuoi_src["staging_path"],
        sha256=leaked_chuoi_src["sha256"],
        content_id=f"img_{leaked_chuoi_src['sha256']}",
        split_group_id="grp_chuoi_leak",
    )
    tampered_rows = list(built_rows) + [leaked_row]
    tampered_csv = repo_a / "tampered_subset.csv"
    with tampered_csv.open("w", encoding="utf-8", newline="") as fp:
        w = csv.DictWriter(fp, fieldnames=list(OUTPUT_MANIFEST_COLUMNS))
        w.writeheader()
        w.writerows(tampered_rows)
    s_data = json.loads(out_json.read_text(encoding="utf-8"))
    s_data["total_assigned_rows"] = len(tampered_rows)
    s_data["manifest_sha256"] = hashlib.sha256(tampered_csv.read_bytes()).hexdigest()
    tampered_json = repo_a / "tampered_subset.json"
    tampered_json.write_text(json.dumps(s_data), encoding="utf-8")
    c_tam, p_tam = run_training_preflight(
        repo_a, tampered_csv, tampered_json, classes=("tao", "chuoi"),
        min_train_per_class=1, min_val_per_class=1, min_test_per_class=1,
        output_model_dir=model_dir, overrides_path=ovr_a,
    )
    assert c_tam == EXIT_FAILED and "outside approved allowed_classes" in p_tam["error"]

    # Scenario A also works when excluded class has full valid groups (>=4): still excluded cleanly
    repo_full = tmp_path / "subset_excluded_full"
    m_full = _build_valid_subset_fixture(repo_full, ("tao", "chuoi"))
    ovr_full = repo_full / "ovr.json"
    ovr_full.write_text(ovr_a.read_text(encoding="utf-8"), encoding="utf-8")
    out_csv_f = repo_full / "datasets/fruits_v2/manifests/v2_split_manifest.csv"
    out_json_f = repo_full / "datasets/fruits_v2/manifests/v2_split_summary.json"
    c_f, _ = run_build_manifest(repo_full, m_full, out_csv_f, out_json_f, overrides_path=ovr_full, classes=("tao", "chuoi"))
    assert c_f == EXIT_SUCCESS
    assert {r["class_name"] for r in _read_built_rows(out_csv_f)} == {"tao"}

    # Scenario D: allow_experimental_subset=false preserves default all-target_classes blocking behavior
    ovr_false = repo_a / "ovr_false.json"
    ovr_false.write_text(json.dumps({
        "override_id": "ovr_off",
        "approved_by": "owner",
        "reason": "disabled subset",
        "allow_experimental_subset": False,
        "allowed_classes": ["tao"],
    }), encoding="utf-8")
    c_def, p_def = run_build_manifest(
        repo_a, m_a, repo_a / "never.csv", repo_a / "never.json", overrides_path=ovr_false, classes=("tao", "chuoi")
    )
    assert c_def == EXIT_BLOCKED and any("chuoi" in r for r in p_def["block_reasons"])
    assert not (repo_a / "never.csv").exists()

    # Scenario E: missing approval metadata rejected
    ovr_no_app = repo_a / "ovr_no_app.json"
    ovr_no_app.write_text(json.dumps({"override_id": "x", "allow_experimental_subset": True, "allowed_classes": ["tao"]}), encoding="utf-8")
    c_na, p_na = run_validate(repo_a, m_a, overrides_path=ovr_no_app, classes=("tao", "chuoi"))
    assert c_na == EXIT_FAILED and "approved_by" in p_na["error"]


# 41. Checkpoint 4I Fix 2 (Scenarios A, F, G, H, I, J, K): coupled_sources TRAIN_ONLY, multi-source, transitive, nonexistent/ineligible & Fruits-360
def test_41_4i_fix2_coupled_sources_train_only_transitive_and_ineligible_cases(tmp_path: Path) -> None:
    extra = ("specimen_id",)

    # Scenario A: src_a owner_approved_train_only + src_b (GROUP_VERIFIED) coupled -> src_b locked TRAIN_ONLY (never VAL/TEST)
    repo_a = tmp_path / "coupled_train_only"
    rows_a = [
        _make_row(repo_a, "train/tao/a1.jpg", "tao", source_name="src_a"),  # GROUP_UNKNOWN approved TRAIN_ONLY
        _make_row(repo_a, "train/tao/b1.jpg", "tao", source_name="src_b", specimen_id="sp_b1"),
        _make_row(repo_a, "train/tao/b2.jpg", "tao", source_name="src_b", specimen_id="sp_b2"),
        _make_row(repo_a, "train/tao/e1.jpg", "tao", source_name="src_indep", specimen_id="sp_e1"),
        _make_row(repo_a, "train/tao/e2.jpg", "tao", source_name="src_indep", specimen_id="sp_e2"),
    ]
    for r in rows_a:
        r.setdefault("specimen_id", "")
    m_a = repo_a / "datasets/fruits_v2/manifests/staging_manifest.csv"
    _write_staging_csv(m_a, rows_a, extra_cols=extra)
    pol_a = repo_a / "pol_a.json"
    pol_a.write_text(json.dumps({
        "owner_approved_train_only_sources": ["src_a"],
        "coupled_sources": [["src_a", "src_b"]],
    }), encoding="utf-8")
    out_a_csv = repo_a / "datasets/fruits_v2/manifests/v2_split_manifest.csv"
    out_a_json = repo_a / "datasets/fruits_v2/manifests/v2_split_summary.json"
    c_a, p_a = run_build_manifest(repo_a, m_a, out_a_csv, out_a_json, source_policy_path=pol_a, classes=("tao",))
    assert c_a == EXIT_SUCCESS, p_a
    for r in _read_built_rows(out_a_csv):
        if r["source_id"] in {"src_a", "src_b"}:
            assert r["dataset_split"] == "TRAIN"
            assert "VAL" not in r["allowed_splits"] and "TEST" not in r["allowed_splits"]

    # Scenario A negative: without independent eval src_indep, src_b alone cannot serve VAL/TEST -> BLOCKED
    repo_a_blk = tmp_path / "coupled_train_only_blk"
    rows_a_blk = [
        _make_row(repo_a_blk, "train/tao/a1.jpg", "tao", source_name="src_a"),
        _make_row(repo_a_blk, "train/tao/b1.jpg", "tao", source_name="src_b", specimen_id="sp_b1"),
        _make_row(repo_a_blk, "train/tao/b2.jpg", "tao", source_name="src_b", specimen_id="sp_b2"),
    ]
    for r in rows_a_blk:
        r.setdefault("specimen_id", "")
    m_a_blk = repo_a_blk / "datasets/fruits_v2/manifests/staging_manifest.csv"
    _write_staging_csv(m_a_blk, rows_a_blk, extra_cols=extra)
    pol_a_blk = repo_a_blk / "pol.json"
    pol_a_blk.write_text(pol_a.read_text(encoding="utf-8"), encoding="utf-8")
    c_blk, p_blk = run_validate(repo_a_blk, m_a_blk, source_policy_path=pol_a_blk, classes=("tao",))
    assert c_blk == EXIT_BLOCKED and any("VAL/TEST-eligible" in r for r in p_blk["block_reasons"])

    # Guard #9: unapproved GROUP_UNKNOWN coupled with approved TRAIN_ONLY does NOT get auto-approved to TRAIN
    repo_no_auto = tmp_path / "coupled_no_auto_train"
    rows_na = [
        _make_row(repo_no_auto, "train/tao/a1.jpg", "tao", source_name="src_a"),
        _make_row(repo_no_auto, "train/tao/b1.jpg", "tao", source_name="src_b_unk"),
        _make_row(repo_no_auto, "train/tao/e1.jpg", "tao", source_name="src_indep", specimen_id="sp_1"),
        _make_row(repo_no_auto, "train/tao/e2.jpg", "tao", source_name="src_indep", specimen_id="sp_2"),
    ]
    for r in rows_na:
        r.setdefault("specimen_id", "")
    m_na = repo_no_auto / "datasets/fruits_v2/manifests/staging_manifest.csv"
    _write_staging_csv(m_na, rows_na, extra_cols=extra)
    pol_na = repo_no_auto / "pol.json"
    pol_na.write_text(json.dumps({
        "owner_approved_train_only_sources": ["src_a"],
        "coupled_sources": [["src_a", "src_b_unk"]],
    }), encoding="utf-8")
    c_una, p_una = run_validate(repo_no_auto, m_na, source_policy_path=pol_na, classes=("tao",))
    assert c_una == EXIT_BLOCKED and any("src_b_unk" in r for r in p_una["block_reasons"])

    # Scenario F (3+ source coupled array) & Scenario G (transitive pairs A-B, B-C) + Scenario J (independent source)
    repo_fg = tmp_path / "coupled_multi_transitive"
    rows_fg = [
        _make_row(repo_fg, "train/tao/a1.jpg", "tao", source_name="src_a", specimen_id="sp_a1"),
        _make_row(repo_fg, "train/tao/b1.jpg", "tao", source_name="src_b", specimen_id="sp_b1"),
        _make_row(repo_fg, "train/tao/c1.jpg", "tao", source_name="src_c", specimen_id="sp_c1"),
        _make_row(repo_fg, "train/tao/d1.jpg", "tao", source_name="src_d", specimen_id="sp_d1"),
        _make_row(repo_fg, "train/tao/d2.jpg", "tao", source_name="src_d", specimen_id="sp_d2"),
        _make_row(repo_fg, "train/tao/i1.jpg", "tao", source_name="src_indep", specimen_id="sp_i1"),
        _make_row(repo_fg, "train/tao/i2.jpg", "tao", source_name="src_indep", specimen_id="sp_i2"),
    ]
    m_fg = repo_fg / "datasets/fruits_v2/manifests/staging_manifest.csv"
    _write_staging_csv(m_fg, rows_fg, extra_cols=extra)
    pol_fg = repo_fg / "pol.json"
    pol_fg.write_text(json.dumps({
        "owner_approved_train_only_sources": ["src_a"],
        # Mix 3-element array [a, b, c] and transitive bridge [c, d] -> all {a,b,c,d} TRAIN_ONLY!
        "coupled_sources": [["src_a", "src_b", "src_c"], ["src_c", "src_d"]],
    }), encoding="utf-8")
    out_fg_csv = repo_fg / "datasets/fruits_v2/manifests/v2_split_manifest.csv"
    out_fg_json = repo_fg / "datasets/fruits_v2/manifests/v2_split_summary.json"
    c_fg, p_fg = run_build_manifest(repo_fg, m_fg, out_fg_csv, out_fg_json, source_policy_path=pol_fg, classes=("tao",))
    assert c_fg == EXIT_SUCCESS, p_fg
    fg_rows = _read_built_rows(out_fg_csv)
    for r in fg_rows:
        if r["source_id"] in {"src_a", "src_b", "src_c", "src_d"}:
            assert r["dataset_split"] == "TRAIN"
    # Scenario J: src_indep keeps normal eval-split behavior across VAL & TEST
    assert {r["dataset_split"] for r in fg_rows if r["source_id"] == "src_indep"} == {"VAL", "TEST"}

    # Scenario H (nonexistent source in coupled_sources) vs Scenario I (existing but all-INELIGIBLE source)
    pol_missing = repo_fg / "pol_missing.json"
    pol_missing.write_text(json.dumps({"coupled_sources": [["src_a", "does_not_exist"]]}), encoding="utf-8")
    c_h, p_h = run_validate(repo_fg, m_fg, source_policy_path=pol_missing, classes=("tao",))
    assert c_h == EXIT_FAILED and "nonexistent source_id" in p_h["error"]

    repo_i = tmp_path / "coupled_existing_ineligible"
    rows_i = [
        _make_row(repo_i, "train/tao/a1.jpg", "tao", source_name="src_a", specimen_id="sp1"),
        _make_row(repo_i, "train/tao/a2.jpg", "tao", source_name="src_a", specimen_id="sp2"),
        _make_row(repo_i, "train/tao/a3.jpg", "tao", source_name="src_a", specimen_id="sp3"),
        _make_row(
            repo_i, "train/tao/bad_b.jpg", "tao", source_name="src_b_inelig",
            tax_status="excluded_from_class", qual_status="accepted",
            specimen_id="sp_b", rel_override="datasets/fruits_v2/excluded_from_class/tao/train/bad_b.jpg",
        ),
    ]
    m_i = repo_i / "datasets/fruits_v2/manifests/staging_manifest.csv"
    _write_staging_csv(m_i, rows_i, extra_cols=extra)
    pol_i = repo_i / "pol_i.json"
    pol_i.write_text(json.dumps({
        "coupled_sources": [["src_a", "src_b_inelig"]],
        "source_held_out_rules": {
            "tao": {"train_sources": ["src_a"], "val_sources": ["src_b_inelig"], "test_sources": [], "verified_independent": True}
        },
    }), encoding="utf-8")
    # Different sources in same coupled group assigned to TRAIN vs VAL conflicts immediately:
    c_i_conf, _ = run_validate(repo_i, m_i, source_policy_path=pol_i, classes=("tao",))
    assert c_i_conf == EXIT_FAILED
    # Valid coupling where src_b_inelig exists in staging but has 0 eligible rows (pin VAL -> BLOCKED, NOT FAILED nonexistent; and NEVER promotes INELIGIBLE row)
    pol_i_ok = repo_i / "pol_i_ok.json"
    pol_i_ok.write_text(json.dumps({
        "coupled_sources": [["src_a", "src_b_inelig"]],
    }), encoding="utf-8")
    c_i_val, p_i_val = run_validate(repo_i, m_i, source_policy_path=pol_i_ok, classes=("tao",))
    assert c_i_val == EXIT_SUCCESS or c_i_val == EXIT_BLOCKED  # NEVER EXIT_FAILED nonexistent
    assert p_i_val["eligible_rows"] == 3 and p_i_val["ineligible_rows"] == 1

    # Scenario K: Fruits-360 default TRAIN_ONLY cannot be relaxed by coupling
    repo_k = tmp_path / "coupled_f360"
    rows_k = [
        _make_row(repo_k, "train/tao/f1.jpg", "tao", source_name=FRUITS_360_SOURCE_ID),
        _make_row(repo_k, "train/tao/b1.jpg", "tao", source_name="src_b", specimen_id="sp_b1"),
        _make_row(repo_k, "train/tao/b2.jpg", "tao", source_name="src_b", specimen_id="sp_b2"),
        _make_row(repo_k, "train/tao/c1.jpg", "tao", source_name="src_c", specimen_id="sp_c1"),
        _make_row(repo_k, "train/tao/c2.jpg", "tao", source_name="src_c", specimen_id="sp_c2"),
    ]
    for r in rows_k:
        r.setdefault("specimen_id", "")
    m_k = repo_k / "datasets/fruits_v2/manifests/staging_manifest.csv"
    _write_staging_csv(m_k, rows_k, extra_cols=extra)
    pol_k_bad = repo_k / "pol_k_bad.json"
    pol_k_bad.write_text(json.dumps({
        "coupled_sources": [[FRUITS_360_SOURCE_ID, "src_b"]],
        "source_held_out_rules": {
            "tao": {"train_sources": [], "val_sources": ["src_b"], "test_sources": ["src_c"], "verified_independent": True}
        },
    }), encoding="utf-8")
    c_kb, p_kb = run_validate(repo_k, m_k, source_policy_path=pol_k_bad, classes=("tao",))
    assert c_kb == EXIT_FAILED and "TRAIN_ONLY" in p_kb["error"]

    pol_k_good = repo_k / "pol_k_good.json"
    pol_k_good.write_text(json.dumps({"coupled_sources": [[FRUITS_360_SOURCE_ID, "src_b"]]}), encoding="utf-8")
    out_k_csv = repo_k / "datasets/fruits_v2/manifests/v2_split_manifest.csv"
    out_k_json = repo_k / "datasets/fruits_v2/manifests/v2_split_summary.json"
    c_kg, p_kg = run_build_manifest(repo_k, m_k, out_k_csv, out_k_json, source_policy_path=pol_k_good, classes=("tao",))
    assert c_kg == EXIT_SUCCESS, p_kg
    for r in _read_built_rows(out_k_csv):
        if r["source_id"] in {FRUITS_360_SOURCE_ID, "src_b"}:
            assert r["dataset_split"] == "TRAIN"


# 42. Checkpoint 4I Fix 2 (Scenarios B, C, D, E + unpinned coupling): split pinning propagation & conflict rejection
def test_42_4i_fix2_coupled_sources_val_test_pin_propagation_and_conflicts(tmp_path: Path) -> None:
    extra = ("specimen_id",)

    # Scenarios B & C: src_a pinned VAL -> unpinned coupled sibling src_b inherits VAL (and src_c pinned TEST -> src_d inherits TEST)
    repo_bc = tmp_path / "coupled_pin_prop"
    rows_bc = [
        _make_row(repo_bc, "train/tao/tr1.jpg", "tao", source_name="src_train", specimen_id="sp_t1"),
        _make_row(repo_bc, "train/tao/va1.jpg", "tao", source_name="src_a", specimen_id="sp_a1"),
        _make_row(repo_bc, "train/tao/vb1.jpg", "tao", source_name="src_b", specimen_id="sp_b1"),
        _make_row(repo_bc, "train/tao/tc1.jpg", "tao", source_name="src_c", specimen_id="sp_c1"),
        _make_row(repo_bc, "train/tao/td1.jpg", "tao", source_name="src_d", specimen_id="sp_d1"),
    ]
    m_bc = repo_bc / "datasets/fruits_v2/manifests/staging_manifest.csv"
    _write_staging_csv(m_bc, rows_bc, extra_cols=extra)
    pol_bc = repo_bc / "pol_bc.json"
    pol_bc.write_text(json.dumps({
        "coupled_sources": [["src_a", "src_b"], ["src_c", "src_d"]],
        "source_held_out_rules": {
            "tao": {
                "train_sources": ["src_train"],
                "val_sources": ["src_a"],
                "test_sources": ["src_c"],
                "verified_independent": True,
            }
        },
    }), encoding="utf-8")
    out_csv = repo_bc / "datasets/fruits_v2/manifests/v2_split_manifest.csv"
    out_json = repo_bc / "datasets/fruits_v2/manifests/v2_split_summary.json"
    c_bc, p_bc = run_build_manifest(repo_bc, m_bc, out_csv, out_json, source_policy_path=pol_bc, classes=("tao",))
    assert c_bc == EXIT_SUCCESS, p_bc
    built_bc = {r["staging_image_id"]: r for r in _read_built_rows(out_csv)}
    assert built_bc["train/tao/va1.jpg"]["dataset_split"] == "VAL"
    assert built_bc["train/tao/vb1.jpg"]["dataset_split"] == "VAL"
    assert built_bc["train/tao/tc1.jpg"]["dataset_split"] == "TEST"
    assert built_bc["train/tao/td1.jpg"]["dataset_split"] == "TEST"

    # Unapproved GROUP_UNKNOWN coupled to VAL-pinned source CANNOT enter VAL (fail-closed)
    repo_unk_val = tmp_path / "coupled_unk_val"
    rows_uv = [
        _make_row(repo_unk_val, "train/tao/tr1.jpg", "tao", source_name="src_train", specimen_id="sp_t1"),
        _make_row(repo_unk_val, "train/tao/va1.jpg", "tao", source_name="src_a", specimen_id="sp_a1"),
        _make_row(repo_unk_val, "train/tao/vb_unk.jpg", "tao", source_name="src_b"),  # GROUP_UNKNOWN!
        _make_row(repo_unk_val, "train/tao/te1.jpg", "tao", source_name="src_c", specimen_id="sp_c1"),
    ]
    for r in rows_uv:
        r.setdefault("specimen_id", "")
    m_uv = repo_unk_val / "datasets/fruits_v2/manifests/staging_manifest.csv"
    _write_staging_csv(m_uv, rows_uv, extra_cols=extra)
    pol_uv = repo_unk_val / "pol_uv.json"
    pol_uv.write_text(json.dumps({
        "coupled_sources": [["src_a", "src_b"]],
        "source_held_out_rules": {
            "tao": {"train_sources": ["src_train"], "val_sources": ["src_a"], "test_sources": ["src_c"], "verified_independent": True}
        },
    }), encoding="utf-8")
    c_uv, p_uv = run_validate(repo_unk_val, m_uv, source_policy_path=pol_uv, classes=("tao",))
    assert c_uv == EXIT_FAILED and "GROUP_UNKNOWN" in p_uv["error"]

    # Scenarios D & E: TRAIN_ONLY coupled conflicts with VAL or TEST
    for bad_split_key in ("val_sources", "test_sources"):
        pol_conflict = repo_bc / f"pol_conf_{bad_split_key}.json"
        rule = {"train_sources": ["src_train"], "val_sources": [], "test_sources": [], "verified_independent": True}
        rule[bad_split_key] = ["src_b"]
        pol_conflict.write_text(json.dumps({
            "owner_approved_train_only_sources": ["src_a"],
            "coupled_sources": [["src_a", "src_b"]],
            "source_held_out_rules": {"tao": rule},
        }), encoding="utf-8")
        c_de, p_de = run_validate(repo_bc, m_bc, source_policy_path=pol_conflict, classes=("tao",))
        assert c_de == EXIT_FAILED and "TRAIN_ONLY" in p_de["error"]

    # Unpinned, unlocked coupled sources keep identical split together and count as 1 unit in readiness
    repo_unp = tmp_path / "coupled_unpinned"
    rows_unp = [
        _make_row(repo_unp, "train/tao/a1.jpg", "tao", source_name="src_a", specimen_id="sp_a1"),
        _make_row(repo_unp, "train/tao/b1.jpg", "tao", source_name="src_b", specimen_id="sp_b1"),
        _make_row(repo_unp, "train/tao/c1.jpg", "tao", source_name="src_c", specimen_id="sp_c1"),
    ]
    m_unp = repo_unp / "datasets/fruits_v2/manifests/staging_manifest.csv"
    _write_staging_csv(m_unp, rows_unp, extra_cols=extra)
    pol_unp = repo_unp / "pol_unp.json"
    pol_unp.write_text(json.dumps({"coupled_sources": [["src_a", "src_b"]]}), encoding="utf-8")
    # Only 2 independent units ({src_a, src_b} coupled unit + src_c) -> must BLOCK (cannot isolate TRAIN/VAL/TEST)
    c_u2, _ = run_validate(repo_unp, m_unp, source_policy_path=pol_unp, classes=("tao",))
    assert c_u2 == EXIT_BLOCKED
    # Adding 1 more independent source src_d -> 3 units -> PASS and src_a & src_b share exact same dataset_split
    rows_unp.append(_make_row(repo_unp, "train/tao/d1.jpg", "tao", source_name="src_d", specimen_id="sp_d1"))
    _write_staging_csv(m_unp, rows_unp, extra_cols=extra)
    out_unp_csv = repo_unp / "datasets/fruits_v2/manifests/v2_split_manifest.csv"
    out_unp_json = repo_unp / "datasets/fruits_v2/manifests/v2_split_summary.json"
    c_u3, p_u3 = run_build_manifest(repo_unp, m_unp, out_unp_csv, out_unp_json, source_policy_path=pol_unp, classes=("tao",))
    assert c_u3 == EXIT_SUCCESS, p_u3
    built_unp = {r["staging_image_id"]: r for r in _read_built_rows(out_unp_csv)}
    assert built_unp["train/tao/a1.jpg"]["dataset_split"] == built_unp["train/tao/b1.jpg"]["dataset_split"]
    assert len({r["dataset_split"] for r in built_unp.values()}) == 3


# =============================================================================
# CHECKPOINT 5D-A REGRESSION TESTS — PROVENANCE REGISTRY & MANDATORY POLICIES
# =============================================================================


# 43. Canonical repo provenance registry completeness, license divergence & non-promotion
def test_43_5da_canonical_registry_covers_all_18_sources_and_preserves_divergence() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    reg_path = repo_root / DEFAULT_PROVENANCE_REGISTRY
    staging_path = repo_root / "datasets" / "fruits_v2" / "manifests" / "staging_manifest.csv"

    reg = load_provenance_registry(reg_path)
    assert len(reg.sources_by_id) == 18

    with staging_path.open("r", encoding="utf-8", newline="") as fp:
        staging_reader = csv.DictReader(fp)
        assert tuple(staging_reader.fieldnames or ()) == REQUIRED_STAGING_COLUMNS
        staging_rows = list(staging_reader)

    staging_sources = {r["source_name"] for r in staging_rows}
    assert set(reg.sources_by_id.keys()) == staging_sources

    # No specimen_id column or auto-import into staging_manifest.csv
    assert "specimen_id" not in (staging_reader.fieldnames or ())

    # Every source keeps rights_clearance_status=UNKNOWN and uploader_rights_status=UNVERIFIED
    for ent in reg.sources_by_id.values():
        assert ent.rights_clearance_status == "UNKNOWN"
        assert ent.uploader_rights_status == "UNVERIFIED"

    # Fruits-360 mirror vs upstream divergence & attribution
    f360 = reg.sources_by_id[FRUITS_360_SOURCE_ID]
    assert f360.owner_decision == "TRAIN_ONLY"
    assert f360.source_lock_policy == "TRAIN_ONLY"
    assert f360.allowed_splits == ("TRAIN",)
    assert f360.mirror_license == "MIT"
    assert "CC BY-SA 4.0" in f360.upstream_license and "MIT" in f360.upstream_license
    assert "Mihai Oltean" in f360.attribution and "Horea Mureșan" in f360.attribution

    # Darthraider mirror vs upstream Mendeley lineage & attribution
    darth = reg.sources_by_id[DARTHRAIDER_SOURCE_ID]
    assert darth.owner_decision == "TRAIN_ONLY"
    assert darth.source_lock_policy == "TRAIN_ONLY"
    assert darth.allowed_splits == ("TRAIN",)
    assert darth.mirror_license == "Apache-2.0"
    assert "CC BY 4.0" in darth.upstream_license
    assert darth.upstream_url and "y3649cmgg6/3" in darth.upstream_url
    assert "darthraider" in darth.attribution and "Abhijeet Sutar" in darth.attribution

    # Densu341 EXCLUDE
    densu = reg.sources_by_id[DENSU341_SOURCE_ID]
    assert densu.owner_decision == "EXCLUDE"
    assert densu.source_lock_policy == "OWNER_EXCLUDED"
    assert densu.allowed_splits == ()

    # Four former OWNER_REVIEW sources promoted to EXCLUDE per Owner Q2 decision
    assert len(MANDATORY_OWNER_REVIEW_SOURCES) == 4
    for rev_sid in MANDATORY_OWNER_REVIEW_SOURCES:
        rev_ent = reg.sources_by_id[rev_sid]
        assert rev_ent.owner_decision == "EXCLUDE"
        assert rev_ent.source_lock_policy == "OWNER_EXCLUDED"
        assert rev_ent.allowed_splits == ()

    # Durian external provenance without rights promotion or DIRECT_FIELD_CAPTURE
    durian = reg.sources_by_id[DURIAN_LOCAL_SOURCE_ID]
    assert durian.source_origin == "EXTERNAL"
    assert durian.owner_decision == "EXTERNAL"
    assert durian.rights_clearance_status == "UNKNOWN"
    assert durian.uploader_rights_status == "UNVERIFIED"


# 44. Registry missing, malformed, duplicate, policy-tampered, or unknown source_id fails closed
def test_44_5da_registry_fail_closed_and_unknown_source_rejection(tmp_path: Path) -> None:
    manifest = _build_valid_subset_fixture(tmp_path, ("tao",))
    out_csv = tmp_path / "datasets/fruits_v2/manifests/v2_split_manifest.csv"
    out_json = tmp_path / "datasets/fruits_v2/manifests/v2_split_summary.json"
    safe_model = tmp_path / "models/releases/v2_cand"
    reg_path = tmp_path / DEFAULT_PROVENANCE_REGISTRY

    # Build valid output first before removing/tampering registry
    assert run_build_manifest(tmp_path, manifest, out_csv, out_json, classes=("tao",))[0] == EXIT_SUCCESS

    # Missing registry -> validate, build, preflight, loader ALL fail closed
    saved_bytes = reg_path.read_bytes()
    reg_path.unlink()
    c_val_m, p_val_m = run_validate(tmp_path, manifest, classes=("tao",))
    assert c_val_m == EXIT_FAILED and "Provenance registry not found" in p_val_m["error"]

    out_missing_csv = tmp_path / "missing_reg_out.csv"
    out_missing_json = tmp_path / "missing_reg_out.json"
    c_bld_m, p_bld_m = run_build_manifest(tmp_path, manifest, out_missing_csv, out_missing_json, classes=("tao",))
    assert c_bld_m == EXIT_FAILED and not out_missing_csv.exists()

    c_pre_m, _ = run_training_preflight(
        tmp_path, out_csv, out_json, classes=("tao",),
        min_train_per_class=1, min_val_per_class=1, min_test_per_class=1,
        output_model_dir=safe_model,
    )
    assert c_pre_m == EXIT_FAILED
    with pytest.raises(BuilderFailureError, match="Provenance registry not found"):
        ManifestImageDataset(out_csv, "TRAIN", repo_root=tmp_path, classes=("tao",))

    # Malformed JSON -> fail closed
    reg_path.write_text("{bad json", encoding="utf-8")
    assert run_validate(tmp_path, manifest, classes=("tao",))[0] == EXIT_FAILED

    # Duplicate source_id -> fail closed
    base_data = json.loads(saved_bytes.decode("utf-8"))
    dup_data = json.loads(json.dumps(base_data))
    dup_data["sources"].append(dict(dup_data["sources"][0]))
    dup_reg = tmp_path / "dup_reg.json"
    dup_reg.write_text(json.dumps(dup_data), encoding="utf-8")
    with pytest.raises(BuilderFailureError, match="Duplicate source_id"):
        load_provenance_registry(dup_reg)

    # Policy-tampered registry variations fail closed
    tamper_mutators = [
        ("durian_direct_capture", lambda s: s["source_id"] == DURIAN_LOCAL_SOURCE_ID and s.__setitem__("source_origin", "DIRECT_FIELD_CAPTURE")),
        ("durian_verified_rights", lambda s: s["source_id"] == DURIAN_LOCAL_SOURCE_ID and s.__setitem__("rights_clearance_status", "VERIFIED_CLEAR")),
        ("darth_unlock_val", lambda s: s["source_id"] == DARTHRAIDER_SOURCE_ID and s.__setitem__("allowed_splits", ["TRAIN", "VAL"])),
        ("densu_train_only", lambda s: s["source_id"] == DENSU341_SOURCE_ID and (s.__setitem__("owner_decision", "TRAIN_ONLY") or s.__setitem__("source_lock_policy", "TRAIN_ONLY") or s.__setitem__("allowed_splits", ["TRAIN"]))),
    ]
    for label, mut in tamper_mutators:
        td = json.loads(json.dumps(base_data))
        for item in td["sources"]:
            mut(item)
        tp = tmp_path / f"tamper_reg_{label}.json"
        tp.write_text(json.dumps(td), encoding="utf-8")
        with pytest.raises(BuilderFailureError):
            load_provenance_registry(tp)

    # Restore valid registry and test unknown source_id in staging CSV & split CSV
    reg_path.write_bytes(saved_bytes)
    unk_stage_rows = [
        _make_row(tmp_path, "train/tao/u1.jpg", "tao", source_name="unregistered_mystery_source", specimen_id="sp1")
    ]
    unk_stage = tmp_path / "unk_source_staging.csv"
    _write_staging_csv(unk_stage, unk_stage_rows, extra_cols=("specimen_id",), write_registry=False)
    c_unk_s, p_unk_s = run_validate(tmp_path, unk_stage, classes=("tao",))
    assert c_unk_s == EXIT_FAILED and "unknown source_id" in p_unk_s["error"]

    built = _read_built_rows(out_csv)
    built[0]["source_id"] = "unregistered_mystery_source"
    tampered_split = tmp_path / "unk_split.csv"
    with tampered_split.open("w", encoding="utf-8", newline="") as fp:
        w = csv.DictWriter(fp, fieldnames=list(OUTPUT_MANIFEST_COLUMNS))
        w.writeheader()
        w.writerows(built)
    s_data = json.loads(out_json.read_text(encoding="utf-8"))
    s_data["manifest_sha256"] = hashlib.sha256(tampered_split.read_bytes()).hexdigest()
    tampered_sum = tmp_path / "unk_sum.json"
    tampered_sum.write_text(json.dumps(s_data), encoding="utf-8")
    c_pre_u, p_pre_u = run_training_preflight(
        tmp_path, tampered_split, tampered_sum, classes=("tao",),
        min_train_per_class=1, min_val_per_class=1, min_test_per_class=1,
        output_model_dir=safe_model, verify_sha256=False,
    )
    assert c_pre_u == EXIT_FAILED and "unknown source_id" in p_pre_u["error"]
    with pytest.raises(BuilderFailureError, match="unknown source_id"):
        ManifestImageDataset(tampered_split, "TRAIN", repo_root=tmp_path, classes=("tao",), verify_sha256=False)


# 45. Densu341 EXCLUDE: excluded from candidate manifest, preserved in staging, rejected by overrides/preflight/loader
def test_45_5da_densu341_exclude_cannot_be_bypassed(tmp_path: Path) -> None:
    extra = ("specimen_id",)
    rows = [
        _make_row(tmp_path, f"train/tao/clean_{i}.jpg", "tao", source_name=DURIAN_LOCAL_SOURCE_ID, specimen_id=f"sp_c{i}")
        for i in range(1, 5)
    ] + [
        # Technically ELIGIBLE Densu341 tao rows -> MUST still be excluded!
        _make_row(tmp_path, "train/tao/densu_elig_1.jpg", "tao", source_name=DENSU341_SOURCE_ID, source_filename="UNAVAILABLE_PER_FILE_NAME"),
        _make_row(tmp_path, "train/tao/densu_elig_2.jpg", "tao", source_name=DENSU341_SOURCE_ID, source_filename="UNAVAILABLE_PER_FILE_NAME"),
        # Preserve needs_manual_review cam_sanh state in staging
        _make_row(
            tmp_path, "train/cam_sanh/densu_cam_1.jpg", "cam_sanh",
            source_name=DENSU341_SOURCE_ID, tax_status="needs_manual_review", qual_status="accepted",
            rel_override="datasets/fruits_v2/needs_manual_review/cam_sanh/train/densu_cam_1.jpg",
        ),
    ]
    for r in rows:
        r.setdefault("specimen_id", "")
    manifest = tmp_path / "datasets/fruits_v2/manifests/staging_manifest.csv"
    _write_staging_csv(manifest, rows, extra_cols=extra)
    staging_before = manifest.read_bytes()

    out_csv = tmp_path / "datasets/fruits_v2/manifests/v2_split_manifest.csv"
    out_json = tmp_path / "datasets/fruits_v2/manifests/v2_split_summary.json"
    code, payload = run_build_manifest(tmp_path, manifest, out_csv, out_json, classes=("tao",))
    assert code == EXIT_SUCCESS, payload
    assert payload["total_assigned_rows"] == 4
    assert payload["excluded_source_policy_rows"] == 3
    assert payload["excluded_sources_summary"][DENSU341_SOURCE_ID]["owner_decision"] == "EXCLUDE"
    assert payload["excluded_sources_summary"][DENSU341_SOURCE_ID]["eligible_staging_rows_excluded"] == 2
    assert payload["excluded_sources_summary"][DENSU341_SOURCE_ID]["ineligible_staging_rows_excluded"] == 1
    assert {r["source_id"] for r in _read_built_rows(out_csv)} == {DURIAN_LOCAL_SOURCE_ID}

    # Staging CSV untouched on disk (both tao and cam_sanh needs_manual_review preserved)
    assert manifest.read_bytes() == staging_before
    staging_after = list(csv.DictReader(manifest.open("r", encoding="utf-8", newline="")))
    assert staging_after[-1]["taxonomy_status"] == "needs_manual_review"

    # Generic overrides & manual groups CANNOT bypass Densu341 exclusion
    pol_bypass = tmp_path / "pol_densu_bypass.json"
    for bad_pol in (
        {"owner_approved_train_only_sources": [DENSU341_SOURCE_ID]},
        {"train_only_locked_sources": [FRUITS_360_SOURCE_ID, DARTHRAIDER_SOURCE_ID, DENSU341_SOURCE_ID]},
        {"excluded_sources": list(MANDATORY_OWNER_REVIEW_SOURCES)},  # tried dropping Densu341
        {"source_held_out_rules": {"tao": {"train_sources": [DENSU341_SOURCE_ID], "val_sources": [], "test_sources": [], "verified_independent": True}}},
    ):
        pol_bypass.write_text(json.dumps(bad_pol), encoding="utf-8")
        c_bp, _ = run_validate(tmp_path, manifest, source_policy_path=pol_bypass, classes=("tao",))
        assert c_bp == EXIT_FAILED

    mg_bypass = tmp_path / "mg_densu.json"
    mg_bypass.write_text(
        json.dumps({"clusters": [{"manual_cluster_id": "mc_d", "approved_by": "owner", "image_ids": ["train/tao/densu_elig_1.jpg", "train/tao/densu_elig_2.jpg"]}]}),
        encoding="utf-8",
    )
    c_mg, p_mg = run_validate(tmp_path, manifest, manual_groups_path=mg_bypass, classes=("tao",))
    assert c_mg == EXIT_FAILED and "excluded" in p_mg["error"].lower()

    # If Densu341 is tampered into split CSV -> rejected by preflight & ManifestImageDataset
    built = _read_built_rows(out_csv)
    leaked = dict(
        built[0],
        staging_image_id="train/tao/densu_elig_1.jpg",
        source_id=DENSU341_SOURCE_ID,
        staging_path=rows[4]["staging_path"],
        sha256=rows[4]["sha256"],
        content_id=f"img_{rows[4]['sha256']}",
        dataset_split="TRAIN",
        source_lock_policy="TRAIN_ONLY",
        allowed_splits="TRAIN",
    )
    tampered_csv = tmp_path / "densu_tampered.csv"
    with tampered_csv.open("w", encoding="utf-8", newline="") as fp:
        w = csv.DictWriter(fp, fieldnames=list(OUTPUT_MANIFEST_COLUMNS))
        w.writeheader()
        w.writerows(built + [leaked])
    s_data = json.loads(out_json.read_text(encoding="utf-8"))
    s_data["total_assigned_rows"] = len(built) + 1
    s_data["manifest_sha256"] = hashlib.sha256(tampered_csv.read_bytes()).hexdigest()
    tampered_sum = tmp_path / "densu_tampered.json"
    tampered_sum.write_text(json.dumps(s_data), encoding="utf-8")

    c_pre, p_pre = run_training_preflight(
        tmp_path, tampered_csv, tampered_sum, classes=("tao",),
        min_train_per_class=1, min_val_per_class=1, min_test_per_class=1,
        output_model_dir=tmp_path / "models/releases/v2_cand",
    )
    assert c_pre == EXIT_FAILED and "EXCLUDE" in p_pre["error"]
    with pytest.raises(BuilderFailureError, match="EXCLUDE"):
        ManifestImageDataset(tampered_csv, "TRAIN", repo_root=tmp_path, classes=("tao",))


# 46. All 4 OWNER_REVIEW sources excluded & rejected across builder, overrides, preflight, and loader
@pytest.mark.parametrize("review_source_id", sorted(MANDATORY_OWNER_REVIEW_SOURCES))
def test_46_5da_four_owner_review_sources_excluded_and_enforced(tmp_path: Path, review_source_id: str) -> None:
    extra = ("specimen_id",)
    rows = [
        _make_row(tmp_path, f"train/mit/clean_{i}.jpg", "mit", source_name="roboflow:nguyn-nht-thnh/trai-mit", specimen_id=f"mit_sp{i}")
        for i in range(1, 5)
    ] + [
        _make_row(tmp_path, "train/mit/rev_1.jpg", "mit", source_name=review_source_id, specimen_id="rev_sp1"),
    ]
    manifest = tmp_path / "datasets/fruits_v2/manifests/staging_manifest.csv"
    _write_staging_csv(manifest, rows, extra_cols=extra)

    out_csv = tmp_path / "datasets/fruits_v2/manifests/v2_split_manifest.csv"
    out_json = tmp_path / "datasets/fruits_v2/manifests/v2_split_summary.json"
    code, payload = run_build_manifest(tmp_path, manifest, out_csv, out_json, classes=("mit",))
    assert code == EXIT_SUCCESS, payload
    assert payload["total_assigned_rows"] == 4
    assert review_source_id in payload["excluded_sources_summary"]
    assert payload["excluded_sources_summary"][review_source_id]["owner_decision"] == "EXCLUDE"
    assert review_source_id not in {r["source_id"] for r in _read_built_rows(out_csv)}

    # Generic policy override cannot bypass OWNER_REVIEW
    pol_bad = tmp_path / "pol_rev_bypass.json"
    pol_bad.write_text(json.dumps({"owner_approved_train_only_sources": [review_source_id]}), encoding="utf-8")
    assert run_validate(tmp_path, manifest, source_policy_path=pol_bad, classes=("mit",))[0] == EXIT_FAILED

    # Preflight & loader reject leaked OWNER_REVIEW row
    built = _read_built_rows(out_csv)
    leaked = dict(
        built[0],
        staging_image_id="train/mit/rev_1.jpg",
        source_id=review_source_id,
        staging_path=rows[-1]["staging_path"],
        sha256=rows[-1]["sha256"],
        content_id=f"img_{rows[-1]['sha256']}",
    )
    tampered_csv = tmp_path / "rev_tampered.csv"
    with tampered_csv.open("w", encoding="utf-8", newline="") as fp:
        w = csv.DictWriter(fp, fieldnames=list(OUTPUT_MANIFEST_COLUMNS))
        w.writeheader()
        w.writerows(built + [leaked])
    s_data = json.loads(out_json.read_text(encoding="utf-8"))
    s_data["total_assigned_rows"] = len(built) + 1
    s_data["manifest_sha256"] = hashlib.sha256(tampered_csv.read_bytes()).hexdigest()
    tampered_sum = tmp_path / "rev_tampered.json"
    tampered_sum.write_text(json.dumps(s_data), encoding="utf-8")

    c_pre, p_pre = run_training_preflight(
        tmp_path, tampered_csv, tampered_sum, classes=("mit",),
        min_train_per_class=1, min_val_per_class=1, min_test_per_class=1,
        output_model_dir=tmp_path / "models/releases/v2_cand",
    )
    assert c_pre == EXIT_FAILED and "EXCLUDE" in p_pre["error"]
    with pytest.raises(BuilderFailureError, match="EXCLUDE"):
        ManifestImageDataset(tampered_csv, "TRAIN", repo_root=tmp_path, classes=("mit",))


# 47. Fruits-360 and Darthraider mandatory TRAIN_ONLY enforcement across builder, overrides, preflight, and loader
@pytest.mark.parametrize("locked_source_id", [FRUITS_360_SOURCE_ID, DARTHRAIDER_SOURCE_ID])
def test_47_5da_fruits360_and_darthraider_mandatory_train_only(tmp_path: Path, locked_source_id: str) -> None:
    extra = ("specimen_id",)
    rows = [
        _make_row(tmp_path, "train/chuoi/locked_1.jpg", "chuoi", source_name=locked_source_id),
        _make_row(tmp_path, "train/chuoi/locked_2.jpg", "chuoi", source_name=locked_source_id),
        _make_row(tmp_path, "train/chuoi/ev_1.jpg", "chuoi", source_name="mendeley:6n9zbrp75r/1", specimen_id="ev_sp1"),
        _make_row(tmp_path, "train/chuoi/ev_2.jpg", "chuoi", source_name="mendeley:6n9zbrp75r/1", specimen_id="ev_sp2"),
    ]
    for r in rows:
        r.setdefault("specimen_id", "")
    manifest = tmp_path / "datasets/fruits_v2/manifests/staging_manifest.csv"
    _write_staging_csv(manifest, rows, extra_cols=extra)

    # Default policy locks both to TRAIN_ONLY, allows TRAIN cleanly
    out_csv = tmp_path / "datasets/fruits_v2/manifests/v2_split_manifest.csv"
    out_json = tmp_path / "datasets/fruits_v2/manifests/v2_split_summary.json"
    code, payload = run_build_manifest(tmp_path, manifest, out_csv, out_json, classes=("chuoi",))
    assert code == EXIT_SUCCESS, payload
    built = _read_built_rows(out_csv)
    for r in built:
        if r["source_id"] == locked_source_id:
            assert r["dataset_split"] == "TRAIN"
            assert r["source_lock_policy"] == "TRAIN_ONLY"
            assert r["allowed_splits"] == "TRAIN"

    # Generic policy override cannot unlock VAL/TEST or drop lock
    other_locked = DARTHRAIDER_SOURCE_ID if locked_source_id == FRUITS_360_SOURCE_ID else FRUITS_360_SOURCE_ID
    for bad_pol in (
        {"train_only_locked_sources": [other_locked]},
        {"owner_approved_train_only_sources": [locked_source_id]},
        {"source_held_out_rules": {"chuoi": {"train_sources": [], "val_sources": [locked_source_id], "test_sources": [], "verified_independent": True}}},
        {"source_held_out_rules": {"chuoi": {"train_sources": [], "val_sources": [], "test_sources": [locked_source_id], "verified_independent": True}}},
    ):
        pol_p = tmp_path / "pol_bad_lock.json"
        pol_p.write_text(json.dumps(bad_pol), encoding="utf-8")
        assert run_validate(tmp_path, manifest, source_policy_path=pol_p, classes=("chuoi",))[0] == EXIT_FAILED

    # Tampering row into VAL or TEST is rejected by preflight AND ManifestImageDataset
    for bad_split in ("VAL", "TEST"):
        tampered = _read_built_rows(out_csv)
        idx_locked = next(i for i, r in enumerate(tampered) if r["source_id"] == locked_source_id)
        tampered[idx_locked]["dataset_split"] = bad_split
        tampered[idx_locked]["allowed_splits"] = f"TRAIN,{bad_split}"
        t_csv = tmp_path / f"tampered_{bad_split}.csv"
        with t_csv.open("w", encoding="utf-8", newline="") as fp:
            w = csv.DictWriter(fp, fieldnames=list(OUTPUT_MANIFEST_COLUMNS))
            w.writeheader()
            w.writerows(tampered)
        s_data = json.loads(out_json.read_text(encoding="utf-8"))
        s_data["manifest_sha256"] = hashlib.sha256(t_csv.read_bytes()).hexdigest()
        t_sum = tmp_path / f"tampered_{bad_split}.json"
        t_sum.write_text(json.dumps(s_data), encoding="utf-8")

        c_pre, p_pre = run_training_preflight(
            tmp_path, t_csv, t_sum, classes=("chuoi",),
            min_train_per_class=1, min_val_per_class=1, min_test_per_class=1,
            output_model_dir=tmp_path / "models/releases/v2_cand",
        )
        assert c_pre == EXIT_FAILED and "TRAIN" in p_pre["error"]
        for loader_split in ("TRAIN", bad_split):
            with pytest.raises(BuilderFailureError):
                ManifestImageDataset(t_csv, loader_split, repo_root=tmp_path, classes=("chuoi",))


# 48. Generic source_lock_policy & allowed_splits tamper detection in preflight and loader
def test_48_5da_generic_source_lock_policy_and_allowed_splits_enforced(tmp_path: Path) -> None:
    manifest = _build_valid_subset_fixture(tmp_path, ("tao",))
    out_csv = tmp_path / "datasets/fruits_v2/manifests/v2_split_manifest.csv"
    out_json = tmp_path / "datasets/fruits_v2/manifests/v2_split_summary.json"
    assert run_build_manifest(tmp_path, manifest, out_csv, out_json, classes=("tao",))[0] == EXIT_SUCCESS

    built = _read_built_rows(out_csv)
    val_idx = next(i for i, r in enumerate(built) if r["dataset_split"] == "VAL")
    tampered_cases = [
        ("locked_policy_in_val", lambda rs: rs[val_idx].__setitem__("source_lock_policy", "OWNER_APPROVED_TRAIN_ONLY")),
        ("allowed_splits_mismatch", lambda rs: rs[val_idx].__setitem__("allowed_splits", "TRAIN,TEST")),
        ("empty_allowed_splits", lambda rs: rs[val_idx].__setitem__("allowed_splits", "")),
    ]
    for label, mut in tampered_cases:
        rs = [dict(r) for r in built]
        mut(rs)
        t_csv = tmp_path / f"gen_{label}.csv"
        with t_csv.open("w", encoding="utf-8", newline="") as fp:
            w = csv.DictWriter(fp, fieldnames=list(OUTPUT_MANIFEST_COLUMNS))
            w.writeheader()
            w.writerows(rs)
        s_data = json.loads(out_json.read_text(encoding="utf-8"))
        s_data["manifest_sha256"] = hashlib.sha256(t_csv.read_bytes()).hexdigest()
        t_sum = tmp_path / f"gen_{label}.json"
        t_sum.write_text(json.dumps(s_data), encoding="utf-8")

        assert run_training_preflight(
            tmp_path, t_csv, t_sum, classes=("tao",),
            min_train_per_class=1, min_val_per_class=1, min_test_per_class=1,
            output_model_dir=tmp_path / "models/releases/v2_cand",
        )[0] == EXIT_FAILED
        with pytest.raises(BuilderFailureError):
            ManifestImageDataset(t_csv, "VAL", repo_root=tmp_path, classes=("tao",))


# 49. Live repo read-only validate leaves staging unchanged & enforces all 5D-A counts
def test_49_5da_real_repo_read_only_validate_preserves_staging_and_counts() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    staging_csv = repo_root / "datasets" / "fruits_v2" / "manifests" / "staging_manifest.csv"
    staging_summary = repo_root / "datasets" / "fruits_v2" / "manifests" / "staging_summary.json"
    csv_before = hashlib.sha256(staging_csv.read_bytes()).hexdigest()
    sum_before = hashlib.sha256(staging_summary.read_bytes()).hexdigest()

    code, payload = run_validate(repo_root, staging_csv, verify_sha256=False)
    assert code == EXIT_BLOCKED
    assert payload["status"] == STATUS_BLOCKED
    assert payload["total_staging_rows"] == 5739
    assert payload["excluded_source_policy_rows"] == 1035
    excluded = payload["excluded_sources_summary"]
    assert excluded[DENSU341_SOURCE_ID]["total_staging_rows"] == 900
    for rev_sid in MANDATORY_OWNER_REVIEW_SOURCES:
        assert rev_sid in excluded

    assert hashlib.sha256(staging_csv.read_bytes()).hexdigest() == csv_before
    assert hashlib.sha256(staging_summary.read_bytes()).hexdigest() == sum_before


# =============================================================================
# CHECKPOINT 5E-1 REGRESSION TESTS — DURIAN SIDECAR & GROUP INDIVISIBILITY
# =============================================================================


def _make_durian_sidecar_dict(
    clusters: list[dict],
    *,
    dataset_source: str = DURIAN_LOCAL_SOURCE_ID,
    source_origin: str = "EXTERNAL",
    schema_version: str = MANUAL_GROUPS_SIDECAR_SCHEMA_VERSION,
) -> dict:
    return {
        "schema_version": schema_version,
        "dataset_source": dataset_source,
        "source_origin": source_origin,
        "rights_note": "Test split-isolation sidecar only.",
        "policy_reference": "CHECKPOINT_5E_1",
        "clusters": clusters,
    }


def _make_durian_cluster_entry(
    cluster_id: str,
    member_rows: list[dict],
    *,
    class_name: str = "sau_rieng",
    source_id: str = DURIAN_LOCAL_SOURCE_ID,
    external_specimen_id: str = "EXT_SPEC_TEST",
    physical_specimen_verified: bool = False,
) -> dict:
    return {
        "manual_cluster_id": cluster_id,
        "class_name": class_name,
        "source_id": source_id,
        "grouping_method": "OWNER_CONSERVATIVE_SPLIT_ISOLATION",
        "owner_decision_ref": f"CP5E1-TEST-{cluster_id}",
        "review_status": "OWNER_APPROVED_SPLIT_GROUP",
        "approved_by": "owner",
        "physical_specimen_verified": physical_specimen_verified,
        "external_specimen_ids": [external_specimen_id],
        "group_rationale": "Conservative split isolation; not a physical-fruit assertion.",
        "source_provenance": {
            "external_manifest": "datasets/manifest_phase4_sau_rieng.json",
            "source_folders": ["Durian Samples/Test"],
        },
        "members": [
            {"staging_image_id": r["image_id"], "sha256": r["sha256"]}
            for r in member_rows
        ],
    }


# 50. Live repo manual_groups_durian.json: exact 15 + 34 = 49 members, exact disk/staging SHA match, 414 remain GROUP_UNKNOWN
def test_50_5e1_live_durian_sidecar_exact_49_members_sha_and_validate() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    sidecar_path = repo_root / DEFAULT_MANUAL_GROUPS_DURIAN
    staging_path = repo_root / "datasets" / "fruits_v2" / "manifests" / "staging_manifest.csv"
    reg = load_provenance_registry(repo_root / DEFAULT_PROVENANCE_REGISTRY)

    with staging_path.open("r", encoding="utf-8", newline="") as fp:
        reader = csv.DictReader(fp)
        assert tuple(reader.fieldnames or ()) == REQUIRED_STAGING_COLUMNS
        assert len(OUTPUT_MANIFEST_COLUMNS) == 33
        srows = list(reader)

    valid_ids = {r["image_id"] for r in srows}
    cls_map = {r["image_id"]: r["class_name"] for r in srows}
    src_map = {r["image_id"]: r["source_name"] for r in srows}
    sha_map = {r["image_id"]: r["sha256"] for r in srows}
    path_map = {r["image_id"]: r["staging_path"] for r in srows}

    specs, img_to_cluster = load_manual_group_specs(
        (sidecar_path,),
        valid_image_ids=valid_ids,
        image_class_map=cls_map,
        image_source_map=src_map,
        image_sha_map=sha_map,
        provenance_registry=reg,
    )
    assert len(specs) == 2
    by_cid = {s.manual_cluster_id: s for s in specs}
    assert set(by_cid.keys()) == {"durian_owner_grp_5d7", "durian_owner_grp_24oct2023_class3"}
    assert len(by_cid["durian_owner_grp_5d7"].members) == 15
    assert len(by_cid["durian_owner_grp_24oct2023_class3"].members) == 34
    assert len(img_to_cluster) == 49
    assert by_cid["durian_owner_grp_5d7"].physical_specimen_verified is False
    assert by_cid["durian_owner_grp_24oct2023_class3"].physical_specimen_verified is False

    # Verify all 49 member files exist on disk and match exact SHA-256
    for mid, expected_sha in {**by_cid["durian_owner_grp_5d7"].members, **by_cid["durian_owner_grp_24oct2023_class3"].members}.items():
        disk_path = repo_root / path_map[mid]
        assert disk_path.exists()
        assert hashlib.sha256(disk_path.read_bytes()).hexdigest() == expected_sha

    # Live validate loads sidecar automatically: 49 MANUAL_GROUPED, 414 GROUP_UNKNOWN, Durian rights stay UNKNOWN/UNVERIFIED
    code, payload = run_validate(repo_root, staging_path, verify_sha256=False)
    assert code == EXIT_BLOCKED
    assert payload["manual_group_count"] == 2
    sr_readiness = payload["per_class_readiness"]["sau_rieng"]
    assert sr_readiness["total_staging"] == 463
    assert sr_readiness["MANUAL_GROUPED"] == 49
    assert sr_readiness["GROUP_UNKNOWN"] == 414
    assert sr_readiness["eval_capable_eligible"] == 49
    assert reg.sources_by_id[DURIAN_LOCAL_SOURCE_ID].rights_clearance_status == "UNKNOWN"
    assert reg.sources_by_id[DURIAN_LOCAL_SOURCE_ID].uploader_rights_status == "UNVERIFIED"


# 51. Sidecar integrity: missing image, unknown ID, wrong SHA, duplicate, conflict, empty, malformed JSON, invalid source/class
def test_51_5e1_sidecar_integrity_negative_cases_fail_closed(tmp_path: Path) -> None:
    rows = [
        _make_row(tmp_path, f"train/sau_rieng/d{i}.jpg", "sau_rieng", source_name=DURIAN_LOCAL_SOURCE_ID)
        for i in range(1, 5)
    ] + [
        _make_row(tmp_path, "train/tao/t1.jpg", "tao", source_name=DURIAN_LOCAL_SOURCE_ID),
    ]
    manifest = tmp_path / "datasets/fruits_v2/manifests/staging_manifest.csv"
    _write_staging_csv(manifest, rows)
    sidecar = tmp_path / DEFAULT_MANUAL_GROUPS_DURIAN

    # Optional sidecar absent -> backward compatible (no crash, standard GROUP_UNKNOWN BLOCKED)
    assert not sidecar.exists()
    c_abs, p_abs = run_validate(tmp_path, manifest, classes=("sau_rieng",))
    assert c_abs == EXIT_BLOCKED

    # Malformed JSON -> EXIT_FAILED
    sidecar.write_text("{not valid json", encoding="utf-8")
    assert run_validate(tmp_path, manifest, classes=("sau_rieng",))[0] == EXIT_FAILED

    # Empty clusters list -> EXIT_FAILED
    sidecar.write_text(json.dumps(_make_durian_sidecar_dict([])), encoding="utf-8")
    assert run_validate(tmp_path, manifest, classes=("sau_rieng",))[0] == EXIT_FAILED

    # Empty members list -> EXIT_FAILED
    empty_c = _make_durian_cluster_entry("grp_empty", [])
    sidecar.write_text(json.dumps(_make_durian_sidecar_dict([empty_c])), encoding="utf-8")
    assert run_validate(tmp_path, manifest, classes=("sau_rieng",))[0] == EXIT_FAILED

    # Invalid cluster ID -> EXIT_FAILED
    bad_cid = _make_durian_cluster_entry("bad cluster id!", [rows[0]])
    sidecar.write_text(json.dumps(_make_durian_sidecar_dict([bad_cid])), encoding="utf-8")
    assert run_validate(tmp_path, manifest, classes=("sau_rieng",))[0] == EXIT_FAILED

    # Unknown image ID -> EXIT_FAILED
    unk_c = _make_durian_cluster_entry("grp_unk", [{"image_id": "train/sau_rieng/nope.jpg", "sha256": "a" * 64}])
    sidecar.write_text(json.dumps(_make_durian_sidecar_dict([unk_c])), encoding="utf-8")
    c_u, p_u = run_validate(tmp_path, manifest, classes=("sau_rieng",))
    assert c_u == EXIT_FAILED and "nonexistent image_id" in p_u["error"]

    # Incorrect SHA-256 -> EXIT_FAILED
    bad_sha_c = _make_durian_cluster_entry("grp_badsha", [{"image_id": rows[0]["image_id"], "sha256": "0" * 64}])
    sidecar.write_text(json.dumps(_make_durian_sidecar_dict([bad_sha_c])), encoding="utf-8")
    c_s, p_s = run_validate(tmp_path, manifest, classes=("sau_rieng",))
    assert c_s == EXIT_FAILED and "SHA-256 mismatch" in p_s["error"]

    # Duplicate member inside same cluster -> EXIT_FAILED
    dup_c = _make_durian_cluster_entry("grp_dup", [rows[0], rows[0]])
    sidecar.write_text(json.dumps(_make_durian_sidecar_dict([dup_c])), encoding="utf-8")
    c_d, p_d = run_validate(tmp_path, manifest, classes=("sau_rieng",))
    assert c_d == EXIT_FAILED and "Duplicate member" in p_d["error"]

    # Conflicting membership across two groups -> EXIT_FAILED
    c1 = _make_durian_cluster_entry("grp_a", [rows[0], rows[1]])
    c2 = _make_durian_cluster_entry("grp_b", [rows[1], rows[2]])
    sidecar.write_text(json.dumps(_make_durian_sidecar_dict([c1, c2])), encoding="utf-8")
    c_cf, p_cf = run_validate(tmp_path, manifest, classes=("sau_rieng",))
    assert c_cf == EXIT_FAILED and "conflict" in p_cf["error"].lower()

    # Invalid class / physical_specimen_verified=True / DIRECT_FIELD_CAPTURE -> EXIT_FAILED
    for bad_payload in (
        _make_durian_sidecar_dict([_make_durian_cluster_entry("grp_cls", [rows[4]], class_name="sau_rieng")]),
        _make_durian_sidecar_dict([_make_durian_cluster_entry("grp_cls2", [rows[0]], class_name="not_a_fruit")]),
        _make_durian_sidecar_dict([_make_durian_cluster_entry("grp_src", [rows[0]], source_id="mendeley:7mgj5bvp5h")]),
        _make_durian_sidecar_dict([_make_durian_cluster_entry("grp_phys", [rows[0]], physical_specimen_verified=True)]),
        _make_durian_sidecar_dict([_make_durian_cluster_entry("grp_orig", [rows[0]])], source_origin="DIRECT_FIELD_CAPTURE"),
    ):
        sidecar.write_text(json.dumps(bad_payload), encoding="utf-8")
        assert run_validate(tmp_path, manifest, classes=("sau_rieng",))[0] == EXIT_FAILED

    # Missing image on disk -> EXIT_FAILED
    valid_c = _make_durian_cluster_entry("grp_ok", [rows[0], rows[1]])
    sidecar.write_text(json.dumps(_make_durian_sidecar_dict([valid_c])), encoding="utf-8")
    (tmp_path / rows[0]["staging_path"]).unlink()
    c_miss, p_miss = run_validate(tmp_path, manifest, classes=("sau_rieng",))
    assert c_miss == EXIT_FAILED and "Missing staging image file" in p_miss["error"]


# 52. Group indivisibility, distinct group IDs, partial inclusion rejection, loader/preflight parity & subset compatibility
def test_52_5e1_group_indivisibility_partial_rejection_loader_preflight_parity_and_subset(tmp_path: Path) -> None:
    extra = ("specimen_id",)
    grp1_rows = [
        _make_row(tmp_path, f"val/sau_rieng/g5d7_{i}.jpg", "sau_rieng", source_name=DURIAN_LOCAL_SOURCE_ID)
        for i in range(1, 4)
    ]
    grp2_rows = [
        _make_row(tmp_path, f"val/sau_rieng/goct_{i}.jpg", "sau_rieng", source_name=DURIAN_LOCAL_SOURCE_ID)
        for i in range(1, 5)
    ]
    # Third independent verified group so sau_rieng can populate TRAIN/VAL/TEST cleanly
    grp3_rows = [
        _make_row(tmp_path, f"train/sau_rieng/g3_{i}.jpg", "sau_rieng", source_name=DURIAN_LOCAL_SOURCE_ID, specimen_id="SPEC_3")
        for i in range(1, 3)
    ]
    # Separate class tao to test subset manifest excluding sau_rieng
    tao_rows = [
        _make_row(tmp_path, f"train/tao/t{i}.jpg", "tao", source_name=DURIAN_LOCAL_SOURCE_ID, specimen_id=f"tao_sp_{i}")
        for i in range(1, 5)
    ]
    all_rows = grp1_rows + grp2_rows + grp3_rows + tao_rows
    for r in all_rows:
        r.setdefault("specimen_id", "")

    manifest = tmp_path / "datasets/fruits_v2/manifests/staging_manifest.csv"
    _write_staging_csv(manifest, all_rows, extra_cols=extra)

    sidecar = tmp_path / DEFAULT_MANUAL_GROUPS_DURIAN
    sidecar.write_text(
        json.dumps(
            _make_durian_sidecar_dict(
                [
                    _make_durian_cluster_entry("durian_owner_grp_5d7", grp1_rows, external_specimen_id="27-09-2023_DSLR_CLASS2-MIDRIPE_5D-7"),
                    _make_durian_cluster_entry("durian_owner_grp_24oct2023_class3", grp2_rows, external_specimen_id="24-10-2023_CLASS3"),
                ]
            )
        ),
        encoding="utf-8",
    )

    out_csv = tmp_path / "datasets/fruits_v2/manifests/v2_split_manifest.csv"
    out_json = tmp_path / "datasets/fruits_v2/manifests/v2_split_summary.json"
    safe_model = tmp_path / "models/releases/v2_cand"

    code, payload = run_build_manifest(tmp_path, manifest, out_csv, out_json, classes=("sau_rieng", "tao"))
    assert code == EXIT_SUCCESS, payload
    assert payload["manual_group_count"] == 2

    built = {r["staging_image_id"]: r for r in _read_built_rows(out_csv)}
    g1_ids = {built[r["image_id"]]["split_group_id"] for r in grp1_rows}
    g2_ids = {built[r["image_id"]]["split_group_id"] for r in grp2_rows}
    g1_splits = {built[r["image_id"]]["dataset_split"] for r in grp1_rows}
    g2_splits = {built[r["image_id"]]["dataset_split"] for r in grp2_rows}
    assert len(g1_ids) == 1 and len(g2_ids) == 1 and g1_ids != g2_ids
    assert len(g1_splits) == 1 and len(g2_splits) == 1
    for r in grp1_rows + grp2_rows:
        assert built[r["image_id"]]["rights_clearance_status"] == "UNKNOWN"
        assert built[r["image_id"]]["uploader_rights_status"] == "UNVERIFIED"

    # Preflight and ManifestImageDataset both PASS on clean build
    assert run_training_preflight(
        tmp_path, out_csv, out_json, classes=("sau_rieng", "tao"),
        min_train_per_class=1, min_val_per_class=1, min_test_per_class=1,
        output_model_dir=safe_model,
    )[0] == EXIT_SUCCESS
    for sp in ("TRAIN", "VAL", "TEST"):
        ds = ManifestImageDataset(out_csv, sp, repo_root=tmp_path, classes=("sau_rieng", "tao"))
        assert len(ds) >= 2

    def _write_tampered(name: str, new_rows: list[dict[str, str]]) -> tuple[Path, Path]:
        t_csv = tmp_path / f"{name}.csv"
        with t_csv.open("w", encoding="utf-8", newline="") as fp:
            w = csv.DictWriter(fp, fieldnames=list(OUTPUT_MANIFEST_COLUMNS))
            w.writeheader()
            w.writerows(new_rows)
        s_data = json.loads(out_json.read_text(encoding="utf-8"))
        s_data["total_assigned_rows"] = len(new_rows)
        s_data["manifest_sha256"] = hashlib.sha256(t_csv.read_bytes()).hexdigest()
        t_sum = tmp_path / f"{name}.json"
        t_sum.write_text(json.dumps(s_data), encoding="utf-8")
        return t_csv, t_sum

    # Partial group inclusion (drop 1 member of grp1) -> preflight & loader BOTH reject
    partial_rows = [r for r in _read_built_rows(out_csv) if r["staging_image_id"] != grp1_rows[0]["image_id"]]
    p_csv, p_sum = _write_tampered("partial_grp", partial_rows)
    c_pp, out_pp = run_training_preflight(
        tmp_path, p_csv, p_sum, classes=("sau_rieng", "tao"),
        min_train_per_class=1, min_val_per_class=1, min_test_per_class=1,
        output_model_dir=safe_model,
    )
    assert c_pp == EXIT_FAILED and "partial manual group" in out_pp["error"]
    with pytest.raises(BuilderFailureError, match="partial manual group"):
        ManifestImageDataset(p_csv, "TRAIN", repo_root=tmp_path, classes=("sau_rieng", "tao"))

    # Fracture split_group_id & leak split on 1 member of grp1 -> preflight & loader BOTH reject
    leaked_rows = _read_built_rows(out_csv)
    target_row = next(r for r in leaked_rows if r["staging_image_id"] == grp1_rows[0]["image_id"])
    other_split = "VAL" if target_row["dataset_split"] != "VAL" else "TEST"
    target_row["split_group_id"] = "grp_tampered_split"
    target_row["dataset_split"] = other_split
    l_csv, l_sum = _write_tampered("leaked_grp", leaked_rows)
    assert run_training_preflight(
        tmp_path, l_csv, l_sum, classes=("sau_rieng", "tao"),
        min_train_per_class=1, min_val_per_class=1, min_test_per_class=1,
        output_model_dir=safe_model,
    )[0] == EXIT_FAILED
    with pytest.raises(BuilderFailureError, match="fractured"):
        ManifestImageDataset(l_csv, "TRAIN", repo_root=tmp_path, classes=("sau_rieng", "tao"))

    # Intentional class subset excluding sau_rieng -> valid without requiring durian rows
    sub_csv = tmp_path / "datasets/fruits_v2/manifests/v2_tao_only.csv"
    sub_json = tmp_path / "datasets/fruits_v2/manifests/v2_tao_only.json"
    assert run_build_manifest(tmp_path, manifest, sub_csv, sub_json, classes=("tao",))[0] == EXIT_SUCCESS
    assert run_training_preflight(
        tmp_path, sub_csv, sub_json, classes=("tao",),
        min_train_per_class=1, min_val_per_class=1, min_test_per_class=1,
        output_model_dir=safe_model,
    )[0] == EXIT_SUCCESS
    assert len(ManifestImageDataset(sub_csv, "TRAIN", repo_root=tmp_path, classes=("tao",))) >= 1


# 53. Sidecar cannot bypass Densu341 EXCLUDE, 4 OWNER_REVIEW sources, or Fruits-360/Darthraider TRAIN_ONLY
def test_53_5e1_sidecar_cannot_bypass_source_policies(tmp_path: Path) -> None:
    rows = [
        _make_row(tmp_path, "train/tao/densu_1.jpg", "tao", source_name=DENSU341_SOURCE_ID),
        _make_row(tmp_path, "train/chuoi/darth_1.jpg", "chuoi", source_name=DARTHRAIDER_SOURCE_ID),
        _make_row(tmp_path, "train/chuoi/f360_1.jpg", "chuoi", source_name=FRUITS_360_SOURCE_ID),
        _make_row(tmp_path, "train/chuoi/ev1.jpg", "chuoi", source_name="mendeley:6n9zbrp75r/1", specimen_id="sp1"),
        _make_row(tmp_path, "train/chuoi/ev2.jpg", "chuoi", source_name="mendeley:6n9zbrp75r/1", specimen_id="sp2"),
    ]
    for idx, rev_src in enumerate(sorted(MANDATORY_OWNER_REVIEW_SOURCES)):
        rows.append(_make_row(tmp_path, f"train/mit/rev_{idx}.jpg", "mit", source_name=rev_src))
    for r in rows:
        r.setdefault("specimen_id", "")

    manifest = tmp_path / "datasets/fruits_v2/manifests/staging_manifest.csv"
    _write_staging_csv(manifest, rows, extra_cols=("specimen_id",))
    sidecar = tmp_path / DEFAULT_MANUAL_GROUPS_DURIAN

    # Densu341 in sidecar -> EXIT_FAILED
    sidecar.write_text(
        json.dumps(
            _make_durian_sidecar_dict(
                [_make_durian_cluster_entry("grp_densu", [rows[0]], class_name="tao", source_id=DENSU341_SOURCE_ID)],
                dataset_source=DENSU341_SOURCE_ID,
            )
        ),
        encoding="utf-8",
    )
    assert run_validate(tmp_path, manifest, classes=("tao",))[0] == EXIT_FAILED

    # Each of the 4 OWNER_REVIEW sources in sidecar -> EXIT_FAILED
    for idx, rev_src in enumerate(sorted(MANDATORY_OWNER_REVIEW_SOURCES)):
        rev_row = rows[5 + idx]
        sidecar.write_text(
            json.dumps(
                _make_durian_sidecar_dict(
                    [_make_durian_cluster_entry(f"grp_rev_{idx}", [rev_row], class_name="mit", source_id=rev_src)],
                    dataset_source=rev_src,
                )
            ),
            encoding="utf-8",
        )
        assert run_validate(tmp_path, manifest, classes=("mit",))[0] == EXIT_FAILED

    # Grouping Fruits-360 or Darthraider via sidecar STILL locks them strictly to TRAIN_ONLY
    for lock_idx, lock_src in ((1, DARTHRAIDER_SOURCE_ID), (2, FRUITS_360_SOURCE_ID)):
        sidecar.write_text(
            json.dumps(
                _make_durian_sidecar_dict(
                    [_make_durian_cluster_entry(f"grp_lock_{lock_idx}", [rows[lock_idx]], class_name="chuoi", source_id=lock_src)],
                    dataset_source=lock_src,
                )
            ),
            encoding="utf-8",
        )
        out_csv = tmp_path / f"datasets/fruits_v2/manifests/v2_lock_{lock_idx}.csv"
        out_json = tmp_path / f"datasets/fruits_v2/manifests/v2_lock_{lock_idx}.json"
        code, _ = run_build_manifest(tmp_path, manifest, out_csv, out_json, classes=("chuoi",))
        assert code == EXIT_SUCCESS
        for r in _read_built_rows(out_csv):
            if r["source_id"] in {FRUITS_360_SOURCE_ID, DARTHRAIDER_SOURCE_ID}:
                assert r["dataset_split"] == "TRAIN"
                assert r["source_lock_policy"] == "TRAIN_ONLY"
                assert r["allowed_splits"] == "TRAIN"


# 52. Q3 VAL/TEST independence and capped-group quota (30/30, >=6 groups/split, <=5/group)
def test_52_q3_eval_quota_enforces_30_30_6_groups_cap_5() -> None:
    from training.v2_dataset_builder import evaluate_q3_eval_quota

    # Passing case: 6 VAL groups x 5 images = 30, 6 TEST groups x 5 images = 30
    good_rows = []
    for sp, prefix in (("VAL", "vg"), ("TEST", "tg")):
        for g in range(6):
            for i in range(5):
                good_rows.append(
                    {
                        "class_name": "tao",
                        "dataset_split": sp,
                        "group_policy_status": "MANUAL_GROUPED",
                        "split_group_id": f"{prefix}_{g}",
                    }
                )
    ok, per_cls, blockers = evaluate_q3_eval_quota(good_rows, classes=("tao",))
    assert ok and not blockers
    assert per_cls["tao"]["val_groups"] == 6 and per_cls["tao"]["val_capped"] == 30
    assert per_cls["tao"]["test_groups"] == 6 and per_cls["tao"]["test_capped"] == 30

    # Failing case: 1 group with 30 images in VAL must be capped at 5 and fail-closed
    inflated_rows = [
        {"class_name": "tao", "dataset_split": "VAL", "group_policy_status": "MANUAL_GROUPED", "split_group_id": "vg_only"}
        for _ in range(30)
    ] + [r for r in good_rows if r["dataset_split"] == "TEST"]
    ok_bad, per_bad, blockers_bad = evaluate_q3_eval_quota(inflated_rows, classes=("tao",))
    assert not ok_bad
    assert per_bad["tao"]["val_groups"] == 1 and per_bad["tao"]["val_capped"] == 5
    assert any("VAL quota unmet" in b for b in blockers_bad)


# 53. Q4/Q5 academic waiver is preserved separately from UNKNOWN rights and blocked on EXCLUDE
def test_53_q4_q5_academic_waiver_preserves_unknown_rights_and_blocks_excluded() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    reg = load_provenance_registry(repo_root / DEFAULT_PROVENANCE_REGISTRY)

    # Durian DSLR & open sources carry academic waiver while keeping rights UNKNOWN/UNVERIFIED
    for sid in (DURIAN_LOCAL_SOURCE_ID, FRUITS_360_SOURCE_ID, DARTHRAIDER_SOURCE_ID):
        ent = reg.sources_by_id[sid]
        assert ent.academic_waiver_status == "OWNER_DECLARED_INTERNAL_ACADEMIC_WAIVER"
        assert ent.academic_waiver_scope == "INTERNAL_TRAINING_ONLY_NO_REDISTRIBUTION"
        assert ent.rights_clearance_status == "UNKNOWN"
        assert ent.uploader_rights_status == "UNVERIFIED"

    # Excluded sources must NOT carry an academic waiver
    for sid in ({DENSU341_SOURCE_ID} | MANDATORY_OWNER_REVIEW_SOURCES):
        ent = reg.sources_by_id[sid]
        assert ent.owner_decision == "EXCLUDE"
        assert ent.academic_waiver_status == "NONE"





