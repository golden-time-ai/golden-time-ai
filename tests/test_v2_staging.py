"""Unit tests for Golden Time AI V2 dataset staging safety and rules."""

from __future__ import annotations

import csv
import json
from pathlib import Path

from PIL import Image

from scripts.prepare_v2_staging import (
    ALLOWED_QUALITY_STATUS,
    ALLOWED_TAXONOMY_STATUS,
    MANIFEST_COLUMNS,
    REASON_CLEMENTINE_MANDARINE,
    REASON_DENSU341_CAM_SANH,
    REASON_DUA_GRAYSCALE,
    REASON_MIT_UNDER_RES,
    REASON_OPUNTIA,
    SourceInfo,
    analyze_image_properties,
    classify_staging_decision,
    main as staging_main,
)


def _make_rgb_img(path: Path, size: tuple[int, int] = (224, 224), gray: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    im = Image.new("RGB", size, (120, 120, 120) if gray else (220, 80, 40))
    im.save(path, format="JPEG", quality=95)


def test_staging_rules_match_owner_conditions(tmp_path: Path) -> None:
    gray_dua = tmp_path / "dua_gray.jpg"
    _make_rgb_img(gray_dua, gray=True)
    props_dua = analyze_image_properties(gray_dua)
    tax, qual, reason = classify_staging_decision(
        "dua", SourceInfo("hf:PedroSampaio/fruits-360", "F360:Pineapple#1", "Pineapple"), props_dua
    )
    assert (tax, qual, reason) == ("accepted", "quarantined", REASON_DUA_GRAYSCALE)

    small_mit = tmp_path / "mit_small.jpg"
    _make_rgb_img(small_mit, size=(135, 200))
    props_mit = analyze_image_properties(small_mit)
    tax, qual, reason = classify_staging_decision(
        "mit", SourceInfo("roboflow:test", "j.jpg"), props_mit
    )
    assert (tax, qual, reason) == ("accepted", "quarantined", REASON_MIT_UNDER_RES)

    ok_img = tmp_path / "ok.jpg"
    _make_rgb_img(ok_img, size=(224, 224))
    props_ok = analyze_image_properties(ok_img)

    # Opuntia excluded from thanh_long (not rejected)
    tax, qual, reason = classify_staging_decision(
        "thanh_long",
        SourceInfo("hf:PedroSampaio/fruits-360", "F360:Cactus fruit#1", "Cactus fruit"),
        props_ok,
    )
    assert (tax, qual, reason) == ("excluded_from_class", "accepted", REASON_OPUNTIA)

    # Clementine excluded from cam_sanh
    tax, qual, reason = classify_staging_decision(
        "cam_sanh",
        SourceInfo("hf:PedroSampaio/fruits-360", "F360:Clementine#1", "Clementine"),
        props_ok,
    )
    assert (tax, qual, reason) == ("excluded_from_class", "accepted", REASON_CLEMENTINE_MANDARINE)

    # Densu341 cam_sanh routed to needs_manual_review
    tax, qual, reason = classify_staging_decision(
        "cam_sanh",
        SourceInfo("kaggle_densu341_local_extracted", "cam_sanh_fresh_0001.jpg", "freshoranges"),
        props_ok,
    )
    assert (tax, qual, reason) == ("needs_manual_review", "accepted", REASON_DENSU341_CAM_SANH)


def test_fail_closed_anti_overwrite_and_same_basename_splits(tmp_path: Path, monkeypatch) -> None:
    repo = tmp_path / "repo"
    # Create V1 images including colliding basename across train and val
    _make_rgb_img(repo / "datasets" / "fruits" / "train" / "cam_sanh" / "cam_sanh_fresh_0001.jpg")
    _make_rgb_img(repo / "datasets" / "fruits" / "val" / "cam_sanh" / "cam_sanh_fresh_0001.jpg")
    _make_rgb_img(repo / "datasets" / "fruits" / "train" / "dua" / "dua_g.jpg", gray=True)
    _make_rgb_img(repo / "datasets" / "fruits" / "train" / "mit" / "mit_s.jpg", size=(129, 200))

    # Avoid loading large user HF cache in unit test
    monkeypatch.setattr("scripts.prepare_v2_staging.load_hf_parquet_hash_map", lambda: {})

    rc = staging_main(["--repo-root", str(repo), "--raw-downloads-dir", str(tmp_path / "missing")])
    assert rc == 0

    manifest_path = repo / "datasets" / "fruits_v2" / "manifests" / "staging_manifest.csv"
    with manifest_path.open("r", encoding="utf-8") as fp:
        reader = csv.DictReader(fp)
        assert reader.fieldnames == MANIFEST_COLUMNS
        rows = list(reader)

    assert len(rows) == 4
    assert all(r["taxonomy_status"] in ALLOWED_TAXONOMY_STATUS for r in rows)
    assert all(r["quality_status"] in ALLOWED_QUALITY_STATUS for r in rows)
    assert len({r["staging_path"] for r in rows}) == 4

    summary = json.loads(
        (repo / "datasets" / "fruits_v2" / "manifests" / "staging_summary.json").read_text(encoding="utf-8")
    )
    assert summary["v1_total_images"] == 4
    assert summary["v2_staged_total_images"] == 4

    # Re-running without --verify-only must fail closed (anti-overwrite)
    try:
        staging_main(["--repo-root", str(repo), "--raw-downloads-dir", str(tmp_path / "missing")])
        raise AssertionError("Expected FileExistsError on non-empty staging directory")
    except FileExistsError:
        pass
