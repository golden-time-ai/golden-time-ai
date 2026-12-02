"""
Unit tests for Dataset Contract V3 (app/schemas/dataset_contract_v3.py).

Covers structural validation, canonical identity, UTC timestamp rules,
Pydantic V2 deep immutability, JSON round-trip, fail-closed rights invariants,
co-ownership constraints, reviewer signature structure, and manifest integrity.

Note: These are strictly structural/contract tests using synthetic fixtures.
Cryptographic Ed25519 verification, Trust Store checks, and legal approvals
are outside CP5.1 scope.
"""

from datetime import datetime, timedelta, timezone
import hashlib
import json
import math
import pytest
from pydantic import ValidationError

from app.core.registry import fruit_registry
from app.schemas.dataset_contract_v3 import (
    CANONICAL_CLASS_IDS,
    AcquisitionMethod,
    AnnotationAttributes,
    AnnotationStatus,
    AnnotationV3,
    AttributeOcclusion,
    AttributeTruncation,
    AttributeVisibility,
    AttributionStatus,
    BoxDimensionsPx,
    ClassDistributionEntryV3,
    ClassDistributionV3,
    CoordinateSystem,
    CropProvenance,
    DatasetIntegrityV3,
    DatasetSplit,
    EvidenceRecordV3,
    ExternalSourceLineage,
    GeometryType,
    ImageProcessingStatus,
    ImageRecordV3,
    LicenseGrantV3,
    LicenseStatus,
    ManifestHeaderV3,
    ManifestV3Unified,
    PermissionDetailV3,
    PermissionState,
    ReviewStatus,
    ReviewerSignatureV3,
    RightsManagementV3,
    RightsRestrictionType,
    RightsRestrictionV3,
    RightsTarget,
    RightsVerificationStatus,
    SignatureAlgorithm,
    SourceProvenanceV3,
    SplitDistributionV3,
    TrainingEligibilityStatus,
    UploaderRightsStatus,
    compute_records_digest_sha256,
)


# =============================================================================
# DETERMINISTIC SYNTHETIC TEST HELPERS (NO REAL DATASET ACCESS)
# =============================================================================


def _hex64(seed: str) -> str:
    return hashlib.sha256(seed.encode("utf-8")).hexdigest()


def _hex32(seed: str) -> str:
    return _hex64(seed)[:32]


def _hex128(seed: str) -> str:
    return _hex64(seed + "_a") + _hex64(seed + "_b")


_UTC_BASE = datetime(2026, 11, 27, 10, 0, 0, tzinfo=timezone.utc)


def make_pending_permission(target: RightsTarget) -> PermissionDetailV3:
    return PermissionDetailV3(
        target=target,
        permission_state=PermissionState.UNKNOWN,
        verification_status=RightsVerificationStatus.PENDING_LEGAL_AUDIT,
        effective_eligibility=TrainingEligibilityStatus.PENDING_LEGAL_AUDIT,
    )


def make_pending_rights() -> RightsManagementV3:
    return RightsManagementV3(
        research_training=make_pending_permission(RightsTarget.RESEARCH_TRAINING),
        commercial_training=make_pending_permission(RightsTarget.COMMERCIAL_TRAINING),
        commercial_inference=make_pending_permission(RightsTarget.COMMERCIAL_INFERENCE),
        weights_distribution=make_pending_permission(RightsTarget.WEIGHTS_DISTRIBUTION),
        dataset_redistribution=make_pending_permission(RightsTarget.DATASET_REDISTRIBUTION),
    )


def make_verified_structural_rights(
    seed: str = "synthetic_1",
    *,
    is_co_owned: bool = False,
    co_owner_unanimous_consent: bool | None = None,
    attribution_status: AttributionStatus = AttributionStatus.SATISFIED,
    commercial_training_eligible: bool = True,
    weights_distribution_eligible: bool = False,
    dataset_redistribution_eligible: bool = False,
) -> RightsManagementV3:
    """Create a synthetic structurally valid RightsManagementV3 fixture."""
    ev_id = f"evd_{_hex32(seed + '_ev')}"
    grt_id = f"grt_{_hex32(seed + '_grt')}"
    rev_id = f"rev_{_hex32(seed + '_rev')}"

    ev = EvidenceRecordV3(
        evidence_id=ev_id,
        evidence_type="SYNTHETIC_STRUCTURAL_TEST_FIXTURE",
        description="Synthetic fixture evidence record",
        artifact_ref=f"fixtures/{ev_id}.txt",
        artifact_sha256=_hex64(seed + "_artifact"),
        recorded_at=_UTC_BASE,
    )
    grant = LicenseGrantV3(
        grant_id=grt_id,
        license_spdx_or_name="CC-BY-4.0",
        license_status=LicenseStatus.VERIFIED,
        uploader_rights_status=UploaderRightsStatus.VERIFIED_AUTHOR,
        is_co_owned=is_co_owned,
        co_owner_unanimous_consent=co_owner_unanimous_consent,
        attribution_status=attribution_status,
        evidence_ids=(ev_id,),
    )
    sig = ReviewerSignatureV3(
        review_id=rev_id,
        reviewer_id="synthetic_reviewer_01",
        key_id="synthetic_key_01",
        signature_algorithm=SignatureAlgorithm.ED25519,
        signature=_hex128(seed + "_sig"),
        signed_at=_UTC_BASE + timedelta(minutes=5),
        payload_version="v3.0",
        evidence_ids=(ev_id,),
    )

    def _perm(target: RightsTarget, enabled: bool) -> PermissionDetailV3:
        if enabled:
            return PermissionDetailV3(
                target=target,
                permission_state=PermissionState.ALLOWED,
                verification_status=RightsVerificationStatus.VERIFIED,
                effective_eligibility=TrainingEligibilityStatus.ELIGIBLE,
                grant_ids=(grt_id,),
                evidence_ids=(ev_id,),
                reviewer_signature_ids=(rev_id,),
            )
        return make_pending_permission(target)

    return RightsManagementV3(
        research_training=_perm(RightsTarget.RESEARCH_TRAINING, True),
        commercial_training=_perm(RightsTarget.COMMERCIAL_TRAINING, commercial_training_eligible),
        commercial_inference=_perm(RightsTarget.COMMERCIAL_INFERENCE, commercial_training_eligible),
        weights_distribution=_perm(RightsTarget.WEIGHTS_DISTRIBUTION, weights_distribution_eligible),
        dataset_redistribution=_perm(RightsTarget.DATASET_REDISTRIBUTION, dataset_redistribution_eligible),
        grants=(grant,),
        evidence_records=(ev,),
        reviewer_signatures=(sig,),
    )


def make_synthetic_record(
    seed: str = "rec_1",
    *,
    class_id: str = "man",
    cultivar: str | None = "man_an_phuoc",
    dataset_split: DatasetSplit = DatasetSplit.UNASSIGNED,
    split_group_id: str | None = None,
    processing_status: ImageProcessingStatus = ImageProcessingStatus.RAW,
    with_bbox: bool = False,
    approved: bool = False,
    rights: RightsManagementV3 | None = None,
    training_eligibility: TrainingEligibilityStatus = TrainingEligibilityStatus.PENDING_LEGAL_AUDIT,
) -> ImageRecordV3:
    sha = _hex64(seed)
    ann_status = AnnotationStatus.ANNOTATED if with_bbox else AnnotationStatus.WHOLE_IMAGE
    rev_status = ReviewStatus.APPROVED if approved else ReviewStatus.PENDING_REVIEW

    ann = AnnotationV3(
        annotation_id=f"ann_{seed}",
        class_id=class_id,
        cultivar=cultivar,
        annotation_status=ann_status,
        review_status=rev_status,
        geometry_type=GeometryType.BBOX_INSTANCE if with_bbox else GeometryType.NONE,
        coordinate_system=CoordinateSystem.NORMALIZED_XYXY if with_bbox else CoordinateSystem.NONE,
        bbox=(0.1, 0.2, 0.8, 0.9) if with_bbox else None,
        pixel_bbox=(40, 80, 320, 360) if with_bbox else None,
        box_dimensions_px=BoxDimensionsPx(width=280, height=280, area_pixels=78400) if with_bbox else None,
        attributes=AnnotationAttributes(
            occlusion=AttributeOcclusion.NONE,
            truncation=AttributeTruncation.NONE,
            visibility=AttributeVisibility.CLEAR,
        ),
        annotated_at=_UTC_BASE,
        reviewed_at=(_UTC_BASE + timedelta(minutes=1)) if approved else None,
    )
    prov = SourceProvenanceV3(
        source_id=f"src_{_hex32(seed + '_src')}",
        acquisition_method=AcquisitionMethod.INTERNAL_PILOT,
        collector_id="collector_synthetic",
        original_filename=f"{seed}.jpg",
        source_recorded_at=_UTC_BASE,
    )
    return ImageRecordV3(
        image_id=f"img_{sha}",
        sha256=sha,
        file_name=f"{seed}.jpg",
        width=400,
        height=400,
        image_processing_status=processing_status,
        dataset_split=dataset_split,
        split_group_id=split_group_id,
        annotation=ann,
        provenance=prov,
        rights=rights or make_pending_rights(),
        training_eligibility=training_eligibility,
    )


def make_manifest_from_records(
    records: tuple[ImageRecordV3, ...],
    *,
    include_digest: bool = True,
) -> ManifestV3Unified:
    class_counts: dict[str, int] = {}
    split_counts = {
        DatasetSplit.TRAIN: 0,
        DatasetSplit.VAL: 0,
        DatasetSplit.TEST: 0,
        DatasetSplit.UNASSIGNED: 0,
    }
    for rec in records:
        class_counts[rec.annotation.class_id] = class_counts.get(rec.annotation.class_id, 0) + 1
        split_counts[rec.dataset_split] += 1

    entries = tuple(
        ClassDistributionEntryV3(class_id=cid, count=cnt)
        for cid, cnt in sorted(class_counts.items())
    )
    digest = compute_records_digest_sha256(records) if include_digest else None

    return ManifestV3Unified(
        header=ManifestHeaderV3(
            dataset_name="synthetic_v3_test",
            release_tag="v3.0.0-test",
            created_at=_UTC_BASE,
        ),
        records=records,
        class_distribution=ClassDistributionV3(entries=entries, total_records=len(records)),
        split_distribution=SplitDistributionV3(
            train_count=split_counts[DatasetSplit.TRAIN],
            val_count=split_counts[DatasetSplit.VAL],
            test_count=split_counts[DatasetSplit.TEST],
            unassigned_count=split_counts[DatasetSplit.UNASSIGNED],
            total_count=len(records),
        ),
        integrity=DatasetIntegrityV3(
            record_count=len(records),
            unique_sha256_count=len({r.sha256 for r in records}),
            records_digest_sha256=digest,
        ),
    )


# =============================================================================
# 1. ENUM VALIDATION & 2. CANONICAL CLASS IDS
# =============================================================================


class TestEnumsAndTaxonomy:
    def test_all_core_enums_exist_with_expected_values(self):
        assert {e.value for e in ImageProcessingStatus} == {
            "RAW",
            "PREPROCESSED",
            "CROPPED",
            "UNDETERMINED",
        }
        assert "ARCHIVED" not in {e.value for e in ImageProcessingStatus}
        assert {e.value for e in DatasetSplit} == {"TRAIN", "VAL", "TEST", "UNASSIGNED"}
        assert {e.value for e in RightsTarget} == {
            "RESEARCH_TRAINING",
            "COMMERCIAL_TRAINING",
            "COMMERCIAL_INFERENCE",
            "WEIGHTS_DISTRIBUTION",
            "DATASET_REDISTRIBUTION",
        }
        assert {e.value for e in TrainingEligibilityStatus} == {
            "ELIGIBLE",
            "RESTRICTED",
            "PENDING_LEGAL_AUDIT",
            "INELIGIBLE",
        }

    def test_canonical_class_ids_match_registry_20_classes(self):
        registry_ids = set(fruit_registry.get_class_ids())
        assert len(registry_ids) == 20
        assert CANONICAL_CLASS_IDS == registry_ids
        assert "man" in CANONICAL_CLASS_IDS
        assert "MAN_AN_PHUOC" not in CANONICAL_CLASS_IDS
        assert "man_an_phuoc" not in CANONICAL_CLASS_IDS

    def test_rejects_invalid_class_id_and_man_an_phuoc_as_class_id(self):
        for bad_cid in ("MAN_AN_PHUOC", "man_an_phuoc", "apple", "unknown_fruit", ""):
            with pytest.raises(ValidationError):
                AnnotationV3(
                    annotation_id="ann_1",
                    class_id=bad_cid,
                    annotation_status=AnnotationStatus.WHOLE_IMAGE,
                    review_status=ReviewStatus.PENDING_REVIEW,
                    geometry_type=GeometryType.NONE,
                    coordinate_system=CoordinateSystem.NONE,
                )

    def test_accepts_man_with_cultivar_metadata(self):
        ann = AnnotationV3(
            annotation_id="ann_man_1",
            class_id="man",
            cultivar="man_an_phuoc",
            annotation_status=AnnotationStatus.WHOLE_IMAGE,
            review_status=ReviewStatus.PENDING_REVIEW,
            geometry_type=GeometryType.NONE,
            coordinate_system=CoordinateSystem.NONE,
        )
        assert ann.class_id == "man"
        assert ann.cultivar == "man_an_phuoc"


# =============================================================================
# 3. CANONICAL IMAGE IDS, 4. NON-IMAGE IDS & 5. SHA256 VALIDATION
# =============================================================================


class TestCanonicalIdentities:
    def test_image_id_requires_img_prefix_and_matching_lowercase_sha256(self):
        sha = _hex64("fruit_a")
        rec = make_synthetic_record("fruit_a")
        assert rec.image_id == f"img_{sha}"

        # Uppercase rejected
        with pytest.raises(ValidationError):
            ImageRecordV3(
                **{
                    **rec.model_dump(),
                    "image_id": f"img_{sha.upper()}",
                    "sha256": sha.upper(),
                }
            )

        # Mismatched sha256 vs image_id rejected
        other_sha = _hex64("fruit_b")
        with pytest.raises(ValidationError):
            ImageRecordV3(**{**rec.model_dump(), "image_id": f"img_{other_sha}"})

    def test_non_image_ids_enforce_prefix_32_lowercase_hex(self):
        valid_src = f"src_{_hex32('s1')}"
        prov = SourceProvenanceV3(
            source_id=valid_src,
            acquisition_method=AcquisitionMethod.INTERNAL_PILOT,
            collector_id="col_1",
            source_recorded_at=_UTC_BASE,
        )
        assert prov.source_id == valid_src

        for bad_src in (
            f"src_{_hex32('s1').upper()}",
            f"src_{_hex32('s1')[:-1]}",
            f"src_{_hex64('s1')}",
            f"img_{_hex32('s1')}",
            f"src_{'z' * 32}",
        ):
            with pytest.raises(ValidationError):
                SourceProvenanceV3(
                    source_id=bad_src,
                    acquisition_method=AcquisitionMethod.INTERNAL_PILOT,
                    collector_id="col_1",
                    source_recorded_at=_UTC_BASE,
                )

        # Test rev_, grt_, evd_, rst_ prefixes
        with pytest.raises(ValidationError):
            EvidenceRecordV3(
                evidence_id=f"wrong_{_hex32('e1')}",
                evidence_type="DOC",
                description="desc",
                artifact_ref="ref",
                recorded_at=_UTC_BASE,
            )
        with pytest.raises(ValidationError):
            LicenseGrantV3(
                grant_id=f"evd_{_hex32('g1')}",
                license_spdx_or_name="CC-BY-4.0",
                license_status=LicenseStatus.UNVERIFIED,
                uploader_rights_status=UploaderRightsStatus.UNVERIFIED,
            )
        with pytest.raises(ValidationError):
            RightsRestrictionV3(
                restriction_id=f"grt_{_hex32('r1')}",
                target_rights=(RightsTarget.COMMERCIAL_TRAINING,),
                restriction_type=RightsRestrictionType.NON_COMMERCIAL,
                scope_description="scope",
                is_blocking=True,
            )


# =============================================================================
# 6. DATASET SPLIT & 7. IMAGE PROCESSING STATUS
# =============================================================================


class TestSplitAndProcessingStatus:
    def test_dataset_split_non_nullable_and_supports_unassigned(self):
        rec = make_synthetic_record("split_1", dataset_split=DatasetSplit.UNASSIGNED)
        assert rec.dataset_split == DatasetSplit.UNASSIGNED

        with pytest.raises(ValidationError):
            ImageRecordV3(**{**rec.model_dump(), "dataset_split": None})

    def test_image_processing_status_undetermined_and_rejects_archived(self):
        rec = make_synthetic_record(
            "proc_1", processing_status=ImageProcessingStatus.UNDETERMINED
        )
        assert rec.image_processing_status == ImageProcessingStatus.UNDETERMINED

        with pytest.raises(ValidationError):
            ImageRecordV3(**{**rec.model_dump(), "image_processing_status": "ARCHIVED"})

    def test_no_resolution_inference_on_processing_status(self):
        # High-resolution image remains UNDETERMINED or PREPROCESSED as declared
        rec = make_synthetic_record(
            "proc_2", processing_status=ImageProcessingStatus.UNDETERMINED
        )
        big_rec = ImageRecordV3(**{**rec.model_dump(), "width": 6000, "height": 4000})
        assert big_rec.image_processing_status == ImageProcessingStatus.UNDETERMINED


# =============================================================================
# 8, 9, 10. ANNOTATION & BOUNDING BOX VALIDATION
# =============================================================================


class TestAnnotationAndBBox:
    def test_whole_image_annotation_allows_optional_none_bbox(self):
        ann = AnnotationV3(
            annotation_id="ann_whole",
            class_id="sau_rieng",
            annotation_status=AnnotationStatus.WHOLE_IMAGE,
            review_status=ReviewStatus.PENDING_REVIEW,
            geometry_type=GeometryType.NONE,
            coordinate_system=CoordinateSystem.NONE,
            bbox=None,
            pixel_bbox=None,
        )
        assert ann.bbox is None

    def test_geometry_none_rejects_bbox(self):
        with pytest.raises(ValidationError):
            AnnotationV3(
                annotation_id="ann_bad_none",
                class_id="tao",
                annotation_status=AnnotationStatus.WHOLE_IMAGE,
                review_status=ReviewStatus.PENDING_REVIEW,
                geometry_type=GeometryType.NONE,
                coordinate_system=CoordinateSystem.NONE,
                bbox=(0.1, 0.1, 0.5, 0.5),
            )

    def test_bbox_coordinate_inequality_and_bounds(self):
        invalid_boxes = [
            (0.5, 0.1, 0.5, 0.8),   # xmin == xmax
            (0.6, 0.1, 0.4, 0.8),   # xmin > xmax
            (-0.1, 0.1, 0.5, 0.8),  # < 0
            (0.1, 0.1, 1.1, 0.8),   # > 1
            (0.1, 0.1, math.nan, 0.8),
        ]
        for bad_box in invalid_boxes:
            with pytest.raises(ValidationError):
                AnnotationV3(
                    annotation_id="ann_bad_box",
                    class_id="tao",
                    annotation_status=AnnotationStatus.ANNOTATED,
                    review_status=ReviewStatus.PENDING_REVIEW,
                    geometry_type=GeometryType.BBOX_INSTANCE,
                    coordinate_system=CoordinateSystem.NORMALIZED_XYXY,
                    bbox=bad_box,
                )

    def test_pixel_bbox_and_dimensions_consistency(self):
        with pytest.raises(ValidationError):
            BoxDimensionsPx(width=100, height=50, area_pixels=4999)

        with pytest.raises(ValidationError):
            AnnotationV3(
                annotation_id="ann_bad_px",
                class_id="tao",
                annotation_status=AnnotationStatus.ANNOTATED,
                review_status=ReviewStatus.PENDING_REVIEW,
                geometry_type=GeometryType.BBOX_INSTANCE,
                coordinate_system=CoordinateSystem.NORMALIZED_XYXY,
                bbox=(0.1, 0.1, 0.5, 0.5),
                pixel_bbox=(10, 10, 110, 60),
                box_dimensions_px=BoxDimensionsPx(width=99, height=50, area_pixels=4950),
            )

    def test_pixel_bbox_cannot_exceed_image_dimensions(self):
        base = make_synthetic_record("px_oob", with_bbox=True)
        with pytest.raises(ValidationError):
            ImageRecordV3(**{**base.model_dump(), "width": 300, "height": 400})

    def test_approved_annotation_requires_reviewed_at_and_complete_status(self):
        with pytest.raises(ValidationError):
            AnnotationV3(
                annotation_id="ann_unreviewed",
                class_id="tao",
                annotation_status=AnnotationStatus.WHOLE_IMAGE,
                review_status=ReviewStatus.APPROVED,
                geometry_type=GeometryType.NONE,
                coordinate_system=CoordinateSystem.NONE,
                reviewed_at=None,
            )


# =============================================================================
# 11 & 12. UTC TIMESTAMP & NAIVE DATETIME REJECTION
# =============================================================================


class TestUtcTimestamps:
    def test_aware_offset_normalized_to_utc(self):
        prov = SourceProvenanceV3(
            source_id=f"src_{_hex32('ts_1')}",
            acquisition_method=AcquisitionMethod.DIRECT_FIELD_CAPTURE,
            collector_id="field_01",
            captured_at="2026-11-27T21:00:00+07:00",
            source_recorded_at="2026-11-27T14:05:00Z",
        )
        assert prov.captured_at == datetime(2026, 11, 27, 14, 0, 0, tzinfo=timezone.utc)
        assert prov.captured_at.tzinfo == timezone.utc
        assert prov.source_downloaded_at is None
        assert prov.migration_timestamp is None

    def test_rejects_naive_datetime_and_missing_timezone_strings(self):
        bad_timestamps = [
            datetime(2026, 11, 27, 12, 0, 0),  # naive datetime
            "2026-11-27T12:00:00",             # naive ISO string
            "2026-11-27",                      # date-only
            1795780800,                        # numeric epoch
        ]
        for bad_ts in bad_timestamps:
            with pytest.raises(ValidationError):
                SourceProvenanceV3(
                    source_id=f"src_{_hex32('ts_bad')}",
                    acquisition_method=AcquisitionMethod.INTERNAL_PILOT,
                    collector_id="col_1",
                    source_recorded_at=bad_ts,
                )


# =============================================================================
# 13, 14, 15. IMMUTABILITY, EXTRA FORBID & JSON ROUND-TRIP
# =============================================================================


class TestPydanticImmutabilityAndRoundTrip:
    def test_models_and_nested_containers_are_immutable(self):
        rights = make_verified_structural_rights("imm_1")
        rec = make_synthetic_record(
            "imm_1",
            approved=True,
            rights=rights,
            training_eligibility=TrainingEligibilityStatus.ELIGIBLE,
        )

        with pytest.raises(ValidationError):
            rec.file_name = "tampered.jpg"  # type: ignore[misc]

        with pytest.raises(ValidationError):
            rec.annotation.class_id = "xoai"  # type: ignore[misc]

        assert isinstance(rec.rights.grants, tuple)
        assert isinstance(rec.rights.evidence_records, tuple)
        assert isinstance(rec.rights.reviewer_signatures, tuple)

    def test_extra_fields_rejected_everywhere(self):
        with pytest.raises(ValidationError):
            ManifestHeaderV3(
                dataset_name="ds",
                release_tag="v3.0",
                created_at=_UTC_BASE,
                unexpected_extra="nope",
            )

        with pytest.raises(ValidationError):
            ReviewerSignatureV3(
                review_id=f"rev_{_hex32('sig_extra')}",
                reviewer_id="rev_user",
                key_id="k1",
                signature=_hex128("sig"),
                signed_at=_UTC_BASE,
                payload_version="v3.0",
                public_key="should_never_be_trusted_inline",
            )

    def test_json_round_trip_preserves_exact_manifest(self):
        rights = make_verified_structural_rights("rt_1", commercial_training_eligible=True)
        rec = make_synthetic_record(
            "rt_1",
            class_id="man",
            dataset_split=DatasetSplit.TRAIN,
            with_bbox=True,
            approved=True,
            rights=rights,
            training_eligibility=TrainingEligibilityStatus.ELIGIBLE,
        )
        manifest = make_manifest_from_records((rec,))
        raw_json = manifest.model_dump_json()
        reloaded = ManifestV3Unified.model_validate_json(raw_json)
        assert reloaded == manifest

    def test_revalidate_instances_catches_bypassed_nested_objects(self):
        rec = make_synthetic_record("reval_1")
        # Construct an unvalidated object via model_construct to simulate tampering
        tampered_ann = AnnotationV3.model_construct(
            annotation_id="ann_tampered",
            class_id="NOT_A_VALID_CLASS",
            annotation_status=AnnotationStatus.WHOLE_IMAGE,
            review_status=ReviewStatus.PENDING_REVIEW,
            geometry_type=GeometryType.NONE,
            coordinate_system=CoordinateSystem.NONE,
        )
        with pytest.raises(ValidationError):
            ImageRecordV3(
                image_id=rec.image_id,
                sha256=rec.sha256,
                file_name=rec.file_name,
                width=rec.width,
                height=rec.height,
                image_processing_status=rec.image_processing_status,
                dataset_split=rec.dataset_split,
                annotation=tampered_ann,
                provenance=rec.provenance,
                rights=rec.rights,
                training_eligibility=rec.training_eligibility,
            )


# =============================================================================
# 16, 17, 18, 19, 20. RIGHTS INDEPENDENCE, FAIL-CLOSED, CO-OWNERSHIP & SIGNATURE
# =============================================================================


class TestRightsGovernanceAndSignatures:
    def test_five_rights_targets_are_independent(self):
        rights = make_verified_structural_rights(
            "indep_1",
            commercial_training_eligible=True,
            weights_distribution_eligible=False,
            dataset_redistribution_eligible=False,
        )
        assert rights.research_training.effective_eligibility == TrainingEligibilityStatus.ELIGIBLE
        assert rights.commercial_training.effective_eligibility == TrainingEligibilityStatus.ELIGIBLE
        assert rights.commercial_inference.effective_eligibility == TrainingEligibilityStatus.ELIGIBLE
        assert rights.weights_distribution.effective_eligibility == TrainingEligibilityStatus.PENDING_LEGAL_AUDIT
        assert rights.dataset_redistribution.effective_eligibility == TrainingEligibilityStatus.PENDING_LEGAL_AUDIT

    def test_missing_evidence_cannot_become_eligible(self):
        with pytest.raises(ValidationError):
            PermissionDetailV3(
                target=RightsTarget.RESEARCH_TRAINING,
                permission_state=PermissionState.ALLOWED,
                verification_status=RightsVerificationStatus.VERIFIED,
                effective_eligibility=TrainingEligibilityStatus.ELIGIBLE,
                grant_ids=(f"grt_{_hex32('g')}",),
                evidence_ids=(),
            )

    def test_commercial_rights_require_reviewer_signature(self):
        for target in (
            RightsTarget.COMMERCIAL_TRAINING,
            RightsTarget.COMMERCIAL_INFERENCE,
            RightsTarget.WEIGHTS_DISTRIBUTION,
            RightsTarget.DATASET_REDISTRIBUTION,
        ):
            with pytest.raises(ValidationError):
                PermissionDetailV3(
                    target=target,
                    permission_state=PermissionState.ALLOWED,
                    verification_status=RightsVerificationStatus.VERIFIED,
                    effective_eligibility=TrainingEligibilityStatus.ELIGIBLE,
                    grant_ids=(f"grt_{_hex32('g')}",),
                    evidence_ids=(f"evd_{_hex32('e')}",),
                    reviewer_signature_ids=(),
                )

    def test_unverified_unknown_disputed_cannot_be_eligible(self):
        ev_id = f"evd_{_hex32('disp_ev')}"
        grt_id = f"grt_{_hex32('disp_grt')}"
        rev_id = f"rev_{_hex32('disp_rev')}"

        for bad_lic_status, bad_up_status in (
            (LicenseStatus.UNVERIFIED, UploaderRightsStatus.VERIFIED_AUTHOR),
            (LicenseStatus.UNKNOWN, UploaderRightsStatus.VERIFIED_AUTHOR),
            (LicenseStatus.DISPUTED, UploaderRightsStatus.VERIFIED_AUTHOR),
            (LicenseStatus.VERIFIED, UploaderRightsStatus.UNVERIFIED),
            (LicenseStatus.VERIFIED, UploaderRightsStatus.UNKNOWN),
            (LicenseStatus.VERIFIED, UploaderRightsStatus.DISPUTED),
        ):
            with pytest.raises(ValidationError):
                RightsManagementV3(
                    research_training=PermissionDetailV3(
                        target=RightsTarget.RESEARCH_TRAINING,
                        permission_state=PermissionState.ALLOWED,
                        verification_status=RightsVerificationStatus.VERIFIED,
                        effective_eligibility=TrainingEligibilityStatus.ELIGIBLE,
                        grant_ids=(grt_id,),
                        evidence_ids=(ev_id,),
                        reviewer_signature_ids=(rev_id,),
                    ),
                    commercial_training=make_pending_permission(RightsTarget.COMMERCIAL_TRAINING),
                    commercial_inference=make_pending_permission(RightsTarget.COMMERCIAL_INFERENCE),
                    weights_distribution=make_pending_permission(RightsTarget.WEIGHTS_DISTRIBUTION),
                    dataset_redistribution=make_pending_permission(RightsTarget.DATASET_REDISTRIBUTION),
                    grants=(
                        LicenseGrantV3(
                            grant_id=grt_id,
                            license_spdx_or_name="CC-BY-4.0",
                            license_status=bad_lic_status,
                            uploader_rights_status=bad_up_status,
                            attribution_status=AttributionStatus.SATISFIED,
                            evidence_ids=(ev_id,),
                        ),
                    ),
                    evidence_records=(
                        EvidenceRecordV3(
                            evidence_id=ev_id,
                            evidence_type="SYNTHETIC",
                            description="desc",
                            artifact_ref="ref",
                            recorded_at=_UTC_BASE,
                        ),
                    ),
                    reviewer_signatures=(
                        ReviewerSignatureV3(
                            review_id=rev_id,
                            reviewer_id="rev_1",
                            key_id="k_1",
                            signature=_hex128("disp"),
                            signed_at=_UTC_BASE,
                            payload_version="v3.0",
                            evidence_ids=(ev_id,),
                        ),
                    ),
                )

    def test_co_ownership_requires_unanimous_consent_silence_not_consent(self):
        # Silence (None) -> rejected if claiming ELIGIBLE
        with pytest.raises(ValidationError):
            make_verified_structural_rights(
                "co_none", is_co_owned=True, co_owner_unanimous_consent=None
            )

        # Explicit refusal (False) -> rejected if claiming ELIGIBLE
        with pytest.raises(ValidationError):
            make_verified_structural_rights(
                "co_false", is_co_owned=True, co_owner_unanimous_consent=False
            )

        # Unanimous consent (True) -> structurally allowed
        ok = make_verified_structural_rights(
            "co_true", is_co_owned=True, co_owner_unanimous_consent=True
        )
        assert ok.commercial_training.effective_eligibility == TrainingEligibilityStatus.ELIGIBLE

    def test_restriction_structure_and_non_derivative_does_not_block_bbox_in_schema(self):
        ev_id = f"evd_{_hex32('nd_ev')}"
        rst = RightsRestrictionV3(
            restriction_id=f"rst_{_hex32('nd_rst')}",
            target_rights=(RightsTarget.WEIGHTS_DISTRIBUTION,),
            restriction_type=RightsRestrictionType.NON_DERIVATIVE,
            scope_description="Declared upstream ND restriction; legal policy layer interprets scope.",
            is_blocking=True,
            evidence_ids=(ev_id,),
        )
        rights = RightsManagementV3(
            research_training=make_pending_permission(RightsTarget.RESEARCH_TRAINING),
            commercial_training=make_pending_permission(RightsTarget.COMMERCIAL_TRAINING),
            commercial_inference=make_pending_permission(RightsTarget.COMMERCIAL_INFERENCE),
            weights_distribution=PermissionDetailV3(
                target=RightsTarget.WEIGHTS_DISTRIBUTION,
                permission_state=PermissionState.DENIED,
                verification_status=RightsVerificationStatus.VERIFIED,
                effective_eligibility=TrainingEligibilityStatus.INELIGIBLE,
                restrictions=(rst,),
                evidence_ids=(ev_id,),
            ),
            dataset_redistribution=make_pending_permission(RightsTarget.DATASET_REDISTRIBUTION),
            evidence_records=(
                EvidenceRecordV3(
                    evidence_id=ev_id,
                    evidence_type="LICENSE_CARD",
                    description="Declared ND",
                    artifact_ref="ref",
                    recorded_at=_UTC_BASE,
                ),
            ),
        )
        # BBox annotation remains structurally valid; policy evaluation happens at policy layer
        rec = make_synthetic_record(
            "nd_bbox",
            with_bbox=True,
            rights=rights,
            training_eligibility=TrainingEligibilityStatus.PENDING_LEGAL_AUDIT,
        )
        assert rec.annotation.bbox is not None

        # Mismatched restriction target rejected
        with pytest.raises(ValidationError):
            PermissionDetailV3(
                target=RightsTarget.RESEARCH_TRAINING,
                restrictions=(rst,),
            )

    def test_reviewer_signature_structural_constraints(self):
        # Uppercase signature rejected
        with pytest.raises(ValidationError):
            ReviewerSignatureV3(
                review_id=f"rev_{_hex32('s1')}",
                reviewer_id="auditor_1",
                key_id="key_1",
                signature=_hex128("s1").upper(),
                signed_at=_UTC_BASE,
                payload_version="v3.0",
            )
        # Short signature rejected
        with pytest.raises(ValidationError):
            ReviewerSignatureV3(
                review_id=f"rev_{_hex32('s2')}",
                reviewer_id="auditor_1",
                key_id="key_1",
                signature="ab" * 32,
                signed_at=_UTC_BASE,
                payload_version="v3.0",
            )


# =============================================================================
# 21, 22, 23, 24. MANIFEST CONSISTENCY, DUPLICATES, LEAKAGE & DISTRIBUTIONS
# =============================================================================


class TestManifestConsistency:
    def test_valid_manifest_passes(self):
        r1 = make_synthetic_record(
            "m1", class_id="man", dataset_split=DatasetSplit.TRAIN, split_group_id="grp_1"
        )
        r2 = make_synthetic_record(
            "m2", class_id="sau_rieng", dataset_split=DatasetSplit.VAL, split_group_id="grp_2"
        )
        manifest = make_manifest_from_records((r1, r2))
        assert manifest.integrity.record_count == 2
        assert manifest.split_distribution.train_count == 1
        assert manifest.split_distribution.val_count == 1

    def test_duplicate_image_identity_rejected(self):
        r1 = make_synthetic_record("dup_1", dataset_split=DatasetSplit.TRAIN)
        r1_dup = ImageRecordV3(**{**r1.model_dump(), "file_name": "dup_copy.jpg"})
        with pytest.raises(ValidationError):
            make_manifest_from_records((r1, r1_dup))

    def test_split_leakage_across_splits_rejected(self):
        r1 = make_synthetic_record(
            "leak_1", dataset_split=DatasetSplit.TRAIN, split_group_id="specimen_001"
        )
        r2 = make_synthetic_record(
            "leak_2", dataset_split=DatasetSplit.TEST, split_group_id="specimen_001"
        )
        with pytest.raises(ValidationError):
            make_manifest_from_records((r1, r2))

    def test_inconsistent_distributions_and_integrity_rejected_without_overwrite(self):
        r1 = make_synthetic_record("dist_1", class_id="tao", dataset_split=DatasetSplit.TRAIN)
        valid = make_manifest_from_records((r1,))

        # Wrong split distribution
        with pytest.raises(ValidationError):
            ManifestV3Unified(
                header=valid.header,
                records=valid.records,
                class_distribution=valid.class_distribution,
                split_distribution=SplitDistributionV3(
                    train_count=0,
                    val_count=1,
                    test_count=0,
                    unassigned_count=0,
                    total_count=1,
                ),
                integrity=valid.integrity,
            )

        # Wrong class distribution
        with pytest.raises(ValidationError):
            ManifestV3Unified(
                header=valid.header,
                records=valid.records,
                class_distribution=ClassDistributionV3(
                    entries=(ClassDistributionEntryV3(class_id="cam_sanh", count=1),),
                    total_records=1,
                ),
                split_distribution=valid.split_distribution,
                integrity=valid.integrity,
            )

        # Wrong digest
        with pytest.raises(ValidationError):
            ManifestV3Unified(
                header=valid.header,
                records=valid.records,
                class_distribution=valid.class_distribution,
                split_distribution=valid.split_distribution,
                integrity=DatasetIntegrityV3(
                    record_count=1,
                    unique_sha256_count=1,
                    records_digest_sha256=_hex64("wrong_digest"),
                ),
            )
