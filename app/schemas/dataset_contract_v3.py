"""
Golden Time AI — Dataset Contract V3 (Pydantic V2).

Strict, immutable data governance contract for fruit dataset records and unified
manifests. Designed according to CP4 Finalization & CP5.1 Design Closure:
- Enforces 5 independent AI rights targets without conflation.
- Enforces fail-closed governance invariants (no evidence -> not ELIGIBLE;
  Silence != Consent for co-ownership; DISPUTED/UNVERIFIED/UNKNOWN blocked).
- Uses strict Pydantic V2 immutability (frozen=True, extra="forbid",
  revalidate_instances="always", tuples instead of mutable lists/dicts).
- Keeps schema validation strictly separated from cryptographic verification,
  Trust Store management, legal approval execution, and dataset migration.

Note on non-image IDs:
- `src_`, `rev_`, `grt_`, `evd_`, `rst_` use `{prefix}_{32_hex}` format per
  CP4 technical recommendation (subject to Owner approval DEC-03). 32-hex
  truncated SHA-256 does not provide absolute zero collision probability;
  global uniqueness requires persistent identity checks outside this schema.
"""

from datetime import datetime, timezone
from enum import Enum
import hashlib
import json
import math
import re
from typing import Annotated, Any, Literal, Optional, Tuple

from pydantic import (
    AfterValidator,
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    model_validator,
)

from app.core.registry import fruit_registry


# =============================================================================
# CANONICAL TAXONOMY & REGEX PATTERNS
# =============================================================================

CANONICAL_CLASS_IDS: frozenset[str] = frozenset(fruit_registry.get_class_ids())

_SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}$")
_IMAGE_ID_RE = re.compile(r"^img_[0-9a-f]{64}$")
_SOURCE_ID_RE = re.compile(r"^src_[0-9a-f]{32}$")
_REVIEW_ID_RE = re.compile(r"^rev_[0-9a-f]{32}$")
_GRANT_ID_RE = re.compile(r"^grt_[0-9a-f]{32}$")
_EVIDENCE_ID_RE = re.compile(r"^evd_[0-9a-f]{32}$")
_RESTRICTION_ID_RE = re.compile(r"^rst_[0-9a-f]{32}$")
_ED25519_SIG_HEX_RE = re.compile(r"^[0-9a-f]{128}$")
_ISO_TZ_RE = re.compile(r"(Z|[+-]\d{2}:\d{2})$")

_BLOCKED_LICENSE_NAMES: frozenset[str] = frozenset(
    {
        "UNKNOWN",
        "UNLICENSED",
        "NONE",
        "ARR",
        "ALL_RIGHTS_RESERVED",
        "ALL RIGHTS RESERVED",
        "PROPRIETARY",
    }
)


# =============================================================================
# SHARED PYDANTIC CONFIGURATION
# =============================================================================

V3_MODEL_CONFIG = ConfigDict(
    frozen=True,
    extra="forbid",
    validate_default=True,
    revalidate_instances="always",
)


# =============================================================================
# VALIDATION HELPERS & ANNOTATED PRIMITIVE TYPES
# =============================================================================


def _validate_non_empty_str(value: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError("Value must be a non-empty string.")
    return value


def _validate_regex(pattern: re.Pattern[str], label: str):
    def _validator(value: str) -> str:
        if not isinstance(value, str) or not pattern.fullmatch(value):
            raise ValueError(f"Invalid {label} format: {value!r}")
        return value

    return _validator


def _validate_canonical_class_id(value: str) -> str:
    if not isinstance(value, str) or value not in CANONICAL_CLASS_IDS:
        raise ValueError(
            f"class_id {value!r} is not in the canonical 20 fruit classes."
        )
    return value


def _pre_parse_utc_datetime(value: Any) -> Any:
    """
    Reject numeric timestamps, naive datetimes, and date/datetime strings
    without explicit timezone offset before Pydantic datetime coercion.
    """
    if isinstance(value, (int, float, bool)):
        raise ValueError("Timestamp must be an ISO-8601 string with timezone or aware datetime, not numeric.")
    if isinstance(value, datetime):
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("Naive datetime is rejected; timezone-aware datetime required.")
        return value
    if isinstance(value, str):
        if "T" not in value and " " not in value:
            raise ValueError(f"Timestamp string must include time and timezone: {value!r}")
        if not _ISO_TZ_RE.search(value):
            raise ValueError(f"Timestamp string must include explicit UTC/offset timezone ('Z' or '+/-HH:MM'): {value!r}")
        return value
    return value


def _normalize_to_utc(value: datetime) -> datetime:
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError("Naive datetime is rejected; timezone-aware datetime required.")
    return value.astimezone(timezone.utc)


NonEmptyStr = Annotated[str, AfterValidator(_validate_non_empty_str)]
Sha256Hex = Annotated[str, AfterValidator(_validate_regex(_SHA256_HEX_RE, "SHA-256 hex (64 lowercase hex chars)"))]
ImageId = Annotated[str, AfterValidator(_validate_regex(_IMAGE_ID_RE, "ImageId ('img_{64_hex}')"))]
SourceId = Annotated[str, AfterValidator(_validate_regex(_SOURCE_ID_RE, "SourceId ('src_{32_hex}')"))]
ReviewId = Annotated[str, AfterValidator(_validate_regex(_REVIEW_ID_RE, "ReviewId ('rev_{32_hex}')"))]
GrantId = Annotated[str, AfterValidator(_validate_regex(_GRANT_ID_RE, "GrantId ('grt_{32_hex}')"))]
EvidenceId = Annotated[str, AfterValidator(_validate_regex(_EVIDENCE_ID_RE, "EvidenceId ('evd_{32_hex}')"))]
RestrictionId = Annotated[str, AfterValidator(_validate_regex(_RESTRICTION_ID_RE, "RestrictionId ('rst_{32_hex}')"))]
Ed25519SignatureHex = Annotated[
    str,
    AfterValidator(_validate_regex(_ED25519_SIG_HEX_RE, "Ed25519 signature (128 lowercase hex chars)")),
]
CanonicalClassId = Annotated[str, AfterValidator(_validate_canonical_class_id)]
UtcDatetime = Annotated[
    datetime,
    BeforeValidator(_pre_parse_utc_datetime),
    AfterValidator(_normalize_to_utc),
]


# =============================================================================
# CORE & SUPPORTING ENUMS
# =============================================================================


class ImageProcessingStatus(str, Enum):
    """Processing stage of the image artifact (ARCHIVED excluded per CP4/CP5.1)."""

    RAW = "RAW"
    PREPROCESSED = "PREPROCESSED"
    CROPPED = "CROPPED"
    UNDETERMINED = "UNDETERMINED"


class DatasetSplit(str, Enum):
    """Dataset partition assignment (non-nullable in V3)."""

    TRAIN = "TRAIN"
    VAL = "VAL"
    TEST = "TEST"
    UNASSIGNED = "UNASSIGNED"


class GeometryType(str, Enum):
    """Spatial annotation geometry type."""

    NONE = "NONE"
    BBOX_INSTANCE = "BBOX_INSTANCE"
    BBOX_CLUSTER = "BBOX_CLUSTER"


class CoordinateSystem(str, Enum):
    """Coordinate representation for spatial annotations."""

    NONE = "NONE"
    NORMALIZED_XYXY = "NORMALIZED_XYXY"


class AnnotationStatus(str, Enum):
    """Status of spatial/label annotation completeness."""

    UNANNOTATED = "UNANNOTATED"
    WHOLE_IMAGE = "WHOLE_IMAGE"
    MANUAL_BBOX_REQUIRED = "MANUAL_BBOX_REQUIRED"
    AUTO_BBOX_REVIEW_REQUIRED = "AUTO_BBOX_REVIEW_REQUIRED"
    ANNOTATED = "ANNOTATED"
    REJECTED = "REJECTED"


class ReviewStatus(str, Enum):
    """Annotation quality review state."""

    PENDING_REVIEW = "PENDING_REVIEW"
    APPROVED = "APPROVED"
    REJECTED = "REJECTED"
    NEEDS_CORRECTION = "NEEDS_CORRECTION"


class LicenseStatus(str, Enum):
    """Verification state of the declared license."""

    VERIFIED = "VERIFIED"
    UNVERIFIED = "UNVERIFIED"
    UNKNOWN = "UNKNOWN"
    DISPUTED = "DISPUTED"
    RESTRICTED = "RESTRICTED"
    EXPIRED = "EXPIRED"
    REVOKED = "REVOKED"


class UploaderRightsStatus(str, Enum):
    """Standing of the uploader or copyright holder."""

    VERIFIED_AUTHOR = "VERIFIED_AUTHOR"
    VERIFIED_PUBLIC_DOMAIN = "VERIFIED_PUBLIC_DOMAIN"
    VERIFIED_HOLDER = "VERIFIED_HOLDER"
    VERIFIED_AUTHORIZED_REPRESENTATIVE = "VERIFIED_AUTHORIZED_REPRESENTATIVE"
    UNVERIFIED = "UNVERIFIED"
    UNKNOWN = "UNKNOWN"
    DISPUTED = "DISPUTED"


class RightsVerificationStatus(str, Enum):
    """Audit verification status for a specific rights target."""

    UNVERIFIED = "UNVERIFIED"
    PENDING_LEGAL_AUDIT = "PENDING_LEGAL_AUDIT"
    VERIFIED = "VERIFIED"
    DISPUTED = "DISPUTED"
    REJECTED = "REJECTED"
    EXPIRED = "EXPIRED"


class RightsTarget(str, Enum):
    """Five independent AI & data rights targets."""

    RESEARCH_TRAINING = "RESEARCH_TRAINING"
    COMMERCIAL_TRAINING = "COMMERCIAL_TRAINING"
    COMMERCIAL_INFERENCE = "COMMERCIAL_INFERENCE"
    WEIGHTS_DISTRIBUTION = "WEIGHTS_DISTRIBUTION"
    DATASET_REDISTRIBUTION = "DATASET_REDISTRIBUTION"


class RightsRestrictionType(str, Enum):
    """Structured legal/license restriction categories."""

    ATTRIBUTION_MANDATORY = "ATTRIBUTION_MANDATORY"
    NON_COMMERCIAL = "NON_COMMERCIAL"
    NON_DERIVATIVE = "NON_DERIVATIVE"
    SHARE_ALIKE_COPYLEFT = "SHARE_ALIKE_COPYLEFT"
    GEO_FENCING = "GEO_FENCING"
    TIME_BOUNDED = "TIME_BOUNDED"
    BEHAVIORAL_USE_RESTRICTION = "BEHAVIORAL_USE_RESTRICTION"
    PURPOSE_LIMITATION = "PURPOSE_LIMITATION"
    NO_AI_TRAINING_WITHOUT_CONSENT = "NO_AI_TRAINING_WITHOUT_CONSENT"


class TrainingEligibilityStatus(str, Enum):
    """Fail-closed training & governance eligibility outcome."""

    ELIGIBLE = "ELIGIBLE"
    RESTRICTED = "RESTRICTED"
    PENDING_LEGAL_AUDIT = "PENDING_LEGAL_AUDIT"
    INELIGIBLE = "INELIGIBLE"


class AcquisitionMethod(str, Enum):
    """How the raw image asset entered the project."""

    DIRECT_FIELD_CAPTURE = "DIRECT_FIELD_CAPTURE"
    CRAWLED_OPEN_DATA = "CRAWLED_OPEN_DATA"
    PARTNER_DATASET = "PARTNER_DATASET"
    DONATED_DATASET = "DONATED_DATASET"
    INTERNAL_PILOT = "INTERNAL_PILOT"
    UNKNOWN = "UNKNOWN"


class SignatureAlgorithm(str, Enum):
    """Supported reviewer signature algorithms."""

    ED25519 = "ED25519"


class PermissionState(str, Enum):
    """Tri-state permission assertion for an individual rights target."""

    ALLOWED = "ALLOWED"
    DENIED = "DENIED"
    UNKNOWN = "UNKNOWN"


class AttributionStatus(str, Enum):
    """Attribution satisfaction status."""

    NOT_REQUIRED = "NOT_REQUIRED"
    SATISFIED = "SATISFIED"
    MISSING = "MISSING"


class AttributeOcclusion(str, Enum):
    NONE = "none"
    PARTIAL = "partial"
    HEAVY = "heavy"
    UNCERTAIN = "uncertain"


class AttributeTruncation(str, Enum):
    NONE = "none"
    TRUNCATED = "truncated"
    UNCERTAIN = "uncertain"


class AttributeVisibility(str, Enum):
    CLEAR = "clear"
    BLURRED = "blurred"
    GLARE = "glare"
    UNCERTAIN = "uncertain"


_VERIFIED_UPLOADER_STATUSES: frozenset[UploaderRightsStatus] = frozenset(
    {
        UploaderRightsStatus.VERIFIED_AUTHOR,
        UploaderRightsStatus.VERIFIED_PUBLIC_DOMAIN,
        UploaderRightsStatus.VERIFIED_HOLDER,
        UploaderRightsStatus.VERIFIED_AUTHORIZED_REPRESENTATIVE,
    }
)

_LEGAL_APPROVAL_REQUIRED_TARGETS: frozenset[RightsTarget] = frozenset(
    {
        RightsTarget.COMMERCIAL_TRAINING,
        RightsTarget.COMMERCIAL_INFERENCE,
        RightsTarget.WEIGHTS_DISTRIBUTION,
        RightsTarget.DATASET_REDISTRIBUTION,
    }
)


# =============================================================================
# ANNOTATION & PROVENANCE MODELS
# =============================================================================


class BoxDimensionsPx(BaseModel):
    """Pixel dimensions of a bounding box."""

    model_config = V3_MODEL_CONFIG

    width: int = Field(..., gt=0)
    height: int = Field(..., gt=0)
    area_pixels: int = Field(..., gt=0)

    @model_validator(mode="after")
    def _check_area_matches_dimensions(self) -> "BoxDimensionsPx":
        expected_area = self.width * self.height
        if self.area_pixels != expected_area:
            raise ValueError(
                f"area_pixels ({self.area_pixels}) must equal width * height ({expected_area})."
            )
        return self


class CropProvenance(BaseModel):
    """Lineage linking a cropped image to its source image."""

    model_config = V3_MODEL_CONFIG

    source_image_id: ImageId
    source_image_filename: NonEmptyStr
    crop_filename: NonEmptyStr
    crop_sha256: Optional[Sha256Hex] = None


class AnnotationAttributes(BaseModel):
    """Visual quality attributes for an annotated fruit instance."""

    model_config = V3_MODEL_CONFIG

    occlusion: AttributeOcclusion
    truncation: AttributeTruncation
    visibility: AttributeVisibility


class AnnotationV3(BaseModel):
    """Annotation contract supporting whole-image and bounding-box labels."""

    model_config = V3_MODEL_CONFIG

    annotation_id: NonEmptyStr
    class_id: CanonicalClassId
    cultivar: Optional[NonEmptyStr] = None
    annotation_status: AnnotationStatus
    review_status: ReviewStatus
    geometry_type: GeometryType
    coordinate_system: CoordinateSystem
    bbox: Optional[Tuple[float, float, float, float]] = None
    pixel_bbox: Optional[Tuple[int, int, int, int]] = None
    box_dimensions_px: Optional[BoxDimensionsPx] = None
    crop_provenance: Optional[CropProvenance] = None
    attributes: Optional[AnnotationAttributes] = None
    annotated_at: Optional[UtcDatetime] = None
    reviewed_at: Optional[UtcDatetime] = None
    review_id: Optional[ReviewId] = None

    @model_validator(mode="after")
    def _validate_geometry_and_workflow(self) -> "AnnotationV3":
        # 1. Geometry and coordinate system consistency
        if self.geometry_type == GeometryType.NONE:
            if self.coordinate_system != CoordinateSystem.NONE:
                raise ValueError(
                    "coordinate_system must be NONE when geometry_type is NONE."
                )
            if self.bbox is not None or self.pixel_bbox is not None or self.box_dimensions_px is not None:
                raise ValueError(
                    "bbox, pixel_bbox, and box_dimensions_px must be None when geometry_type is NONE."
                )
        else:
            if self.coordinate_system != CoordinateSystem.NORMALIZED_XYXY:
                raise ValueError(
                    f"coordinate_system must be NORMALIZED_XYXY for {self.geometry_type.value}."
                )
            if self.bbox is None:
                raise ValueError(
                    f"bbox is required when geometry_type is {self.geometry_type.value}."
                )

        # 2. Normalized XYXY [xmin, ymin, xmax, ymax] validation
        if self.bbox is not None:
            xmin, ymin, xmax, ymax = self.bbox
            if not all(math.isfinite(coord) for coord in self.bbox):
                raise ValueError(f"bbox coordinates must be finite floats: {self.bbox}")
            if not (0.0 <= xmin < xmax <= 1.0 and 0.0 <= ymin < ymax <= 1.0):
                raise ValueError(
                    f"bbox must satisfy 0 <= xmin < xmax <= 1 and 0 <= ymin < ymax <= 1; got {self.bbox}"
                )

        # 3. Pixel BBox [px_min, py_min, px_max, py_max] validation
        if self.pixel_bbox is not None:
            px_min, py_min, px_max, py_max = self.pixel_bbox
            if not (0 <= px_min < px_max and 0 <= py_min < py_max):
                raise ValueError(
                    f"pixel_bbox must satisfy 0 <= px_min < px_max and 0 <= py_min < py_max; got {self.pixel_bbox}"
                )
            if self.box_dimensions_px is not None:
                expected_w = px_max - px_min
                expected_h = py_max - py_min
                if (
                    self.box_dimensions_px.width != expected_w
                    or self.box_dimensions_px.height != expected_h
                ):
                    raise ValueError(
                        "box_dimensions_px does not match pixel_bbox width/height."
                    )

        # 4. Annotation status vs geometry semantic checks
        if self.annotation_status == AnnotationStatus.WHOLE_IMAGE and self.geometry_type != GeometryType.NONE:
            raise ValueError("WHOLE_IMAGE annotation_status requires geometry_type=NONE.")
        if self.annotation_status == AnnotationStatus.UNANNOTATED and self.bbox is not None:
            raise ValueError("UNANNOTATED annotation_status cannot carry a bounding box.")

        # 5. Review workflow consistency (never auto-approve)
        if self.review_status == ReviewStatus.APPROVED:
            if self.annotation_status not in {AnnotationStatus.WHOLE_IMAGE, AnnotationStatus.ANNOTATED}:
                raise ValueError(
                    "APPROVED review_status requires annotation_status to be WHOLE_IMAGE or ANNOTATED."
                )
            if self.reviewed_at is None:
                raise ValueError("APPROVED review_status requires reviewed_at timestamp.")
        elif self.review_status == ReviewStatus.NEEDS_CORRECTION:
            if self.annotation_status not in {
                AnnotationStatus.MANUAL_BBOX_REQUIRED,
                AnnotationStatus.AUTO_BBOX_REVIEW_REQUIRED,
                AnnotationStatus.REJECTED,
            }:
                raise ValueError(
                    "NEEDS_CORRECTION review_status requires a correction-pending or rejected annotation_status."
                )

        if self.annotated_at is not None and self.reviewed_at is not None:
            if self.reviewed_at < self.annotated_at:
                raise ValueError("reviewed_at cannot precede annotated_at.")

        return self


class ExternalSourceLineage(BaseModel):
    """Lineage metadata for assets imported from external datasets."""

    model_config = V3_MODEL_CONFIG

    upstream_dataset_name: NonEmptyStr
    upstream_url: Optional[NonEmptyStr] = None
    upstream_record_id: Optional[NonEmptyStr] = None
    upstream_license_declared: Optional[NonEmptyStr] = None
    parent_source_id: Optional[SourceId] = None


class SourceProvenanceV3(BaseModel):
    """Provenance record distinguishing capture, download, record, and migration timestamps."""

    model_config = V3_MODEL_CONFIG

    source_id: SourceId
    acquisition_method: AcquisitionMethod
    collector_id: NonEmptyStr
    original_filename: Optional[NonEmptyStr] = None
    specimen_id: Optional[NonEmptyStr] = None
    external_lineage: Optional[ExternalSourceLineage] = None
    captured_at: Optional[UtcDatetime] = None
    source_downloaded_at: Optional[UtcDatetime] = None
    source_recorded_at: UtcDatetime
    migration_timestamp: Optional[UtcDatetime] = None

    @model_validator(mode="after")
    def _validate_lineage_and_timestamps(self) -> "SourceProvenanceV3":
        if self.acquisition_method in {
            AcquisitionMethod.CRAWLED_OPEN_DATA,
            AcquisitionMethod.PARTNER_DATASET,
            AcquisitionMethod.DONATED_DATASET,
        } and self.external_lineage is None:
            raise ValueError(
                f"external_lineage is required for acquisition_method={self.acquisition_method.value}."
            )
        if self.captured_at is not None and self.source_downloaded_at is not None:
            if self.source_downloaded_at < self.captured_at:
                raise ValueError("source_downloaded_at cannot precede captured_at.")
        return self


# =============================================================================
# RIGHTS, EVIDENCE, RESTRICTIONS & REVIEWER SIGNATURE MODELS
# =============================================================================


class EvidenceRecordV3(BaseModel):
    """Immutable reference to licensing, consent, or legal audit evidence."""

    model_config = V3_MODEL_CONFIG

    evidence_id: EvidenceId
    evidence_type: NonEmptyStr
    description: NonEmptyStr
    artifact_ref: NonEmptyStr
    artifact_sha256: Optional[Sha256Hex] = None
    recorded_at: UtcDatetime


class RightsRestrictionV3(BaseModel):
    """Structured legal/license restriction scoped to specific rights targets."""

    model_config = V3_MODEL_CONFIG

    restriction_id: RestrictionId
    target_rights: Tuple[RightsTarget, ...] = Field(..., min_length=1)
    restriction_type: RightsRestrictionType
    scope_description: NonEmptyStr
    is_blocking: bool
    evidence_ids: Tuple[EvidenceId, ...] = ()

    @model_validator(mode="after")
    def _check_unique_targets(self) -> "RightsRestrictionV3":
        if len(set(self.target_rights)) != len(self.target_rights):
            raise ValueError("target_rights must not contain duplicate RightsTarget entries.")
        return self


class LicenseGrantV3(BaseModel):
    """License and uploader-rights grant assertion with co-ownership tracking."""

    model_config = V3_MODEL_CONFIG

    grant_id: GrantId
    license_spdx_or_name: NonEmptyStr
    license_status: LicenseStatus
    uploader_rights_status: UploaderRightsStatus
    is_co_owned: bool = False
    co_owner_unanimous_consent: Optional[bool] = None
    attribution_status: AttributionStatus = AttributionStatus.MISSING
    evidence_ids: Tuple[EvidenceId, ...] = ()

    @model_validator(mode="after")
    def _validate_grant_consistency(self) -> "LicenseGrantV3":
        normalized_name = self.license_spdx_or_name.strip().upper()
        if normalized_name in _BLOCKED_LICENSE_NAMES and self.license_status == LicenseStatus.VERIFIED:
            raise ValueError(
                f"Blocked/unknown license {self.license_spdx_or_name!r} cannot have license_status=VERIFIED."
            )
        if self.is_co_owned and self.co_owner_unanimous_consent is False:
            if self.uploader_rights_status in _VERIFIED_UPLOADER_STATUSES:
                raise ValueError(
                    "Co-owned asset with co_owner_unanimous_consent=False cannot claim verified uploader rights."
                )
        return self


class ReviewerSignatureV3(BaseModel):
    """
    Structural contract for Ed25519 legal/audit signatures.
    Verification against a Trust Store happens at the application boundary;
    this schema intentionally forbids embedding trusted public keys inline.
    """

    model_config = V3_MODEL_CONFIG

    review_id: ReviewId
    reviewer_id: NonEmptyStr
    key_id: NonEmptyStr
    signature_algorithm: SignatureAlgorithm = SignatureAlgorithm.ED25519
    signature: Ed25519SignatureHex
    signed_at: UtcDatetime
    payload_version: NonEmptyStr
    evidence_ids: Tuple[EvidenceId, ...] = ()


class PermissionDetailV3(BaseModel):
    """Independent governance state for a single RightsTarget."""

    model_config = V3_MODEL_CONFIG

    target: RightsTarget
    permission_state: PermissionState = PermissionState.UNKNOWN
    verification_status: RightsVerificationStatus = RightsVerificationStatus.PENDING_LEGAL_AUDIT
    effective_eligibility: TrainingEligibilityStatus = TrainingEligibilityStatus.PENDING_LEGAL_AUDIT
    grant_ids: Tuple[GrantId, ...] = ()
    restrictions: Tuple[RightsRestrictionV3, ...] = ()
    evidence_ids: Tuple[EvidenceId, ...] = ()
    reviewer_signature_ids: Tuple[ReviewId, ...] = ()

    @model_validator(mode="after")
    def _validate_fail_closed_permission(self) -> "PermissionDetailV3":
        # Restrictions attached to a permission must include this permission's target
        for restriction in self.restrictions:
            if self.target not in restriction.target_rights:
                raise ValueError(
                    f"Restriction {restriction.restriction_id} does not target {self.target.value}."
                )

        # Denied permission must be INELIGIBLE
        if self.permission_state == PermissionState.DENIED:
            if self.effective_eligibility != TrainingEligibilityStatus.INELIGIBLE:
                raise ValueError(
                    "DENIED permission_state requires effective_eligibility=INELIGIBLE."
                )

        # Disputed / Rejected / Expired verification cannot be ELIGIBLE or RESTRICTED
        if self.verification_status == RightsVerificationStatus.DISPUTED:
            if self.effective_eligibility in {
                TrainingEligibilityStatus.ELIGIBLE,
                TrainingEligibilityStatus.RESTRICTED,
            }:
                raise ValueError(
                    "DISPUTED verification_status cannot yield ELIGIBLE or RESTRICTED."
                )

        if self.verification_status == RightsVerificationStatus.REJECTED:
            if self.effective_eligibility != TrainingEligibilityStatus.INELIGIBLE:
                raise ValueError(
                    "REJECTED verification_status requires effective_eligibility=INELIGIBLE."
                )

        # Fail-closed ELIGIBLE gate
        if self.effective_eligibility == TrainingEligibilityStatus.ELIGIBLE:
            if self.permission_state != PermissionState.ALLOWED:
                raise ValueError(
                    "ELIGIBLE requires permission_state=ALLOWED."
                )
            if self.verification_status != RightsVerificationStatus.VERIFIED:
                raise ValueError(
                    "ELIGIBLE requires verification_status=VERIFIED."
                )
            if not self.evidence_ids:
                raise ValueError(
                    "ELIGIBLE requires at least one evidence_id (missing evidence cannot grant eligibility)."
                )
            if not self.grant_ids:
                raise ValueError(
                    "ELIGIBLE requires at least one grant_id."
                )
            if any(r.is_blocking for r in self.restrictions):
                raise ValueError(
                    "ELIGIBLE cannot coexist with a blocking restriction."
                )
            if (
                self.target in _LEGAL_APPROVAL_REQUIRED_TARGETS
                and not self.reviewer_signature_ids
            ):
                raise ValueError(
                    f"{self.target.value} requires at least one reviewer_signature_id for ELIGIBLE."
                )

        return self


class RightsManagementV3(BaseModel):
    """
    Aggregates all 5 independent AI rights targets with cross-reference and
    fail-closed consistency validation.
    """

    model_config = V3_MODEL_CONFIG

    research_training: PermissionDetailV3
    commercial_training: PermissionDetailV3
    commercial_inference: PermissionDetailV3
    weights_distribution: PermissionDetailV3
    dataset_redistribution: PermissionDetailV3
    grants: Tuple[LicenseGrantV3, ...] = ()
    evidence_records: Tuple[EvidenceRecordV3, ...] = ()
    reviewer_signatures: Tuple[ReviewerSignatureV3, ...] = ()

    @model_validator(mode="after")
    def _validate_rights_cross_references(self) -> "RightsManagementV3":
        expected_pairs = (
            (self.research_training, RightsTarget.RESEARCH_TRAINING),
            (self.commercial_training, RightsTarget.COMMERCIAL_TRAINING),
            (self.commercial_inference, RightsTarget.COMMERCIAL_INFERENCE),
            (self.weights_distribution, RightsTarget.WEIGHTS_DISTRIBUTION),
            (self.dataset_redistribution, RightsTarget.DATASET_REDISTRIBUTION),
        )
        for perm, expected_target in expected_pairs:
            if perm.target != expected_target:
                raise ValueError(
                    f"Permission slot expects target {expected_target.value}, got {perm.target.value}."
                )

        # Check unique registry keys inside RightsManagementV3
        grants_by_id: dict[str, LicenseGrantV3] = {}
        for g in self.grants:
            if g.grant_id in grants_by_id:
                raise ValueError(f"Duplicate grant_id: {g.grant_id}")
            grants_by_id[g.grant_id] = g

        evidences_by_id: dict[str, EvidenceRecordV3] = {}
        for ev in self.evidence_records:
            if ev.evidence_id in evidences_by_id:
                raise ValueError(f"Duplicate evidence_id: {ev.evidence_id}")
            evidences_by_id[ev.evidence_id] = ev

        reviews_by_id: dict[str, ReviewerSignatureV3] = {}
        for sig in self.reviewer_signatures:
            if sig.review_id in reviews_by_id:
                raise ValueError(f"Duplicate review_id: {sig.review_id}")
            for eid in sig.evidence_ids:
                if eid not in evidences_by_id:
                    raise ValueError(
                        f"ReviewerSignatureV3 {sig.review_id} references unknown evidence_id {eid}."
                    )
            reviews_by_id[sig.review_id] = sig

        for g in self.grants:
            for eid in g.evidence_ids:
                if eid not in evidences_by_id:
                    raise ValueError(
                        f"LicenseGrantV3 {g.grant_id} references unknown evidence_id {eid}."
                    )

        # Verify every permission's internal references and grant invariants
        for perm, _ in expected_pairs:
            for gid in perm.grant_ids:
                if gid not in grants_by_id:
                    raise ValueError(
                        f"{perm.target.value} references unknown grant_id {gid}."
                    )
            for eid in perm.evidence_ids:
                if eid not in evidences_by_id:
                    raise ValueError(
                        f"{perm.target.value} references unknown evidence_id {eid}."
                    )
            for rid in perm.reviewer_signature_ids:
                if rid not in reviews_by_id:
                    raise ValueError(
                        f"{perm.target.value} references unknown review_id {rid}."
                    )
            for restriction in perm.restrictions:
                for eid in restriction.evidence_ids:
                    if eid not in evidences_by_id:
                        raise ValueError(
                            f"Restriction {restriction.restriction_id} references unknown evidence_id {eid}."
                        )

            linked_grants = [grants_by_id[gid] for gid in perm.grant_ids]

            # Fail-closed rules against linked grants
            for g in linked_grants:
                if (
                    g.license_status == LicenseStatus.DISPUTED
                    or g.uploader_rights_status == UploaderRightsStatus.DISPUTED
                ) and perm.effective_eligibility in {
                    TrainingEligibilityStatus.ELIGIBLE,
                    TrainingEligibilityStatus.RESTRICTED,
                }:
                    raise ValueError(
                        f"{perm.target.value} cannot be ELIGIBLE/RESTRICTED while grant {g.grant_id} is DISPUTED."
                    )

                if g.license_status == LicenseStatus.REVOKED and perm.effective_eligibility != TrainingEligibilityStatus.INELIGIBLE:
                    raise ValueError(
                        f"{perm.target.value} must be INELIGIBLE when grant {g.grant_id} is REVOKED."
                    )

            if perm.effective_eligibility == TrainingEligibilityStatus.ELIGIBLE:
                for g in linked_grants:
                    if g.license_status != LicenseStatus.VERIFIED:
                        raise ValueError(
                            f"{perm.target.value} cannot be ELIGIBLE with license_status={g.license_status.value}."
                        )
                    if g.uploader_rights_status not in _VERIFIED_UPLOADER_STATUSES:
                        raise ValueError(
                            f"{perm.target.value} cannot be ELIGIBLE with uploader_rights_status={g.uploader_rights_status.value}."
                        )
                    if g.is_co_owned and g.co_owner_unanimous_consent is not True:
                        raise ValueError(
                            f"{perm.target.value} cannot be ELIGIBLE without unanimous co-owner consent."
                        )
                    if g.co_owner_unanimous_consent is False:
                        raise ValueError(
                            f"{perm.target.value} cannot be ELIGIBLE when co_owner_unanimous_consent is False."
                        )
                    if not g.evidence_ids:
                        raise ValueError(
                            f"{perm.target.value} cannot be ELIGIBLE when grant {g.grant_id} lacks evidence_ids."
                        )
                    if g.attribution_status == AttributionStatus.MISSING and any(
                        r.restriction_type == RightsRestrictionType.ATTRIBUTION_MANDATORY
                        for r in perm.restrictions
                    ):
                        raise ValueError(
                            f"{perm.target.value} requires attribution to be SATISFIED or NOT_REQUIRED."
                        )

                for rid in perm.reviewer_signature_ids:
                    if not reviews_by_id[rid].evidence_ids:
                        raise ValueError(
                            f"ReviewerSignatureV3 {rid} supporting ELIGIBLE must reference evidence_ids."
                        )

        return self


# =============================================================================
# RECORD & MANIFEST ROOT MODELS
# =============================================================================


class ImageRecordV3(BaseModel):
    """Canonical dataset record combining identity, annotation, provenance, and rights."""

    model_config = V3_MODEL_CONFIG

    image_id: ImageId
    sha256: Sha256Hex
    file_name: NonEmptyStr
    width: int = Field(..., gt=0)
    height: int = Field(..., gt=0)
    image_processing_status: ImageProcessingStatus
    dataset_split: DatasetSplit
    split_group_id: Optional[NonEmptyStr] = None
    annotation: AnnotationV3
    provenance: SourceProvenanceV3
    rights: RightsManagementV3
    training_eligibility: TrainingEligibilityStatus

    @model_validator(mode="after")
    def _validate_record_consistency(self) -> "ImageRecordV3":
        expected_id = f"img_{self.sha256}"
        if self.image_id != expected_id:
            raise ValueError(
                f"image_id {self.image_id!r} must match sha256 ({expected_id!r})."
            )

        if self.annotation.pixel_bbox is not None:
            px_min, py_min, px_max, py_max = self.annotation.pixel_bbox
            if px_max > self.width or py_max > self.height:
                raise ValueError(
                    f"pixel_bbox {self.annotation.pixel_bbox} exceeds image bounds ({self.width}x{self.height})."
                )

        # Fail-closed training eligibility consistency
        if self.training_eligibility == TrainingEligibilityStatus.ELIGIBLE:
            if self.annotation.review_status != ReviewStatus.APPROVED:
                raise ValueError(
                    "ImageRecordV3 cannot be training_eligibility=ELIGIBLE when annotation.review_status != APPROVED."
                )
            training_rights_eligibilities = {
                self.rights.research_training.effective_eligibility,
                self.rights.commercial_training.effective_eligibility,
            }
            if TrainingEligibilityStatus.ELIGIBLE not in training_rights_eligibilities:
                raise ValueError(
                    "ImageRecordV3 cannot be training_eligibility=ELIGIBLE when neither research_training nor commercial_training is ELIGIBLE."
                )

        if self.annotation.review_status == ReviewStatus.REJECTED:
            if self.training_eligibility != TrainingEligibilityStatus.INELIGIBLE:
                raise ValueError(
                    "Rejected annotation requires training_eligibility=INELIGIBLE."
                )

        return self


class ManifestHeaderV3(BaseModel):
    """Metadata header for a unified V3 dataset manifest."""

    model_config = V3_MODEL_CONFIG

    schema_version: Literal["3.0.0"] = "3.0.0"
    dataset_name: NonEmptyStr
    release_tag: NonEmptyStr
    created_at: UtcDatetime
    migration_timestamp: Optional[UtcDatetime] = None


class ClassDistributionEntryV3(BaseModel):
    """Immutable per-class count entry."""

    model_config = V3_MODEL_CONFIG

    class_id: CanonicalClassId
    count: int = Field(..., ge=0)


class ClassDistributionV3(BaseModel):
    """Immutable class distribution table (replaces dict/MappingProxyType)."""

    model_config = V3_MODEL_CONFIG

    entries: Tuple[ClassDistributionEntryV3, ...]
    total_records: int = Field(..., ge=0)

    @model_validator(mode="after")
    def _validate_entries_and_sum(self) -> "ClassDistributionV3":
        seen: set[str] = set()
        total = 0
        for entry in self.entries:
            if entry.class_id in seen:
                raise ValueError(f"Duplicate class_id in ClassDistributionV3: {entry.class_id}")
            seen.add(entry.class_id)
            total += entry.count
        if total != self.total_records:
            raise ValueError(
                f"ClassDistributionV3 total_records ({self.total_records}) does not match sum of entries ({total})."
            )
        return self


class SplitDistributionV3(BaseModel):
    """Immutable split counts including explicit UNASSIGNED count."""

    model_config = V3_MODEL_CONFIG

    train_count: int = Field(..., ge=0)
    val_count: int = Field(..., ge=0)
    test_count: int = Field(..., ge=0)
    unassigned_count: int = Field(..., ge=0)
    total_count: int = Field(..., ge=0)

    @model_validator(mode="after")
    def _validate_split_sum(self) -> "SplitDistributionV3":
        computed = (
            self.train_count
            + self.val_count
            + self.test_count
            + self.unassigned_count
        )
        if computed != self.total_count:
            raise ValueError(
                f"SplitDistributionV3 total_count ({self.total_count}) does not match sum of splits ({computed})."
            )
        return self


class DatasetIntegrityV3(BaseModel):
    """Structural & digest integrity block for ManifestV3Unified."""

    model_config = V3_MODEL_CONFIG

    record_count: int = Field(..., ge=0)
    unique_sha256_count: int = Field(..., ge=0)
    records_digest_sha256: Optional[Sha256Hex] = None

    @model_validator(mode="after")
    def _validate_integrity_bounds(self) -> "DatasetIntegrityV3":
        if self.unique_sha256_count > self.record_count:
            raise ValueError(
                "unique_sha256_count cannot exceed record_count."
            )
        return self


def compute_records_digest_sha256(records: Tuple[ImageRecordV3, ...]) -> str:
    """
    Compute deterministic SHA-256 digest over sorted (image_id, sha256) pairs
    for ManifestV3Unified integrity verification.
    """
    canonical_pairs = sorted((rec.image_id, rec.sha256) for rec in records)
    payload = json.dumps(canonical_pairs, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


class ManifestV3Unified(BaseModel):
    """Root unified Dataset Contract V3 manifest."""

    model_config = V3_MODEL_CONFIG

    header: ManifestHeaderV3
    records: Tuple[ImageRecordV3, ...]
    class_distribution: ClassDistributionV3
    split_distribution: SplitDistributionV3
    integrity: DatasetIntegrityV3

    @model_validator(mode="after")
    def _validate_manifest_consistency(self) -> "ManifestV3Unified":
        seen_image_ids: set[str] = set()
        seen_sha256s: set[str] = set()
        split_groups: dict[str, DatasetSplit] = {}
        actual_class_counts: dict[str, int] = {}
        actual_split_counts: dict[DatasetSplit, int] = {
            DatasetSplit.TRAIN: 0,
            DatasetSplit.VAL: 0,
            DatasetSplit.TEST: 0,
            DatasetSplit.UNASSIGNED: 0,
        }

        for rec in self.records:
            if rec.image_id in seen_image_ids:
                raise ValueError(f"Duplicate image_id in manifest records: {rec.image_id}")
            seen_image_ids.add(rec.image_id)

            if rec.sha256 in seen_sha256s:
                raise ValueError(f"Duplicate sha256 in manifest records: {rec.sha256}")
            seen_sha256s.add(rec.sha256)

            if rec.split_group_id is not None:
                prev_split = split_groups.get(rec.split_group_id)
                if prev_split is not None and prev_split != rec.dataset_split:
                    raise ValueError(
                        f"Split leakage detected for split_group_id={rec.split_group_id!r}: "
                        f"found both {prev_split.value} and {rec.dataset_split.value}."
                    )
                split_groups[rec.split_group_id] = rec.dataset_split

            cls_id = rec.annotation.class_id
            actual_class_counts[cls_id] = actual_class_counts.get(cls_id, 0) + 1
            actual_split_counts[rec.dataset_split] += 1

        # Verify SplitDistributionV3 matches records exactly (reject mismatch, never overwrite)
        if (
            self.split_distribution.train_count != actual_split_counts[DatasetSplit.TRAIN]
            or self.split_distribution.val_count != actual_split_counts[DatasetSplit.VAL]
            or self.split_distribution.test_count != actual_split_counts[DatasetSplit.TEST]
            or self.split_distribution.unassigned_count != actual_split_counts[DatasetSplit.UNASSIGNED]
            or self.split_distribution.total_count != len(self.records)
        ):
            raise ValueError(
                "split_distribution does not match actual record split counts."
            )

        # Verify ClassDistributionV3 matches records exactly (reject mismatch, never overwrite)
        if self.class_distribution.total_records != len(self.records):
            raise ValueError(
                "class_distribution.total_records does not match number of records."
            )
        declared_class_counts = {
            entry.class_id: entry.count
            for entry in self.class_distribution.entries
            if entry.count > 0
        }
        if declared_class_counts != actual_class_counts:
            raise ValueError(
                "class_distribution entries do not match actual per-class record counts."
            )

        # Verify DatasetIntegrityV3 matches records exactly
        if self.integrity.record_count != len(self.records):
            raise ValueError(
                "integrity.record_count does not match number of records."
            )
        if self.integrity.unique_sha256_count != len(seen_sha256s):
            raise ValueError(
                "integrity.unique_sha256_count does not match unique record sha256 count."
            )
        if self.integrity.records_digest_sha256 is not None:
            expected_digest = compute_records_digest_sha256(self.records)
            if self.integrity.records_digest_sha256 != expected_digest:
                raise ValueError(
                    "integrity.records_digest_sha256 does not match computed records digest."
                )

        return self


__all__ = [
    "CANONICAL_CLASS_IDS",
    "V3_MODEL_CONFIG",
    "NonEmptyStr",
    "Sha256Hex",
    "ImageId",
    "SourceId",
    "ReviewId",
    "GrantId",
    "EvidenceId",
    "RestrictionId",
    "Ed25519SignatureHex",
    "CanonicalClassId",
    "UtcDatetime",
    "ImageProcessingStatus",
    "DatasetSplit",
    "GeometryType",
    "CoordinateSystem",
    "AnnotationStatus",
    "ReviewStatus",
    "LicenseStatus",
    "UploaderRightsStatus",
    "RightsVerificationStatus",
    "RightsTarget",
    "RightsRestrictionType",
    "TrainingEligibilityStatus",
    "AcquisitionMethod",
    "SignatureAlgorithm",
    "PermissionState",
    "AttributionStatus",
    "AttributeOcclusion",
    "AttributeTruncation",
    "AttributeVisibility",
    "BoxDimensionsPx",
    "CropProvenance",
    "AnnotationAttributes",
    "AnnotationV3",
    "ExternalSourceLineage",
    "SourceProvenanceV3",
    "EvidenceRecordV3",
    "RightsRestrictionV3",
    "LicenseGrantV3",
    "ReviewerSignatureV3",
    "PermissionDetailV3",
    "RightsManagementV3",
    "ImageRecordV3",
    "ManifestHeaderV3",
    "ClassDistributionEntryV3",
    "ClassDistributionV3",
    "SplitDistributionV3",
    "DatasetIntegrityV3",
    "ManifestV3Unified",
    "compute_records_digest_sha256",
]
