"""Golden Time AI V2 Dataset Builder & Preflight Gate.

Implements three strictly separated commands:
    - validate: Read-only audit of staging manifest, files, SHA-256, dual
      eligibility gate, group resolution, and split-policy readiness.
    - build_manifest: Deterministic group-aware split generation outputting
      v2_split_manifest.csv and v2_split_summary.json atomically with rollback.
    - training_preflight: Read-only verification of built split manifest,
      summary hash, thresholds, group isolation, and V1 model protection.

Exit codes:
    0 -> VALIDATION_PASS / BUILD_PASS / TRAINING_READY
    1 -> FAILED (integrity, schema, conflict, missing file, rollback failure)
    2 -> BLOCKED (insufficient eligible data, missing policy, missing thresholds)
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import ntpath
import os
import posixpath
import random
import re
import shutil
import sys
import tempfile
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

from app.core.registry import fruit_registry

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

# Exit codes & statuses (never collapse into a single boolean)
EXIT_SUCCESS = 0
EXIT_FAILED = 1
EXIT_BLOCKED = 2

STATUS_VALIDATION_PASS = "VALIDATION_PASS"
STATUS_BUILD_PASS = "BUILD_PASS"
STATUS_TRAINING_READY = "TRAINING_READY"
STATUS_BLOCKED = "BLOCKED"
STATUS_FAILED = "FAILED"

FRUITS_360_SOURCE_ID = "hf:PedroSampaio/fruits-360"
DARTHRAIDER_SOURCE_ID = "hf:darthraider/fruit-ripeness-detection-dataset"
DENSU341_SOURCE_ID = "kaggle_densu341_local_extracted"
DURIAN_LOCAL_SOURCE_ID = "durian_dslr_local"

MANDATORY_TRAIN_ONLY_SOURCES: frozenset[str] = frozenset(
    {
        FRUITS_360_SOURCE_ID,
        DARTHRAIDER_SOURCE_ID,
    }
)
MANDATORY_OWNER_REVIEW_SOURCES: frozenset[str] = frozenset(
    {
        "roboflow:kraevees-workspace/jackfruit-disease-detection-4j3xw-otl5h",
        "kaggle:mhantor/guava-fruit-disease",
        "roboflow:nixon-saises/jackfruit-healthy-disease",
        "roboflow:pineapple-quality-and-size-classification/fresh-and-rotten-iayrs",
    }
)
MANDATORY_EXCLUDED_SOURCES: frozenset[str] = frozenset({DENSU341_SOURCE_ID}) | MANDATORY_OWNER_REVIEW_SOURCES

ALLOWED_V3_SPLITS = ("TRAIN", "VAL", "TEST")
ALLOWED_TAXONOMY_STATUS = {"accepted", "needs_manual_review", "excluded_from_class"}
ALLOWED_QUALITY_STATUS = {"accepted", "quarantined"}
_SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}$")

BASELINE_15_CLASSES: tuple[str, ...] = (
    "tao",
    "cam_sanh",
    "chuoi",
    "xoai",
    "nho",
    "dau_tay",
    "thanh_long",
    "dua",
    "bo",
    "sau_rieng",
    "mit",
    "du_du",
    "oi",
    "vai",
    "mang_cau",
)

REQUIRED_STAGING_COLUMNS: tuple[str, ...] = (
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
)

OUTPUT_MANIFEST_COLUMNS: tuple[str, ...] = (
    "staging_image_id",
    "content_id",
    "class_name",
    "taxonomy_status",
    "quality_status",
    "eligibility_verdict",
    "source_id",
    "source_image_id",
    "source_path",
    "staging_path",
    "sha256",
    "width",
    "height",
    "image_mode",
    "specimen_id",
    "capture_session_id",
    "duplicate_group_id",
    "manual_cluster_id",
    "split_group_id",
    "split_group_confidence",
    "group_policy_status",
    "dataset_split",
    "split_seed",
    "source_lock_policy",
    "allowed_splits",
    "rights_clearance_status",
    "license_declared",
    "uploader_rights_status",
    "override_applied",
    "override_id",
    "override_approved_by",
    "override_reason",
    "reason",
)

VALID_RIGHTS_CLEARANCE = {
    "VERIFIED_CLEAR",
    "UNVERIFIED",
    "UNKNOWN",
    "DISPUTED",
    "RESTRICTED",
}

VALID_UPLOADER_RIGHTS_STATUS = {
    "VERIFIED_AUTHOR",
    "VERIFIED_PUBLIC_DOMAIN",
    "VERIFIED_HOLDER",
    "VERIFIED_AUTHORIZED_REPRESENTATIVE",
    "UNVERIFIED",
    "UNKNOWN",
    "DISPUTED",
}

VALID_OWNER_DECISIONS = {
    "EXCLUDE",
    "OWNER_REVIEW",
    "TRAIN_ONLY",
    "EXTERNAL",
    "STANDARD",
}

VALID_PROVENANCE_LOCK_POLICIES = {
    "OWNER_EXCLUDED",
    "OWNER_REVIEW_EXCLUDED",
    "TRAIN_ONLY",
    "NONE",
}

VALID_ACADEMIC_WAIVER_STATUSES = {
    "NONE",
    "OWNER_DECLARED_INTERNAL_ACADEMIC_WAIVER",
}

Q3_MIN_VAL_IMAGES_PER_CLASS = 30
Q3_MIN_TEST_IMAGES_PER_CLASS = 30
Q3_MIN_INDEPENDENT_GROUPS_PER_EVAL_SPLIT = 6
Q3_MAX_IMAGES_PER_GROUP_FOR_EVAL_QUOTA = 5

REQUIRED_PROVENANCE_FIELDS: tuple[str, ...] = (
    "source_id",
    "source_origin",
    "source_url",
    "mirror_url",
    "upstream_url",
    "mirror_license",
    "upstream_license",
    "attribution",
    "owner_decision",
    "source_lock_policy",
    "allowed_splits",
    "rights_clearance_status",
    "uploader_rights_status",
    "evidence_status",
    "unresolved_questions",
)

PROVENANCE_REGISTRY_SCHEMA_VERSION = "v2_provenance_registry_1.0"
MANUAL_GROUPS_SIDECAR_SCHEMA_VERSION = "v2_manual_groups_durian_1.0"
MANUAL_GROUP_ALLOWED_METHODS = {"OWNER_CONSERVATIVE_SPLIT_ISOLATION"}
MANUAL_GROUP_ALLOWED_REVIEW_STATUS = {"OWNER_APPROVED_SPLIT_GROUP"}
_MANUAL_CLUSTER_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")

DEFAULT_STAGING_MANIFEST = Path("datasets/fruits_v2/manifests/staging_manifest.csv")
DEFAULT_PROVENANCE_REGISTRY = Path("datasets/fruits_v2/manifests/source_provenance_registry.json")
DEFAULT_MANUAL_GROUPS_DURIAN = Path("datasets/fruits_v2/manifests/manual_groups_durian.json")
DEFAULT_OUTPUT_MANIFEST = Path("datasets/fruits_v2/manifests/v2_split_manifest.csv")
DEFAULT_OUTPUT_SUMMARY = Path("datasets/fruits_v2/manifests/v2_split_summary.json")


class BuilderFailureError(RuntimeError):
    """Raised on integrity, schema, conflict, or I/O failure (EXIT_FAILED = 1)."""


class BuilderBlockedError(RuntimeError):
    """Raised when structural checks pass but readiness/policy blocks progression (EXIT_BLOCKED = 2)."""


@dataclass(frozen=True)
class ProvenanceEntry:
    """Validated provenance and mandatory policy entry for one dataset source."""

    source_id: str
    source_origin: str
    source_url: str
    mirror_url: str | None
    upstream_url: str | None
    mirror_license: str | None
    upstream_license: str
    attribution: str
    owner_decision: str
    source_lock_policy: str
    allowed_splits: tuple[str, ...]
    rights_clearance_status: str
    uploader_rights_status: str
    evidence_status: str
    unresolved_questions: tuple[str, ...]
    academic_waiver_status: str = "NONE"
    academic_waiver_scope: str | None = None


@dataclass(frozen=True)
class ProvenanceRegistry:
    """Validated sidecar registry covering every permitted staging/split source_id."""

    path: Path
    schema_version: str
    sources_by_id: Mapping[str, ProvenanceEntry]

    @property
    def excluded_sources(self) -> frozenset[str]:
        return frozenset(
            sid
            for sid, ent in self.sources_by_id.items()
            if ent.owner_decision in {"EXCLUDE", "OWNER_REVIEW"}
            or ent.source_lock_policy in {"OWNER_EXCLUDED", "OWNER_REVIEW_EXCLUDED"}
        )

    @property
    def train_only_sources(self) -> frozenset[str]:
        return frozenset(
            sid
            for sid, ent in self.sources_by_id.items()
            if ent.owner_decision == "TRAIN_ONLY" or ent.source_lock_policy == "TRAIN_ONLY"
        )


@dataclass(frozen=True)
class SourcePolicy:
    train_only_locked_sources: frozenset[str]
    owner_approved_train_only_sources: frozenset[str]
    excluded_sources: frozenset[str]
    source_held_out_rules: Mapping[str, Mapping[str, Any]]
    coupled_sources: tuple[tuple[str, ...], ...]

    @classmethod
    def conservative_default(
        cls, provenance_registry: ProvenanceRegistry | None = None
    ) -> "SourcePolicy":
        """Default conservative policy locking TRAIN_ONLY and Owner-excluded sources."""
        train_only = set(MANDATORY_TRAIN_ONLY_SOURCES)
        excluded = set(MANDATORY_EXCLUDED_SOURCES)
        if provenance_registry is not None:
            train_only.update(provenance_registry.train_only_sources)
            excluded.update(provenance_registry.excluded_sources)
        return cls(
            train_only_locked_sources=frozenset(train_only),
            owner_approved_train_only_sources=frozenset(),
            excluded_sources=frozenset(excluded),
            source_held_out_rules={},
            coupled_sources=(),
        )


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def evaluate_q3_eval_quota(
    rows: Sequence[Mapping[str, Any]],
    *,
    classes: Sequence[str] = BASELINE_15_CLASSES,
    min_val_images: int = Q3_MIN_VAL_IMAGES_PER_CLASS,
    min_test_images: int = Q3_MIN_TEST_IMAGES_PER_CLASS,
    min_groups_per_split: int = Q3_MIN_INDEPENDENT_GROUPS_PER_EVAL_SPLIT,
    max_images_per_group: int = Q3_MAX_IMAGES_PER_GROUP_FOR_EVAL_QUOTA,
) -> tuple[bool, dict[str, dict[str, Any]], list[str]]:
    """Evaluate Q3 VAL/TEST independence and capped-group quota per class (fail-closed)."""
    per_class: dict[str, dict[str, Any]] = {}
    blockers: list[str] = []

    for cls in classes:
        val_groups: Counter[str] = Counter()
        test_groups: Counter[str] = Counter()
        val_raw = 0
        test_raw = 0
        for row in rows:
            if row.get("class_name") != cls:
                continue
            sp = str(row.get("dataset_split") or "").strip().upper()
            if sp not in {"VAL", "TEST"}:
                continue
            gps = str(row.get("group_policy_status") or "").strip()
            gid = str(row.get("split_group_id") or "").strip()
            if gps == "GROUP_UNKNOWN" or not gid:
                blockers.append(f"Class '{cls}': GROUP_UNKNOWN/ungrouped record forbidden in {sp}.")
                continue
            if sp == "VAL":
                val_raw += 1
                val_groups[gid] += 1
            else:
                test_raw += 1
                test_groups[gid] += 1

        overlap = sorted(set(val_groups.keys()) & set(test_groups.keys()))
        if overlap:
            blockers.append(f"Class '{cls}': VAL/TEST group overlap detected: {overlap}.")

        val_capped = sum(min(cnt, max_images_per_group) for cnt in val_groups.values())
        test_capped = sum(min(cnt, max_images_per_group) for cnt in test_groups.values())
        cls_ok = (
            not overlap
            and len(val_groups) >= min_groups_per_split
            and len(test_groups) >= min_groups_per_split
            and val_capped >= min_val_images
            and test_capped >= min_test_images
        )
        if len(val_groups) < min_groups_per_split or val_capped < min_val_images:
            blockers.append(
                f"Class '{cls}': VAL quota unmet (groups={len(val_groups)}/{min_groups_per_split}, capped_images={val_capped}/{min_val_images})."
            )
        if len(test_groups) < min_groups_per_split or test_capped < min_test_images:
            blockers.append(
                f"Class '{cls}': TEST quota unmet (groups={len(test_groups)}/{min_groups_per_split}, capped_images={test_capped}/{min_test_images})."
            )
        per_class[cls] = {
            "val_raw": val_raw,
            "test_raw": test_raw,
            "val_groups": len(val_groups),
            "test_groups": len(test_groups),
            "val_capped": val_capped,
            "test_capped": test_capped,
            "group_overlap": overlap,
            "q3_ready": cls_ok,
        }

    return len(blockers) == 0, per_class, blockers


def sha256_file(path: Path) -> str:
    return sha256_bytes(path.read_bytes())


def _clean_opt_str(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    if not text or text.lower() in {"null", "none", "nan"}:
        return None
    if text.startswith("UNAVAILABLE_PER_FILE_NAME"):
        return None
    return text


def _is_relative_to(path: Path, base: Path) -> bool:
    try:
        path.resolve().relative_to(base.resolve())
        return True
    except ValueError:
        return False


def resolve_staging_image_path(repo_root: Path, staging_path_rel: str) -> Path:
    """Resolve staging_path strictly within <repo_root>/datasets/fruits_v2 (F4F-001)."""
    raw = str(staging_path_rel or "").strip()
    if not raw or "\x00" in raw:
        raise BuilderFailureError(f"Invalid empty or null-byte staging_path: {staging_path_rel!r}")

    if (
        raw.startswith(("/", "\\"))
        or os.path.isabs(raw)
        or ntpath.isabs(raw)
        or posixpath.isabs(raw)
        or bool(ntpath.splitdrive(raw)[0])
        or Path(raw).is_absolute()
    ):
        raise BuilderFailureError(f"Absolute staging_path is not allowed: {staging_path_rel!r}")

    parts = [p for p in raw.replace("\\", "/").split("/") if p]
    if not parts or any(p in {".", ".."} for p in parts):
        raise BuilderFailureError(f"Path traversal or relative segment in staging_path: {staging_path_rel!r}")

    staging_root = (repo_root / "datasets" / "fruits_v2").resolve()
    v1_root = (repo_root / "datasets" / "fruits").resolve()
    candidate = repo_root.joinpath(*parts)
    try:
        resolved = candidate.resolve()
    except OSError as exc:
        raise BuilderFailureError(f"Unresolvable staging_path '{staging_path_rel}': {exc}") from exc

    if resolved == v1_root or _is_relative_to(resolved, v1_root):
        raise BuilderFailureError(f"Staging path must not reference V1 dataset '{staging_path_rel}'.")
    if resolved == staging_root or not _is_relative_to(resolved, staging_root):
        raise BuilderFailureError(
            f"Staging path escapes datasets/fruits_v2 confinement: {staging_path_rel!r}"
        )
    return resolved


def assert_safe_output_path(path: Path, repo_root: Path) -> None:
    """Protect V1 dataset, V1 models, and V2 staging artifacts from modification."""
    resolved = path.resolve()
    protected_exact = {
        (repo_root / "datasets" / "fruits_v2" / "manifests" / "staging_manifest.csv").resolve(),
        (repo_root / "datasets" / "fruits_v2" / "manifests" / "staging_summary.json").resolve(),
        (repo_root / "datasets" / "fruits_v2" / "manifests" / "defect_review_candidates.json").resolve(),
        (repo_root / "datasets" / "fruits_v2" / "manifests" / "source_provenance_registry.json").resolve(),
        (repo_root / "datasets" / "fruits_v2" / "manifests" / "manual_groups_durian.json").resolve(),
        (repo_root / "models" / "fruit_model.pt").resolve(),
        (repo_root / "models" / "fruit_model.pt.bak").resolve(),
        (repo_root / "models" / "model_meta.json").resolve(),
        (repo_root / "app" / "core" / "classes.json").resolve(),
    }
    protected_dirs = [
        (repo_root / "datasets" / "fruits").resolve(),
        (repo_root / "datasets" / "fruits_v2" / "accepted").resolve(),
        (repo_root / "datasets" / "fruits_v2" / "excluded_from_class").resolve(),
        (repo_root / "datasets" / "fruits_v2" / "needs_manual_review").resolve(),
        (repo_root / "datasets" / "fruits_v2" / "quarantine").resolve(),
        (repo_root / "models" / "releases" / "baseline_v1").resolve(),
    ]
    if resolved in protected_exact:
        raise BuilderFailureError(f"Refusing protected path write target: {path}")
    for pdir in protected_dirs:
        if resolved == pdir or _is_relative_to(resolved, pdir):
            raise BuilderFailureError(f"Refusing write inside protected directory '{pdir}': {path}")


def assert_safe_model_output_dir(output_model_dir: Path, repo_root: Path) -> None:
    resolved = output_model_dir.resolve()
    models_root = (repo_root / "models").resolve()
    baseline_v1 = (repo_root / "models" / "releases" / "baseline_v1").resolve()
    if resolved == models_root:
        raise BuilderFailureError(
            "Output model directory cannot be the top-level 'models/' directory because it risks overwriting active V1 'models/fruit_model.pt'."
        )
    if resolved == baseline_v1 or _is_relative_to(resolved, baseline_v1):
        raise BuilderFailureError(
            f"Output model directory '{output_model_dir}' targets protected V1 baseline release directory."
        )


def resolve_provenance_registry_path(
    repo_root: Path, provenance_registry_path: Path | None = None
) -> Path:
    if provenance_registry_path is None:
        return repo_root / DEFAULT_PROVENANCE_REGISTRY
    return provenance_registry_path if provenance_registry_path.is_absolute() else (repo_root / provenance_registry_path)


def _require_nonempty_str(raw: Mapping[str, Any], key: str, source_ctx: str) -> str:
    val = raw.get(key)
    if not isinstance(val, str) or not val.strip():
        raise BuilderFailureError(
            f"Provenance entry {source_ctx} requires non-empty string field '{key}'."
        )
    return val.strip()


def _optional_nonempty_str(raw: Mapping[str, Any], key: str, source_ctx: str) -> str | None:
    val = raw.get(key)
    if val is None:
        return None
    if not isinstance(val, str) or not val.strip():
        raise BuilderFailureError(
            f"Provenance entry {source_ctx} field '{key}' must be null or a non-empty string."
        )
    return val.strip()


def load_provenance_registry(registry_path: Path) -> ProvenanceRegistry:
    """Load and fail-closed validate sidecar source_provenance_registry.json."""
    if not registry_path.exists() or not registry_path.is_file():
        raise BuilderFailureError(f"Provenance registry not found: {registry_path}")
    try:
        raw = json.loads(registry_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise BuilderFailureError(
            f"Invalid JSON in provenance registry '{registry_path}': {exc}"
        ) from exc
    if not isinstance(raw, dict):
        raise BuilderFailureError("Provenance registry JSON must be an object.")
    schema_version = raw.get("schema_version")
    if schema_version != PROVENANCE_REGISTRY_SCHEMA_VERSION:
        raise BuilderFailureError(
            f"Unsupported provenance registry schema_version {schema_version!r}; expected {PROVENANCE_REGISTRY_SCHEMA_VERSION!r}."
        )

    sources_raw = raw.get("sources")
    if not isinstance(sources_raw, list) or len(sources_raw) == 0:
        raise BuilderFailureError("Provenance registry 'sources' must be a non-empty JSON array.")

    sources_by_id: dict[str, ProvenanceEntry] = {}
    for idx, item in enumerate(sources_raw):
        if not isinstance(item, dict):
            raise BuilderFailureError(f"Provenance registry entry [{idx}] must be a JSON object.")
        missing_keys = [k for k in REQUIRED_PROVENANCE_FIELDS if k not in item]
        if missing_keys:
            raise BuilderFailureError(
                f"Provenance registry entry [{idx}] missing required fields: {missing_keys}"
            )
        sid = _require_nonempty_str(item, "source_id", f"[{idx}]")
        if sid in sources_by_id:
            raise BuilderFailureError(f"Duplicate source_id in provenance registry: '{sid}'")

        src_ctx = f"'{sid}'"
        source_origin = _require_nonempty_str(item, "source_origin", src_ctx)
        source_url = _require_nonempty_str(item, "source_url", src_ctx)
        mirror_url = _optional_nonempty_str(item, "mirror_url", src_ctx)
        upstream_url = _optional_nonempty_str(item, "upstream_url", src_ctx)
        mirror_license = _optional_nonempty_str(item, "mirror_license", src_ctx)
        upstream_license = _require_nonempty_str(item, "upstream_license", src_ctx)
        attribution = _require_nonempty_str(item, "attribution", src_ctx)
        owner_decision = _require_nonempty_str(item, "owner_decision", src_ctx)
        lock_policy = _require_nonempty_str(item, "source_lock_policy", src_ctx)
        rights_clearance = _require_nonempty_str(item, "rights_clearance_status", src_ctx)
        uploader_rights = _require_nonempty_str(item, "uploader_rights_status", src_ctx)
        evidence_status = _require_nonempty_str(item, "evidence_status", src_ctx)

        if owner_decision not in VALID_OWNER_DECISIONS:
            raise BuilderFailureError(
                f"Invalid owner_decision '{owner_decision}' for {src_ctx}; allowed={sorted(VALID_OWNER_DECISIONS)}"
            )
        if lock_policy not in VALID_PROVENANCE_LOCK_POLICIES:
            raise BuilderFailureError(
                f"Invalid source_lock_policy '{lock_policy}' for {src_ctx}; allowed={sorted(VALID_PROVENANCE_LOCK_POLICIES)}"
            )
        if rights_clearance not in VALID_RIGHTS_CLEARANCE:
            raise BuilderFailureError(
                f"Invalid rights_clearance_status '{rights_clearance}' for {src_ctx}"
            )
        if uploader_rights not in VALID_UPLOADER_RIGHTS_STATUS:
            raise BuilderFailureError(
                f"Invalid uploader_rights_status '{uploader_rights}' for {src_ctx}"
            )

        splits_raw = item.get("allowed_splits")
        if not isinstance(splits_raw, list) or not all(isinstance(s, str) for s in splits_raw):
            raise BuilderFailureError(f"Provenance entry {src_ctx} 'allowed_splits' must be a list of strings.")
        allowed_splits = tuple(s.strip() for s in splits_raw if s.strip())
        if len(allowed_splits) != len(set(allowed_splits)) or any(s not in ALLOWED_V3_SPLITS for s in allowed_splits):
            raise BuilderFailureError(
                f"Provenance entry {src_ctx} has invalid/duplicate allowed_splits: {splits_raw!r}"
            )

        unresolved_raw = item.get("unresolved_questions")
        if not isinstance(unresolved_raw, list) or not all(isinstance(q, str) and q.strip() for q in unresolved_raw):
            raise BuilderFailureError(
                f"Provenance entry {src_ctx} 'unresolved_questions' must be a list of non-empty strings."
            )
        unresolved_questions = tuple(q.strip() for q in unresolved_raw)

        # Enforce internal consistency between owner_decision, lock_policy, allowed_splits, and evidence
        if owner_decision == "EXCLUDE":
            if lock_policy != "OWNER_EXCLUDED" or allowed_splits != ():
                raise BuilderFailureError(
                    f"Provenance conflict for {src_ctx}: owner_decision='EXCLUDE' requires source_lock_policy='OWNER_EXCLUDED' and allowed_splits=[]."
                )
        elif owner_decision == "OWNER_REVIEW":
            if lock_policy != "OWNER_REVIEW_EXCLUDED" or allowed_splits != ():
                raise BuilderFailureError(
                    f"Provenance conflict for {src_ctx}: owner_decision='OWNER_REVIEW' requires source_lock_policy='OWNER_REVIEW_EXCLUDED' and allowed_splits=[]."
                )
        elif owner_decision == "TRAIN_ONLY":
            if lock_policy != "TRAIN_ONLY" or allowed_splits != ("TRAIN",):
                raise BuilderFailureError(
                    f"Provenance conflict for {src_ctx}: owner_decision='TRAIN_ONLY' requires source_lock_policy='TRAIN_ONLY' and allowed_splits=['TRAIN']."
                )
        else:
            if lock_policy != "NONE" or not allowed_splits:
                raise BuilderFailureError(
                    f"Provenance conflict for {src_ctx}: owner_decision='{owner_decision}' requires source_lock_policy='NONE' and non-empty allowed_splits."
                )

        if rights_clearance == "VERIFIED_CLEAR" and any(
            tok in evidence_status.upper() for tok in ("MISSING", "UNVERIFIED", "UNCONFIRMED", "UNAVAILABLE", "DIVERGENCE")
        ):
            raise BuilderFailureError(
                f"Provenance conflict for {src_ctx}: missing/unverified/divergent evidence cannot have rights_clearance_status='VERIFIED_CLEAR'."
            )

        academic_waiver_status = str(item.get("academic_waiver_status") or "NONE").strip()
        if academic_waiver_status not in VALID_ACADEMIC_WAIVER_STATUSES:
            raise BuilderFailureError(
                f"Provenance entry {src_ctx} has invalid academic_waiver_status: {academic_waiver_status!r}"
            )
        academic_waiver_scope_raw = item.get("academic_waiver_scope")
        academic_waiver_scope = (
            str(academic_waiver_scope_raw).strip()
            if isinstance(academic_waiver_scope_raw, str) and academic_waiver_scope_raw.strip()
            else None
        )
        if academic_waiver_status != "NONE" and owner_decision in {"EXCLUDE", "OWNER_REVIEW"}:
            raise BuilderFailureError(
                f"Provenance conflict for {src_ctx}: EXCLUDE/OWNER_REVIEW source cannot carry academic_waiver_status={academic_waiver_status!r}."
            )

        sources_by_id[sid] = ProvenanceEntry(
            source_id=sid,
            source_origin=source_origin,
            source_url=source_url,
            mirror_url=mirror_url,
            upstream_url=upstream_url,
            mirror_license=mirror_license,
            upstream_license=upstream_license,
            attribution=attribution,
            owner_decision=owner_decision,
            source_lock_policy=lock_policy,
            allowed_splits=allowed_splits,
            rights_clearance_status=rights_clearance,
            uploader_rights_status=uploader_rights,
            evidence_status=evidence_status,
            unresolved_questions=unresolved_questions,
            academic_waiver_status=academic_waiver_status,
            academic_waiver_scope=academic_waiver_scope,
        )

    # Mandatory Owner decisions fail-closed enforcement against tampering in provenance registry
    mandatory_required = {DENSU341_SOURCE_ID} | set(MANDATORY_OWNER_REVIEW_SOURCES) | set(MANDATORY_TRAIN_ONLY_SOURCES)
    missing_mandatory = sorted(s for s in mandatory_required if s not in sources_by_id)
    if missing_mandatory:
        raise BuilderFailureError(
            f"Provenance registry missing mandatory Owner-governed source(s): {missing_mandatory}"
        )

    densu = sources_by_id[DENSU341_SOURCE_ID]
    if densu.owner_decision != "EXCLUDE" or densu.source_lock_policy != "OWNER_EXCLUDED" or densu.allowed_splits != ():
        raise BuilderFailureError(
            f"Provenance conflict: '{DENSU341_SOURCE_ID}' must keep owner_decision='EXCLUDE', source_lock_policy='OWNER_EXCLUDED', allowed_splits=[]."
        )

    for rev_sid in sorted(MANDATORY_OWNER_REVIEW_SOURCES):
        rev_ent = sources_by_id[rev_sid]
        valid_excluded = (
            rev_ent.owner_decision == "EXCLUDE" and rev_ent.source_lock_policy == "OWNER_EXCLUDED"
        )
        valid_owner_review = (
            rev_ent.owner_decision == "OWNER_REVIEW" and rev_ent.source_lock_policy == "OWNER_REVIEW_EXCLUDED"
        )
        if not (valid_excluded or valid_owner_review) or rev_ent.allowed_splits != ():
            raise BuilderFailureError(
                f"Provenance conflict: '{rev_sid}' must keep owner_decision in ('EXCLUDE', 'OWNER_REVIEW') with matching exclusion lock_policy and allowed_splits=[]."
            )

    for to_sid in sorted(MANDATORY_TRAIN_ONLY_SOURCES):
        to_ent = sources_by_id[to_sid]
        if (
            to_ent.owner_decision != "TRAIN_ONLY"
            or to_ent.source_lock_policy != "TRAIN_ONLY"
            or to_ent.allowed_splits != ("TRAIN",)
            or to_ent.rights_clearance_status != "UNKNOWN"
            or to_ent.uploader_rights_status != "UNVERIFIED"
        ):
            raise BuilderFailureError(
                f"Provenance conflict: '{to_sid}' must keep TRAIN_ONLY with UNKNOWN/UNVERIFIED legal rights."
            )

    if DURIAN_LOCAL_SOURCE_ID in sources_by_id:
        dur_ent = sources_by_id[DURIAN_LOCAL_SOURCE_ID]
        if (
            dur_ent.source_origin != "EXTERNAL"
            or dur_ent.owner_decision != "EXTERNAL"
            or dur_ent.rights_clearance_status != "UNKNOWN"
            or dur_ent.uploader_rights_status != "UNVERIFIED"
        ):
            raise BuilderFailureError(
                f"Provenance conflict: '{DURIAN_LOCAL_SOURCE_ID}' must keep source_origin='EXTERNAL', owner_decision='EXTERNAL', UNKNOWN/UNVERIFIED rights."
            )

    return ProvenanceRegistry(
        path=registry_path,
        schema_version=schema_version,
        sources_by_id=sources_by_id,
    )


def validate_source_id_against_registry(
    source_id: str,
    registry: ProvenanceRegistry,
    *,
    context: str,
    record_id: str = "",
) -> ProvenanceEntry:
    """Validate that source_id exists in the provenance registry (fail-closed on unknown sources)."""
    cleaned = str(source_id or "").strip()
    if not cleaned or cleaned not in registry.sources_by_id:
        raise BuilderFailureError(
            f"{context}: unknown source_id {source_id!r} for record '{record_id}' (not present in provenance registry '{registry.path}')."
        )
    return registry.sources_by_id[cleaned]


def validate_manifest_row_policy(
    row: Mapping[str, Any],
    registry: ProvenanceRegistry,
    *,
    context: str,
) -> None:
    """Shared fail-closed policy enforcement for builder output, preflight, and PyTorch loader."""
    img_id = str(row.get("staging_image_id") or row.get("image_id") or "").strip()
    src_id = str(row.get("source_id") or row.get("source_name") or "").strip()
    row_split = str(row.get("dataset_split") or "").strip()
    row_lock_policy = str(row.get("source_lock_policy") or "").strip()

    entry = validate_source_id_against_registry(
        src_id, registry, context=context, record_id=img_id
    )

    # 1. Hard EXCLUDE (Densu341 & any registry/row EXCLUDE)
    if (
        src_id == DENSU341_SOURCE_ID
        or entry.owner_decision == "EXCLUDE"
        or entry.source_lock_policy == "OWNER_EXCLUDED"
        or row_lock_policy == "OWNER_EXCLUDED"
    ):
        raise BuilderFailureError(
            f"{context}: Excluded source_id '{src_id}' (record '{img_id}', split '{row_split or 'UNASSIGNED'}') violates Owner EXCLUDE policy."
        )

    # 2. Hard OWNER_REVIEW exclusion (4 unverified online sources & any registry/row OWNER_REVIEW)
    if (
        src_id in MANDATORY_OWNER_REVIEW_SOURCES
        or entry.owner_decision == "OWNER_REVIEW"
        or entry.source_lock_policy == "OWNER_REVIEW_EXCLUDED"
        or row_lock_policy == "OWNER_REVIEW_EXCLUDED"
    ):
        raise BuilderFailureError(
            f"{context}: OWNER_REVIEW source_id '{src_id}' (record '{img_id}', split '{row_split or 'UNASSIGNED'}') violates Owner OWNER_REVIEW exclusion policy."
        )

    # 3. Mandatory & generic TRAIN_ONLY lock enforcement
    is_train_locked = (
        src_id in MANDATORY_TRAIN_ONLY_SOURCES
        or entry.owner_decision == "TRAIN_ONLY"
        or entry.source_lock_policy == "TRAIN_ONLY"
        or row_lock_policy in {"TRAIN_ONLY", "OWNER_APPROVED_TRAIN_ONLY"}
    )
    if is_train_locked and row_split != "TRAIN":
        if src_id == FRUITS_360_SOURCE_ID:
            raise BuilderFailureError(
                f"{context}: Fruits-360 record '{img_id}' (source_id='{src_id}') must stay TRAIN only (policy: TRAIN_ONLY), found in {row_split}."
            )
        raise BuilderFailureError(
            f"{context}: TRAIN_ONLY source_id '{src_id}' (record '{img_id}', source_lock_policy='{row_lock_policy or entry.source_lock_policy}') is prohibited in split '{row_split}'."
        )

    # 4. Registry & row-level allowed_splits enforcement
    if row_split:
        if row_split not in entry.allowed_splits:
            raise BuilderFailureError(
                f"{context}: source_id '{src_id}' (record '{img_id}') split '{row_split}' violates registry allowed_splits {list(entry.allowed_splits)}."
            )

    if "allowed_splits" in row:
        raw_allowed = str(row.get("allowed_splits") or "").strip()
        if not raw_allowed:
            raise BuilderFailureError(
                f"{context}: empty allowed_splits for '{img_id}' (source_id='{src_id}', split='{row_split}')."
            )
        parsed_allowed = tuple(tok.strip() for tok in raw_allowed.split(",") if tok.strip())
        if any(tok not in ALLOWED_V3_SPLITS for tok in parsed_allowed):
            raise BuilderFailureError(
                f"{context}: invalid allowed_splits '{raw_allowed}' for '{img_id}' (source_id='{src_id}')."
            )
        if not set(parsed_allowed).issubset(set(entry.allowed_splits)):
            raise BuilderFailureError(
                f"{context}: row allowed_splits {list(parsed_allowed)} exceeds registry allowed_splits {list(entry.allowed_splits)} for source_id '{src_id}' ('{img_id}')."
            )
        if is_train_locked and set(parsed_allowed) != {"TRAIN"}:
            raise BuilderFailureError(
                f"{context}: TRAIN_ONLY row '{img_id}' (source_id='{src_id}') cannot widen allowed_splits={raw_allowed!r}."
            )
        if row_split and row_split not in parsed_allowed:
            raise BuilderFailureError(
                f"{context}: split '{row_split}' violates row allowed_splits={raw_allowed!r} for '{img_id}' (source_id='{src_id}')."
            )


def load_source_policy(
    policy_path: Path | None,
    provenance_registry: ProvenanceRegistry | None = None,
) -> SourcePolicy:
    mandatory_train_only = set(MANDATORY_TRAIN_ONLY_SOURCES)
    mandatory_excluded = set(MANDATORY_EXCLUDED_SOURCES)
    if provenance_registry is not None:
        mandatory_train_only.update(provenance_registry.train_only_sources)
        mandatory_excluded.update(provenance_registry.excluded_sources)

    if policy_path is None:
        return SourcePolicy.conservative_default(provenance_registry)
    if not policy_path.exists():
        raise BuilderFailureError(f"Source policy file not found: {policy_path}")
    try:
        raw = json.loads(policy_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise BuilderFailureError(f"Invalid JSON in source policy file '{policy_path}': {exc}") from exc
    if not isinstance(raw, dict):
        raise BuilderFailureError("Source policy JSON must be an object.")

    locked_raw = raw.get("train_only_locked_sources", sorted(mandatory_train_only))
    approved_unknown_raw = raw.get("owner_approved_train_only_sources", [])
    excluded_raw = raw.get("excluded_sources", sorted(mandatory_excluded))
    held_out_raw = raw.get("source_held_out_rules", {})
    coupled_raw = raw.get("coupled_sources", [])

    if (
        not isinstance(locked_raw, list)
        or not isinstance(approved_unknown_raw, list)
        or not isinstance(excluded_raw, list)
    ):
        raise BuilderFailureError("Policy source lists must be JSON arrays.")
    if not isinstance(held_out_raw, dict) or not isinstance(coupled_raw, list):
        raise BuilderFailureError("Invalid source_held_out_rules or coupled_sources format.")

    locked = frozenset(str(x).strip() for x in locked_raw if str(x).strip())
    missing_train_locks = sorted(mandatory_train_only - locked)
    if missing_train_locks:
        raise BuilderFailureError(
            f"Source policy cannot remove mandatory TRAIN_ONLY source(s) from train_only_locked_sources: {missing_train_locks}"
        )
    approved_unknown = frozenset(str(x).strip() for x in approved_unknown_raw if str(x).strip())
    excluded_set = frozenset(str(x).strip() for x in excluded_raw if str(x).strip())
    missing_exclusions = sorted(mandatory_excluded - excluded_set)
    if missing_exclusions:
        raise BuilderFailureError(
            f"Source policy cannot bypass mandatory EXCLUDE/OWNER_REVIEW source(s): {missing_exclusions}"
        )

    # Conflict checks: excluded sources can never be approved or TRAIN_ONLY locked
    if excluded_set & locked:
        raise BuilderFailureError(
            f"Policy conflict: excluded/OWNER_REVIEW source(s) cannot appear in train_only_locked_sources: {sorted(excluded_set & locked)}"
        )
    if excluded_set & approved_unknown:
        raise BuilderFailureError(
            f"Policy conflict: excluded/OWNER_REVIEW source(s) cannot appear in owner_approved_train_only_sources: {sorted(excluded_set & approved_unknown)}"
        )

    # Conflict check: same source cannot be both TRAIN_ONLY locked and approved_unknown
    overlap_lock = locked & approved_unknown
    if overlap_lock:
        raise BuilderFailureError(
            f"Policy conflict: sources cannot appear in both train_only_locked_sources and owner_approved_train_only_sources: {sorted(overlap_lock)}"
        )

    raw_coupled_groups: list[tuple[str, ...]] = []
    for group in coupled_raw:
        if not isinstance(group, list) or len(group) < 2:
            raise BuilderFailureError(
                f"coupled_sources entries must be arrays of at least 2 source_ids, got {group!r}"
            )
        cleaned_group = [str(x).strip() for x in group]
        if any(not s for s in cleaned_group):
            raise BuilderFailureError(f"coupled_sources entry contains empty source_id: {group!r}")
        if len(set(cleaned_group)) < 2:
            raise BuilderFailureError(
                f"coupled_sources entry must contain at least 2 distinct source_ids, got {group!r}"
            )
        raw_coupled_groups.append(tuple(dict.fromkeys(cleaned_group)))

    # Normalize overlapping / transitive coupled_sources entries into connected groups
    all_coupled_sources: list[str] = sorted({s for grp in raw_coupled_groups for s in grp})
    if all_coupled_sources:
        cg_uf = UnionFind(all_coupled_sources)
        for grp in raw_coupled_groups:
            head = grp[0]
            for other in grp[1:]:
                cg_uf.union(head, other)
        grouped_buckets: dict[str, list[str]] = defaultdict(list)
        for s in all_coupled_sources:
            grouped_buckets[cg_uf.find(s)].append(s)
        coupled_groups: tuple[tuple[str, ...], ...] = tuple(
            tuple(sorted(members)) for _, members in sorted(grouped_buckets.items())
        )
    else:
        coupled_groups = ()

    registry_ids = set(fruit_registry.get_class_ids())
    train_locked_all = locked | approved_unknown

    # Validate source-held-out structure eagerly for fail-closed behavior (F4F-006 / 4I Fix 2)
    for cls_name, rule in held_out_raw.items():
        if cls_name not in registry_ids:
            raise BuilderFailureError(
                f"Invalid class_name '{cls_name}' in source_held_out_rules: not found in FruitRegistry."
            )
        if not isinstance(rule, dict):
            raise BuilderFailureError(f"source_held_out_rules['{cls_name}'] must be an object.")
        for split_key in ("train_sources", "val_sources", "test_sources"):
            raw_list = rule.get(split_key, [])
            if not isinstance(raw_list, list):
                raise BuilderFailureError(
                    f"source_held_out_rules['{cls_name}']['{split_key}'] must be a JSON array."
                )
        t_srcs = {str(x).strip() for x in rule.get("train_sources", []) if str(x).strip()}
        v_srcs = {str(x).strip() for x in rule.get("val_sources", []) if str(x).strip()}
        te_srcs = {str(x).strip() for x in rule.get("test_sources", []) if str(x).strip()}
        if (t_srcs & v_srcs) or (t_srcs & te_srcs) or (v_srcs & te_srcs):
            raise BuilderFailureError(
                f"Source-held-out policy conflict in class '{cls_name}': same source assigned to multiple splits."
            )
        eval_srcs = v_srcs | te_srcs
        if eval_srcs & locked:
            raise BuilderFailureError(
                f"Source-held-out policy conflict in class '{cls_name}': locked TRAIN_ONLY source assigned to VAL/TEST: {sorted(eval_srcs & locked)}"
            )
        if eval_srcs & approved_unknown:
            raise BuilderFailureError(
                f"Source-held-out policy conflict in class '{cls_name}': TRAIN_ONLY GROUP_UNKNOWN source assigned to VAL/TEST."
            )
        all_held_out = t_srcs | v_srcs | te_srcs
        if all_held_out & excluded_set:
            raise BuilderFailureError(
                f"Source-held-out policy conflict in class '{cls_name}': excluded/OWNER_REVIEW source(s) cannot be scheduled for splits: {sorted(all_held_out & excluded_set)}"
            )
        for cgroup in coupled_groups:
            cg_set = set(cgroup)
            if cg_set & excluded_set:
                raise BuilderFailureError(
                    f"Coupled sources {list(cgroup)} cannot include excluded/OWNER_REVIEW source(s): {sorted(cg_set & excluded_set)}"
                )
            cg_splits = [
                sp
                for sp, ss in (("TRAIN", t_srcs), ("VAL", v_srcs), ("TEST", te_srcs))
                if cg_set & ss
            ]
            if len(cg_splits) > 1:
                raise BuilderFailureError(
                    f"Coupled sources {list(cgroup)} conflict across splits {sorted(cg_splits)} in class '{cls_name}'."
                )
            if (cg_set & train_locked_all) and (cg_set & eval_srcs):
                raise BuilderFailureError(
                    f"Coupled sources {list(cgroup)} violate isolation in class '{cls_name}': TRAIN_ONLY source coupled to VAL/TEST source."
                )

    for cgroup in coupled_groups:
        cg_set = set(cgroup)
        if cg_set & excluded_set:
            raise BuilderFailureError(
                f"Coupled sources {list(cgroup)} cannot include excluded/OWNER_REVIEW source(s): {sorted(cg_set & excluded_set)}"
            )

    return SourcePolicy(
        train_only_locked_sources=locked,
        owner_approved_train_only_sources=approved_unknown,
        excluded_sources=excluded_set,
        source_held_out_rules=held_out_raw,
        coupled_sources=coupled_groups,
    )


def _validate_policy_against_staging(
    policy: SourcePolicy,
    records: Sequence[Mapping[str, Any]],
    *,
    has_explicit_policy: bool,
    provenance_registry: ProvenanceRegistry | None = None,
) -> None:
    """Verify configured source_ids in source_policy exist in staging manifest (F4F-006 / 4I Fix 2)."""
    if not has_explicit_policy:
        return
    staging_sources = {str(r["source_id"]) for r in records}
    mandatory_train_only = set(MANDATORY_TRAIN_ONLY_SOURCES)
    mandatory_excluded = set(MANDATORY_EXCLUDED_SOURCES)
    if provenance_registry is not None:
        mandatory_train_only.update(provenance_registry.train_only_sources)
        mandatory_excluded.update(provenance_registry.excluded_sources)

    configured_sources: set[str] = set(policy.train_only_locked_sources - mandatory_train_only)
    configured_sources |= set(policy.owner_approved_train_only_sources)
    configured_sources |= set(policy.excluded_sources - mandatory_excluded)
    for rule in policy.source_held_out_rules.values():
        for key in ("train_sources", "val_sources", "test_sources"):
            configured_sources.update(str(s).strip() for s in rule.get(key, []) if str(s).strip())
    for cgroup in policy.coupled_sources:
        configured_sources.update(cgroup)

    missing_sources = sorted(s for s in configured_sources if s not in staging_sources)
    if missing_sources:
        raise BuilderFailureError(
            f"Source policy references nonexistent source_id(s) absent from staging manifest: {missing_sources}"
        )


@dataclass(frozen=True)
class ManualGroupSpec:
    """Validated manual/Owner-approved split-isolation group definition."""

    manual_cluster_id: str
    approved_by: str
    class_name: str | None
    source_id: str | None
    grouping_method: str | None
    owner_decision_ref: str | None
    review_status: str | None
    physical_specimen_verified: bool
    members: Mapping[str, str | None]
    source_path: Path


def resolve_manual_groups_paths(
    repo_root: Path, manual_groups_path: Path | None = None
) -> tuple[Path, ...]:
    """Resolve optional default durian sidecar and/or explicit manual_groups JSON path."""
    default_durian = (repo_root / DEFAULT_MANUAL_GROUPS_DURIAN).resolve()
    paths: list[Path] = []
    if default_durian.exists():
        paths.append(default_durian)
    if manual_groups_path is not None:
        resolved_explicit = (
            manual_groups_path.resolve()
            if manual_groups_path.is_absolute()
            else (repo_root / manual_groups_path).resolve()
        )
        if not resolved_explicit.exists() or not resolved_explicit.is_file():
            raise BuilderFailureError(f"Manual groups file not found: {manual_groups_path}")
        if resolved_explicit not in paths:
            paths.append(resolved_explicit)
    return tuple(paths)


def load_manual_group_specs(
    sidecar_paths: Sequence[Path],
    *,
    valid_image_ids: set[str] | None = None,
    image_class_map: Mapping[str, str] | None = None,
    image_source_map: Mapping[str, str] | None = None,
    image_sha_map: Mapping[str, str] | None = None,
    provenance_registry: ProvenanceRegistry | None = None,
) -> tuple[tuple[ManualGroupSpec, ...], dict[str, str]]:
    """Load and fail-closed validate manual group sidecars (5E-1 SHA-verified & legacy)."""
    if not sidecar_paths:
        return (), {}

    registry_class_ids = set(fruit_registry.get_class_ids())
    excluded_sources = set(MANDATORY_EXCLUDED_SOURCES)
    if provenance_registry is not None:
        excluded_sources.update(provenance_registry.excluded_sources)

    specs: list[ManualGroupSpec] = []
    seen_cluster_ids: dict[str, Path] = {}
    image_to_cluster: dict[str, str] = {}
    seen_member_shas: dict[str, tuple[str, str]] = {}

    for path in sidecar_paths:
        if not path.exists() or not path.is_file():
            raise BuilderFailureError(f"Manual groups file not found: {path}")
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except Exception as exc:
            raise BuilderFailureError(f"Invalid JSON in manual groups file '{path}': {exc}") from exc
        if not isinstance(raw, dict) or not isinstance(raw.get("clusters"), list):
            raise BuilderFailureError(
                f"Manual groups JSON '{path}' must be an object containing a 'clusters' list."
            )

        is_v2_sidecar = "schema_version" in raw
        top_dataset_source: str | None = None
        if is_v2_sidecar:
            if raw.get("schema_version") != MANUAL_GROUPS_SIDECAR_SCHEMA_VERSION:
                raise BuilderFailureError(
                    f"Unsupported manual groups schema_version {raw.get('schema_version')!r} in '{path}'; expected {MANUAL_GROUPS_SIDECAR_SCHEMA_VERSION!r}."
                )
            top_dataset_source = _clean_opt_str(raw.get("dataset_source"))
            if not top_dataset_source:
                raise BuilderFailureError(
                    f"Manual groups sidecar '{path}' requires non-empty 'dataset_source'."
                )
            source_origin = _clean_opt_str(raw.get("source_origin"))
            if not source_origin:
                raise BuilderFailureError(
                    f"Manual groups sidecar '{path}' requires non-empty 'source_origin'."
                )
            if top_dataset_source == DURIAN_LOCAL_SOURCE_ID and source_origin != "EXTERNAL":
                raise BuilderFailureError(
                    f"Manual groups sidecar '{path}' for '{DURIAN_LOCAL_SOURCE_ID}' must declare source_origin='EXTERNAL', got {source_origin!r}."
                )
            if top_dataset_source in excluded_sources:
                raise BuilderFailureError(
                    f"Manual groups sidecar '{path}' cannot target excluded/OWNER_REVIEW source '{top_dataset_source}'."
                )
            if provenance_registry is not None and top_dataset_source not in provenance_registry.sources_by_id:
                raise BuilderFailureError(
                    f"Manual groups sidecar '{path}' references unknown dataset_source '{top_dataset_source}'."
                )
            if len(raw["clusters"]) == 0:
                raise BuilderFailureError(
                    f"Manual groups sidecar '{path}' must contain at least one cluster."
                )

        for idx, entry in enumerate(raw["clusters"]):
            if not isinstance(entry, dict):
                raise BuilderFailureError(
                    f"Each entry in manual groups 'clusters' must be an object ({path} index {idx})."
                )
            cid = _clean_opt_str(entry.get("manual_cluster_id"))
            reviewer = _clean_opt_str(entry.get("approved_by"))
            if not cid or not _MANUAL_CLUSTER_ID_RE.fullmatch(cid):
                raise BuilderFailureError(
                    f"Invalid or empty manual_cluster_id {entry.get('manual_cluster_id')!r} in '{path}'."
                )
            if cid in seen_cluster_ids:
                raise BuilderFailureError(
                    f"Conflicting duplicate manual_cluster_id '{cid}' across sidecars ('{seen_cluster_ids[cid]}' and '{path}')."
                )
            seen_cluster_ids[cid] = path

            if not reviewer:
                raise BuilderFailureError(
                    f"Invalid manual cluster '{cid}' in '{path}': missing 'approved_by'."
                )

            cluster_class: str | None = None
            cluster_source: str | None = None
            grouping_method: str | None = None
            owner_decision_ref: str | None = None
            review_status: str | None = None
            physical_specimen_verified = False
            member_sha_map: dict[str, str | None] = {}

            if is_v2_sidecar or "members" in entry:
                cluster_class = _clean_opt_str(entry.get("class_name"))
                cluster_source = _clean_opt_str(entry.get("source_id"))
                grouping_method = _clean_opt_str(entry.get("grouping_method"))
                owner_decision_ref = _clean_opt_str(entry.get("owner_decision_ref"))
                review_status = _clean_opt_str(entry.get("review_status"))
                phys_flag = entry.get("physical_specimen_verified")
                rationale = _clean_opt_str(entry.get("group_rationale"))
                ext_specs = entry.get("external_specimen_ids")
                src_prov = entry.get("source_provenance")
                members_raw = entry.get("members")

                if not cluster_class or cluster_class not in registry_class_ids:
                    raise BuilderFailureError(
                        f"Manual cluster '{cid}' has invalid class_name {entry.get('class_name')!r}."
                    )
                if not cluster_source:
                    raise BuilderFailureError(f"Manual cluster '{cid}' requires non-empty 'source_id'.")
                if top_dataset_source is not None and cluster_source != top_dataset_source:
                    raise BuilderFailureError(
                        f"Manual cluster '{cid}' source_id '{cluster_source}' conflicts with sidecar dataset_source '{top_dataset_source}'."
                    )
                if cluster_source in excluded_sources:
                    raise BuilderFailureError(
                        f"Manual cluster '{cid}' cannot include excluded/OWNER_REVIEW source '{cluster_source}'."
                    )
                if provenance_registry is not None and cluster_source not in provenance_registry.sources_by_id:
                    raise BuilderFailureError(
                        f"Manual cluster '{cid}' references unknown source_id '{cluster_source}'."
                    )
                if grouping_method not in MANUAL_GROUP_ALLOWED_METHODS:
                    raise BuilderFailureError(
                        f"Manual cluster '{cid}' has unsupported grouping_method {grouping_method!r}."
                    )
                if not owner_decision_ref:
                    raise BuilderFailureError(
                        f"Manual cluster '{cid}' requires non-empty 'owner_decision_ref'."
                    )
                if review_status not in MANUAL_GROUP_ALLOWED_REVIEW_STATUS:
                    raise BuilderFailureError(
                        f"Manual cluster '{cid}' has invalid review_status {review_status!r}."
                    )
                if not isinstance(phys_flag, bool):
                    raise BuilderFailureError(
                        f"Manual cluster '{cid}' requires boolean 'physical_specimen_verified'."
                    )
                if grouping_method == "OWNER_CONSERVATIVE_SPLIT_ISOLATION" and phys_flag is not False:
                    raise BuilderFailureError(
                        f"Manual cluster '{cid}' with OWNER_CONSERVATIVE_SPLIT_ISOLATION must keep physical_specimen_verified=false."
                    )
                physical_specimen_verified = phys_flag
                if (
                    not isinstance(ext_specs, list)
                    or len(ext_specs) == 0
                    or not all(isinstance(s, str) and s.strip() for s in ext_specs)
                ):
                    raise BuilderFailureError(
                        f"Manual cluster '{cid}' requires non-empty 'external_specimen_ids' list."
                    )
                if not rationale:
                    raise BuilderFailureError(
                        f"Manual cluster '{cid}' requires non-empty 'group_rationale'."
                    )
                if not isinstance(src_prov, dict) or not _clean_opt_str(src_prov.get("external_manifest")):
                    raise BuilderFailureError(
                        f"Manual cluster '{cid}' requires 'source_provenance' with non-empty 'external_manifest'."
                    )
                if not isinstance(members_raw, list) or len(members_raw) == 0:
                    raise BuilderFailureError(
                        f"Manual cluster '{cid}' requires a non-empty 'members' list."
                    )

                for m_idx, mem in enumerate(members_raw):
                    if not isinstance(mem, dict):
                        raise BuilderFailureError(
                            f"Manual cluster '{cid}' member[{m_idx}] must be an object."
                        )
                    img_id = _clean_opt_str(mem.get("staging_image_id"))
                    sha_val = _clean_opt_str(mem.get("sha256"))
                    if not img_id:
                        raise BuilderFailureError(
                            f"Manual cluster '{cid}' member[{m_idx}] missing staging_image_id."
                        )
                    if not sha_val or not _SHA256_HEX_RE.fullmatch(sha_val):
                        raise BuilderFailureError(
                            f"Manual cluster '{cid}' member '{img_id}' has invalid sha256 {mem.get('sha256')!r}."
                        )
                    if img_id in member_sha_map:
                        raise BuilderFailureError(
                            f"Duplicate member '{img_id}' inside manual cluster '{cid}'."
                        )
                    if img_id in image_to_cluster:
                        raise BuilderFailureError(
                            f"Manual group conflict: image_id '{img_id}' appears in multiple clusters ('{image_to_cluster[img_id]}' and '{cid}')."
                        )
                    if sha_val in seen_member_shas:
                        prev_cid, prev_img = seen_member_shas[sha_val]
                        raise BuilderFailureError(
                            f"Duplicate member sha256 '{sha_val}' in manual cluster '{cid}' ('{img_id}') conflicts with '{prev_cid}' ('{prev_img}')."
                        )
                    member_sha_map[img_id] = sha_val
                    seen_member_shas[sha_val] = (cid, img_id)
            else:
                img_ids = entry.get("image_ids")
                if not isinstance(img_ids, list) or len(img_ids) == 0:
                    raise BuilderFailureError(
                        f"Invalid manual cluster schema (requires manual_cluster_id, approved_by, non-empty image_ids): {entry!r}"
                    )
                for raw_img_id in img_ids:
                    img_id = str(raw_img_id).strip()
                    if not img_id:
                        raise BuilderFailureError(f"Manual cluster '{cid}' contains an empty image_id.")
                    if img_id in member_sha_map:
                        raise BuilderFailureError(
                            f"Duplicate member '{img_id}' inside manual cluster '{cid}'."
                        )
                    if img_id in image_to_cluster:
                        raise BuilderFailureError(
                            f"Manual group conflict: image_id '{img_id}' appears in multiple clusters ('{image_to_cluster[img_id]}' and '{cid}')."
                        )
                    member_sha_map[img_id] = None

            cluster_classes: set[str] = set()
            for img_id, expected_sha in member_sha_map.items():
                if valid_image_ids is not None and img_id not in valid_image_ids:
                    raise BuilderFailureError(
                        f"Manual cluster '{cid}' references nonexistent image_id '{img_id}'."
                    )
                if image_sha_map is not None and expected_sha is not None:
                    actual_sha = image_sha_map.get(img_id)
                    if actual_sha != expected_sha:
                        raise BuilderFailureError(
                            f"Manual cluster '{cid}' SHA-256 mismatch for '{img_id}': sidecar={expected_sha}, staging={actual_sha}."
                        )
                if image_class_map is not None and img_id in image_class_map:
                    actual_cls = image_class_map[img_id]
                    if cluster_class is not None and actual_cls != cluster_class:
                        raise BuilderFailureError(
                            f"Manual cluster '{cid}' class mismatch for '{img_id}': sidecar={cluster_class!r}, staging={actual_cls!r}."
                        )
                    cluster_classes.add(actual_cls)
                if image_source_map is not None and img_id in image_source_map:
                    actual_src = image_source_map[img_id]
                    if actual_src in excluded_sources:
                        raise BuilderFailureError(
                            f"Manual group '{cid}' cannot include excluded/OWNER_REVIEW source '{actual_src}' ({img_id})."
                        )
                    if cluster_source is not None and actual_src != cluster_source:
                        raise BuilderFailureError(
                            f"Manual cluster '{cid}' source mismatch for '{img_id}': sidecar={cluster_source!r}, staging={actual_src!r}."
                        )
                image_to_cluster[img_id] = cid

            if len(cluster_classes) > 1:
                raise BuilderFailureError(
                    f"Manual cluster '{cid}' mixes multiple classes: {sorted(cluster_classes)}."
                )

            specs.append(
                ManualGroupSpec(
                    manual_cluster_id=cid,
                    approved_by=reviewer,
                    class_name=cluster_class,
                    source_id=cluster_source,
                    grouping_method=grouping_method,
                    owner_decision_ref=owner_decision_ref,
                    review_status=review_status,
                    physical_specimen_verified=physical_specimen_verified,
                    members=member_sha_map,
                    source_path=path,
                )
            )

    return tuple(specs), image_to_cluster


def load_manual_groups(
    manual_groups_path: Path | None,
    valid_image_ids: set[str],
    image_class_map: Mapping[str, str],
    *,
    image_source_map: Mapping[str, str] | None = None,
    image_sha_map: Mapping[str, str] | None = None,
    provenance_registry: ProvenanceRegistry | None = None,
) -> dict[str, str]:
    """Load reviewer-approved manual clusters: image_id -> manual_cluster_id."""
    if manual_groups_path is None:
        return {}
    _, image_to_cluster = load_manual_group_specs(
        (manual_groups_path,),
        valid_image_ids=valid_image_ids,
        image_class_map=image_class_map,
        image_source_map=image_source_map,
        image_sha_map=image_sha_map,
        provenance_registry=provenance_registry,
    )
    return image_to_cluster


def validate_manifest_manual_groups(
    rows: Sequence[Mapping[str, str]],
    group_specs: Sequence[ManualGroupSpec],
    *,
    active_classes: set[str] | None = None,
    context: str,
) -> None:
    """Enforce identical manual-group indivisibility & SHA integrity across preflight and loader."""
    if not group_specs:
        return

    rows_by_id: dict[str, Mapping[str, str]] = {r["staging_image_id"]: r for r in rows}
    manifest_classes: set[str] = {r["class_name"] for r in rows}

    for spec in group_specs:
        expected_ids = tuple(spec.members.keys())
        present_ids = [mid for mid in expected_ids if mid in rows_by_id]
        class_applicable = (
            spec.class_name is not None
            and (
                spec.class_name in manifest_classes
                or (active_classes is not None and spec.class_name in active_classes)
            )
        )

        if not present_ids:
            if class_applicable:
                raise BuilderFailureError(
                    f"{context}: manual group '{spec.manual_cluster_id}' (class='{spec.class_name}') is applicable to selected classes but 0/{len(expected_ids)} members appear in split manifest."
                )
            continue

        missing_ids = [mid for mid in expected_ids if mid not in rows_by_id]
        if missing_ids:
            raise BuilderFailureError(
                f"{context}: partial manual group '{spec.manual_cluster_id}' in split manifest (present={len(present_ids)}/{len(expected_ids)}, missing={missing_ids[:3]})."
            )

        observed_splits: set[str] = set()
        observed_group_ids: set[str] = set()
        for mid in expected_ids:
            row = rows_by_id[mid]
            expected_sha = spec.members[mid]
            if expected_sha is not None and row["sha256"] != expected_sha:
                raise BuilderFailureError(
                    f"{context}: manual group '{spec.manual_cluster_id}' SHA-256 mismatch for '{mid}': expected {expected_sha}, got {row['sha256']}."
                )
            if spec.class_name is not None and row["class_name"] != spec.class_name:
                raise BuilderFailureError(
                    f"{context}: manual group '{spec.manual_cluster_id}' class mismatch for '{mid}': expected {spec.class_name!r}, got {row['class_name']!r}."
                )
            if spec.source_id is not None and row["source_id"] != spec.source_id:
                raise BuilderFailureError(
                    f"{context}: manual group '{spec.manual_cluster_id}' source mismatch for '{mid}': expected {spec.source_id!r}, got {row['source_id']!r}."
                )
            row_cid = (row.get("manual_cluster_id") or "").strip()
            if row_cid != spec.manual_cluster_id:
                raise BuilderFailureError(
                    f"{context}: manual group '{spec.manual_cluster_id}' member '{mid}' has inconsistent manual_cluster_id={row_cid!r}."
                )
            gid = (row.get("split_group_id") or "").strip()
            if not gid:
                raise BuilderFailureError(
                    f"{context}: manual group '{spec.manual_cluster_id}' member '{mid}' has empty split_group_id."
                )
            observed_group_ids.add(gid)
            observed_splits.add(row["dataset_split"])

        if len(observed_group_ids) != 1:
            raise BuilderFailureError(
                f"{context}: manual group '{spec.manual_cluster_id}' fractured across multiple split_group_ids: {sorted(observed_group_ids)}."
            )
        if len(observed_splits) != 1:
            raise BuilderFailureError(
                f"{context}: manual group '{spec.manual_cluster_id}' leaked across multiple dataset splits: {sorted(observed_splits)}."
            )


def load_overrides(overrides_path: Path | None) -> dict[str, Any]:
    if overrides_path is None:
        return {}
    if not overrides_path.exists():
        raise BuilderFailureError(f"Overrides file not found: {overrides_path}")
    try:
        raw = json.loads(overrides_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise BuilderFailureError(f"Invalid JSON in overrides file '{overrides_path}': {exc}") from exc
    if not isinstance(raw, dict):
        raise BuilderFailureError("Overrides file must be a JSON object.")
    override_id = _clean_opt_str(raw.get("override_id"))
    approved_by = _clean_opt_str(raw.get("approved_by"))
    reason = _clean_opt_str(raw.get("reason"))
    if not (override_id and approved_by and reason):
        raise BuilderFailureError(
            "Overrides JSON must declare override_id, approved_by, and reason."
        )
    allow_subset = raw.get("allow_experimental_subset", False)
    if not isinstance(allow_subset, bool):
        raise BuilderFailureError("Overrides 'allow_experimental_subset' must be a boolean.")
    if allow_subset:
        allowed_raw = raw.get("allowed_classes")
        if not isinstance(allowed_raw, list) or len(allowed_raw) == 0:
            raise BuilderFailureError(
                "Overrides with allow_experimental_subset=true must declare a non-empty 'allowed_classes' list."
            )
        cleaned_allowed = [str(c).strip() for c in allowed_raw]
        if any(not c for c in cleaned_allowed):
            raise BuilderFailureError("Overrides 'allowed_classes' must not contain empty class IDs.")
        if len(cleaned_allowed) != len(set(cleaned_allowed)):
            raise BuilderFailureError("Overrides 'allowed_classes' contains duplicate class IDs.")
        registry_ids = set(fruit_registry.get_class_ids())
        invalid = [c for c in cleaned_allowed if c not in registry_ids]
        if invalid:
            raise BuilderFailureError(
                f"Overrides 'allowed_classes' contains invalid FruitRegistry class ID(s): {invalid}"
            )
        raw = dict(raw)
        raw["allowed_classes"] = cleaned_allowed
    return raw


class UnionFind:
    """Deterministic Union-Find with path compression."""

    def __init__(self, items: Iterable[str]) -> None:
        self.parent: dict[str, str] = {x: x for x in items}

    def find(self, x: str) -> str:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: str, b: str) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return
        if ra < rb:
            self.parent[rb] = ra
        else:
            self.parent[ra] = rb


def _validate_target_classes(classes: Sequence[str]) -> tuple[str, ...]:
    if not classes:
        raise BuilderFailureError("Target classes list cannot be empty.")
    registry_ids = set(fruit_registry.get_class_ids())
    seen: list[str] = []
    for cls in classes:
        if cls not in registry_ids:
            raise BuilderFailureError(f"Target class '{cls}' is not registered in FruitRegistry.")
        if cls not in seen:
            seen.append(cls)
    return tuple(seen)


def _load_and_verify_staging_rows(
    staging_manifest: Path,
    repo_root: Path,
    verify_sha256: bool,
    provenance_registry: ProvenanceRegistry | None = None,
) -> list[dict[str, Any]]:
    if not staging_manifest.exists():
        raise BuilderFailureError(f"Staging manifest not found: {staging_manifest}")

    with staging_manifest.open("r", encoding="utf-8", newline="") as fp:
        reader = csv.DictReader(fp)
        fieldnames = reader.fieldnames or []
        missing_cols = [c for c in REQUIRED_STAGING_COLUMNS if c not in fieldnames]
        if missing_cols:
            raise BuilderFailureError(f"Staging manifest missing required columns: {missing_cols}")
        raw_rows = list(reader)

    if not raw_rows:
        raise BuilderFailureError("Staging manifest contains zero rows.")

    registry_ids = set(fruit_registry.get_class_ids())
    seen_image_ids: set[str] = set()
    seen_staging_paths: set[str] = set()
    seen_sha256: dict[str, tuple[str, str]] = {}
    records: list[dict[str, Any]] = []

    for idx, row in enumerate(raw_rows):
        img_id = _clean_opt_str(row.get("image_id"))
        cls_name = _clean_opt_str(row.get("class_name"))
        source_name = _clean_opt_str(row.get("source_name"))
        staging_path_rel = _clean_opt_str(row.get("staging_path"))
        sha = _clean_opt_str(row.get("sha256"))
        tax_status = _clean_opt_str(row.get("taxonomy_status"))
        qual_status = _clean_opt_str(row.get("quality_status"))

        if not all([img_id, cls_name, source_name, staging_path_rel, sha, tax_status, qual_status]):
            raise BuilderFailureError(f"Row {idx} missing mandatory staging metadata.")
        assert img_id and cls_name and source_name and staging_path_rel and sha and tax_status and qual_status

        if img_id in seen_image_ids:
            raise BuilderFailureError(f"Duplicate staging image_id: {img_id}")
        seen_image_ids.add(img_id)

        if staging_path_rel in seen_staging_paths:
            raise BuilderFailureError(f"Duplicate staging_path: {staging_path_rel}")
        seen_staging_paths.add(staging_path_rel)

        if cls_name not in registry_ids:
            raise BuilderFailureError(f"Invalid class_name '{cls_name}' not in FruitRegistry at row {img_id}")

        if tax_status not in ALLOWED_TAXONOMY_STATUS:
            raise BuilderFailureError(f"Invalid taxonomy_status '{tax_status}' for {img_id}")
        if qual_status not in ALLOWED_QUALITY_STATUS:
            raise BuilderFailureError(f"Invalid quality_status '{qual_status}' for {img_id}")

        if provenance_registry is not None:
            validate_source_id_against_registry(
                source_name,
                provenance_registry,
                context="Staging manifest",
                record_id=img_id,
            )

        try:
            width = int(row["width"])
            height = int(row["height"])
        except Exception as exc:
            raise BuilderFailureError(f"Invalid width/height for {img_id}") from exc
        if width <= 0 or height <= 0:
            raise BuilderFailureError(f"Non-positive dimensions ({width}x{height}) for {img_id}")

        abs_img = resolve_staging_image_path(repo_root, staging_path_rel)
        if not abs_img.exists() or not abs_img.is_file():
            raise BuilderFailureError(f"Missing staging image file: {staging_path_rel}")

        if not _SHA256_HEX_RE.fullmatch(sha):
            raise BuilderFailureError(f"Invalid SHA-256 hex digest for {img_id}: {sha!r}")

        if sha in seen_sha256:
            prev_cls, prev_id = seen_sha256[sha]
            if prev_cls != cls_name:
                raise BuilderFailureError(
                    f"Cross-class duplicate SHA-256 conflict ({sha}): '{img_id}' ({cls_name}) collides with '{prev_id}' ({prev_cls})."
                )
            raise BuilderFailureError(
                f"Duplicate SHA-256 content in staging manifest without prior deduplication ({sha}): '{img_id}' collides with '{prev_id}' (class='{cls_name}')."
            )
        seen_sha256[sha] = (cls_name, img_id)

        if verify_sha256:
            actual_sha = sha256_file(abs_img)
            if actual_sha != sha:
                raise BuilderFailureError(
                    f"SHA-256 mismatch for {staging_path_rel}: expected {sha}, got {actual_sha}"
                )

        # Preserve rights metadata conservatively; NEVER infer legal clearance from V2 eligibility
        rights_clearance = _clean_opt_str(row.get("rights_clearance_status")) or "UNKNOWN"
        if rights_clearance not in VALID_RIGHTS_CLEARANCE:
            raise BuilderFailureError(f"Invalid rights_clearance_status '{rights_clearance}' for {img_id}")
        license_declared = _clean_opt_str(row.get("license_declared")) or "UNKNOWN"
        uploader_rights = _clean_opt_str(row.get("uploader_rights_status")) or "UNVERIFIED"

        eligible = (tax_status == "accepted") and (qual_status == "accepted")

        records.append(
            {
                "staging_image_id": img_id,
                "content_id": f"img_{sha}",
                "class_name": cls_name,
                "taxonomy_status": tax_status,
                "quality_status": qual_status,
                "eligibility_verdict": "ELIGIBLE" if eligible else "INELIGIBLE",
                "source_id": source_name,
                "source_image_id": _clean_opt_str(row.get("source_filename")),
                "source_path": row["source_path"],
                "staging_path": staging_path_rel,
                "sha256": sha,
                "width": width,
                "height": height,
                "image_mode": row["image_mode"],
                "specimen_id": _clean_opt_str(row.get("specimen_id")),
                "capture_session_id": _clean_opt_str(row.get("capture_session_id")),
                "duplicate_group_id": _clean_opt_str(row.get("duplicate_group_id")),
                "rights_clearance_status": rights_clearance,
                "license_declared": license_declared,
                "uploader_rights_status": uploader_rights,
                "reason": row["reason"],
            }
        )

    return records


def _build_coupled_lookup(
    source_policy: SourcePolicy,
) -> tuple[dict[str, tuple[str, ...]], frozenset[str]]:
    """Map each coupled source to its canonical coupled group and identify TRAIN_ONLY-coupled sources."""
    src_to_group: dict[str, tuple[str, ...]] = {}
    coupled_train_locked: set[str] = set()
    hard_or_approved = source_policy.train_only_locked_sources | source_policy.owner_approved_train_only_sources
    for cgroup in source_policy.coupled_sources:
        cg_set = set(cgroup)
        cg_locked = bool(cg_set & hard_or_approved)
        for src in cgroup:
            src_to_group[src] = cgroup
            if cg_locked:
                coupled_train_locked.add(src)
    return src_to_group, frozenset(coupled_train_locked)


def _excluded_lock_policy_for_source(
    source_id: str, provenance_registry: ProvenanceRegistry | None
) -> tuple[str, str]:
    if provenance_registry is not None and source_id in provenance_registry.sources_by_id:
        ent = provenance_registry.sources_by_id[source_id]
        if ent.owner_decision == "EXCLUDE" or ent.source_lock_policy == "OWNER_EXCLUDED":
            return "EXCLUDE", "OWNER_EXCLUDED"
        return "OWNER_REVIEW", "OWNER_REVIEW_EXCLUDED"
    if source_id == DENSU341_SOURCE_ID:
        return "EXCLUDE", "OWNER_EXCLUDED"
    return "OWNER_REVIEW", "OWNER_REVIEW_EXCLUDED"


def _resolve_groups_and_policies(
    records: list[dict[str, Any]],
    source_policy: SourcePolicy,
    manual_clusters: Mapping[str, str],
    provenance_registry: ProvenanceRegistry | None = None,
) -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]], list[str], dict[str, dict[str, Any]]]:
    """Resolve Union-Find verified relationships and classify every record into policy state."""
    excluded_sources = source_policy.excluded_sources
    excluded_stats: dict[str, dict[str, Any]] = {}

    for rec in records:
        mc_id = manual_clusters.get(rec["staging_image_id"])
        rec["manual_cluster_id"] = mc_id
        src_id = rec["source_id"]
        if mc_id and src_id in excluded_sources:
            raise BuilderFailureError(
                f"Manual group '{mc_id}' cannot include excluded/OWNER_REVIEW source '{src_id}' ({rec['staging_image_id']})."
            )
        if src_id in excluded_sources:
            decision_label, lock_label = _excluded_lock_policy_for_source(src_id, provenance_registry)
            bucket = excluded_stats.setdefault(
                src_id,
                {
                    "owner_decision": decision_label,
                    "source_lock_policy": lock_label,
                    "total_staging_rows": 0,
                    "eligible_staging_rows_excluded": 0,
                    "ineligible_staging_rows_excluded": 0,
                    "per_class_excluded": Counter(),
                },
            )
            bucket["total_staging_rows"] += 1
            if rec["eligibility_verdict"] == "ELIGIBLE":
                bucket["eligible_staging_rows_excluded"] += 1
            else:
                bucket["ineligible_staging_rows_excluded"] += 1
            bucket["per_class_excluded"][rec["class_name"]] += 1

    excluded_summary: dict[str, dict[str, Any]] = {
        sid: {
            "owner_decision": info["owner_decision"],
            "source_lock_policy": info["source_lock_policy"],
            "total_staging_rows": info["total_staging_rows"],
            "eligible_staging_rows_excluded": info["eligible_staging_rows_excluded"],
            "ineligible_staging_rows_excluded": info["ineligible_staging_rows_excluded"],
            "per_class_excluded": dict(sorted(info["per_class_excluded"].items())),
        }
        for sid, info in sorted(excluded_stats.items())
    }

    eligible_records = [
        r
        for r in records
        if r["eligibility_verdict"] == "ELIGIBLE" and r["source_id"] not in excluded_sources
    ]
    uf = UnionFind(r["staging_image_id"] for r in eligible_records)

    # Index verified linking tokens ONLY (source-scoped specimen_id, duplicate_group_id, manual_cluster_id).
    # Intentionally NEVER join on capture_session_id or bare source_id.
    token_buckets: dict[tuple[str, ...], list[str]] = defaultdict(list)
    for r in eligible_records:
        sid = r["staging_image_id"]
        if r["specimen_id"]:
            token_buckets[("spec", r["source_id"], r["specimen_id"])].append(sid)
        if r["duplicate_group_id"]:
            token_buckets[("dup", r["duplicate_group_id"])].append(sid)
        if r["manual_cluster_id"]:
            token_buckets[("man", r["manual_cluster_id"])].append(sid)

    for _, members in token_buckets.items():
        head = members[0]
        for other in members[1:]:
            uf.union(head, other)

    comp_members: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in eligible_records:
        comp_members[uf.find(r["staging_image_id"])].append(r)

    src_to_coupled, coupled_train_locked = _build_coupled_lookup(source_policy)

    block_reasons: list[str] = []
    components_meta: dict[str, dict[str, Any]] = {}

    for _, members in sorted(comp_members.items()):
        classes = {m["class_name"] for m in members}
        if len(classes) > 1:
            raise BuilderFailureError(
                f"Conflicting classes inside verified connected component {[m['staging_image_id'] for m in members]}: {sorted(classes)}"
            )
        cls_name = next(iter(classes))

        spec_tokens = sorted({f"spec:{m['source_id']}:{m['specimen_id']}" for m in members if m["specimen_id"]})
        dup_tokens = sorted({f"dup:{m['duplicate_group_id']}" for m in members if m["duplicate_group_id"]})
        man_tokens = sorted({f"man:{m['manual_cluster_id']}" for m in members if m["manual_cluster_id"]})
        verified_tokens = spec_tokens + dup_tokens + man_tokens

        srcs = {m["source_id"] for m in members}
        expanded_srcs = set(srcs)
        coupled_groups_touched: set[tuple[str, ...]] = set()
        for src_item in srcs:
            cg = src_to_coupled.get(src_item)
            if cg is not None:
                expanded_srcs.update(cg)
                coupled_groups_touched.add(cg)

        touches_locked = bool(srcs & source_policy.train_only_locked_sources)
        touches_approved_unknown = bool(srcs & source_policy.owner_approved_train_only_sources)
        touches_coupled_train_locked = bool(srcs & coupled_train_locked)

        # Check source-held-out policy across both direct sources and coupled groups (4I Fix 2)
        held_out_rule = source_policy.source_held_out_rules.get(cls_name)
        assigned_forced_split: str | None = None
        if held_out_rule is not None:
            if not held_out_rule.get("verified_independent", False):
                block_reasons.append(
                    f"Class '{cls_name}' has source_held_out_rules without verified_independent=true."
                )
            t_srcs = set(map(str, held_out_rule.get("train_sources", [])))
            v_srcs = set(map(str, held_out_rule.get("val_sources", [])))
            te_srcs = set(map(str, held_out_rule.get("test_sources", [])))
            member_splits = set()
            for s in expanded_srcs:
                if s in t_srcs:
                    member_splits.add("TRAIN")
                if s in v_srcs:
                    member_splits.add("VAL")
                if s in te_srcs:
                    member_splits.add("TEST")
            if len(member_splits) > 1:
                raise BuilderFailureError(
                    f"Source-held-out conflict inside component/coupled group {[m['staging_image_id'] for m in members]} spans {sorted(member_splits)}"
                )
            if member_splits:
                assigned_forced_split = next(iter(member_splits))
                if (
                    touches_locked or touches_approved_unknown or touches_coupled_train_locked
                ) and assigned_forced_split in {"VAL", "TEST"}:
                    raise BuilderFailureError(
                        f"TRAIN_ONLY locked or owner-approved GROUP_UNKNOWN (direct or coupled) inside component cannot be forced into {assigned_forced_split}."
                    )

        if verified_tokens:
            digest = sha256_bytes("|".join(verified_tokens).encode("utf-8"))[:16]
            split_group_id: str | None = f"grp_{digest}"
            if spec_tokens or dup_tokens:
                group_status = "GROUP_VERIFIED"
                confidence = "VERIFIED_SPECIMEN" if spec_tokens else "VERIFIED_DUPLICATE"
            else:
                group_status = "MANUAL_GROUPED"
                confidence = "MANUAL_REVIEWED"

            if touches_locked or touches_coupled_train_locked:
                lock_policy = "TRAIN_ONLY"
                allowed_splits = ("TRAIN",)
            elif touches_approved_unknown:
                lock_policy = "OWNER_APPROVED_TRAIN_ONLY"
                allowed_splits = ("TRAIN",)
            elif assigned_forced_split is not None:
                lock_policy = "SOURCE_HELD_OUT"
                allowed_splits = (assigned_forced_split,)
            else:
                lock_policy = "NONE"
                allowed_splits = ALLOWED_V3_SPLITS

            forced_split_val = (
                "TRAIN"
                if (touches_locked or touches_approved_unknown or touches_coupled_train_locked)
                else assigned_forced_split
            )
            components_meta[split_group_id] = {
                "split_group_id": split_group_id,
                "split_unit_id": split_group_id,
                "coupled_groups": sorted(coupled_groups_touched),
                "class_name": cls_name,
                "group_policy_status": group_status,
                "allowed_splits": allowed_splits,
                "forced_split": forced_split_val,
                "members": members,
            }
            for m in members:
                m["split_group_id"] = split_group_id
                m["split_group_confidence"] = confidence
                m["group_policy_status"] = group_status
                m["source_lock_policy"] = lock_policy
                m["allowed_splits"] = ",".join(allowed_splits)
        elif touches_locked:
            # Source-locked without individual specimen tokens (e.g., Fruits-360)
            src_only = next(iter(sorted(srcs)))
            split_group_id = f"src_lock:{src_only}:{cls_name}"
            if assigned_forced_split in {"VAL", "TEST"}:
                raise BuilderFailureError(f"Locked source '{src_only}' cannot enter {assigned_forced_split}.")
            if split_group_id not in components_meta:
                components_meta[split_group_id] = {
                    "split_group_id": split_group_id,
                    "split_unit_id": split_group_id,
                    "coupled_groups": [],
                    "class_name": cls_name,
                    "group_policy_status": "SOURCE_LOCKED",
                    "allowed_splits": ("TRAIN",),
                    "forced_split": "TRAIN",
                    "members": [],
                }
            for m in members:
                m["split_group_id"] = split_group_id
                m["split_group_confidence"] = "SOURCE_LOCKED"
                m["group_policy_status"] = "SOURCE_LOCKED"
                m["source_lock_policy"] = "TRAIN_ONLY"
                m["allowed_splits"] = "TRAIN"
                components_meta[split_group_id]["members"].append(m)
        else:
            # GROUP_UNKNOWN: MUST stay split_group_id=None and NEVER auto-promoted to TRAIN or VAL/TEST
            for m in members:
                src_id = m["source_id"]
                m["split_group_id"] = None
                m["split_group_confidence"] = "UNKNOWN"
                m["group_policy_status"] = "GROUP_UNKNOWN"
                if src_id in source_policy.owner_approved_train_only_sources:
                    m["source_lock_policy"] = "OWNER_APPROVED_TRAIN_ONLY"
                    m["allowed_splits"] = "TRAIN"
                else:
                    if assigned_forced_split in {"VAL", "TEST"}:
                        raise BuilderFailureError(
                            f"Unapproved GROUP_UNKNOWN record '{m['staging_image_id']}' (source='{src_id}') cannot be pushed into {assigned_forced_split} via coupled_sources or source_held_out_rules."
                        )
                    m["source_lock_policy"] = "UNAPPROVED_UNKNOWN"
                    m["allowed_splits"] = ""
                    block_reasons.append(
                        f"GROUP_UNKNOWN record '{m['staging_image_id']}' (class='{cls_name}', source='{src_id}') lacks verified grouping and is not in owner_approved_train_only_sources."
                    )

    # Link unforced verified components sharing unpinned/unlocked coupled_sources into atomic split_unit_ids
    unforced_by_cls: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for cmeta in components_meta.values():
        if cmeta["forced_split"] is None and cmeta["coupled_groups"]:
            unforced_by_cls[cmeta["class_name"]].append(cmeta)

    for cls_name, cmetas in unforced_by_cls.items():
        node_ids: list[str] = []
        for cm in cmetas:
            node_ids.append(f"g:{cm['split_group_id']}")
            for cg in cm["coupled_groups"]:
                node_ids.append(f"c:{'|'.join(cg)}")
        unit_uf = UnionFind(sorted(set(node_ids)))
        for cm in cmetas:
            gnode = f"g:{cm['split_group_id']}"
            for cg in cm["coupled_groups"]:
                unit_uf.union(gnode, f"c:{'|'.join(cg)}")
        for cm in cmetas:
            root = unit_uf.find(f"g:{cm['split_group_id']}")
            cm["split_unit_id"] = f"coupled_unit:{cls_name}:{sha256_bytes(root.encode('utf-8'))[:12]}"

    for r in records:
        if r["source_id"] in excluded_sources:
            _, lock_label = _excluded_lock_policy_for_source(r["source_id"], provenance_registry)
            r["split_group_id"] = None
            r["split_group_confidence"] = "EXCLUDED_SOURCE_POLICY"
            r["group_policy_status"] = (
                "EXCLUDED_SOURCE_POLICY" if r["eligibility_verdict"] == "ELIGIBLE" else "INELIGIBLE"
            )
            r["source_lock_policy"] = lock_label
            r["allowed_splits"] = ""
        elif r["eligibility_verdict"] != "ELIGIBLE":
            r["split_group_id"] = None
            r["split_group_confidence"] = "INELIGIBLE"
            r["group_policy_status"] = "INELIGIBLE"
            r["source_lock_policy"] = "EXCLUDED"
            r["allowed_splits"] = ""

    return components_meta, eligible_records, sorted(set(block_reasons)), excluded_summary


def _resolve_allowed_classes(target_classes: Sequence[str], overrides: Mapping[str, Any]) -> set[str]:
    allow_subset = bool(overrides.get("allow_experimental_subset", False))
    if not allow_subset:
        return set(target_classes)
    allowed_raw = overrides.get("allowed_classes")
    if not isinstance(allowed_raw, list) or len(allowed_raw) == 0:
        raise BuilderFailureError(
            "Overrides with allow_experimental_subset=true must declare a non-empty 'allowed_classes' list."
        )
    allowed_set = {str(c).strip() for c in allowed_raw if str(c).strip()}
    outside = sorted(allowed_set - set(target_classes))
    if outside:
        raise BuilderFailureError(
            f"Overrides 'allowed_classes' contains classes outside target --classes: {outside}"
        )
    return allowed_set


def _evaluate_readiness(
    records: list[dict[str, Any]],
    components_meta: Mapping[str, Mapping[str, Any]],
    target_classes: Sequence[str],
    overrides: Mapping[str, Any],
    base_block_reasons: Sequence[str],
    allowed_classes: set[str] | None = None,
) -> tuple[dict[str, dict[str, int]], list[str]]:
    per_class: dict[str, dict[str, int]] = {}
    elig_by_cls: dict[str, list[dict[str, Any]]] = {}
    reasons = list(base_block_reasons)
    active_classes = (
        set(allowed_classes)
        if allowed_classes is not None
        else _resolve_allowed_classes(target_classes, overrides)
    )

    for cls in target_classes:
        cls_recs = [r for r in records if r["class_name"] == cls]
        elig = [
            r
            for r in cls_recs
            if r["eligibility_verdict"] == "ELIGIBLE"
            and r["group_policy_status"] != "EXCLUDED_SOURCE_POLICY"
        ]
        inelig_dual = sum(1 for r in cls_recs if r["eligibility_verdict"] != "ELIGIBLE")
        excluded_policy_elig = sum(
            1
            for r in cls_recs
            if r["eligibility_verdict"] == "ELIGIBLE"
            and r["group_policy_status"] == "EXCLUDED_SOURCE_POLICY"
        )
        elig_by_cls[cls] = elig
        counts = Counter(r["group_policy_status"] for r in elig)
        eval_capable = sum(
            1 for r in elig if ("VAL" in r["allowed_splits"].split(",") or "TEST" in r["allowed_splits"].split(","))
        )
        per_class[cls] = {
            "total_staging": len(cls_recs),
            "eligible": len(elig),
            "ineligible": inelig_dual,
            "excluded_by_source_policy": excluded_policy_elig,
            "GROUP_VERIFIED": counts.get("GROUP_VERIFIED", 0),
            "MANUAL_GROUPED": counts.get("MANUAL_GROUPED", 0),
            "SOURCE_LOCKED": counts.get("SOURCE_LOCKED", 0),
            "GROUP_UNKNOWN": counts.get("GROUP_UNKNOWN", 0),
            "eval_capable_eligible": eval_capable,
        }
        if cls not in active_classes:
            continue
        if len(elig) == 0:
            reasons.append(f"Class '{cls}' has 0 ELIGIBLE images after dual gate.")
        elif eval_capable == 0:
            reasons.append(
                f"Class '{cls}' has 0 VAL/TEST-eligible images (all eligible samples are TRAIN_ONLY locked or GROUP_UNKNOWN)."
            )

    # Ensure independent split-isolation capacity across TRAIN, VAL, and TEST (F4F-003 / 4I Fix 2)
    for cls in target_classes:
        if cls not in active_classes or per_class[cls]["eval_capable_eligible"] == 0:
            continue
        elig_cls = elig_by_cls[cls]
        approved_unknown_cnt = sum(
            1
            for r in elig_cls
            if r["group_policy_status"] == "GROUP_UNKNOWN"
            and r["source_lock_policy"] == "OWNER_APPROVED_TRAIN_ONLY"
        )
        forced_train_grouped_cnt = sum(
            len(cmeta["members"])
            for cmeta in components_meta.values()
            if cmeta["class_name"] == cls
            and cmeta["forced_split"] == "TRAIN"
            and cmeta["group_policy_status"] != "SOURCE_LOCKED"
        )
        forced_val_cnt = sum(
            len(cmeta["members"])
            for cmeta in components_meta.values()
            if cmeta["class_name"] == cls and cmeta["forced_split"] == "VAL"
        )
        forced_test_cnt = sum(
            len(cmeta["members"])
            for cmeta in components_meta.values()
            if cmeta["class_name"] == cls and cmeta["forced_split"] == "TEST"
        )
        train_capable_cnt = per_class[cls]["SOURCE_LOCKED"] + approved_unknown_cnt + forced_train_grouped_cnt

        unforced_units = {
            cmeta.get("split_unit_id", gid)
            for gid, cmeta in components_meta.items()
            if cmeta["class_name"] == cls and cmeta["forced_split"] is None
        }
        val_capable_units = {
            cmeta.get("split_unit_id", gid)
            for gid, cmeta in components_meta.items()
            if cmeta["class_name"] == cls and "VAL" in cmeta["allowed_splits"]
        }
        test_capable_units = {
            cmeta.get("split_unit_id", gid)
            for gid, cmeta in components_meta.items()
            if cmeta["class_name"] == cls and "TEST" in cmeta["allowed_splits"]
        }

        if len(val_capable_units) == 0:
            reasons.append(f"Class '{cls}' has 0 VAL-capable groups after applying source policy.")
            continue
        if len(test_capable_units) == 0:
            reasons.append(f"Class '{cls}' has 0 TEST-capable groups after applying source policy.")
            continue

        needed_empty_splits = int(train_capable_cnt == 0) + int(forced_val_cnt == 0) + int(forced_test_cnt == 0)
        if len(unforced_units) < needed_empty_splits:
            if forced_val_cnt == 0 and forced_test_cnt == 0 and train_capable_cnt > 0:
                reasons.append(
                    f"Class '{cls}' has fewer than 2 independent eval-capable groups ({len(unforced_units)}), cannot isolate VAL and TEST without leakage."
                )
            else:
                reasons.append(
                    f"Class '{cls}' lacks independent groups to isolate TRAIN, VAL, and TEST (needs {needed_empty_splits} unforced groups, found {len(unforced_units)})."
                )

    return per_class, reasons


def run_validate(
    repo_root: Path,
    staging_manifest: Path,
    source_policy_path: Path | None = None,
    manual_groups_path: Path | None = None,
    overrides_path: Path | None = None,
    provenance_registry_path: Path | None = None,
    classes: Sequence[str] = BASELINE_15_CLASSES,
    verify_sha256: bool = True,
) -> tuple[int, dict[str, Any]]:
    try:
        target_classes = _validate_target_classes(classes)
        registry = load_provenance_registry(
            resolve_provenance_registry_path(repo_root, provenance_registry_path)
        )
        policy = load_source_policy(source_policy_path, provenance_registry=registry)
        overrides = load_overrides(overrides_path)
        allowed_classes = _resolve_allowed_classes(target_classes, overrides)
        records = _load_and_verify_staging_rows(
            staging_manifest,
            repo_root,
            verify_sha256=verify_sha256,
            provenance_registry=registry,
        )
        _validate_policy_against_staging(
            policy,
            records,
            has_explicit_policy=source_policy_path is not None,
            provenance_registry=registry,
        )
        valid_ids = {r["staging_image_id"] for r in records}
        cls_map = {r["staging_image_id"]: r["class_name"] for r in records}
        src_map = {r["staging_image_id"]: r["source_id"] for r in records}
        sha_map = {r["staging_image_id"]: r["sha256"] for r in records}
        sidecar_paths = resolve_manual_groups_paths(repo_root, manual_groups_path)
        manual_specs, manual_clusters = load_manual_group_specs(
            sidecar_paths,
            valid_image_ids=valid_ids,
            image_class_map=cls_map,
            image_source_map=src_map,
            image_sha_map=sha_map,
            provenance_registry=registry,
        )
        components_meta, eligible_records, base_blocks, excluded_summary = _resolve_groups_and_policies(
            records, policy, manual_clusters, provenance_registry=registry
        )
        per_class, block_reasons = _evaluate_readiness(
            records,
            components_meta,
            target_classes,
            overrides,
            base_blocks,
            allowed_classes=allowed_classes,
        )
    except BuilderFailureError as exc:
        return EXIT_FAILED, {
            "status": STATUS_FAILED,
            "error": str(exc),
        }

    status = STATUS_BLOCKED if block_reasons else STATUS_VALIDATION_PASS
    exit_code = EXIT_BLOCKED if block_reasons else EXIT_SUCCESS
    ineligible_dual_cnt = sum(1 for r in records if r["eligibility_verdict"] != "ELIGIBLE")
    excluded_total_cnt = sum(v["total_staging_rows"] for v in excluded_summary.values())
    return exit_code, {
        "status": status,
        "staging_manifest": str(staging_manifest),
        "provenance_registry": str(registry.path),
        "manual_groups_sidecars": [str(p) for p in sidecar_paths],
        "manual_group_count": len(manual_specs),
        "total_staging_rows": len(records),
        "eligible_rows": len(eligible_records),
        "ineligible_rows": ineligible_dual_cnt,
        "excluded_source_policy_rows": excluded_total_cnt,
        "excluded_sources_summary": excluded_summary,
        "target_classes": list(target_classes),
        "allowed_classes": [c for c in target_classes if c in allowed_classes],
        "per_class_readiness": per_class,
        "block_reasons": block_reasons,
        "rights_note": "V2 eligibility is not equivalent to V3 legal rights clearance; UNKNOWN rights remain UNKNOWN.",
    }


def _assign_group_splits(
    records: list[dict[str, Any]],
    components_meta: Mapping[str, dict[str, Any]],
    target_classes: Sequence[str],
    ratios: tuple[float, float, float],
    seed: int,
    overrides: Mapping[str, Any],
    allowed_classes: set[str] | None = None,
    provenance_registry: ProvenanceRegistry | None = None,
) -> list[dict[str, Any]]:
    """Assign deterministic group-aware splits (TRAIN / VAL / TEST) to ELIGIBLE records."""
    train_ratio, val_ratio, test_ratio = ratios
    if train_ratio <= 0 or val_ratio <= 0 or test_ratio <= 0 or abs(sum(ratios) - 1.0) > 1e-6:
        raise BuilderFailureError(f"Split ratios must be positive and sum to 1.0, got {ratios}")

    active_classes = (
        set(allowed_classes)
        if allowed_classes is not None
        else _resolve_allowed_classes(target_classes, overrides)
    )
    ordered_active = tuple(c for c in target_classes if c in active_classes)
    override_id = overrides.get("override_id")
    override_by = overrides.get("approved_by")
    override_reason = overrides.get("reason")
    override_applied = bool(overrides)

    # First handle all SOURCE_LOCKED & OWNER_APPROVED_TRAIN_ONLY items -> strictly TRAIN
    by_class_unit_members: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    by_class_assigned_counts: dict[str, Counter[str]] = defaultdict(Counter)

    for rec in records:
        if (
            rec["eligibility_verdict"] != "ELIGIBLE"
            or rec["group_policy_status"] == "EXCLUDED_SOURCE_POLICY"
            or rec["source_lock_policy"] in {"OWNER_EXCLUDED", "OWNER_REVIEW_EXCLUDED"}
            or rec["class_name"] not in active_classes
        ):
            continue
        if rec["group_policy_status"] == "GROUP_UNKNOWN":
            # Only possible if OWNER_APPROVED_TRAIN_ONLY (otherwise already BLOCKED in validate)
            if rec["source_lock_policy"] != "OWNER_APPROVED_TRAIN_ONLY":
                raise BuilderBlockedError(
                    f"Cannot assign split to unapproved GROUP_UNKNOWN record {rec['staging_image_id']}"
                )
            rec["dataset_split"] = "TRAIN"
            by_class_assigned_counts[rec["class_name"]]["TRAIN"] += 1

    for gid in sorted(components_meta):
        cmeta = components_meta[gid]
        cls = cmeta["class_name"]
        if cls not in active_classes:
            continue
        forced = cmeta["forced_split"]
        if forced is not None:
            for m in cmeta["members"]:
                m["dataset_split"] = forced
                by_class_assigned_counts[cls][forced] += 1
        else:
            unit_id = str(cmeta.get("split_unit_id") or gid)
            by_class_unit_members[cls][unit_id].extend(cmeta["members"])

    rng = random.Random(seed)
    eval_denom = max(train_ratio + val_ratio + test_ratio, 1e-9)

    for cls in sorted(ordered_active):
        unit_map = by_class_unit_members.get(cls, {})
        groups = [
            {"split_group_id": uid, "members": mems}
            for uid, mems in sorted(unit_map.items())
        ]
        if not groups:
            continue
        rng.shuffle(groups)

        # Ensure empty VAL and TEST splits get seeded cleanly before balancing remaining groups
        already_train = by_class_assigned_counts[cls]["TRAIN"]
        already_val = by_class_assigned_counts[cls]["VAL"]
        already_test = by_class_assigned_counts[cls]["TEST"]
        total_eval_imgs = sum(len(g["members"]) for g in groups)
        total_cls_imgs = already_train + already_val + already_test + total_eval_imgs

        desired_val = max(1, round(total_cls_imgs * (val_ratio / eval_denom)))
        desired_test = max(1, round(total_cls_imgs * (test_ratio / eval_denom)))

        val_groups: list[dict[str, Any]] = []
        test_groups: list[dict[str, Any]] = []
        train_groups: list[dict[str, Any]] = []

        need_val_seed = already_val == 0
        need_test_seed = already_test == 0
        reserved_ids: set[str] = set()
        sorted_small = sorted(groups, key=lambda g: (len(g["members"]), g["split_group_id"]))
        for g_seed in sorted_small:
            if need_val_seed:
                val_groups.append(g_seed)
                reserved_ids.add(g_seed["split_group_id"])
                need_val_seed = False
            elif need_test_seed:
                test_groups.append(g_seed)
                reserved_ids.add(g_seed["split_group_id"])
                need_test_seed = False
            else:
                break

        val_count = already_val + sum(len(g["members"]) for g in val_groups)
        test_count = already_test + sum(len(g["members"]) for g in test_groups)
        remaining = [g for g in groups if g["split_group_id"] not in reserved_ids]

        for g in remaining:
            sz = len(g["members"])
            if val_count < desired_val:
                val_groups.append(g)
                val_count += sz
            elif test_count < desired_test:
                test_groups.append(g)
                test_count += sz
            else:
                train_groups.append(g)

        # Prefer sending extra unforced groups to TRAIN if TRAIN still has 0 items
        if by_class_assigned_counts[cls]["TRAIN"] == 0 and not train_groups:
            if len(val_groups) > 1 or (len(val_groups) == 1 and already_val > 0):
                train_groups.append(val_groups.pop())
            elif len(test_groups) > 1 or (len(test_groups) == 1 and already_test > 0):
                train_groups.append(test_groups.pop())

        for split_name, grp_list in (("TRAIN", train_groups), ("VAL", val_groups), ("TEST", test_groups)):
            for g in grp_list:
                for m in g["members"]:
                    m["dataset_split"] = split_name
                    by_class_assigned_counts[cls][split_name] += 1

    # Assemble final eligible rows in target classes and run post-split invariants
    built_rows: list[dict[str, Any]] = []
    seen_group_splits: dict[str, str] = {}

    for rec in sorted(records, key=lambda r: (r["class_name"], r["staging_image_id"])):
        if (
            rec["eligibility_verdict"] != "ELIGIBLE"
            or rec["group_policy_status"] == "EXCLUDED_SOURCE_POLICY"
            or rec["source_lock_policy"] in {"OWNER_EXCLUDED", "OWNER_REVIEW_EXCLUDED"}
            or rec["class_name"] not in active_classes
        ):
            continue
        split_val = rec.get("dataset_split")
        if split_val not in ALLOWED_V3_SPLITS:
            raise BuilderFailureError(f"Unassigned split for eligible record {rec['staging_image_id']}")
        if rec["group_policy_status"] == "GROUP_UNKNOWN" and split_val in {"VAL", "TEST"}:
            raise BuilderFailureError(
                f"Invariant violation: GROUP_UNKNOWN '{rec['staging_image_id']}' assigned to {split_val}."
            )
        if rec["source_id"] == FRUITS_360_SOURCE_ID and split_val in {"VAL", "TEST"}:
            raise BuilderFailureError(
                f"Invariant violation: Fruits-360 record '{rec['staging_image_id']}' assigned to {split_val}."
            )
        gid = rec["split_group_id"]
        if gid:
            if gid in seen_group_splits and seen_group_splits[gid] != split_val:
                raise BuilderFailureError(
                    f"Group leakage invariant violated for split_group_id={gid}: {seen_group_splits[gid]} vs {split_val}"
                )
            seen_group_splits[gid] = split_val

        out_row = {
            "staging_image_id": rec["staging_image_id"],
            "content_id": rec["content_id"],
            "class_name": rec["class_name"],
            "taxonomy_status": rec["taxonomy_status"],
            "quality_status": rec["quality_status"],
            "eligibility_verdict": rec["eligibility_verdict"],
            "source_id": rec["source_id"],
            "source_image_id": rec["source_image_id"] or "",
            "source_path": rec["source_path"],
            "staging_path": rec["staging_path"],
            "sha256": rec["sha256"],
            "width": rec["width"],
            "height": rec["height"],
            "image_mode": rec["image_mode"],
            "specimen_id": rec["specimen_id"] or "",
            "capture_session_id": rec["capture_session_id"] or "",
            "duplicate_group_id": rec["duplicate_group_id"] or "",
            "manual_cluster_id": rec["manual_cluster_id"] or "",
            "split_group_id": gid or "",
            "split_group_confidence": rec["split_group_confidence"],
            "group_policy_status": rec["group_policy_status"],
            "dataset_split": split_val,
            "split_seed": seed,
            "source_lock_policy": rec["source_lock_policy"],
            "allowed_splits": rec["allowed_splits"],
            "rights_clearance_status": rec["rights_clearance_status"],
            "license_declared": rec["license_declared"],
            "uploader_rights_status": rec["uploader_rights_status"],
            "override_applied": "true" if override_applied else "false",
            "override_id": override_id or "",
            "override_approved_by": override_by or "",
            "override_reason": override_reason or "",
            "reason": rec["reason"],
        }
        if provenance_registry is not None:
            validate_manifest_row_policy(
                out_row, provenance_registry, context="Builder split output"
            )
        built_rows.append(out_row)

    # Confirm no allowed target class ended with an empty split, and build is non-empty (F4F-004 / 4I Fix 1)
    for cls in ordered_active:
        for sp in ALLOWED_V3_SPLITS:
            if by_class_assigned_counts[cls][sp] == 0:
                raise BuilderBlockedError(
                    f"Class '{cls}' ended with 0 assigned samples in split '{sp}'."
                )

    if not built_rows:
        raise BuilderFailureError("Build produced 0 assigned rows.")

    return built_rows


def atomic_write_manifest_pair(
    built_rows: list[dict[str, Any]],
    summary_payload: dict[str, Any],
    output_manifest: Path,
    output_summary: Path,
    overwrite: bool = False,
    replace_fn: Callable[[Path | str, Path | str], None] = os.replace,
) -> dict[str, Any]:
    """Write CSV and JSON to per-target-parent temp dirs, re-read verify, and commit with clean rollback."""
    if not built_rows:
        raise BuilderFailureError("Refusing to write an empty split manifest.")
    if output_manifest.resolve() == output_summary.resolve():
        raise BuilderFailureError("output_manifest and output_summary must be distinct paths.")
    if not overwrite and (output_manifest.exists() or output_summary.exists()):
        existing = [str(p) for p in (output_manifest, output_summary) if p.exists()]
        raise BuilderFailureError(
            f"Refusing to overwrite existing output(s) without --overwrite: {existing}"
        )

    output_manifest.parent.mkdir(parents=True, exist_ok=True)
    output_summary.parent.mkdir(parents=True, exist_ok=True)

    same_parent = output_manifest.parent.resolve() == output_summary.parent.resolve()
    tmp_dir_csv = Path(tempfile.mkdtemp(dir=str(output_manifest.parent), prefix=".tmp_v2_csv_"))
    tmp_dir_json = (
        tmp_dir_csv
        if same_parent
        else Path(tempfile.mkdtemp(dir=str(output_summary.parent), prefix=".tmp_v2_json_"))
    )
    bak_manifest = output_manifest.with_name(output_manifest.name + ".bak_rollback")
    bak_summary = output_summary.with_name(output_summary.name + ".bak_rollback")

    try:
        tmp_csv = tmp_dir_csv / output_manifest.name
        tmp_json = tmp_dir_json / output_summary.name

        with tmp_csv.open("w", encoding="utf-8", newline="") as fp:
            writer = csv.DictWriter(fp, fieldnames=list(OUTPUT_MANIFEST_COLUMNS))
            writer.writeheader()
            writer.writerows(built_rows)
            fp.flush()
            os.fsync(fp.fileno())

        csv_sha = sha256_file(tmp_csv)
        summary_full = {
            **summary_payload,
            "build_status": STATUS_BUILD_PASS,
            "manifest_sha256": csv_sha,
            "output_manifest": str(output_manifest),
            "output_summary": str(output_summary),
        }

        with tmp_json.open("w", encoding="utf-8") as fp:
            json.dump(summary_full, fp, ensure_ascii=False, indent=2)
            fp.flush()
            os.fsync(fp.fileno())

        # Re-read both temporary artifacts before committing
        with tmp_csv.open("r", encoding="utf-8", newline="") as fp:
            reread_reader = csv.DictReader(fp)
            if tuple(reread_reader.fieldnames or ()) != OUTPUT_MANIFEST_COLUMNS:
                raise BuilderFailureError("Pre-commit CSV re-read header mismatch.")
            reread_rows = list(reread_reader)
        if len(reread_rows) != len(built_rows):
            raise BuilderFailureError("Pre-commit CSV row count mismatch.")

        reread_json = json.loads(tmp_json.read_text(encoding="utf-8"))
        if reread_json.get("manifest_sha256") != sha256_file(tmp_csv):
            raise BuilderFailureError("Pre-commit summary manifest_sha256 verification failed.")
        if reread_json.get("total_assigned_rows") != len(reread_rows):
            raise BuilderFailureError("Pre-commit summary row count mismatch.")

        # Backup existing targets if --overwrite is active
        had_manifest = output_manifest.exists()
        had_summary = output_summary.exists()
        if had_manifest:
            shutil.copy2(output_manifest, bak_manifest)
        if had_summary:
            shutil.copy2(output_summary, bak_summary)

        # Two-step commit with explicit rollback & full .bak_rollback cleanup (F4F-005)
        committed_first = False
        try:
            replace_fn(tmp_csv, output_manifest)
            committed_first = True
            replace_fn(tmp_json, output_summary)
        except Exception as commit_exc:
            rollback_errors: list[str] = []
            if committed_first:
                try:
                    if had_manifest and bak_manifest.exists():
                        os.replace(bak_manifest, output_manifest)
                    else:
                        if output_manifest.exists():
                            output_manifest.unlink()
                        if bak_manifest.exists():
                            bak_manifest.unlink()
                except Exception as rb_exc:
                    rollback_errors.append(f"manifest rollback error: {rb_exc}")
            elif bak_manifest.exists():
                try:
                    bak_manifest.unlink()
                except Exception as rb_exc:
                    rollback_errors.append(f"manifest backup cleanup error: {rb_exc}")

            if had_summary and bak_summary.exists():
                try:
                    os.replace(bak_summary, output_summary)
                except Exception as rb_exc:
                    rollback_errors.append(f"summary rollback error: {rb_exc}")
            elif bak_summary.exists():
                try:
                    bak_summary.unlink()
                except Exception as rb_exc:
                    rollback_errors.append(f"summary backup cleanup error: {rb_exc}")

            remaining = [
                str(p) for p in (output_manifest, output_summary, bak_manifest, bak_summary) if p.exists()
            ]
            if rollback_errors:
                raise BuilderFailureError(
                    f"Commit failed ({commit_exc}) AND rollback failed ({rollback_errors}); remaining files: {remaining}"
                ) from commit_exc
            raise BuilderFailureError(
                f"Atomic commit rolled back cleanly after failure ({commit_exc}); remaining files: {remaining}"
            ) from commit_exc

        # Cleanup backups once both replacements succeed
        if bak_manifest.exists():
            bak_manifest.unlink()
        if bak_summary.exists():
            bak_summary.unlink()

        return summary_full
    finally:
        if tmp_dir_csv.exists():
            shutil.rmtree(tmp_dir_csv, ignore_errors=True)
        if tmp_dir_json != tmp_dir_csv and tmp_dir_json.exists():
            shutil.rmtree(tmp_dir_json, ignore_errors=True)


def run_build_manifest(
    repo_root: Path,
    staging_manifest: Path,
    output_manifest: Path,
    output_summary: Path,
    source_policy_path: Path | None = None,
    manual_groups_path: Path | None = None,
    overrides_path: Path | None = None,
    provenance_registry_path: Path | None = None,
    classes: Sequence[str] = BASELINE_15_CLASSES,
    ratios: tuple[float, float, float] = (0.70, 0.15, 0.15),
    seed: int = 42,
    verify_sha256: bool = True,
    overwrite: bool = False,
) -> tuple[int, dict[str, Any]]:
    try:
        assert_safe_output_path(output_manifest, repo_root)
        assert_safe_output_path(output_summary, repo_root)
        if output_manifest.resolve() == output_summary.resolve():
            raise BuilderFailureError("output_manifest and output_summary must be distinct paths.")

        if not overwrite and (output_manifest.exists() or output_summary.exists()):
            existing = [str(p) for p in (output_manifest, output_summary) if p.exists()]
            raise BuilderFailureError(
                f"Refusing to overwrite existing output(s) without --overwrite: {existing}"
            )

        target_classes = _validate_target_classes(classes)
        registry = load_provenance_registry(
            resolve_provenance_registry_path(repo_root, provenance_registry_path)
        )
        policy = load_source_policy(source_policy_path, provenance_registry=registry)
        overrides = load_overrides(overrides_path)
        allowed_classes = _resolve_allowed_classes(target_classes, overrides)
        records = _load_and_verify_staging_rows(
            staging_manifest,
            repo_root,
            verify_sha256=verify_sha256,
            provenance_registry=registry,
        )
        _validate_policy_against_staging(
            policy,
            records,
            has_explicit_policy=source_policy_path is not None,
            provenance_registry=registry,
        )
        valid_ids = {r["staging_image_id"] for r in records}
        cls_map = {r["staging_image_id"]: r["class_name"] for r in records}
        src_map = {r["staging_image_id"]: r["source_id"] for r in records}
        sha_map = {r["staging_image_id"]: r["sha256"] for r in records}
        sidecar_paths = resolve_manual_groups_paths(repo_root, manual_groups_path)
        manual_specs, manual_clusters = load_manual_group_specs(
            sidecar_paths,
            valid_image_ids=valid_ids,
            image_class_map=cls_map,
            image_source_map=src_map,
            image_sha_map=sha_map,
            provenance_registry=registry,
        )
        components_meta, _, base_blocks, excluded_summary = _resolve_groups_and_policies(
            records, policy, manual_clusters, provenance_registry=registry
        )
        per_class_pre, block_reasons = _evaluate_readiness(
            records,
            components_meta,
            target_classes,
            overrides,
            base_blocks,
            allowed_classes=allowed_classes,
        )
        excluded_total_cnt = sum(v["total_staging_rows"] for v in excluded_summary.values())
        if block_reasons:
            return EXIT_BLOCKED, {
                "status": STATUS_BLOCKED,
                "provenance_registry": str(registry.path),
                "manual_groups_sidecars": [str(p) for p in sidecar_paths],
                "manual_group_count": len(manual_specs),
                "excluded_source_policy_rows": excluded_total_cnt,
                "excluded_sources_summary": excluded_summary,
                "block_reasons": block_reasons,
                "per_class_readiness": per_class_pre,
            }

        built_rows = _assign_group_splits(
            records,
            components_meta,
            target_classes,
            ratios=ratios,
            seed=seed,
            overrides=overrides,
            allowed_classes=allowed_classes,
            provenance_registry=registry,
        )
        validate_manifest_manual_groups(
            built_rows,
            manual_specs,
            active_classes=allowed_classes,
            context="Builder split output",
        )
        split_counts = Counter(r["dataset_split"] for r in built_rows)
        per_class_splits: dict[str, dict[str, int]] = defaultdict(lambda: {"TRAIN": 0, "VAL": 0, "TEST": 0, "total": 0})
        for r in built_rows:
            c = per_class_splits[r["class_name"]]
            c[r["dataset_split"]] += 1
            c["total"] += 1

        summary_payload = {
            "status": STATUS_BUILD_PASS,
            "staging_manifest": str(staging_manifest),
            "provenance_registry": str(registry.path),
            "manual_groups_sidecars": [str(p) for p in sidecar_paths],
            "manual_group_count": len(manual_specs),
            "seed": seed,
            "ratios": list(ratios),
            "target_classes": list(target_classes),
            "allowed_classes": [c for c in target_classes if c in allowed_classes],
            "total_assigned_rows": len(built_rows),
            "excluded_source_policy_rows": excluded_total_cnt,
            "excluded_sources_summary": excluded_summary,
            "split_counts": {sp: split_counts.get(sp, 0) for sp in ALLOWED_V3_SPLITS},
            "per_class_splits": dict(sorted(per_class_splits.items())),
            "rights_note": "V2 eligibility is not equivalent to V3 legal rights clearance; UNKNOWN rights preserved verbatim.",
        }
        committed = atomic_write_manifest_pair(
            built_rows,
            summary_payload,
            output_manifest=output_manifest,
            output_summary=output_summary,
            overwrite=overwrite,
        )
        return EXIT_SUCCESS, committed
    except BuilderBlockedError as exc:
        return EXIT_BLOCKED, {"status": STATUS_BLOCKED, "block_reasons": [str(exc)]}
    except BuilderFailureError as exc:
        return EXIT_FAILED, {"status": STATUS_FAILED, "error": str(exc)}


def run_training_preflight(
    repo_root: Path,
    split_manifest: Path,
    split_summary: Path,
    classes: Sequence[str] = BASELINE_15_CLASSES,
    min_train_per_class: int | None = None,
    min_val_per_class: int | None = None,
    min_test_per_class: int | None = None,
    output_model_dir: Path | None = None,
    overrides_path: Path | None = None,
    provenance_registry_path: Path | None = None,
    manual_groups_path: Path | None = None,
    verify_sha256: bool = True,
) -> tuple[int, dict[str, Any]]:
    """Strictly read-only verification before training."""
    try:
        if output_model_dir is not None:
            assert_safe_model_output_dir(output_model_dir, repo_root)

        if not split_manifest.exists():
            raise BuilderFailureError(f"Split manifest not found: {split_manifest}")
        if not split_summary.exists():
            raise BuilderFailureError(f"Split summary not found: {split_summary}")

        target_classes = _validate_target_classes(classes)
        registry = load_provenance_registry(
            resolve_provenance_registry_path(repo_root, provenance_registry_path)
        )
        sidecar_paths = resolve_manual_groups_paths(repo_root, manual_groups_path)
        manual_specs, _ = load_manual_group_specs(
            sidecar_paths, provenance_registry=registry
        )
        overrides = load_overrides(overrides_path)
        allowed_classes = _resolve_allowed_classes(target_classes, overrides)
        subset_override_active = bool(overrides.get("allow_experimental_subset", False))

        try:
            summary = json.loads(split_summary.read_text(encoding="utf-8"))
        except Exception as exc:
            raise BuilderFailureError(f"Invalid split summary JSON '{split_summary}': {exc}") from exc

        actual_manifest_sha = sha256_file(split_manifest)
        declared_manifest_sha = summary.get("manifest_sha256")
        if not declared_manifest_sha or declared_manifest_sha != actual_manifest_sha:
            raise BuilderFailureError(
                f"Manifest hash mismatch against summary: expected {declared_manifest_sha}, got {actual_manifest_sha}"
            )

        with split_manifest.open("r", encoding="utf-8", newline="") as fp:
            reader = csv.DictReader(fp)
            if tuple(reader.fieldnames or ()) != OUTPUT_MANIFEST_COLUMNS:
                raise BuilderFailureError("Split manifest header does not match V2 output schema.")
            rows = list(reader)

        if len(rows) != summary.get("total_assigned_rows"):
            raise BuilderFailureError(
                f"Row count mismatch: CSV={len(rows)} vs summary={summary.get('total_assigned_rows')}"
            )

        seen_ids: set[str] = set()
        seen_shas: set[str] = set()
        seen_content_ids: set[str] = set()
        seen_group_splits: dict[str, str] = {}
        per_class_splits: dict[str, dict[str, int]] = {
            c: {"TRAIN": 0, "VAL": 0, "TEST": 0} for c in target_classes
        }
        unknown_rights_count = 0

        for row in rows:
            img_id = row["staging_image_id"]
            if img_id in seen_ids:
                raise BuilderFailureError(f"Duplicate staging_image_id in split manifest: {img_id}")
            seen_ids.add(img_id)

            sha_val = row["sha256"]
            if not _SHA256_HEX_RE.fullmatch(sha_val):
                raise BuilderFailureError(f"Invalid SHA-256 hex digest in split manifest for {img_id}: {sha_val!r}")
            if row["content_id"] != f"img_{sha_val}":
                raise BuilderFailureError(f"content_id mismatch for {img_id}: {row['content_id']}")
            if sha_val in seen_shas:
                raise BuilderFailureError(f"Duplicate sha256 in split manifest for {img_id}: {sha_val}")
            seen_shas.add(sha_val)
            if row["content_id"] in seen_content_ids:
                raise BuilderFailureError(f"Duplicate content_id in split manifest for {img_id}: {row['content_id']}")
            seen_content_ids.add(row["content_id"])

            if row["eligibility_verdict"] != "ELIGIBLE" or row["taxonomy_status"] != "accepted" or row["quality_status"] != "accepted":
                raise BuilderFailureError(f"Ineligible row present in split manifest: {img_id}")

            sp = row["dataset_split"]
            if sp not in ALLOWED_V3_SPLITS:
                raise BuilderFailureError(f"Invalid uppercase DatasetSplit '{sp}' for {img_id}")

            if row["group_policy_status"] == "GROUP_UNKNOWN" and sp in {"VAL", "TEST"}:
                raise BuilderFailureError(f"GROUP_UNKNOWN not allowed in {sp}: {img_id}")
            validate_manifest_row_policy(row, registry, context="Training preflight")

            gid = _clean_opt_str(row.get("split_group_id"))
            if gid:
                if gid in seen_group_splits and seen_group_splits[gid] != sp:
                    raise BuilderFailureError(
                        f"Group leakage detected for split_group_id={gid}: {seen_group_splits[gid]} vs {sp}"
                    )
                seen_group_splits[gid] = sp
            elif sp in {"VAL", "TEST"}:
                raise BuilderFailureError(f"Empty split_group_id not allowed in {sp}: {img_id}")

            if row["rights_clearance_status"] in {"UNKNOWN", "UNVERIFIED"}:
                unknown_rights_count += 1

            abs_img = resolve_staging_image_path(repo_root, row["staging_path"])
            if not abs_img.exists() or not abs_img.is_file():
                raise BuilderFailureError(f"Missing image file referenced by split manifest: {row['staging_path']}")
            if verify_sha256 and sha256_file(abs_img) != sha_val:
                raise BuilderFailureError(f"SHA-256 mismatch at preflight for {img_id}")

            cls = row["class_name"]
            if subset_override_active and cls not in allowed_classes:
                raise BuilderFailureError(
                    f"Split manifest contains class '{cls}' outside approved allowed_classes {sorted(allowed_classes)}."
                )
            if cls in per_class_splits:
                per_class_splits[cls][sp] += 1

        validate_manifest_manual_groups(
            rows,
            manual_specs,
            active_classes=allowed_classes,
            context="Training preflight",
        )

        block_reasons: list[str] = []
        if min_train_per_class is None or min_val_per_class is None or min_test_per_class is None:
            block_reasons.append(
                "Missing explicit split threshold parameters (--min-train-per-class, --min-val-per-class, --min-test-per-class)."
            )
        else:
            if min_train_per_class < 1 or min_val_per_class < 1 or min_test_per_class < 1:
                raise BuilderFailureError("Minimum split thresholds must be >= 1.")

        if output_model_dir is None:
            block_reasons.append("Missing explicit non-V1 --output-model-dir for preflight safety check.")

        if not block_reasons:
            assert min_train_per_class is not None and min_val_per_class is not None and min_test_per_class is not None
            for cls in target_classes:
                if cls not in allowed_classes:
                    continue
                c = per_class_splits[cls]
                if c["TRAIN"] < min_train_per_class:
                    block_reasons.append(f"Class '{cls}' TRAIN count {c['TRAIN']} < min_train_per_class {min_train_per_class}.")
                if c["VAL"] < min_val_per_class:
                    block_reasons.append(f"Class '{cls}' VAL count {c['VAL']} < min_val_per_class {min_val_per_class}.")
                if c["TEST"] < min_test_per_class:
                    block_reasons.append(f"Class '{cls}' TEST count {c['TEST']} < min_test_per_class {min_test_per_class}.")

        if block_reasons:
            return EXIT_BLOCKED, {
                "status": STATUS_BLOCKED,
                "block_reasons": block_reasons,
                "per_class_splits": per_class_splits,
                "unknown_or_unverified_rights_rows": unknown_rights_count,
            }

        return EXIT_SUCCESS, {
            "status": STATUS_TRAINING_READY,
            "manifest_sha256": actual_manifest_sha,
            "provenance_registry": str(registry.path),
            "total_rows": len(rows),
            "target_classes": list(target_classes),
            "per_class_splits": per_class_splits,
            "unknown_or_unverified_rights_rows": unknown_rights_count,
            "rights_warning": "V2 technical preflight does not grant commercial legal rights clearance.",
            "output_model_dir": str(output_model_dir),
        }
    except BuilderFailureError as exc:
        return EXIT_FAILED, {"status": STATUS_FAILED, "error": str(exc)}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Golden Time AI V2 Dataset Builder")
    sub = parser.add_subparsers(dest="command", required=True)

    def add_common_inputs(p: argparse.ArgumentParser) -> None:
        p.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parent.parent)
        p.add_argument("--staging-manifest", type=Path, default=DEFAULT_STAGING_MANIFEST)
        p.add_argument("--provenance-registry", type=Path, default=None)
        p.add_argument("--source-policy", type=Path, default=None)
        p.add_argument("--manual-groups", type=Path, default=None)
        p.add_argument("--overrides", type=Path, default=None)
        p.add_argument("--classes", nargs="+", default=list(BASELINE_15_CLASSES))
        p.add_argument("--no-verify-sha256", action="store_true")

    p_val = sub.add_parser("validate", help="Read-only validation of staging manifest & split readiness.")
    add_common_inputs(p_val)

    p_build = sub.add_parser("build_manifest", help="Build atomic V2 split manifest and summary.")
    add_common_inputs(p_build)
    p_build.add_argument("--output-manifest", type=Path, default=DEFAULT_OUTPUT_MANIFEST)
    p_build.add_argument("--output-summary", type=Path, default=DEFAULT_OUTPUT_SUMMARY)
    p_build.add_argument("--ratios", nargs=3, type=float, default=[0.70, 0.15, 0.15], metavar=("TRAIN", "VAL", "TEST"))
    p_build.add_argument("--seed", type=int, default=42)
    p_build.add_argument("--overwrite", action="store_true")

    p_pre = sub.add_parser("training_preflight", help="Read-only preflight check before training.")
    p_pre.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parent.parent)
    p_pre.add_argument("--split-manifest", type=Path, default=DEFAULT_OUTPUT_MANIFEST)
    p_pre.add_argument("--split-summary", type=Path, default=DEFAULT_OUTPUT_SUMMARY)
    p_pre.add_argument("--provenance-registry", type=Path, default=None)
    p_pre.add_argument("--manual-groups", type=Path, default=None)
    p_pre.add_argument("--overrides", type=Path, default=None)
    p_pre.add_argument("--classes", nargs="+", default=list(BASELINE_15_CLASSES))
    p_pre.add_argument("--min-train-per-class", type=int, default=None)
    p_pre.add_argument("--min-val-per-class", type=int, default=None)
    p_pre.add_argument("--min-test-per-class", type=int, default=None)
    p_pre.add_argument("--output-model-dir", type=Path, default=None)
    p_pre.add_argument("--no-verify-sha256", action="store_true")

    return parser.parse_args(argv)


def _resolve_under(base: Path, p: Path | None) -> Path | None:
    if p is None:
        return None
    return p if p.is_absolute() else (base / p)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    repo_root = args.repo_root.resolve()
    verify_sha = not getattr(args, "no_verify_sha256", False)

    if args.command == "validate":
        code, payload = run_validate(
            repo_root=repo_root,
            staging_manifest=_resolve_under(repo_root, args.staging_manifest),  # type: ignore[arg-type]
            source_policy_path=_resolve_under(repo_root, args.source_policy),
            manual_groups_path=_resolve_under(repo_root, args.manual_groups),
            overrides_path=_resolve_under(repo_root, args.overrides),
            provenance_registry_path=_resolve_under(repo_root, args.provenance_registry),
            classes=args.classes,
            verify_sha256=verify_sha,
        )
    elif args.command == "build_manifest":
        code, payload = run_build_manifest(
            repo_root=repo_root,
            staging_manifest=_resolve_under(repo_root, args.staging_manifest),  # type: ignore[arg-type]
            output_manifest=_resolve_under(repo_root, args.output_manifest),  # type: ignore[arg-type]
            output_summary=_resolve_under(repo_root, args.output_summary),  # type: ignore[arg-type]
            source_policy_path=_resolve_under(repo_root, args.source_policy),
            manual_groups_path=_resolve_under(repo_root, args.manual_groups),
            overrides_path=_resolve_under(repo_root, args.overrides),
            provenance_registry_path=_resolve_under(repo_root, args.provenance_registry),
            classes=args.classes,
            ratios=tuple(args.ratios),  # type: ignore[arg-type]
            seed=args.seed,
            verify_sha256=verify_sha,
            overwrite=args.overwrite,
        )
    else:
        code, payload = run_training_preflight(
            repo_root=repo_root,
            split_manifest=_resolve_under(repo_root, args.split_manifest),  # type: ignore[arg-type]
            split_summary=_resolve_under(repo_root, args.split_summary),  # type: ignore[arg-type]
            classes=args.classes,
            min_train_per_class=args.min_train_per_class,
            min_val_per_class=args.min_val_per_class,
            min_test_per_class=args.min_test_per_class,
            output_model_dir=_resolve_under(repo_root, args.output_model_dir),
            overrides_path=_resolve_under(repo_root, args.overrides),
            provenance_registry_path=_resolve_under(repo_root, args.provenance_registry),
            manual_groups_path=_resolve_under(repo_root, args.manual_groups),
            verify_sha256=verify_sha,
        )

    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return code


if __name__ == "__main__":
    raise SystemExit(main())
