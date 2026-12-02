"""PyTorch Dataset loader strictly backed by V2 split manifest (never scans V1 folders)."""

from __future__ import annotations

import csv
import re
from pathlib import Path
from typing import Callable, Sequence

import torch
from PIL import Image

from app.core.registry import fruit_registry
from training.v2_dataset_builder import (
    ALLOWED_V3_SPLITS,
    BASELINE_15_CLASSES,
    FRUITS_360_SOURCE_ID,
    OUTPUT_MANIFEST_COLUMNS,
    BuilderFailureError,
    load_manual_group_specs,
    load_provenance_registry,
    resolve_manual_groups_paths,
    resolve_provenance_registry_path,
    resolve_staging_image_path,
    sha256_file,
    validate_manifest_manual_groups,
    validate_manifest_row_policy,
)

_SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}$")


def _resolve_repo_root(split_manifest: Path, repo_root: Path | None) -> Path:
    if repo_root is not None:
        return Path(repo_root).resolve()
    resolved = split_manifest.resolve()
    for parent in resolved.parents:
        if (parent / "datasets" / "fruits_v2").is_dir():
            return parent
    raise BuilderFailureError(
        f"Cannot infer repo_root containing 'datasets/fruits_v2' from split_manifest='{split_manifest}'; pass repo_root explicitly."
    )


class ManifestImageDataset(torch.utils.data.Dataset):
    """Loads eligible images for a specific uppercase DatasetSplit from v2_split_manifest.csv."""

    def __init__(
        self,
        split_manifest: Path,
        split: str,
        repo_root: Path | None = None,
        classes: Sequence[str] = BASELINE_15_CLASSES,
        transform: Callable[[Image.Image], torch.Tensor] | None = None,
        provenance_registry_path: Path | None = None,
        manual_groups_path: Path | None = None,
        verify_sha256: bool = True,
    ) -> None:
        normalized_split = split.strip().upper()
        if normalized_split not in ALLOWED_V3_SPLITS:
            raise ValueError(f"Unsupported split {split!r}; expected one of {ALLOWED_V3_SPLITS}")

        self.split = normalized_split
        self.split_manifest = Path(split_manifest)
        if not self.split_manifest.exists():
            raise FileNotFoundError(f"V2 split manifest not found: {self.split_manifest}")

        self.repo_root = _resolve_repo_root(self.split_manifest, repo_root)
        self.provenance_registry = load_provenance_registry(
            resolve_provenance_registry_path(self.repo_root, provenance_registry_path)
        )
        sidecar_paths = resolve_manual_groups_paths(self.repo_root, manual_groups_path)
        self.manual_group_specs, _ = load_manual_group_specs(
            sidecar_paths, provenance_registry=self.provenance_registry
        )
        self.transform = transform

        ordered_classes: list[str] = []
        self.class_to_idx: dict[str, int] = {}
        registry_ids = set(fruit_registry.get_class_ids())
        for cid in classes:
            if cid not in registry_ids:
                raise BuilderFailureError(f"Class '{cid}' not found in FruitRegistry.")
            if cid not in self.class_to_idx:
                self.class_to_idx[cid] = len(ordered_classes)
                ordered_classes.append(cid)
        self.classes = ordered_classes

        self.samples: list[tuple[Path, int, str]] = []
        self.metadata_rows: list[dict[str, str]] = []

        with self.split_manifest.open("r", encoding="utf-8", newline="") as fp:
            reader = csv.DictReader(fp)
            if tuple(reader.fieldnames or ()) != OUTPUT_MANIFEST_COLUMNS:
                raise BuilderFailureError("V2 split manifest schema mismatch.")
            rows = list(reader)

        seen_image_ids: set[str] = set()
        seen_shas: set[str] = set()
        seen_content_ids: set[str] = set()
        seen_group_splits: dict[str, str] = {}

        for row in rows:
            img_id = row["staging_image_id"]
            if img_id in seen_image_ids:
                raise BuilderFailureError(f"Duplicate staging_image_id in split manifest: {img_id}")
            seen_image_ids.add(img_id)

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

            if (
                row["eligibility_verdict"] != "ELIGIBLE"
                or row["taxonomy_status"] != "accepted"
                or row["quality_status"] != "accepted"
            ):
                raise BuilderFailureError(
                    f"Ineligible record detected in split manifest: {img_id}"
                )

            row_split = row["dataset_split"]
            if row_split not in ALLOWED_V3_SPLITS:
                raise BuilderFailureError(f"Invalid DatasetSplit '{row_split}' for {img_id}")
            if row["group_policy_status"] == "GROUP_UNKNOWN" and row_split in {"VAL", "TEST"}:
                raise BuilderFailureError(
                    f"GROUP_UNKNOWN not allowed in {row_split}: {img_id}"
                )
            validate_manifest_row_policy(
                row, self.provenance_registry, context="ManifestImageDataset"
            )

            gid = (row.get("split_group_id") or "").strip()
            if gid:
                if gid in seen_group_splits and seen_group_splits[gid] != row_split:
                    raise BuilderFailureError(
                        f"Group leakage detected for split_group_id={gid}: {seen_group_splits[gid]} vs {row_split}"
                    )
                seen_group_splits[gid] = row_split
            elif row_split in {"VAL", "TEST"}:
                raise BuilderFailureError(f"Empty split_group_id not allowed in {row_split}: {img_id}")

            if row_split != normalized_split:
                continue
            if row["class_name"] not in self.class_to_idx:
                continue

            img_path = resolve_staging_image_path(self.repo_root, row["staging_path"])
            if not img_path.exists() or not img_path.is_file():
                raise FileNotFoundError(f"Missing image file: {img_path}")
            if verify_sha256 and sha256_file(img_path) != sha_val:
                raise BuilderFailureError(f"SHA-256 mismatch for {img_id}")

            self.samples.append((img_path, self.class_to_idx[row["class_name"]], row["content_id"]))
            self.metadata_rows.append(row)

        validate_manifest_manual_groups(
            rows,
            self.manual_group_specs,
            active_classes=set(self.classes),
            context="ManifestImageDataset",
        )

        if not self.samples:
            raise BuilderFailureError(
                f"No eligible samples loaded for split='{normalized_split}' from {self.split_manifest}"
            )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor | Image.Image, int]:
        img_path, target, _ = self.samples[idx]
        with Image.open(img_path) as im:
            rgb = im.convert("RGB")
        if self.transform is not None:
            return self.transform(rgb), target
        return rgb, target
