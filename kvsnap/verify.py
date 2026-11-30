"""m3 — integrity verification.

Every blob carries an xxhash64 in the manifest; :func:`verify_checkpoint`
recomputes each one and validates the manifest structure so a torn write, a
disk error, or a tampered blob is caught *before* restore injects bad bytes
into the engine. This is the air-gap operator's "can I trust this checkpoint"
answer — there is no cloud to re-fetch the model from.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Any

import xxhash

from . import config
from .storage import BlobRef, CheckpointError, Manifest, bytes_to_tensor, load_manifest

__all__ = ["VerifyResult", "VerifyError", "verify_checkpoint", "verify_blob"]


class VerifyError(CheckpointError):
    """A checkpoint failed verification (corruption or structural drift)."""


@dataclasses.dataclass
class VerifyResult:
    ok: bool
    session: str
    checked: int
    errors: list[str]

    def to_error(self) -> VerifyError:
        return VerifyError(
            f"checkpoint '{self.session}' failed verification: "
            + "; ".join(self.errors)
        )


def verify_blob(
    path: str | Path, offset: int, length: int, expected_xxhash64: str
) -> bool:
    """Recompute the xxhash64 of a blob slice and compare to ``expected``."""
    p = Path(path)
    if not p.exists():
        return False
    raw = p.read_bytes()
    return xxhash.xxh64(raw[offset : offset + length]).hexdigest() == expected_xxhash64


def _structure_errors(manifest: Manifest, dest: Path) -> list[str]:
    """Invariants a re-hash cannot see: the manifest must describe what the blobs hold.

    Editing a manifest scalar leaves every stored hash valid, so a checkpoint
    that claims more blocks or tokens than it carries would otherwise pass as
    "all hashes match" and reach ``restore`` with a geometry that is a lie.
    """
    arch = manifest.arch
    errors: list[str] = []
    if arch.num_layers < 1:
        errors.append(f"manifest declares {arch.num_layers} layers")
    if manifest.num_blocks_used < 1:
        errors.append(f"manifest declares {manifest.num_blocks_used} used blocks")
    if manifest.block_size < 1:
        errors.append(f"manifest declares a block_size of {manifest.block_size}")

    by_kind = {
        kind: [b for b in manifest.blobs if b.kind == kind]
        for kind in ("k", "v", "block_map")
    }
    for kind, expected in (("k", arch.num_layers), ("v", arch.num_layers),
                           ("block_map", 1)):
        if len(by_kind[kind]) != expected:
            errors.append(
                f"expected {expected} {kind} blob(s), found {len(by_kind[kind])}"
            )

    for ref in by_kind["k"] + by_kind["v"]:
        if len(ref.shape) != 4:
            errors.append(
                f"{ref.path}: shape {list(ref.shape)} is not a 4-D "
                f"paged-cache tensor"
            )
        elif ref.shape[0] != manifest.num_blocks_used:
            errors.append(
                f"{ref.path}: holds {ref.shape[0]} blocks but the manifest "
                f"declares {manifest.num_blocks_used} used"
            )

    capacity = manifest.num_blocks_used * max(manifest.block_size, 0)
    if manifest.seq_len < 1 or manifest.seq_len > capacity:
        errors.append(
            f"seq_len {manifest.seq_len} outside 1..{capacity} "
            f"({manifest.num_blocks_used} blocks x {manifest.block_size} tokens)"
        )

    block_maps = by_kind["block_map"]
    if len(block_maps) == 1:
        ref = block_maps[0]
        if len(ref.shape) != 1 or ref.shape[0] != manifest.num_blocks_used:
            errors.append(
                f"{ref.path}: shape {list(ref.shape)} does not match "
                f"num_blocks_used {manifest.num_blocks_used}"
            )
        elif ref.dtype != "int64":
            errors.append(f"{ref.path}: block ids must be int64, got {ref.dtype}")
        else:
            errors.extend(_block_id_errors(dest, ref, manifest))

    return errors


def _block_id_errors(dest: Path, ref: BlobRef, manifest: Manifest) -> list[str]:
    """Block ids must address the pool the manifest records.

    ``arch.num_blocks`` is the engine's allocated pool; a checkpoint naming a
    block outside it can never be injected. When the pool size is unknown
    (engines that expose no block-manager count report 0) there is nothing to
    compare against.
    """
    capacity = manifest.arch.num_blocks
    if capacity < 1:
        return []
    blob = dest / ref.path
    if not blob.exists():
        return []  # the hash loop reports the missing blob
    try:
        ids = bytes_to_tensor(
            blob.read_bytes()[ref.offset : ref.offset + ref.length],
            tuple(ref.shape),
            ref.dtype,
        )
    except CheckpointError:
        return []  # byte-size problems are reported by the hash loop
    if ids.numel() == 0:
        return []  # an empty block table is already a structural error above
    lo, hi = int(ids.min()), int(ids.max())
    if lo < 0 or hi >= capacity:
        return [
            f"{ref.path}: block ids {lo}..{hi} outside the recorded "
            f"pool of {capacity} blocks"
        ]
    return []


def verify_checkpoint(
    dest_dir: str | Path, *, session: str = ""
) -> VerifyResult:
    """Validate the manifest and every blob's xxhash64.

    Returns a :class:`VerifyResult`; ``ok`` is False if anything is off. The
    manifest is checked first (magic, format version, blob count vs arch), then
    each blob is re-hashed — the order means a structural failure reports
    without touching disk for every blob.
    """
    dest = Path(dest_dir)
    if not dest.is_dir():
        return VerifyResult(False, session, 0, [f"{dest} is not a directory"])
    if not session:
        session = dest.name

    errors: list[str] = []

    try:
        manifest = load_manifest(dest)
    except CheckpointError as exc:
        return VerifyResult(False, session, 0, [str(exc)])

    # structural checks
    if manifest.magic != config.FORMAT_MAGIC:
        errors.append(
            f"magic mismatch: expected {config.FORMAT_MAGIC}, "
            f"got {manifest.magic}"
        )
    if manifest.format_version != config.FORMAT_VERSION:
        errors.append(
            f"format version {manifest.format_version} != "
            f"{config.FORMAT_VERSION}"
        )

    arch = manifest.arch
    # every layer needs exactly one K and one V blob
    k_layers = {b.layer for b in manifest.blobs if b.kind == "k"}
    v_layers = {b.layer for b in manifest.blobs if b.kind == "v"}
    block_maps = [b for b in manifest.blobs if b.kind == "block_map"]
    if k_layers != set(range(arch.num_layers)):
        errors.append(
            f"K blobs cover layers {sorted(k_layers)}, "
            f"expected 0..{arch.num_layers - 1}"
        )
    if v_layers != set(range(arch.num_layers)):
        errors.append(
            f"V blobs cover layers {sorted(v_layers)}, "
            f"expected 0..{arch.num_layers - 1}"
        )
    if len(block_maps) != 1:
        errors.append(
            f"expected exactly 1 block_map blob, found {len(block_maps)}"
        )

    # declared geometry vs the blobs (a hash match cannot see an edited scalar)
    errors.extend(_structure_errors(manifest, dest))

    # per-blob xxhash64 recompute — this is the corruption detector
    checked = 0
    for ref in manifest.blobs:
        blob = dest / ref.path
        if not blob.exists():
            errors.append(f"missing blob: {ref.path}")
            continue
        raw = blob.read_bytes()[ref.offset : ref.offset + ref.length]
        actual = xxhash.xxh64(raw).hexdigest()
        checked += 1
        if actual != ref.xxhash64:
            errors.append(
                f"hash mismatch for {ref.path}: "
                f"manifest {ref.xxhash64} != disk {actual}"
            )
        # size sanity
        if len(raw) != ref.length:
            errors.append(
                f"size mismatch for {ref.path}: "
                f"manifest {ref.length} != disk {len(raw)}"
            )

    ok = not errors
    return VerifyResult(ok=ok, session=session, checked=checked, errors=errors)
