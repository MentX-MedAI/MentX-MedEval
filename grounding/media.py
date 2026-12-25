"""Image encoding and SHA-256 verification for multimodal OpenAI-compatible requests."""
from __future__ import annotations

import base64
from pathlib import Path

from .io import file_sha256

MIME_BY_SUFFIX = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
}


def resolve_image_path(rel_path: str, media_dir: Path) -> Path:
    path = Path(rel_path)
    if path.is_absolute() or ".." in path.parts or not path.parts:
        raise ValueError(f"Image path must be relative: {rel_path!r}")
    return media_dir / path


def encode_image_parts(
    sample: dict,
    media_dir: Path,
    verify_sha256: bool = True,
) -> list[dict]:
    """Encode all images of a sample as base64 data URL image_url parts."""
    parts: list[dict] = []
    for image in sample["images"]:
        path = resolve_image_path(image["path"], media_dir)
        if not path.is_file():
            raise FileNotFoundError(
                f"Image not found: {path}. For external benchmarks (medsg / external_ood), "
                f"download the official images and pass --media-dir or run mentx-grounding-eval prepare --benchmark medsg --source-dir <dir>."
            )
        suffix = path.suffix.lower()
        if suffix not in MIME_BY_SUFFIX:
            raise ValueError(f"Unsupported image format {suffix!r}: {path}")
        raw = path.read_bytes()
        if verify_sha256 and image.get("sha256"):
            actual = file_sha256(path)
            if actual != image["sha256"]:
                raise ValueError(f"{image['path']}: SHA-256 mismatch (expected {image['sha256']}, got {actual})")
        mime = MIME_BY_SUFFIX[suffix]
        b64 = base64.b64encode(raw).decode("ascii")
        parts.append({"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}})
    return parts
