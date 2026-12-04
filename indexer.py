from __future__ import annotations

import csv
import hashlib
import io
import os
import pickle
import tempfile
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as functional
from huggingface_hub import hf_hub_download, snapshot_download
from huggingface_hub.errors import HfHubHTTPError
from PIL import Image, UnidentifiedImageError
from transformers import CLIPModel, CLIPProcessor
from transformers.modeling_outputs import BaseModelOutputWithPooling

MODEL_ID = "openai/clip-vit-base-patch32"


def _as_feature_tensor(
    output: torch.Tensor | BaseModelOutputWithPooling,
) -> torch.Tensor:
    if isinstance(output, torch.Tensor):
        return output
    if output.pooler_output is None:
        raise ValueError("CLIP model output is missing pooled features.")
    return output.pooler_output


@dataclass(frozen=True)
class ImageRecord:
    filename: str
    alt_text: str
    path: Path
    captions: tuple[str, ...] = ()


def archive_signature(metadata_path: Path, images_dir: Path) -> str:
    if not metadata_path.is_file():
        raise FileNotFoundError(f"Metadata CSV not found: {metadata_path}")
    if not images_dir.is_dir():
        raise FileNotFoundError(f"Image directory not found: {images_dir}")

    signature = hashlib.sha256(MODEL_ID.encode("utf-8"))
    signature.update(metadata_path.read_bytes())
    for image_path in sorted(images_dir.rglob("*")):
        if image_path.is_file():
            stat = image_path.stat()
            signature.update(image_path.relative_to(images_dir).as_posix().encode("utf-8"))
            signature.update(str(stat.st_size).encode("ascii"))
            signature.update(str(stat.st_mtime_ns).encode("ascii"))
    return signature.hexdigest()


def download_hf_archive(
    repo_id: str,
    cache_dir: Path,
    max_images: int = 200,
) -> tuple[Path, Path, int]:
    if max_images < 0:
        raise ValueError("The image limit must be non-negative, or 0 for all images.")

    cache_dir.mkdir(parents=True, exist_ok=True)
    try:
        metadata_path = Path(
            hf_hub_download(
                repo_id=repo_id,
                filename="flickr8k.csv",
                repo_type="dataset",
                cache_dir=cache_dir,
            )
        )
        with metadata_path.open("r", encoding="utf-8-sig", newline="") as metadata_file:
            reader = csv.DictReader(metadata_file)
            if not {"file_name", "split", "caption_0"}.issubset(reader.fieldnames or []):
                raise ValueError(
                    "The Hugging Face dataset CSV must contain file_name, split, "
                    "and caption_0 columns."
                )
            rows = list(reader)

        selected_rows = rows if max_images == 0 else rows[:max_images]
        if max_images > 0 and not selected_rows:
            raise ValueError("The Hugging Face dataset contains no image rows.")

        if max_images == 0:
            image_patterns = ["train/*.jpg", "dev/*.jpg", "test/*.jpg"]
        else:
            image_patterns = []
            seen_paths: set[str] = set()
            for row in selected_rows:
                filename = (row.get("file_name") or "").strip()
                split = (row.get("split") or "").strip()
                if (
                    not filename
                    or Path(filename).name != filename
                    or split not in {"train", "dev", "test"}
                ):
                    raise ValueError("The Hugging Face metadata has an invalid image path.")
                remote_path = f"{split}/{filename}"
                if remote_path not in seen_paths:
                    image_patterns.append(remote_path)
                    seen_paths.add(remote_path)

        snapshot_path = Path(
            snapshot_download(
                repo_id=repo_id,
                repo_type="dataset",
                cache_dir=cache_dir,
                allow_patterns=["flickr8k.csv", *image_patterns],
            )
        )
    except HfHubHTTPError as exc:
        raise RuntimeError(
            f"Could not download dataset {repo_id!r} from Hugging Face: {exc}"
        ) from exc

    return snapshot_path / "flickr8k.csv", snapshot_path, len(rows)


def load_archive(
    metadata_path: Path,
    images_dir: Path,
    issues: list[str] | None = None,
    max_records: int | None = None,
) -> list[ImageRecord]:
    if max_records is not None and max_records < 0:
        raise ValueError("The metadata record limit must be non-negative.")
    if not metadata_path.is_file():
        raise FileNotFoundError(f"Metadata CSV not found: {metadata_path}")
    if not images_dir.is_dir():
        raise FileNotFoundError(f"Image directory not found: {images_dir}")

    records: list[ImageRecord] = []
    seen_filenames: set[str] = set()
    with metadata_path.open("r", encoding="utf-8-sig", newline="") as metadata_file:
        reader = csv.DictReader(metadata_file)
        fieldnames = set(reader.fieldnames or [])
        if {"filename", "alt_text"}.issubset(fieldnames):
            filename_column, alt_text_column = "filename", "alt_text"
        elif {"file_name", "caption_0"}.issubset(fieldnames):
            filename_column, alt_text_column = "file_name", "caption_0"
        else:
            columns = ", ".join(reader.fieldnames or [])
            raise ValueError(
                f"{metadata_path.name} must contain filename and alt_text "
                "columns, or file_name and caption_0 columns. "
                f"Found: {columns or 'no columns'}."
            )
        caption_columns = [f"caption_{index}" for index in range(5)]
        has_captions = any(column in fieldnames for column in caption_columns)

        for line_number, row in enumerate(reader, start=2):
            if max_records is not None and line_number > max_records + 1:
                break
            filename = (row.get(filename_column) or "").strip()
            alt_text = (row.get(alt_text_column) or "").strip()
            if not filename:
                raise ValueError(
                    f"Missing filename in {metadata_path.name} at row {line_number}."
                )
            if Path(filename).name != filename or filename in {".", ".."}:
                raise ValueError(f"Expected a filename, not a path, at row {line_number}.")
            if filename in seen_filenames:
                raise ValueError(
                    f"Duplicate filename in {metadata_path.name}: {filename}"
                )

            image_path = images_dir / filename
            if not image_path.is_file():
                split = (row.get("split") or "").strip()
                if split in {"train", "dev", "test"}:
                    split_image_path = images_dir / split / filename
                    if split_image_path.is_file():
                        image_path = split_image_path
            if not image_path.is_file():
                message = (
                    f"Image listed in {metadata_path.name} was not found: {image_path}"
                )
                if issues is None:
                    raise FileNotFoundError(message)
                issues.append(message)
                continue
            try:
                with Image.open(image_path) as image:
                    image.verify()
            except (UnidentifiedImageError, OSError) as exc:
                message = f"Invalid image file: {image_path}"
                if issues is None:
                    raise ValueError(message) from exc
                issues.append(message)
                continue

            seen_filenames.add(filename)
            captions = (
                tuple((row.get(column) or "").strip() for column in caption_columns)
                if has_captions
                else ((alt_text,) if alt_text else ())
            )
            records.append(ImageRecord(filename, alt_text, image_path, captions))

    return records


def load_clip() -> tuple[CLIPModel, CLIPProcessor]:
    model = CLIPModel.from_pretrained(MODEL_ID)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()
    return model, CLIPProcessor.from_pretrained(MODEL_ID)


def _model_device(model: CLIPModel) -> torch.device:
    try:
        return next(model.parameters()).device
    except (AttributeError, StopIteration, TypeError):
        return torch.device("cpu")


def _move_inputs_to_device(inputs: dict, model: CLIPModel) -> dict:
    device = _model_device(model)
    if hasattr(inputs, "to"):
        return inputs.to(device)
    return {
        key: value.to(device) if isinstance(value, torch.Tensor) else value
        for key, value in inputs.items()
    }


def encode_image(
    image_bytes: bytes, model: CLIPModel, processor: CLIPProcessor
) -> list[float]:
    with Image.open(io.BytesIO(image_bytes)) as image:
        inputs = processor(images=image.convert("RGB"), return_tensors="pt")
    inputs = _move_inputs_to_device(inputs, model)
    with torch.inference_mode():
        features = _as_feature_tensor(model.get_image_features(**inputs))
        features = functional.normalize(features, p=2, dim=-1)
    return features[0].cpu().tolist()


def encode_text(
    text: str, model: CLIPModel, processor: CLIPProcessor
) -> list[float]:
    if not text.strip():
        raise ValueError("Text to encode must not be empty.")
    inputs = processor(text=[text], return_tensors="pt", padding=True, truncation=True)
    inputs = _move_inputs_to_device(inputs, model)
    with torch.inference_mode():
        features = _as_feature_tensor(model.get_text_features(**inputs))
        features = functional.normalize(features, p=2, dim=-1)
    return features[0].cpu().tolist()


def encode_texts(
    texts: Sequence[str],
    model: CLIPModel,
    processor: CLIPProcessor,
    batch_size: int = 32,
) -> dict[str, list[float]]:
    if batch_size < 1:
        raise ValueError("Text batch size must be at least 1.")

    non_empty_texts = [text for text in texts if text.strip()]
    embeddings: dict[str, list[float]] = {}
    for start in range(0, len(non_empty_texts), batch_size):
        batch = non_empty_texts[start : start + batch_size]
        inputs = processor(
            text=batch,
            return_tensors="pt",
            padding=True,
            truncation=True,
        )
        inputs = _move_inputs_to_device(inputs, model)
        with torch.inference_mode():
            features = _as_feature_tensor(model.get_text_features(**inputs))
            features = functional.normalize(features.float(), p=2, dim=-1)
        if features.ndim != 2 or features.shape[0] != len(batch):
            raise ValueError("CLIP returned an unexpected number of text embeddings.")
        for text, feature in zip(batch, features):
            embeddings[text] = feature.cpu().tolist()

    return embeddings


def encode_images(
    records: Sequence[ImageRecord],
    model: CLIPModel,
    processor: CLIPProcessor,
    batch_size: int = 32,
    progress_callback: Callable[[int, int], None] | None = None,
    issues: list[str] | None = None,
) -> dict[str, list[float]]:
    if batch_size < 1:
        raise ValueError("Image batch size must be at least 1.")

    embeddings: dict[str, list[float]] = {}
    total = len(records)

    for start in range(0, total, batch_size):
        batch_records = records[start : start + batch_size]
        batch_images: list[Image.Image] = []
        valid_records: list[ImageRecord] = []

        for record in batch_records:
            try:
                with Image.open(record.path) as image:
                    batch_images.append(image.convert("RGB").copy())
                valid_records.append(record)
            except (UnidentifiedImageError, OSError) as exc:
                message = f"Invalid image file: {record.path}"
                if issues is None:
                    raise ValueError(message) from exc
                issues.append(message)

        if batch_images:
            inputs = processor(images=batch_images, return_tensors="pt")
            inputs = _move_inputs_to_device(inputs, model)
            with torch.inference_mode():
                features = _as_feature_tensor(model.get_image_features(**inputs))
                features = functional.normalize(features.float(), p=2, dim=-1)

            if features.ndim != 2 or features.shape[0] != len(valid_records):
                raise ValueError("CLIP returned an unexpected number of image embeddings.")

            for record, feature in zip(valid_records, features):
                embeddings[record.filename] = feature.cpu().tolist()

        if progress_callback is not None:
            progress_callback(start + len(batch_records), total)

    return embeddings


def load_or_create_image_embeddings(
    records: Sequence[ImageRecord],
    model: CLIPModel,
    processor: CLIPProcessor,
    cache_path: Path,
    signature: str | None = None,
    progress_callback: Callable[[int, int], None] | None = None,
    issues: list[str] | None = None,
) -> dict[str, list[float]]:
    if signature is None:
        signature_hash = hashlib.sha256(MODEL_ID.encode("utf-8"))
        for record in records:
            stat = record.path.stat()
            signature_hash.update(record.filename.encode("utf-8"))
            signature_hash.update(str(stat.st_size).encode("ascii"))
            signature_hash.update(str(stat.st_mtime_ns).encode("ascii"))
        signature = signature_hash.hexdigest()

    if cache_path.is_file():
        try:
            payload = torch.load(cache_path, map_location="cpu", weights_only=True)
            filenames = payload["filenames"]
            matrix = payload["embeddings"]
            if (
                payload["signature"] == signature
                and isinstance(filenames, list)
                and all(isinstance(name, str) for name in filenames)
                and isinstance(matrix, torch.Tensor)
                and matrix.ndim == 2
                and matrix.shape[0] == len(filenames)
                and set(filenames).issubset({record.filename for record in records})
            ):
                if progress_callback is not None:
                    progress_callback(len(records), len(records))
                return {
                    filename: embedding.tolist()
                    for filename, embedding in zip(filenames, matrix)
                }
        except (
            OSError,
            RuntimeError,
            EOFError,
            ValueError,
            KeyError,
            TypeError,
            pickle.UnpicklingError,
        ) as exc:
            if issues is not None:
                issues.append(f"Could not read the embedding cache; rebuilding it: {exc}")

    embeddings = encode_images(
        records,
        model,
        processor,
        progress_callback=progress_callback,
        issues=issues,
    )
    if not embeddings:
        return embeddings

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=cache_path.parent,
            prefix=f"{cache_path.name}.",
            suffix=".tmp",
            delete=False,
        ) as temporary_file:
            temporary_path = Path(temporary_file.name)
        torch.save(
            {
                "signature": signature,
                "filenames": list(embeddings),
                "embeddings": torch.tensor(list(embeddings.values()), dtype=torch.float32),
            },
            temporary_path,
        )
        os.replace(temporary_path, cache_path)
    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()

    return embeddings


def rank_images(
    query_embedding: Sequence[float],
    image_embeddings: Sequence[tuple[str, Sequence[float]]],
) -> list[tuple[str, float]]:
    if not image_embeddings:
        return []

    query = torch.tensor(query_embedding, dtype=torch.float32)
    if query.ndim != 1 or query.numel() == 0:
        raise ValueError("Embeddings must be non-empty and have the same dimensions.")
    matrix = torch.tensor(
        [embedding for _, embedding in image_embeddings],
        dtype=torch.float32,
    )
    if matrix.ndim != 2 or matrix.shape[1] != query.numel():
        raise ValueError("Embeddings must be non-empty and have the same dimensions.")
    if torch.any(torch.linalg.vector_norm(query) == 0) or torch.any(
        torch.linalg.vector_norm(matrix, dim=1) == 0
    ):
        raise ValueError("Embeddings must have non-zero length.")

    scores = functional.cosine_similarity(matrix, query.unsqueeze(0), dim=1).tolist()
    return sorted(
        (
            (filename, score)
            for (filename, _), score in zip(image_embeddings, scores)
        ),
        key=lambda result: result[1],
        reverse=True,
    )
