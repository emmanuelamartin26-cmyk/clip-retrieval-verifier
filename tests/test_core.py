import csv
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import torch
from PIL import Image
from transformers.modeling_outputs import BaseModelOutputWithPooling

from indexer import (
    ImageRecord,
    encode_image,
    encode_images,
    encode_text,
    download_hf_archive,
    load_archive,
    load_or_create_image_embeddings,
    rank_images,
)
from verifier import cosine_similarity, is_alt_text_mismatch


class RetrievalTests(unittest.TestCase):
    def test_encoders_accept_transformers_model_output(self) -> None:
        model = Mock()
        model.get_text_features.return_value = BaseModelOutputWithPooling(
            pooler_output=torch.tensor([[3.0, 4.0]])
        )
        processor = Mock(return_value={})

        text_embedding = encode_text("a test caption", model, processor)
        self.assertAlmostEqual(text_embedding[0], 0.6)
        self.assertAlmostEqual(text_embedding[1], 0.8)

        image_buffer = io.BytesIO()
        Image.new("RGB", (2, 2)).save(image_buffer, format="PNG")
        model.get_image_features.return_value = BaseModelOutputWithPooling(
            pooler_output=torch.tensor([[3.0, 4.0]])
        )

        image_embedding = encode_image(image_buffer.getvalue(), model, processor)
        self.assertAlmostEqual(image_embedding[0], 0.6)
        self.assertAlmostEqual(image_embedding[1], 0.8)

    def test_cosine_similarity_handles_orthogonal_and_aligned_vectors(self) -> None:
        self.assertAlmostEqual(cosine_similarity([1.0, 0.0], [1.0, 0.0]), 1.0)
        self.assertAlmostEqual(cosine_similarity([1.0, 0.0], [0.0, 1.0]), 0.0)

    def test_rank_images_orders_best_match_first(self) -> None:
        ranked = rank_images(
            [1.0, 0.0],
            [("sideways.png", [0.0, 1.0]), ("best.png", [1.0, 0.0])],
        )
        self.assertEqual([name for name, _ in ranked], ["best.png", "sideways.png"])

    def test_alt_text_below_threshold_is_flagged(self) -> None:
        self.assertTrue(is_alt_text_mismatch([1.0, 0.0], [0.0, 1.0], 0.25))
        self.assertFalse(is_alt_text_mismatch([1.0, 0.0], [1.0, 0.0], 0.25))

    def test_archive_loader_rejects_paths_in_filename_column(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            images_dir = root / "images"
            images_dir.mkdir()
            metadata_path = root / "metadata.csv"
            with metadata_path.open("w", encoding="utf-8", newline="") as output:
                writer = csv.writer(output)
                writer.writerow(["filename", "alt_text"])
                writer.writerow(["..\\outside.png", "test"])

            with self.assertRaises(ValueError):
                load_archive(metadata_path, images_dir)

    def test_archive_loader_accepts_flickr8k_columns(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            images_dir = root / "images"
            images_dir.mkdir()
            image_path = images_dir / "sample.jpg"
            Image.new("RGB", (2, 2)).save(image_path)
            metadata_path = root / "flickr8k.csv"
            with metadata_path.open("w", encoding="utf-8", newline="") as output:
                writer = csv.writer(output)
                writer.writerow(["file_name", "split", "caption_0"])
                writer.writerow(["sample.jpg", "train", "A test image"])

            records = load_archive(metadata_path, images_dir)

            self.assertEqual(len(records), 1)
            self.assertEqual(records[0].filename, "sample.jpg")
            self.assertEqual(records[0].alt_text, "A test image")

    def test_archive_loader_preserves_all_five_flickr_captions(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            images_dir = root / "images"
            images_dir.mkdir()
            Image.new("RGB", (2, 2)).save(images_dir / "sample.jpg")
            metadata_path = root / "flickr8k.csv"
            with metadata_path.open("w", encoding="utf-8", newline="") as output:
                writer = csv.writer(output)
                writer.writerow(["file_name", *(f"caption_{i}" for i in range(5))])
                writer.writerow(["sample.jpg", "first", "second", "third", "fourth", "fifth"])

            records = load_archive(metadata_path, images_dir)

            self.assertEqual(records[0].alt_text, "first")
            self.assertEqual(
                records[0].captions,
                ("first", "second", "third", "fourth", "fifth"),
            )

    def test_archive_loader_resolves_huggingface_split_paths(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            images_dir = root / "dataset"
            split_dir = images_dir / "train"
            split_dir.mkdir(parents=True)
            image_path = split_dir / "sample.jpg"
            Image.new("RGB", (2, 2)).save(image_path)
            metadata_path = root / "flickr8k.csv"
            with metadata_path.open("w", encoding="utf-8", newline="") as output:
                writer = csv.writer(output)
                writer.writerow(["file_name", "split", "caption_0"])
                writer.writerow(["sample.jpg", "train", "A test image"])

            records = load_archive(metadata_path, images_dir)

            self.assertEqual(records[0].path, image_path)

    def test_archive_loader_limits_rows_before_reporting_missing_images(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            images_dir = root / "images"
            images_dir.mkdir()
            Image.new("RGB", (2, 2)).save(images_dir / "first.jpg")
            metadata_path = root / "flickr8k.csv"
            with metadata_path.open("w", encoding="utf-8", newline="") as output:
                writer = csv.writer(output)
                writer.writerow(["file_name", "caption_0"])
                writer.writerows(
                    [
                        ["first.jpg", "first caption"],
                        ["not-downloaded.jpg", "second caption"],
                    ]
                )
            issues: list[str] = []

            records = load_archive(
                metadata_path,
                images_dir,
                issues,
                max_records=1,
            )

            self.assertEqual([record.filename for record in records], ["first.jpg"])
            self.assertEqual(issues, [])

    def test_huggingface_download_limits_image_patterns(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            metadata_path = root / "flickr8k.csv"
            with metadata_path.open("w", encoding="utf-8", newline="") as output:
                writer = csv.writer(output)
                writer.writerow(["file_name", "split", "caption_0"])
                writer.writerows(
                    [
                        ["one.jpg", "train", "first"],
                        ["two.jpg", "dev", "second"],
                        ["three.jpg", "test", "third"],
                    ]
                )
            snapshot_path = root / "snapshot"
            snapshot_path.mkdir()

            with (
                patch("indexer.hf_hub_download", return_value=str(metadata_path)),
                patch("indexer.snapshot_download", return_value=str(snapshot_path)) as download,
            ):
                csv_path, images_path, total = download_hf_archive(
                    "intro/flickr8k",
                    root / "cache",
                    max_images=2,
                )

            self.assertEqual(csv_path, snapshot_path / "flickr8k.csv")
            self.assertEqual(images_path, snapshot_path)
            self.assertEqual(total, 3)
            self.assertEqual(
                download.call_args.kwargs["allow_patterns"],
                ["flickr8k.csv", "train/one.jpg", "dev/two.jpg"],
            )

    def test_archive_loader_reports_and_skips_missing_or_invalid_images(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            images_dir = root / "images"
            images_dir.mkdir()
            Image.new("RGB", (2, 2)).save(images_dir / "valid.jpg")
            (images_dir / "invalid.jpg").write_text("not an image", encoding="utf-8")
            metadata_path = root / "flickr8k.csv"
            with metadata_path.open("w", encoding="utf-8", newline="") as output:
                writer = csv.writer(output)
                writer.writerow(["file_name", "caption_0"])
                writer.writerows(
                    [
                        ["valid.jpg", "valid caption"],
                        ["missing.jpg", "missing caption"],
                        ["invalid.jpg", "invalid caption"],
                    ]
                )
            issues: list[str] = []

            records = load_archive(metadata_path, images_dir, issues)

            self.assertEqual([record.filename for record in records], ["valid.jpg"])
            self.assertEqual(len(issues), 2)

    def test_images_are_encoded_in_batches_with_progress(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            records = []
            for index in range(3):
                path = root / f"{index}.png"
                Image.new("RGB", (2, 2)).save(path)
                records.append(ImageRecord(path.name, "", path))

            model = Mock()
            model.parameters.return_value = iter(())
            model.get_image_features.side_effect = lambda pixel_values: pixel_values
            processor = Mock(
                side_effect=lambda images, return_tensors: {
                    "pixel_values": torch.tensor(
                        [[1.0, float(index)] for index, _ in enumerate(images)]
                    )
                }
            )
            progress: list[tuple[int, int]] = []

            embeddings = encode_images(
                records,
                model,
                processor,
                batch_size=2,
                progress_callback=lambda completed, total: progress.append(
                    (completed, total)
                ),
            )

            self.assertEqual(len(embeddings), 3)
            self.assertEqual(processor.call_count, 2)
            self.assertEqual(progress, [(2, 3), (3, 3)])

    def test_image_embeddings_are_loaded_from_disk_cache_on_reuse(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            image_path = root / "sample.png"
            Image.new("RGB", (2, 2)).save(image_path)
            record = ImageRecord("sample.png", "", image_path)
            cache_path = root / "image_embeddings.pt"
            model = Mock()
            model.parameters.return_value = iter(())
            model.get_image_features.return_value = torch.tensor([[3.0, 4.0]])
            processor = Mock(return_value={"pixel_values": torch.tensor([[3.0, 4.0]])})

            first = load_or_create_image_embeddings(
                [record], model, processor, cache_path
            )
            second = load_or_create_image_embeddings(
                [record], model, processor, cache_path
            )

            self.assertEqual(first, second)
            self.assertEqual(model.get_image_features.call_count, 1)
            self.assertTrue(cache_path.is_file())

    def test_invalid_embedding_dimensions_are_rejected(self) -> None:
        with self.assertRaises(ValueError):
            cosine_similarity([1.0], [1.0, 0.0])


if __name__ == "__main__":
    unittest.main()
