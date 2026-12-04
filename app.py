from __future__ import annotations

import os
from pathlib import Path

import streamlit as st
from transformers import CLIPModel, CLIPProcessor

from indexer import (
    ImageRecord,
    archive_signature,
    download_hf_archive,
    encode_text,
    encode_texts,
    load_archive,
    load_clip,
    load_or_create_image_embeddings,
    rank_images,
)
from verifier import cosine_similarity, is_alt_text_mismatch

ROOT = Path(__file__).resolve().parent
METADATA_PATH = ROOT / "sample_data" / "flickr8k.csv"
IMAGES_DIR = ROOT / "sample_data" / "images" / "Flicker8k_Dataset"
EMBEDDINGS_PATH = ROOT / "image_embeddings.pt"
HF_DATASET_ID = "intro/flickr8k"
HF_CACHE_DIR = Path.home() / ".cache" / "cross-modal-flickr8k"


@st.cache_resource
def get_model() -> tuple[CLIPModel, CLIPProcessor]:
    return load_clip()


@st.cache_data(show_spinner=False)
def get_archive(
    metadata_path: str,
    images_dir: str,
    signature: str,
) -> tuple[list[ImageRecord], list[str]]:
    if not signature:
        raise ValueError("Dataset signature must not be empty.")
    issues: list[str] = []
    records = load_archive(Path(metadata_path), Path(images_dir), issues)
    return records, issues


@st.cache_data(show_spinner=False)
def get_huggingface_archive(
    repo_id: str,
    cache_dir: str,
    index_limit: int,
) -> tuple[list[ImageRecord], str, list[str], int]:
    metadata_path, images_dir, total_images = download_hf_archive(
        repo_id,
        Path(cache_dir),
        max_images=index_limit,
    )
    issues: list[str] = []
    records = load_archive(
        metadata_path,
        images_dir,
        issues,
        max_records=index_limit or None,
    )
    signature = archive_signature(metadata_path, images_dir)
    return records, signature, issues, total_images


@st.cache_data(show_spinner=False)
def get_image_embeddings(
    signature: str,
    index_limit: int,
    cache_path: str,
    _records: list[ImageRecord],
    _model: CLIPModel,
    _processor: CLIPProcessor,
    _issues: list[str],
) -> dict[str, list[float]]:
    progress = st.progress(0, text="Preparing image embeddings...")
    return load_or_create_image_embeddings(
        _records,
        _model,
        _processor,
        Path(cache_path),
        signature=f"{signature}:{index_limit}",
        progress_callback=lambda completed, total: progress.progress(
            completed / total,
            text=f"Prepared {completed:,} / {total:,} image embeddings",
        ),
        issues=_issues,
    )


@st.cache_data(show_spinner=False)
def get_text_embedding(text: str) -> list[float]:
    model, processor = get_model()
    return encode_text(text, model, processor)


@st.cache_data(show_spinner=False)
def get_caption_embeddings(captions: tuple[str, ...]) -> dict[str, list[float]]:
    model, processor = get_model()
    return encode_texts(captions, model, processor)


def display_result(
    record: ImageRecord,
    image_embedding: list[float],
    search_score: float,
    threshold: float,
    caption_embeddings: dict[str, list[float]],
) -> None:
    image_column, details_column = st.columns([1, 2])
    with image_column:
        st.image(str(record.path), use_container_width=True)
    with details_column:
        st.subheader(record.filename)
        st.write(f"Search similarity: **{search_score:.3f}**")
        if not record.alt_text:
            st.warning("No alt text is recorded for this image.")
        else:
            alt_embedding = caption_embeddings.get(record.alt_text)
            if alt_embedding is None:
                alt_embedding = get_text_embedding(record.alt_text)
            alt_score = cosine_similarity(image_embedding, alt_embedding)
            if is_alt_text_mismatch(image_embedding, alt_embedding, threshold):
                st.warning(f"Possible alt-text mismatch (similarity: {alt_score:.3f}).")
            else:
                st.success(f"Alt text looks consistent (similarity: {alt_score:.3f}).")
            st.caption(f"Alt text: {record.alt_text}")

        if record.captions:
            with st.expander("Original Flickr8k captions"):
                for index, caption in enumerate(record.captions, start=1):
                    if caption:
                        st.write(f"{index}. {caption}")


st.set_page_config(page_title="Image Retrieval & Alt-Text Verifier", page_icon="🔎")
st.title("Cross-Modal Image Retrieval & Caption Verifier")
st.write(
    "Search the local image archive using a natural-language description and "
    "review alt text that may not match its image."
)
st.caption("A low similarity score is a review signal, not proof that a caption is wrong.")

try:
    index_limit = int(os.environ.get("CLIP_MAX_IMAGES", "200"))
    if index_limit < 0:
        raise ValueError(
            "CLIP_MAX_IMAGES must be a non-negative integer, or 0 for all images."
        )

    has_local_images = IMAGES_DIR.is_dir() and any(
        path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}
        for path in IMAGES_DIR.iterdir()
    )
    if METADATA_PATH.is_file() and has_local_images:
        data_signature = archive_signature(METADATA_PATH, IMAGES_DIR)
        archive, archive_issues = get_archive(
            str(METADATA_PATH),
            str(IMAGES_DIR),
            data_signature,
        )
        total_images = len(archive)
        indexed_records = archive if index_limit == 0 else archive[:index_limit]
    else:
        with st.spinner(f"Loading Flickr8k from Hugging Face ({HF_DATASET_ID})..."):
            (
                indexed_records,
                data_signature,
                archive_issues,
                total_images,
            ) = get_huggingface_archive(
                HF_DATASET_ID,
                str(HF_CACHE_DIR),
                index_limit,
            )
        archive = indexed_records
except (FileNotFoundError, OSError, RuntimeError, ValueError) as error:
    st.error(str(error))
    st.stop()

if archive_issues:
    st.warning(f"Skipped {len(archive_issues)} missing or invalid dataset files.")
    with st.expander("Dataset loading details"):
        for issue in archive_issues:
            st.write(issue)
if not indexed_records:
    st.error("No valid images with metadata were found in the dataset.")
    st.stop()

st.caption(
    f"Indexing {len(indexed_records):,} of {total_images:,} available images. "
    "Set CLIP_MAX_IMAGES=0 to use the full dataset."
)

query = st.text_input("Search description", placeholder="A red bicycle beside a brick wall")
threshold = st.slider(
    "Flag captions below this cosine similarity",
    min_value=0.0,
    max_value=1.0,
    value=0.25,
    step=0.01,
    help="Tune this review threshold for your archive. CLIP scores are not probabilities.",
)

if st.button("Search and verify"):
    if not query.strip():
        st.error("Enter a search description before searching.")
        st.stop()

    with st.spinner("Encoding the archive and comparing it with your search..."):
        query_embedding = get_text_embedding(query.strip())
        indexing_issues: list[str] = []
        try:
            model, processor = get_model()
            embeddings_by_name = get_image_embeddings(
                data_signature,
                index_limit,
                str(EMBEDDINGS_PATH),
                indexed_records,
                model,
                processor,
                indexing_issues,
            )
        except (OSError, ValueError) as error:
            st.error(f"Could not prepare image embeddings: {error}")
            st.stop()
        if not embeddings_by_name:
            st.error("No valid image embeddings could be created for this dataset.")
            st.stop()
        if indexing_issues:
            st.warning(f"Encountered {len(indexing_issues)} indexing issue(s).")
            with st.expander("Indexing details"):
                for issue in indexing_issues:
                    st.write(issue)
        embeddings = list(embeddings_by_name.items())
        ranked = rank_images(query_embedding, embeddings)
        records_by_name = {record.filename: record for record in indexed_records}
        captions = tuple(
            dict.fromkeys(record.alt_text for record in indexed_records if record.alt_text)
        )
        caption_embeddings = get_caption_embeddings(captions)

    st.subheader("Ranked results and alt-text checks")
    for filename, search_score in ranked:
        display_result(
            records_by_name[filename],
            embeddings_by_name[filename],
            search_score,
            threshold,
            caption_embeddings,
        )
