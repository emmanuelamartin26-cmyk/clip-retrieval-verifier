# Cross-Modal Image Retrieval & Caption Verifier

## Project layout

```text
clip-retrieval-verifier/
├── sample_data/
│   ├── flickr8k.csv
│   └── images/
│       └── Flicker8k_Dataset/  # Flickr8k images expected by the app
├── image_embeddings.pt    # Generated, ignored local CLIP image index
├── indexer.py              # Archive loading, CLIP encoding, image ranking
├── verifier.py             # Similarity and caption mismatch checks
├── app.py                  # Streamlit interface
├── requirements.txt
├── Dockerfile
└── README.md
```

The loader accepts `filename,alt_text` columns or Flickr8k
`file_name,caption_0` through `caption_4` columns. It uses the first caption for
verification and preserves all five captions for review. The included
`sample_data/flickr8k.csv` points to images in
`sample_data/images/Flicker8k_Dataset/`. Missing or invalid image files are
skipped with a visible warning; missing or invalid metadata is reported in the
app.

## Project purpose

This project helps people find images in an archive and audit the alt text already
attached to those images. It uses a CLIP-style dual encoder to represent both
images and text as vectors in a shared embedding space. An image and a phrase
that describe similar content should have vectors with a higher cosine
similarity than an unrelated image and phrase.

The app is intended as a human-review aid for image libraries, e-commerce
catalogues, editorial archives, and accessibility workflows. It does not decide
whether a caption is definitively right or wrong: it ranks likely matches and
surfaces low-scoring captions for a person to inspect.

## What the MVP does

1. **Loads an image collection.** Read JPG, JPEG, PNG, or WebP images from
   `sample_data/images/Flicker8k_Dataset/` and captions from
   `sample_data/flickr8k.csv`.
   Images are stored as ordinary project files; no database or cloud bucket is
   required for the local demo.
2. **Searches by natural language.** Enter a phrase such as “a red bicycle next
   to a brick wall.” CLIP encodes the phrase and each archive image. The app
   ranks images from highest to lowest cosine similarity and displays the score.
3. **Checks supplied alt text.** Enter each image's existing alt text. The app
   compares its text embedding with the corresponding image embedding. A score
   below the adjustable threshold receives a “Review: possible mismatch” label.
   Missing alt text is clearly reported rather than silently treated as a match.
4. **Reuses model work.** The app encodes images in batches of 32 and writes
   normalized image vectors to `image_embeddings.pt`. The first run indexes
   the first 200 valid images for a quick test. Later searches load that index
   instead of encoding those images again. The cache refreshes when the
   metadata, image files, or CLIP model changes. Streamlit also caches the model,
   dataset validation, and image/text embeddings during the app process.
5. **Uses available hardware.** CLIP runs on CUDA when available and otherwise
   falls back to CPU. The progress bar shows indexing progress, and search
   ranks and verifies all indexed images.

## How it works

```text
Archive image ─── CLIP image encoder ── image vector ──┬── similarity to query vector
                                                       └── similarity to alt-text vector
Search phrase ─── CLIP text encoder ─── query vector ───── rank images
Alt text ──────── CLIP text encoder ─── caption vector ─── flag low-scoring captions
```

The implementation in `indexer.py` uses the public
`openai/clip-vit-base-patch32` checkpoint through Hugging Face Transformers.
`verifier.py` computes cosine similarity and applies the configurable review
threshold. Image and text vectors are L2-normalized.
Their dot product is therefore cosine similarity. Search scores are used for
ordering; the caption threshold is an adjustable review setting, not a
probability or a universal correctness boundary.

## Run locally

Use Python 3.10 or later. The first model load downloads the checkpoint, so the
machine needs internet access and enough disk space for the model cache.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
streamlit run app.py
```

The first search builds the image index and may take a while, especially on
CPU. Subsequent searches reuse the saved embeddings. By default, the test
indexes only 200 valid images. Set `CLIP_MAX_IMAGES=0` to index the full
dataset, or set it to another positive number to choose a different limit.
Open the local URL printed by Streamlit, enter a query, and select
**Search and verify**.

For example, in PowerShell, run the full dataset with:

```powershell
$env:CLIP_MAX_IMAGES = "0"
streamlit run app.py
```

## Run with Docker

From the project directory, build and run the container:

```powershell
docker build -t clip-retrieval-verifier .
docker run --rm -p 8501:8501 clip-retrieval-verifier
```

The sample data is copied into the image at build time. For local data edits
without rebuilding, mount the data directory:

```powershell
docker run --rm -p 8501:8501 `
  -v "${PWD}/sample_data:/app/sample_data" `
  clip-retrieval-verifier
```

Run the unit tests for the vector ranking and threshold logic:

```powershell
python -m unittest discover -s tests -v
```

## Limitations and responsible interpretation

- The MVP reads a small local archive and does not provide production-scale
  indexing, authentication, or multi-user storage.
- CLIP can miss fine-grained details, text inside images, negation, or domain-
  specific meanings. It may also reflect biases in its training data.
- A low image/alt-text similarity means “please inspect,” not “the alt text is
  wrong.” Choose a threshold using representative examples from the target
  collection and review flagged and unflagged samples.
- The default model is downloaded from Hugging Face at first use. Production
  deployments should pin and review model/dependency versions and plan for model
  cache storage, upload limits, privacy, and licensing.
- For large archives, store normalized vectors in a vector index (for example,
  FAISS or a managed vector database) and retrieve nearest neighbors instead of
  encoding and comparing every image on each new deployment.

## Deploy to Streamlit Community Cloud

The app is configured to start with the first 200 valid images so a cloud demo
does not try to encode the full collection on its first search. Set
`CLIP_MAX_IMAGES=0` locally to use all available images.

### Dataset hosting

The local `Flicker8k_Dataset` folder contains 8,091 image files (about 1.11 GB),
so `.gitignore` excludes that local folder from Git. If local images are not
present, the app downloads the CSV and only the selected image files from the
public Hugging Face dataset [`intro/flickr8k`](https://huggingface.co/datasets/intro/flickr8k).
The dataset card labels its repackaged data CC0 and includes the paper citation.
The first 200 rows are downloaded by default; setting `CLIP_MAX_IMAGES=0`
requests the full dataset and is not recommended for a small cloud demo.

When the full local image folder exists, the app uses it. In a clean GitHub
checkout, it falls back to the Hugging Face dataset rather than requiring the
1.11 GB of local images in the repository. Network access is required on the
first cloud startup. The generated embedding cache is not committed.

### Deployment steps

1. Create a GitHub repository and upload the project code, `requirements.txt`,
   tests, and README. `.gitignore` keeps the local image folder and generated
   `image_embeddings.pt` out of Git. Do not upload `.streamlit/secrets.toml`.
2. Push the files to the repository's `main` branch.
3. Sign in at [share.streamlit.io](https://share.streamlit.io) with GitHub and
   choose **Create app** → **Yup, I have an app**.
4. Select your repository, `main` branch, and `app.py` as the entry point.
5. In **Advanced settings**, choose Python 3.13 to match the tested local
   environment. `requirements.txt` selects CPU-only PyTorch; cloud inference
   will use CPU.
6. Deploy. The first cloud startup downloads the CSV and up to 200 image files
   from Hugging Face. The first search downloads the CLIP checkpoint and builds
   the embedding cache. Later searches reuse cached vectors. The generated
   caches are local to the running app and may be rebuilt after a restart.
7. Check the Community Cloud app logs if dependency installation, dataset or
   model download, or data loading fails. After it starts, share the URL ending in
   `.streamlit.app`.

For official deployment steps, see the
[Community Cloud deployment guide](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy)
and [dependency guide](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/app-dependencies).
