# 🎌 Manga Translator OCR 🎌

[![Hugging Face Spaces](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Spaces-blue)](http://projects.kaushikpaul.co.in/manga-ocr)
[![Python Version](https://img.shields.io/badge/python-3.11%2B-blue)](https://www.python.org/)
[![Gradio](https://img.shields.io/badge/UI-Gradio-orange)](https://gradio.app/)
[![Modal](https://img.shields.io/badge/Acceleration-Modal-green)](https://modal.com/)

Manga Translator OCR is an end-to-end, state-of-the-art pipeline for seamlessly extracting, translating, and rendering Japanese manga and doujinshi pages into English.

Whether you're looking for an interactive reading experience through a clean Web UI or you need to bulk-translate entire chapters via the CLI, this tool provides an automated, high-quality translation pipeline tailored specifically for graphic novels. This project uses parallel processing to dramatically speed up page operations and runs the resource-heavy models on Modal.com, so nothing heavy runs on your machine.

## 🙌 Acknowledgements & Shoutouts

This project wouldn't be possible without the incredible work from the open-source community. A massive shoutout to the models that power the core OCR and text detection capabilities:

* **[manga-ocr-base by kha-white](https://huggingface.co/kha-white/manga-ocr-base)** - For flawless Japanese vertical/horizontal OCR and furigana handling.
* **[comic-text-detector-onnx by mayocream](https://huggingface.co/mayocream/comic-text-detector-onnx)** - For highly accurate text bubble object detection model parsing.

---

## ✨ Why It's Awesome (Features)

* **Robust Speech Bubble Detection**: Powered by `comic-text-detector` to accurately find text regions, even in complex panels.
* **Cutting-Edge Japanese OCR**: Utilizes `manga-ocr` to handle vertical text, furigana, and varied manga fonts with incredibly high accuracy.
* **Smart LLM Translations**: Context-aware translations through an OpenAI-compatible chat-completions endpoint, configured entirely with environment variables. Translation requests explicitly disable reasoning so the output budget is reserved for translated text.
* **Seamless Inpainting & Rendering**: Dynamically removes original Japanese text from the image and smartly renders the translated English text to fit perfectly inside the speech bubbles.
* **Parallel Page Processing**: Processes multiple pages concurrently out of the box — overlapping I/O-bound API calls with CPU-bound detection/OCR for faster batch translations, even without a local GPU.
* **Cloud Inference on Modal**: Detection and OCR run as Modal.com CPU services, so the app itself stays light and processes chapters in parallel.
* **Flexibility & Speed**: Use the interactive Gradio Web UI for single page experimentation, or the robust CLI for automated, folder-wide batch processing.

## 🚀 Try It Live

Don't want to install anything? **[Try the live demo on Hugging Face Spaces!](http://projects.kaushikpaul.co.in/manga-ocr)**

---

## 🛠️ Installation & Setup

We recommend using [`uv`](https://github.com/astral-sh/uv) for lightning-fast dependency management.

### 1. Clone the repository

```bash
git clone https://github.com/kaushikpaul/Manga-Translator-OCR.git
cd Manga-Translator-OCR
```

### 2. Prepare Fonts

No model weights are needed locally: detection and OCR run on Modal (see "Deploying Models to Modal" below), and the Modal services download their models themselves.

* **Fonts (`main/fonts/`)**: The comic fonts the renderer uses (`animeace2.otf`, `CCWildWordsRoman.ttf`) ship with the repository. You can also add your favorite custom `.ttf` or `.otf` fonts into the `main/fonts/` folder. These will be used to render the translated English text cleanly onto the speech bubbles.
  * *Important:* After adding your fonts, you must update the font search lists at the top of `main/renderer.py` (e.g., `_DIALOGUE_FONT_SEARCH_PATHS`) to include your new font filenames so the pipeline knows which ones to use.

### 3. Install dependencies

```bash
uv sync
```

### 4. Configure Environment Variables

Copy the environment template, then configure your OpenAI-compatible translation endpoint:

```bash
cp .env.example .env
```

```env
# Required: OpenAI-compatible chat-completions endpoint
BASE_URL="https://api.example.com/v1"
API_KEY="your-api-key"
MODEL="your-model-name"

# Required: Modal credentials. Detection and OCR always run on Modal.
MODAL_TOKEN_ID="ak-xxx"
MODAL_TOKEN_SECRET="as-xxx"

# Optional: Hugging Face token, used by the Space deploy script
HF_TOKEN="hf_xxx"

# Optional: Max parallel LLM translation requests (set to 1 to fully serialize)
TRANSLATION_MAX_CONCURRENT_CALLS="3"

# Optional: max pages processed at once
MODAL_MAX_PARALLEL_PAGES="2"

# Optional: switch the Gradio queue from Modal ("modal", default) to Google Colab GPU ("colab")
# Set as Space secrets/variables to toggle back and forth without code changes.
TRANSLATION_BACKEND="modal"
COLAB_OAUTH_TOKEN_JSON=""
COLAB_GPU="T4"
COLAB_HIGH_MEM="true"
COLAB_IDLE_STOP_SECONDS="300"

# Required for the Gradio web UI: the password on its lock screen
GRADIO_ACTION_PASSWORD="change-this-password"
```

`BASE_URL` should be the API root (typically ending in `/v1`), not the full endpoint path. The client sends requests to `{BASE_URL}/chat/completions`. `MODEL` must be a model ID supported by that endpoint.

---

## ☁️ Deployments

### Deploying Models to Modal (Required)

Text detection and OCR always run on Modal, so deploy both services before translating anything:

1. Setting up Modal:

   ```bash
   uv run modal setup
   ```

2. Deploy the services:

   ```bash
   uv run modal deploy main/scripts/modal_detector_service.py
   uv run modal deploy main/scripts/modal_ocr_service.py
   ```

3. Put the same Modal credentials in `.env` (`MODAL_TOKEN_ID`, `MODAL_TOKEN_SECRET`) so the app can call the services.

### Deploying to Hugging Face (Gradio Spaces)

To host the app on Hugging Face Spaces, use the bundled deploy helper instead of `gradio deploy`. It uses the Hugging Face API directly and respects Git's ignore rules, so local folders like `.venv/`, `output/` and `manga_testing/` are never uploaded. The fonts are uploaded with the code, and any file on the Space that is not in the upload set (left over from an older deploy) is deleted in the same commit.

1. **Point the script at your Spaces**: edit `SPACES` in `main/scripts/deploy_space.py`. Each entry holds a Space id and its front matter (title, emoji, colors). The script adds that front matter to the uploaded `README.md` only, so the repository README stays clean.

2. **Deploy** from a clean `master`, with `HF_TOKEN` in `.env`:

   ```bash
   uv run python -m main.scripts.deploy_space --dry-run   # preview uploads and deletions
   uv run python -m main.scripts.deploy_space             # deploy every Space and wait until it runs
   ```

   Add `--repo-id <Space id>` to deploy a single Space.

3. **Configure Secrets**: In each Space's settings tab, add `BASE_URL`, `API_KEY`, `MODEL`, `MODAL_TOKEN_ID`, `MODAL_TOKEN_SECRET`, `GCP_SERVICE_ACCOUNT_BASE64`, `GCP_BUCKET_NAME` and `GRADIO_ACTION_PASSWORD` as Space secrets.

---

## 💻 Usage Guide

### 🎨 Gradio Web Interface

The Gradio UI provides a beautiful, interactive way to upload pages, inspect detected text, and view side-by-side translations.

```bash
uv run python main/app.py
```

*The UI will be accessible locally at `http://0.0.0.0:7860`.*

The app opens on a lock screen. Enter `GRADIO_ACTION_PASSWORD` once and the whole app unlocks for that session, with no more prompts for each action. The browser also remembers the device: localStorage keeps a token derived from the password (never the password itself), so later visits skip the lock screen. **🔒 Log out** forgets the device. Changing `GRADIO_ACTION_PASSWORD` logs out every remembered device.

### ⚡ Command Line Interface (CLI)

Built for speed and automation. Process entire chapters automatically and watch your output folder populate with translated pages.

**Translate a single page:**

```bash
uv run python -m main.cli --input page01.jpg
```

**Translate multiple specific pages:**

```bash
uv run python -m main.cli --input page01.jpg page02.jpg page03.webp
```

**Translate an entire directory:**

```bash
uv run python -m main.cli --input ./raw_manga_chapter/ --output output/translated -v
```

**Change the LLM dynamically:**

```bash
uv run python -m main.cli --input page.png --model kimi-k2.6
```

`--model` overrides `MODEL` for that CLI run. The override must be supported by the configured `BASE_URL`.

---

## 🏗️ How It Works (The Pipeline)

1. **Detection**: `comic-text-detector` analyzes the image and creates precise masks for every speech bubble and text block.
2. **Text Extraction (OCR)**: The masked regions are passed to `manga-ocr` (running on Modal) to extract raw Japanese text.
3. **Translation**: The extracted Japanese text is sent to the configured OpenAI-compatible LLM endpoint.
4. **Inpainting**: The original Japanese text is erased from the background image using advanced inpainting techniques.
5. **Rendering**: The translated English text is algorithmically fitted, word-wrapped, and rendered back onto the clean image bubbles.

---

## 📄 License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.

---

### 🎉 Enjoy Reading

---
