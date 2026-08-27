# 🌙 Dream Forge AI

**Dream Forge AI** is a local creative workspace for turning ideas into images, exploring variations, transforming artwork, and organizing creative work. 🎨✨

It uses **Hugging Face Inference Providers** for image generation and image editing, so **Gemini image billing is not required**. Gemini can remain optional for text/prompt enhancement.

## ✨ Features

* 🎨 **AI Image Generation** — Turn text prompts into detailed artwork.
* 🪄 **Image Transform** — Transform an existing image using natural-language instructions.
* 🧪 **Image Editor** — Edit and refine creative assets.
* ⚡ **Batch Studio** — Create multiple variations from one base concept.
* 💡 **Prompt Lab** — Develop and improve creative prompts.
* 🌈 **Style Studio** — Experiment with different artistic styles.
* 📊 **Analytics** — Review creative-generation activity.
* 🗂️ **Gallery & History** — Organize and revisit generated artwork.
* ❤️ **Favorites & Collections** — Save your best creations.
* 🎛️ **Advanced Controls** — Customize aspect ratio, quality, lighting, mood, camera, and other generation options.

## 🆓 Free Image Generation Setup

Dream Forge uses Hugging Face for image generation instead of requiring paid Gemini image generation.

### 1. 👤 Create a Hugging Face account

Create a free account at:

[Hugging Face](https://huggingface.co/?utm_source=chatgpt.com)

When choosing your username, remember that Hugging Face usernames use **letters, numbers, and dashes (`-`)**. Underscores (`_`) aren't accepted.

### 2. 🔑 Create your Hugging Face token

Open:

[Hugging Face Access Tokens](https://huggingface.co/settings/tokens?utm_source=chatgpt.com)

Create a **User Access Token** with **Inference Providers** permission.

Your token will look similar to:

```text
hf_xxxxxxxxxxxxxxxxxxxxxxxxx
```

⚠️ **Never share your token publicly or commit it to GitHub.** If a token is exposed, revoke it and create a new one.

### 3. ⚙️ Configure `.env`

Create or edit the `.env` file in the same folder as `app.py`:

```env
HF_TOKEN=hf_your_token_here
HF_IMAGE_MODEL=Qwen/Qwen-Image
HF_EDIT_MODEL=Qwen/Qwen-Image-Edit
```

Gemini is optional. If you use Gemini for prompt enhancement, you can also configure:

```env
GEMINI_API_KEY=your_gemini_api_key
GEMINI_TEXT_MODEL=gemini-3.6-flash
```

**Gemini image generation is not required.** 🚫💳

### 4. 📦 Install dependencies

```bash
pip install -r requirements.txt
```

### 5. 🚀 Start Dream Forge

```bash
python -m streamlit run app.py
```

Then open the local Streamlit address shown in your terminal and start creating. 🎨

## 💰 About the Free Hugging Face Tier

Hugging Face provides a **small amount of included monthly Inference Provider credits** for free users. 🆓

However, it is **not unlimited**. Once the included credits are exhausted, additional inference usage may require purchased credits.

For the latest limits and pricing, see:

[Hugging Face Inference Providers Pricing](https://huggingface.co/docs/inference-providers/pricing?utm_source=chatgpt.com)

## 🧠 Image Models

Dream Forge is configured around:

* 🖼️ **Generation:** `Qwen/Qwen-Image`
* ✏️ **Editing:** `Qwen/Qwen-Image-Edit`

These models are accessed through Hugging Face Inference Providers rather than requiring a paid Gemini image API.

## 🎛️ Creative Controls

Dream Forge can combine your prompt with controls such as:

* 🎨 Style
* 📐 Aspect ratio
* 💎 Quality
* 💡 Lighting
* 🌙 Mood
* 📷 Camera
* ⚙️ Advanced generation settings

This allows you to create multiple interpretations of the same idea while maintaining control over the visual direction.

## 🔐 API Key & Security

Keep your API credentials inside `.env` and **never upload `.env` to a public repository**.

A recommended `.gitignore` entry is:

```text
.env
__pycache__/
*.pyc
```

If your token has accidentally been exposed, **revoke it immediately and create a replacement token**.

## 🚀 Future Enhancements

Planned improvements for Dream Forge could include:

1. 🖼️ **Multi-model image generation** — Choose between several image-generation providers and models.
2. 🎞️ **AI video generation** — Turn generated artwork into short animated clips.
3. 🧑‍🎨 **Character consistency** — Keep the same character appearance across multiple generations.
4. ☁️ **Cloud gallery & synchronization** — Access projects and artwork across devices.
5. 🤖 **Smarter AI creative assistant** — Automatically improve prompts, suggest styles, and help build complete visual concepts.

---

### 🌟 Dream Forge AI

**Imagine it. Forge it. Transform it.** ✨

A creative workspace designed to turn simple ideas into visual experiences while keeping the existing Dream Forge navigation and visual design intact.
