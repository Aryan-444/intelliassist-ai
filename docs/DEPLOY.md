# Deployment Guide — IntelliAssist AI

This guide covers deploying **IntelliAssist AI** so it is accessible from anywhere via a public URL.

> **Never commit API keys** (`.env` or `.streamlit/secrets.toml`) to GitHub. Configure secrets strictly in your hosting provider's dashboard.

---

## 1. Streamlit Community Cloud (Primary — Free Tier)

1. **Push to GitHub**:
   Ensure `app.py`, `requirements.txt`, `packages.txt`, `runtime.txt`, `.streamlit/config.toml`, and `data/sample_docs/` are pushed to a public or private GitHub repository.
2. **Create App**:
   Go to [share.streamlit.io](https://share.streamlit.io) -> **New app** -> select your GitHub repository, branch (`main`), and main file path `app.py`.
3. **Advanced Settings**:
   - Python version: **3.11** (matches `runtime.txt`).
4. **Configure Secrets**:
   Open **App Settings -> Secrets** and paste (using `.streamlit/secrets.toml.example` as a template):
   ```toml
   LLM_PROVIDER = "gemini"
   GOOGLE_API_KEY = "your-actual-google-api-key"
   GEMINI_MODEL = "gemini-3.5-flash-lite"
   PROFILE = "lite"
   VECTOR_DB = "faiss"
   ```
   *(Optionally add `OPENAI_API_KEY` and `OPENAI_MODEL` if you want to switch providers in the sidebar.)*
5. **Deploy**: Click **Deploy!**. Streamlit Cloud installs `packages.txt` (`ffmpeg`, `libsndfile1`) and `requirements.txt` (CPU-only PyTorch, FAISS, MiniLM, DistilBERT). Keep `PROFILE = "lite"` to stay comfortably inside the ~1 GB RAM budget.

---

## 2. Render (Primary — Docker Web Service)

1. **Connect Repository**:
   Log in to [dashboard.render.com](https://dashboard.render.com) -> **New + -> Blueprint** (or **Web Service**) -> connect your GitHub repo.
2. **Blueprint (`render.yaml`)**:
   Render detects `render.yaml` automatically:
   - Runtime: `docker` using `./Dockerfile`
   - Start command: `streamlit run app.py --server.port $PORT --server.address 0.0.0.0 --server.headless true`
   - Health check: `/_stcore/health`
3. **Environment Variables**:
   In Render -> **Environment**, add your secret keys:
   - `GOOGLE_API_KEY` (and/or `OPENAI_API_KEY`)
   - Verify `GEMINI_MODEL` (default `gemini-3.5-flash-lite`), `OPENAI_MODEL` (default `gpt-4o-mini`), `PROFILE=lite`, `VECTOR_DB=faiss`.
4. **RAM Tip**: Render's free tier provides 512 MB RAM. Keep `PROFILE=lite` and `VECTOR_DB=faiss`, and use **Clear index** in the sidebar when switching large document batches.

---

## 3. Hugging Face Spaces (Optional Bonus — Docker SDK)

See [DEPLOY_HF.md](DEPLOY_HF.md) for full instructions on deploying via Docker SDK (`app_port: 7860`) and automating sync with `.github/workflows/sync_to_hf.yml`.
