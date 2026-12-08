# Optional Bonus: Hugging Face Spaces Deployment (Docker SDK)

> **Note:** Hugging Face Spaces Docker hosting or persistent compute tiers may require a paid plan depending on current HF quota/policy. Use Streamlit Community Cloud or Render (`docs/DEPLOY.md`) as your primary free-tier targets.

## Manual Space Setup
1. Create a new Space on [huggingface.co/new-space](https://huggingface.co/new-space) and choose **Docker** SDK (blank).
2. In the Space's **Settings -> Variables and secrets**, add:
   - Secrets: `GOOGLE_API_KEY` (and optionally `OPENAI_API_KEY`)
   - Variables: `GEMINI_MODEL=gemini-3.5-flash-lite`, `OPENAI_MODEL=gpt-4o-mini`, `PROFILE=lite`, `VECTOR_DB=faiss`, `PORT=7860`
3. Note that `Dockerfile` already starts Streamlit with `--server.enableXsrfProtection=false --server.enableCORS=false` for iframe compatibility inside Hugging Face Spaces.

## Automated GitHub Actions Sync
The workflow `.github/workflows/sync_to_hf.yml` swaps `README.md` with `docs/README_HF.md` (which contains the required HF YAML header `sdk: docker`, `app_port: 7860`) on push to `main` inside the CI runner only, keeping your main GitHub `README.md` clean.

To enable it in your GitHub repository:
1. Add GitHub Secret `HF_TOKEN` (a Hugging Face Write access token).
2. Add GitHub Variable `HF_SPACE_REPO` in the format `<your-hf-username>/<your-space-name>`.
