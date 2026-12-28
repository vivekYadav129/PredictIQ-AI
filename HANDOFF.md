# Continuing this project with another coding assistant

You are developing PredictIQ AI, an attributed open-source extension for your AI/ML portfolio. The original GitHub project is https://github.com/ajazhussainsiddiqui/cmapss-rul-mlops (MIT). Do not remove copyright or invent resume achievements.

## Current status
- Original user project on Windows: D:\downloads\cmapss-rul-mlops.
- Original local FastAPI docs and Streamlit dashboard worked. The frontend was switched from the author's remote service to localhost.
- Python 3.11 virtual environment and original dependencies installed. New requirements must be checked after applying this update.
- Updated source code was syntax-checked and unit/integration tests were executed with synthetic rows in the assistant's environment. Actual C-MAPSS data and model binaries were not uploaded. No verified new XGBoost or NASA evaluation metrics yet.
- Next: overlay the update, reinstall requirements and run tests on Windows. Train Ridge and XGBoost, inspect MLflow and the JSON metric reports, restart servers, run sample predictions with the newly trained model, and confirm history and report export. PostgreSQL and SHAP have not yet been tested on the target laptop. Do not deploy publicly without auth/storage and input-limit improvements.

## Prompt to paste into a coding agent

Inspect this local repository as an AI/ML mentor. Continue from README.md and HANDOFF.md, preserve the original license and existing data/models, and use Python 3.11 in .venv. Verify the local test suite, train the CPU Ridge and XGBoost models on NASA FD001, debug failures without silently changing evaluation protocols, log real metric values, verify prediction/history/report features, review the Streamlit UI and optional PostgreSQL configuration. Explain changes concisely, never fabricate metrics, and do not push or deploy without my approval. Keep the Git history meaningful and cite the original work. Help me prepare honest portfolio and resume bullet points only after successful verification.
