# Deploy the public PredictIQ AI demo

This free/low-cost deployment mode hosts the existing Streamlit UI and runs inference directly in the app process. The full FastAPI + database application remains available for local development; it is **not** a public API deployment. Visitor histories are per-session and not stored in a shared database. The demo does not use or contact the upstream author's hosted service.

## Prepare trusted models
From the root of your own Git repository (after pulling the cloud demo commit):
```powershell
New-Item -ItemType Directory -Force .\cloud_demo\weights
Copy-Item ".\models\PredictIQ XGBoost - FD001.pkl" .\cloud_demo\weights\
Copy-Item ".\models\PredictIQ Ridge - FD001.pkl" .\cloud_demo\weights\
git add cloud_demo/weights
git commit -m "Publish independently trained FD001 demo models"
git push origin main
```
Do not copy upstream models, private history, credentials or MLflow databases. Pickle/joblib is only safe for trusted artifacts you trained yourself. Review the staged files and size before publishing. The cloud requirements pin Python packages to the locally reported training versions, so select Python 3.11 at deployment.

## Streamlit Community Cloud
Sign in to https://share.streamlit.io/ with your own GitHub account and authorize the specific repository if asked. Create app → existing app → choose:
- Repository: vivekYadav129/PredictIQ-AI
- Branch: main
- Main file: cloud_demo/app.py
- App URL (if available): predictiq-vivek
- Advanced settings: Python 3.11

Click Deploy and monitor the logs until the interface opens. No FastAPI URL setting or database credentials are necessary for this demo. The proposed hostname must be available and the deployment is not live until Community Cloud confirms it.

## Verify
- Select PredictIQ XGBoost - FD001 and run sample prediction for engine 50.
- Confirm Model evaluation lists the independent metrics from reports/.
- Download CSV and HTML reports; check session-only history.
- Open another private/incognito browser session and verify that its history starts empty.

Public demo limitations: uploaded CSV/TXT files limited to 2 MiB and 5,000 rows, optional SHAP up to 500 input rows, history resets when browser session ends. No validated risk probability, no real maintenance or aviation decisions. Community Cloud can sleep or impose resource limits; performance and dependencies must be verified in the deployed environment.
