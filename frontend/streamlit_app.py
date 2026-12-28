"""PredictIQ AI — a local-first portfolio dashboard."""
import html
import json
import os
from pathlib import Path
import pandas as pd
import requests
import streamlit as st
import plotly.express as px

PUBLIC_DEMO = os.environ.get("PREDICTIQ_PUBLIC_DEMO", "") == "1"
ROOT = os.environ.get("PREDICTIQ_API_URL", "http://127.0.0.1:8000").rstrip("/")
SAMPLE = json.loads((Path(__file__).parent/"sample_data.json").read_text())

st.set_page_config(page_title="PredictIQ AI", page_icon="⚙️", layout="wide")
st.markdown("""<style>
.block-container {max-width: 1320px; padding-top:2.5rem}
[data-testid="stMetric"] {border:1px solid rgba(128,128,128,.28); border-radius:12px; padding:16px; }
</style>""", unsafe_allow_html=True)

def request(method, path, **kwargs):
    if PUBLIC_DEMO:
        from cloud_demo.adapter import dispatch
        return dispatch(method, path, st.session_state, **kwargs)
    response = requests.request(method, f"{ROOT}{path}", timeout=(5,90), **kwargs)
    if not response.ok:
        try: detail = response.json().get("detail", response.reason)
        except ValueError: detail = response.reason
        raise ValueError(f"API {response.status_code}: {detail}")
    return response.json()

def model_origin(name):
    return "Locally trained PredictIQ model" if name.startswith("PredictIQ ") else "Upstream model"

def html_report(result, predictions):
    s = result["summary"]
    name = html.escape(result["model_name"])
    body = predictions[["engine_id","cycle","predicted_RUL"]].to_html(index=False, escape=True, float_format=lambda f:f"{f:.2f}")
    return f"""<!doctype html><html lang="en"><meta charset="utf-8"><title>PredictIQ diagnostic report</title>
<style>body{{font:16px system-ui;max-width:900px;margin:48px auto;padding:12px;color:#172b3d}}table{{border-collapse:collapse;width:100%}}th,td{{border:1px solid #cbd5e1;padding:10px;text-align:right}}th{{background:#eef2ff}}h1{{color:#0d5368}}.note{{color:#5b6471}}</style>
<h1>PredictIQ AI · Diagnostic summary</h1><p class="note">Model: {name} · {html.escape(model_origin(result["model_name"]))}</p>
<h2>Engine {s["engine_id"]} / cycle {s["cycle"]}</h2>
<p>Estimated remaining life: <strong>{s["latest_rul"]:.2f} cycles</strong> · Demonstration risk band: <strong>{html.escape(s["risk_band"])}</strong></p>
<p>Upward prediction steps: {s["upward_steps"]} across {s["prediction_count"]} predictions.</p>
{body}
<p class="note">Educational demonstration using simulated NASA C-MAPSS sensor data. The risk bands are illustrative thresholds, not operational or airworthiness criteria. Predictions are not guarantees.</p></html>"""

def render_result(result):
    pred = pd.DataFrame(result["df_pred"]).sort_values("cycle")
    s = result["summary"]
    st.subheader(f"Engine {s['engine_id']} · prediction result")
    st.caption(f"{result['model_name']} — {model_origin(result['model_name'])}")
    a,b,c,d = st.columns(4)
    a.metric("Remaining useful life", f"{s['latest_rul']:.1f} cycles")
    b.metric("Current cycle", s["cycle"])
    c.metric("Demo risk band", s["risk_band"])
    d.metric("Upward prediction steps", s["upward_steps"])
    if s["upward_steps"]:
        st.warning("The model's remaining-life estimate increased in some steps. Predictions can fluctuate; this is a consistency diagnostic, not a measured increase in actual life.")
    if result.get("history_warning"):
        st.warning(result["history_warning"])
    if result.get("shap_warning"):
        st.info(result["shap_warning"])
    chart = px.line(pred, x="cycle", y="predicted_RUL", markers=True,
                    labels={"cycle":"Operating cycle","predicted_RUL":"Predicted RUL (cycles)"},
                    color_discrete_sequence=["#0d9488"])
    chart.update_layout(height=380, margin=dict(l=12,r=12,t=20,b=12))
    st.plotly_chart(chart, use_container_width=True)
    st.caption("The plotted line contains model estimates only, not observed ground truth.")
    x,y=st.columns([2,1])
    with x:
        st.dataframe(pred[["engine_id","cycle","predicted_RUL"]],hide_index=True,use_container_width=True)
    with y:
        st.download_button("Download predictions (CSV)",pred.to_csv(index=False).encode(),
                           "predictiq-predictions.csv","text/csv",use_container_width=True)
        st.download_button("Download diagnostic report (HTML)",html_report(result,pred),
                           "predictiq-report.html","text/html",use_container_width=True)
    if result.get("shap_data"):
        data=result["shap_data"]
        values=pd.DataFrame({"feature":data["feature_names"],"effect":data["shap_values"][-1]})
        values=values.assign(abs_effect=values.effect.abs()).nlargest(12,"abs_effect").sort_values("effect")
        st.subheader("Model explanation · latest prediction")
        fig=px.bar(values,x="effect",y="feature",orientation="h",color="effect",
                   color_continuous_scale=["#dc2626","#f1f5f9","#0d9488"],color_continuous_midpoint=0,
                   labels={"effect":"Contribution to raw model output","feature":"Feature"})
        fig.update_layout(height=420,coloraxis_showscale=False)
        st.plotly_chart(fig,use_container_width=True)
        st.caption(f"SHAP base value: {data['base_value']:.2f}. Contributions describe the raw model output, before nonnegative clipping.")
    with st.expander("Full sensor results"):
        st.dataframe(pred,use_container_width=True,hide_index=True)

st.sidebar.title("PredictIQ AI")
st.sidebar.caption("Engine health analytics")
st.sidebar.markdown("**Inference service**" if PUBLIC_DEMO else "**Backend**")
if PUBLIC_DEMO:
    st.sidebar.info("Hosted demo · in-process inference")
else:
    st.sidebar.code(ROOT)
try:
    models=request("GET","/models")
    st.sidebar.success("Demo ready" if PUBLIC_DEMO else "API connected")
except (requests.RequestException, ValueError) as e:
    st.sidebar.error("API unavailable")
    st.error(str(e))
    st.info("Check the owner’s deployment logs." if PUBLIC_DEMO else "Start the FastAPI server from the project directory, then refresh.")
    st.stop()

st.title("Engine health dashboard")
st.caption("Predict remaining useful life from simulated turbofan sensor readings.")
st.caption("Portfolio research demonstration — not for operational aviation or maintenance decisions.")
if PUBLIC_DEMO:
    st.caption("Hosted demo: trusted, independently trained models only. History is private to this browser session and is not retained after the session ends.")
prediction_tab,history_tab,metrics_tab=st.tabs(["Predict", "History", "Model evaluation"])
with prediction_tab:
    if not models:
        st.warning("The owner has not published the trained demo models yet." if PUBLIC_DEMO else "No local models found. Restore trusted upstream models or train a PredictIQ model first.")
    else:
        preferred=next((i for i,m in enumerate(models) if m.startswith("PredictIQ XGBoost")),0)
        a,b,c=st.columns([2,1,1])
        model=a.selectbox("Model",models,index=preferred)
        engine_id=b.number_input("Engine ID",min_value=1,value=50,step=1)
        include_shap=c.checkbox("Explain prediction (SHAP)")
        st.caption(model_origin(model))
        mode=st.radio("Sensor data source",["Sample / manual input","Upload CSV or TXT"],horizontal=True)
        params={"engine_id":int(engine_id),"model_name":model,"include_shap":include_shap}
        if mode=="Sample / manual input":
            sample=st.data_editor(pd.DataFrame(SAMPLE),num_rows="dynamic",hide_index=True,use_container_width=True,key="sensor_editor")
            if st.button("Predict remaining life",type="primary"):
                try:
                    with st.spinner("Running local inference…"):
                        st.session_state["prediction"]=request("POST","/predict",params=params,json=sample.to_dict(orient="list"))
                except (ValueError,requests.RequestException) as e:
                    st.session_state.pop("prediction",None)
                    st.error(str(e))
        else:
            uploaded=st.file_uploader("Upload a C-MAPSS sensor file",type=["csv","txt"],help="26 columns; selected engine must have at least six consecutive cycles. Public demo limit: 2 MiB and 5,000 rows." if PUBLIC_DEMO else "26 columns; selected engine must have at least six consecutive cycles.")
            if st.button("Predict remaining life",type="primary",disabled=uploaded is None):
                try:
                    with st.spinner("Running local inference…"):
                        st.session_state["prediction"]=request("POST","/predict_from_uploaded_file",params=params,
                                                               files={"file":(uploaded.name,uploaded.getvalue(),"application/octet-stream")})
                except (ValueError,requests.RequestException) as e:
                    st.session_state.pop("prediction",None)
                    st.error(str(e))
        st.caption("Demo bands: ≤30 cycles elevated, 31–60 watch, above 60 lower. Thresholds are illustrative only.")
    if st.session_state.get("prediction"):
        render_result(st.session_state["prediction"])
with history_tab:
    st.subheader("Recent predictions")
    if PUBLIC_DEMO:
        st.caption("Only predictions made in this session are shown.")
    if st.button("Refresh history"): pass
    try:
        history=pd.DataFrame(request("GET","/history"))
        if history.empty: st.info("No saved predictions yet.")
        else:
            st.dataframe(history.drop(columns=["id"],errors="ignore"),hide_index=True,use_container_width=True)
            st.download_button("Export history CSV",history.to_csv(index=False).encode(),"predictiq-history.csv","text/csv")
    except (ValueError,requests.RequestException) as e: st.error(str(e))
with metrics_tab:
    st.subheader("Independently trained model results")
    st.caption("CV uses separate engine groups; official test metrics are evaluated after training on uncapped true RUL. Compare only models using the same dataset and evaluation protocol.")
    try:
        reports=pd.DataFrame(request("GET","/benchmarks"))
        if reports.empty: st.info("No independent evaluation results yet. Train a model to populate this view.")
        else:
            cols=["model_name","dataset","cv_rmse_capped_target","test_last_rmse","test_last_mae","test_last_nasa_score","test_engines","trained_at"]
            st.dataframe(reports[[c for c in cols if c in reports]],hide_index=True,use_container_width=True)
            dataset=st.selectbox("Compare models on dataset",sorted(reports.dataset.unique()))
            filtered=reports[reports.dataset.eq(dataset)]
            fig=px.bar(filtered,x="model_name",y="test_last_rmse",color_discrete_sequence=["#0d9488"],
                       labels={"model_name":"Model","test_last_rmse":"Last-cycle test RMSE (cycles)"})
            st.plotly_chart(fig,use_container_width=True)
    except (ValueError,requests.RequestException) as e: st.error(str(e))

st.divider()
st.caption("Original MIT-licensed project: Ajaz Hussain Siddiqui / cmapss-rul-mlops. Data source: NASA C-MAPSS. PredictIQ AI is an extension.")
