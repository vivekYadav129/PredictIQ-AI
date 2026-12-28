from fastapi import FastAPI
from api.app import router

app = FastAPI(title="PredictIQ AI API",
              description="Portfolio demonstration of turbofan remaining useful life prediction. Not for operational aviation decisions.",
              version="2.0.0")
app.include_router(router)

@app.get("/")
def root():
    return {"message":"PredictIQ AI API is running"}

@app.get("/health")
def health():
    return {"status":"ok"}
