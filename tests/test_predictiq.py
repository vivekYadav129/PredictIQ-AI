import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import joblib
import numpy as np
import pandas as pd
from fastapi.testclient import TestClient
from src.data_schema import COLUMNS, validate_sensor_frame
from src.data_preprocessing import load_config
from src.feature_engineering import build_features
from src.diagnostics import risk_band, summarize_predictions
from src.train import build_model, train
from src.evaluate import nasa_asymmetric_score
from api.main import app


def sample_frame(engines=2, cycles=12):
    rows=[]
    for engine in range(1,engines+1):
        for cycle in range(1,cycles+1):
            rows.append([engine,cycle,0.,0.1,100.,*[float(engine*i+cycle*.2+i*.01) for i in range(1,22)]])
    return pd.DataFrame(rows,columns=COLUMNS)


class Tests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.models = self.root/"models";self.models.mkdir()
        self.env = patch.dict(os.environ,{"PREDICTIQ_MODELS_DIR":str(self.models),
                                         "PREDICTIQ_HISTORY_PATH":str(self.root/"history.sqlite")},
                              clear=False)
        self.env.start()
        self.db = os.environ.pop("PREDICTIQ_DATABASE_URL",None)
        self.name="Test Ridge - FD001"
        self.frame=sample_frame()
        features=build_features(self.frame,load_config())
        X=features.drop(columns="engine_id")
        pipeline=build_model("Ridge",{"alpha":1.0})
        pipeline.fit(X, np.arange(len(X),dtype=float))
        joblib.dump(pipeline,self.models/f"{self.name}.pkl")
        self.client=TestClient(app)

    def tearDown(self):
        self.env.stop()
        self.tmp.cleanup()

    def post(self, frame, **params):
        return self.client.post("/predict",params={"engine_id":1,"model_name":self.name,**params},
                                json=frame.to_dict(orient="list"))

    def test_model_listing_and_health(self):
        (self.models/"extra.txt").write_text("not a model")
        self.assertEqual(self.client.get("/health").status_code,200)
        self.assertEqual(self.client.get("/models").json(),[self.name])

    def test_sorted_multi_engine_prediction_alignment(self):
        res=self.post(self.frame.sample(frac=1,random_state=42))
        self.assertEqual(res.status_code,200,res.text)
        out=pd.DataFrame(res.json()["df_pred"])
        self.assertEqual(out.cycle.tolist(),list(range(6,13)))
        self.assertEqual(out.engine_id.tolist(),[1]*7)
        self.assertTrue((out.predicted_RUL>=0).all())

    def test_duplicate_and_invalid_inputs(self):
        frame=pd.concat([self.frame,self.frame.iloc[[0]]])
        self.assertEqual(self.post(frame).status_code,422)
        frame=self.frame.copy()
        frame["s1"]=frame.s1.astype(object);frame.loc[1,"s1"]="bad"
        self.assertEqual(self.post(frame).status_code,422)

    def test_unknown_missing_gap(self):
        self.assertEqual(self.post(self.frame,engine_id=999).status_code,422)
        self.assertEqual(self.post(self.frame,model_name="../unsafe").status_code,404)
        self.assertEqual(self.post(self.frame.drop(index=2)).status_code,422)

    def test_csv_txt_and_history(self):
        params={"model_name":self.name,"engine_id":1}
        csv=self.frame.to_csv(index=False).encode()
        txt=self.frame.to_csv(index=False,header=False,sep=" ").encode()
        for name,content in [("sensor.csv",csv),("sensor.txt",txt)]:
            res=self.client.post("/predict_from_uploaded_file",params=params,files={"file":(name,content)})
            self.assertEqual(res.status_code,200,res.text)
        history=self.client.get("/history").json()
        self.assertEqual(len(history),2)
        self.assertEqual(history[0]["engine_id"],1)

    def test_history_failure_does_not_lose_prediction(self):
        with patch("api.app.save_prediction", side_effect=RuntimeError("Unavailable")):
            with self.assertLogs("api.app", level="ERROR"):
                res=self.post(self.frame)
        self.assertEqual(res.status_code,200,res.text)
        self.assertIn("history_warning",res.json())
        self.assertIn("df_pred",res.json())

    def test_shap_failure_does_not_lose_prediction(self):
        res=self.post(self.frame,include_shap=True)
        self.assertEqual(res.status_code,200,res.text)
        self.assertIn("shap_warning",res.json())

    def test_short_selected_engine(self):
        frame=pd.concat([self.frame[self.frame.engine_id.eq(1)].head(4),self.frame[self.frame.engine_id.eq(2)]])
        self.assertEqual(self.post(frame).status_code,422)

    def test_diagnostic_thresholds_and_score(self):
        self.assertEqual([risk_band(x) for x in [0,30,30.1,60,60.1]],["Elevated","Elevated","Watch","Watch","Lower"])
        frame=pd.DataFrame({"engine_id":[1,1,1],"cycle":[1,2,3],"predicted_RUL":[50,49,52]})
        self.assertEqual(summarize_predictions(frame)["upward_steps"],1)
        self.assertEqual(nasa_asymmetric_score([10],[10]),0)
        self.assertGreater(nasa_asymmetric_score([10],[15]),nasa_asymmetric_score([10],[5]))

    def test_training_evaluation_with_synthetic_engines(self):
        cfg=load_config()
        cfg["data"]["raw_path"]=str(self.root)
        cfg["mlflow"]["artifact"]=str(self.root/"artifacts")
        for kind in ("train","test"):
            sample_frame(engines=4,cycles=15).to_csv(self.root/f"{kind}_FD001.txt",header=False,index=False,sep=" ")
        (self.root/"RUL_FD001.txt").write_text("2\n3\n4\n5\n")
        result=train(cfg,"FD001","Ridge",trials=0,folds=2,tracking=False)
        self.assertEqual(result["test_engines"],4)
        self.assertTrue(np.isfinite(result["test_last_rmse"]))
        self.assertTrue((self.models/"PredictIQ Ridge - FD001.pkl").exists())
        self.assertTrue((self.root/"artifacts"/"predictiq_metrics"/"PredictIQ Ridge - FD001.json").exists())

if __name__=="__main__":
    unittest.main()
