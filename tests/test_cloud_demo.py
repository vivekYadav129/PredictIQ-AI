"""Cloud demo adapter tests; no external service needed."""
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import joblib
import numpy as np
import pandas as pd
from cloud_demo.adapter import dispatch
from src.data_preprocessing import load_config
from src.feature_engineering import build_features
from src.train import build_model

class CloudDemoTest(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.root=Path(self.tmp.name)
        self.name="PredictIQ Ridge - FD001"
        self.frame=pd.DataFrame(json.loads((Path(__file__).resolve().parents[1]/"frontend"/"sample_data.json").read_text()))
        featured=build_features(self.frame,load_config())
        X=featured.drop(columns="engine_id")
        pipeline=build_model("Ridge",{"alpha":1})
        pipeline.fit(X,np.arange(len(X))+40.)
        joblib.dump(pipeline,self.root/f"{self.name}.pkl")
        (self.root/"Unapproved.pkl").write_text("This should never be loaded")
        self.patch=patch.dict(os.environ,{"PREDICTIQ_MODELS_DIR":str(self.root)})
        self.patch.start()
        self.params={"engine_id":50,"model_name":self.name}

    def tearDown(self):
        self.patch.stop()
        self.tmp.cleanup()

    def test_only_approved_models_visible(self):
        self.assertEqual(dispatch("GET","/models",{}),[self.name])
        with self.assertRaises(ValueError):
            dispatch("POST","/predict",{},params={**self.params,"model_name":"Unapproved"},json=self.frame.to_dict(orient="list"))

    def test_predictions_and_session_isolation(self):
        first,second={},{}
        result=dispatch("POST","/predict",first,params=self.params,json=self.frame.to_dict(orient="list"))
        self.assertEqual(result["summary"]["prediction_count"],3)
        self.assertEqual(len(dispatch("GET","/history",first)),1)
        self.assertEqual(dispatch("GET","/history",second),[])

    def test_csv_upload_and_limit(self):
        content=self.frame.to_csv(index=False).encode()
        result=dispatch("POST","/predict_from_uploaded_file",{},params=self.params,files={"file":("data.csv",content,"text/csv")})
        self.assertEqual(result["summary"]["cycle"],139)
        with self.assertRaises(ValueError):
            dispatch("POST","/predict_from_uploaded_file",{},params=self.params,files={"file":("data.csv",b"x"*2097153,"text/csv")})
