from pathlib import Path
import joblib

from .preprocess import preprocess

MODEL_PATH = Path(__file__).parent / "salary_model.pkl"

TEST_MAE = 11390

model = joblib.load(MODEL_PATH)


def inference(data):
    prediction = float(model.predict(preprocess(data))[0])

    low = max(prediction - TEST_MAE, 0)
    high = prediction + TEST_MAE

    return prediction, low, high