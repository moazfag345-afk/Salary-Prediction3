from pathlib import Path
import joblib

from .preprocess import preprocess_data

MODEL_PATH = Path(__file__).parent / "salary_model.pkl"

TEST_MAE = 5905.59

model = joblib.load(MODEL_PATH)


def inference(data):
    input_data = preprocess_data(data)

    prediction = float(model.predict(input_data)[0])

    low = max(prediction - TEST_MAE, 0)
    high = prediction + TEST_MAE

    return prediction, low, high
