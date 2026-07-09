import pandas as pd
import joblib

model = joblib.load("knn_model.pkl")
scaler = joblib.load("scaler.pkl")

sample = pd.DataFrame([{
    "hair":1,
    "feathers":0,
    "eggs":0,
    "milk":1,
    "airborne":0,
    "aquatic":0,
    "predator":1,
    "toothed":1,
    "backbone":1,
    "breathes":1,
    "venomous":0,
    "fins":0,
    "legs":4,
    "tail":1,
    "domestic":0,
    "catsize":1
}])

sample = scaler.transform(sample)

prediction = model.predict(sample)

print("Predicted Animal Class:", prediction[0])