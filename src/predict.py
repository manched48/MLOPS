import pickle
import numpy as np

# Load model
with open("models/model.pkl", "rb") as f:
    model = pickle.load(f)

# Sample prediction
sample = np.array([[2.0, 3.0]])
prediction = model.predict(sample)

print("Prediction:", prediction)
