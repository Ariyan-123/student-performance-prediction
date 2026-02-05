import joblib
import pandas as pd

# Load model and scaler
model = joblib.load("student_performance_model.pkl")
scaler = joblib.load("scaler.pkl")

print("Student Performance Prediction System")
print("-------------------------------------")

# Example input (same structure as training data AFTER encoding)
# NOTE: For now we use average values from dataset to avoid mismatch
# Later we’ll build a proper UI

sample_input = pd.DataFrame([scaler.mean_], columns=None)

# Predict
prediction = model.predict(sample_input)

print(f"Predicted Final Grade (G3): {prediction[0]:.2f}")
