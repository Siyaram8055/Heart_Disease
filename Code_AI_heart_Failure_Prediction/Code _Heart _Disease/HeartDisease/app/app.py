from flask import Flask, render_template, request
import pandas as pd
import pickle

app = Flask(__name__)

# Load trained model and scaler
MODEL_PATH = "xgb_heart_disease_model.pkl"
SCALER_PATH = "scaler.pkl"
CATEGORY_MAPPINGS = {
    "Sex": {"M": 1, "F": 0},
    "ChestPainType": {"ATA": 0, "NAP": 1, "ASY": 2, "TA": 3},
    "RestingECG": {"Normal": 0, "ST": 1, "LVH": 2},
    "ExerciseAngina": {"N": 0, "Y": 1},
    "ST_Slope": {"Up": 0, "Flat": 1, "Down": 2}
}

with open(MODEL_PATH, "rb") as file:
    model = pickle.load(file)

with open(SCALER_PATH, "rb") as file:
    scaler = pickle.load(file)

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    input_data = {key: request.form[key] for key in request.form}

    # Convert categorical values
    for col, mapping in CATEGORY_MAPPINGS.items():
        input_data[col] = mapping.get(input_data[col], -1)  # Default to -1 if not found

    # Convert to DataFrame and order columns
    input_df = pd.DataFrame([input_data])
    input_df = input_df.astype(float)  # Convert all values to float
    input_df_scaled = scaler.transform(input_df)

    # Predict
    prediction = model.predict(input_df_scaled)[0]
    result = "Heart Disease Detected" if prediction == 1 else "No Heart Disease"

    return render_template("result.html", prediction=result)

if __name__ == "__main__":
    app.run(debug=True, use_reloader=False)
