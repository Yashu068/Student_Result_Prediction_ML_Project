from flask import Flask, request, render_template
import joblib
import numpy as np

# Flask app initialize
app = Flask(__name__)

# Model aur scaler load karna
model = joblib.load("student_model.pkl")
scaler = joblib.load("scaler.pkl")

@app.route('/')
def home():
    return render_template("index.html")  # frontend page

@app.route('/predict', methods=['POST'])
def predict():
    # Form se data lena
    study_hours = float(request.form['study_hours'])
    attendance = float(request.form['attendance'])
    past_scores = float(request.form['past_scores'])
    interaction = study_hours * attendance  # interaction feature

    # Data ko scaler se transform karna
    input_data = np.array([[study_hours, attendance, past_scores, interaction]])
    # import pandas as pd

    # input_data = pd.DataFrame([{
    #     'Study_Hours_per_Week': study_hours,
    #     'Attendance_Rate': attendance,
    #     'Past_Exam_Scores': past_scores,
    #     'Study_Attendance_Interaction': interaction
    # }])

    input_data_scaled = scaler.transform(input_data)

    # Prediction
    prediction = model.predict(input_data_scaled)[0]
    result = "Pass ✅" if prediction == 1 else "Fail ❌"

    return render_template("index.html", prediction_text=f"Prediction: {result}")

if __name__ == "__main__":
    app.run(debug=True)
