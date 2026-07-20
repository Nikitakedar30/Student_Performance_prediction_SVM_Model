import os
import joblib
import numpy as np
from flask import Flask, render_template, request, jsonify

app = Flask(__name__)

# Corrected filename to match your upload
MODEL_PATH = os.path.join(os.path.dirname(__file__), 'Svm_model.pkl')

# Safely attempt to load the model
try:
    model = joblib.load(MODEL_PATH)
    print("Model loaded successfully!")
except Exception as e:
    model = None
    print(f"CRITICAL ERROR loading model: {e}")

@app.route('/', methods=['GET'])
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if model is None:
        return jsonify({
            'success': False, 
            'error': 'Model file could not be loaded on the server. Please check Render logs.'
        }), 200  # Return 200 so the UI displays the error message gracefully

    try:
        # Extract features in exact expected order (9 features)
        gender = int(request.form.get('gender', 0))
        age = float(request.form.get('age', 0))
        study_hours = float(request.form.get('study_hours_per_week', 0))
        attendance = float(request.form.get('attendance_rate', 0))
        parent_edu = int(request.form.get('parent_education', 0))
        internet = int(request.form.get('internet_access', 0))
        extracurricular = int(request.form.get('extracurricular', 0))
        previous_score = float(request.form.get('previous_score', 0))
        final_score = float(request.form.get('final_score', 0))

        # Build numpy array
        features = np.array([[
            gender, age, study_hours, attendance, 
            parent_edu, internet, extracurricular, 
            previous_score, final_score
        ]])

        prediction = model.predict(features)[0]
        result_text = "High / Pass Performance" if prediction == 1 else "Low / At-Risk Performance"
        badge_type = "success" if prediction == 1 else "warning"

        return jsonify({
            'success': True,
            'prediction': int(prediction),
            'result_text': result_text,
            'badge_type': badge_type
        })

    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 400

if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5000))
    app.run(host='0.0.0.0', port=port, debug=False)
