import os
import joblib
import numpy as np
from flask import Flask, render_template, request, jsonify

app = Flask(__name__)

# Load the trained SVM model
MODEL_PATH = os.path.join(os.path.dirname(__file__), 'model.pkl')

try:
    model = joblib.load(MODEL_PATH)
except Exception as e:
    model = None
    print(f"Error loading model: {e}")

@app.route('/', methods=['GET'])
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if not model:
        return jsonify({'error': 'Model file not loaded.'}), 500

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

        # Model prediction
        prediction = model.predict(features)[0]
        
        # Binary prediction mapping
        result_text = "High / Pass Performance" if prediction == 1 else "Low / At-Risk Performance"
        badge_type = "success" if prediction == 1 else "warning"

        return jsonify({
            'success': True,
            'prediction': int(prediction),
            'result_text': result_text,
            'badge_type': badge_type
        })

    except Exception as e:
        return jsonify({'error': str(e)}), 400

if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5000))
    app.run(host='0.0.0.0', port=port, debug=False)
