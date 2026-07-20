import os
import pickle
import numpy as np
from flask import Flask, request, render_template_string, jsonify

app = Flask(__name__)

# Model filename matching your pickle file
MODEL_FILE = 'Svm_model.pkl'
MODEL_PATH = os.path.join(os.path.dirname(__file__), MODEL_FILE)

# Load the SVM model safely using pickle
model = None
try:
    if os.path.exists(MODEL_PATH):
        with open(MODEL_PATH, 'rb') as f:
            model = pickle.load(f)
            print("Successfully loaded Svm_model.pkl via pickle!")
    else:
        print(f"Warning: {MODEL_FILE} not found at {MODEL_PATH}")
except Exception as e:
    print(f"Error loading pickle model: {e}")


# Single HTML Page Template with Built-in Styles & CSS Animations
HTML_TEMPLATE = """
<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>Student Performance Analytics</title>
  <script src="https://cdn.tailwindcss.com"></script>
  <link href="https://cdnjs.cloudflare.com/ajax/libs/font-awesome/6.4.0/css/all.min.css" rel="stylesheet">
  <style>
    @keyframes pulseGlow {
      0%, 100% { box-shadow: 0 0 15px rgba(99, 102, 241, 0.2); }
      50% { box-shadow: 0 0 30px rgba(99, 102, 241, 0.5); }
    }
    @keyframes slideUp {
      from { opacity: 0; transform: translateY(20px); }
      to { opacity: 1; transform: translateY(0); }
    }
    @keyframes popIn {
      0% { opacity: 0; transform: scale(0.9); }
      100% { opacity: 1; transform: scale(1); }
    }
    .animate-slide-up { animation: slideUp 0.6s cubic-bezier(0.16, 1, 0.3, 1) forwards; }
    .animate-pop-in { animation: popIn 0.4s cubic-bezier(0.16, 1, 0.3, 1) forwards; }
    .glow-effect { animation: pulseGlow 4s infinite ease-in-out; }
  </style>
</head>
<body class="bg-slate-950 text-slate-100 min-h-screen font-sans flex flex-col justify-between selection:bg-indigo-500 selection:text-white">

  <!-- Header -->
  <header class="border-b border-slate-800/80 bg-slate-900/60 backdrop-blur-md sticky top-0 z-50">
    <div class="max-w-6xl mx-auto px-6 py-4 flex items-center justify-between">
      <div class="flex items-center space-x-3">
        <div class="p-2.5 bg-gradient-to-tr from-indigo-600 to-violet-500 rounded-xl text-white shadow-lg shadow-indigo-500/30">
          <i class="fa-solid fa-graduation-cap text-xl"></i>
        </div>
        <div>
          <h1 class="text-lg font-bold tracking-tight text-white leading-none">Student Intelligence Portal</h1>
          <p class="text-xs text-slate-400 mt-0.5">SVM Predictive Analytics Engine</p>
        </div>
      </div>
      <div class="flex items-center space-x-2">
        <span class="inline-flex items-center gap-1.5 text-xs px-3 py-1 bg-indigo-500/10 text-indigo-400 border border-indigo-500/20 rounded-full font-medium">
          <span class="w-2 h-2 rounded-full bg-emerald-400 animate-ping"></span> Live Model
        </span>
      </div>
    </div>
  </header>

  <!-- Main Grid Container -->
  <main class="max-w-6xl mx-auto px-6 py-8 w-full grid grid-cols-1 lg:grid-cols-12 gap-8 items-start">
    
    <!-- Input Form Section -->
    <div class="lg:col-span-7 bg-slate-900/50 border border-slate-800 rounded-2xl p-6 sm:p-8 shadow-2xl backdrop-blur-xl animate-slide-up glow-effect">
      <h2 class="text-lg font-semibold mb-6 text-white flex items-center gap-2.5">
        <i class="fa-solid fa-sliders text-indigo-400"></i> Predictor Parameters
      </h2>

      <form id="prediction-form" class="space-y-4">
        
        <div class="grid grid-cols-1 sm:grid-cols-2 gap-4">
          <div>
            <label class="block text-xs font-medium text-slate-400 mb-1.5">Gender</label>
            <select name="gender" class="w-full bg-slate-950 border border-slate-800 rounded-xl px-3.5 py-2.5 text-sm text-slate-200 focus:border-indigo-500 focus:ring-1 focus:ring-indigo-500 transition outline-none">
              <option value="0">Female</option>
              <option value="1">Male</option>
            </select>
          </div>

          <div>
            <label class="block text-xs font-medium text-slate-400 mb-1.5">Age</label>
            <input type="number" name="age" value="18" min="10" max="100" class="w-full bg-slate-950 border border-slate-800 rounded-xl px-3.5 py-2.5 text-sm text-slate-200 focus:border-indigo-500 focus:ring-1 focus:ring-indigo-500 transition outline-none">
          </div>
        </div>

        <div class="grid grid-cols-1 sm:grid-cols-2 gap-4">
          <div>
            <label class="block text-xs font-medium text-slate-400 mb-1.5">Study Hours / Week</label>
            <input type="number" step="0.1" name="study_hours_per_week" value="12.5" class="w-full bg-slate-950 border border-slate-800 rounded-xl px-3.5 py-2.5 text-sm text-slate-200 focus:border-indigo-500 focus:ring-1 focus:ring-indigo-500 transition outline-none">
          </div>

          <div>
            <label class="block text-xs font-medium text-slate-400 mb-1.5">Attendance Rate (%)</label>
            <input type="number" step="0.1" name="attendance_rate" value="88.0" min="0" max="100" class="w-full bg-slate-950 border border-slate-800 rounded-xl px-3.5 py-2.5 text-sm text-slate-200 focus:border-indigo-500 focus:ring-1 focus:ring-indigo-500 transition outline-none">
          </div>
        </div>

        <div class="grid grid-cols-1 sm:grid-cols-3 gap-4">
          <div>
            <label class="block text-xs font-medium text-slate-400 mb-1.5">Parent Education</label>
            <select name="parent_education" class="w-full bg-slate-950 border border-slate-800 rounded-xl px-3 py-2.5 text-xs text-slate-200 focus:border-indigo-500 transition outline-none">
              <option value="0">High School</option>
              <option value="1">Bachelor's</option>
              <option value="2">Master's / Higher</option>
            </select>
          </div>

          <div>
            <label class="block text-xs font-medium text-slate-400 mb-1.5">Internet Access</label>
            <select name="internet_access" class="w-full bg-slate-950 border border-slate-800 rounded-xl px-3 py-2.5 text-xs text-slate-200 focus:border-indigo-500 transition outline-none">
              <option value="1">Yes</option>
              <option value="0">No</option>
            </select>
          </div>

          <div>
            <label class="block text-xs font-medium text-slate-400 mb-1.5">Extracurricular</label>
            <select name="extracurricular" class="w-full bg-slate-950 border border-slate-800 rounded-xl px-3 py-2.5 text-xs text-slate-200 focus:border-indigo-500 transition outline-none">
              <option value="1">Yes</option>
              <option value="0">No</option>
            </select>
          </div>
        </div>

        <div class="grid grid-cols-1 sm:grid-cols-2 gap-4">
          <div>
            <label class="block text-xs font-medium text-slate-400 mb-1.5">Previous Score</label>
            <input type="number" step="0.1" name="previous_score" value="75.0" class="w-full bg-slate-950 border border-slate-800 rounded-xl px-3.5 py-2.5 text-sm text-slate-200 focus:border-indigo-500 focus:ring-1 focus:ring-indigo-500 transition outline-none">
          </div>

          <div>
            <label class="block text-xs font-medium text-slate-400 mb-1.5">Final Score</label>
            <input type="number" step="0.1" name="final_score" value="82.0" class="w-full bg-slate-950 border border-slate-800 rounded-xl px-3.5 py-2.5 text-sm text-slate-200 focus:border-indigo-500 focus:ring-1 focus:ring-indigo-500 transition outline-none">
          </div>
        </div>

        <button type="submit" id="btn-submit" class="w-full mt-6 bg-gradient-to-r from-indigo-600 to-violet-600 hover:from-indigo-500 hover:to-violet-500 active:scale-[0.99] transition duration-200 text-white font-semibold py-3 rounded-xl shadow-lg shadow-indigo-600/25 flex items-center justify-center gap-2">
          <span>Evaluate Performance</span>
          <i class="fa-solid fa-arrow-right text-xs"></i>
        </button>
      </form>
    </div>

    <!-- Prediction Output Card -->
    <div class="lg:col-span-5 bg-slate-900/50 border border-slate-800 rounded-2xl p-6 sm:p-8 shadow-2xl backdrop-blur-xl animate-slide-up flex flex-col justify-between min-h-[460px]">
      <div>
        <h2 class="text-lg font-semibold mb-6 text-white flex items-center gap-2.5">
          <i class="fa-solid fa-chart-pie text-indigo-400"></i> Model Output
        </h2>

        <div id="result-container" class="min-h-[260px] flex flex-col justify-center items-center rounded-2xl bg-slate-950/80 border border-slate-800/80 p-6 text-center transition-all duration-300">
          <div class="w-16 h-16 rounded-2xl bg-indigo-500/10 border border-indigo-500/20 flex items-center justify-center text-indigo-400 text-2xl mb-4">
            <i class="fa-solid fa-microchip"></i>
          </div>
          <p class="text-slate-400 text-sm max-w-xs">Fill out student metric values and click evaluate to run real-time inference.</p>
        </div>
      </div>

      <div class="mt-6 pt-4 border-t border-slate-800/80 text-xs text-slate-500 flex justify-between items-center">
        <span>Classifier: RBF Kernel</span>
        <span class="font-mono text-slate-400">Svm_model.pkl</span>
      </div>
    </div>
  </main>

  <footer class="py-4 text-center text-xs text-slate-600 border-t border-slate-900">
    Deployed on Render Application Cloud
  </footer>

  <script>
    document.getElementById('prediction-form').addEventListener('submit', async (e) => {
      e.preventDefault();
      const formData = new FormData(e.target);
      const container = document.getElementById('result-container');

      // Loading state animation
      container.innerHTML = `
        <div class="animate-spin text-3xl text-indigo-400 mb-3">
          <i class="fa-solid fa-circle-notch"></i>
        </div>
        <p class="text-slate-300 text-sm font-medium">Running inference model...</p>
      `;

      try {
        const response = await fetch('/predict', {
          method: 'POST',
          body: formData
        });

        const data = await response.json();

        if (data.success) {
          const isHighPerformance = data.prediction === 1;
          container.innerHTML = `
            <div class="animate-pop-in flex flex-col items-center">
              <div class="w-20 h-20 rounded-2xl ${isHighPerformance ? 'bg-emerald-500/10 text-emerald-400 border border-emerald-500/30 shadow-lg shadow-emerald-500/10' : 'bg-amber-500/10 text-amber-400 border border-amber-500/30 shadow-lg shadow-amber-500/10'} flex items-center justify-center text-3xl mb-4">
                <i class="fa-solid ${isHighPerformance ? 'fa-award' : 'fa-triangle-exclamation'}"></i>
              </div>
              <h3 class="text-2xl font-bold ${isHighPerformance ? 'text-emerald-400' : 'text-amber-400'}">${data.result_text}</h3>
              <div class="mt-3 inline-flex items-center gap-2 px-3 py-1 bg-slate-900 border border-slate-800 rounded-lg text-xs font-mono text-slate-300">
                <span>Class ID:</span> 
                <span class="font-bold ${isHighPerformance ? 'text-emerald-400' : 'text-amber-400'}">${data.prediction}</span>
              </div>
            </div>
          `;
        } else {
          container.innerHTML = `
            <div class="text-rose-400 text-sm flex flex-col items-center gap-2">
              <i class="fa-solid fa-circle-xmark text-2xl"></i>
              <p>${data.error}</p>
            </div>
          `;
        }
      } catch (err) {
        container.innerHTML = `
          <div class="text-rose-400 text-sm flex flex-col items-center gap-2">
            <i class="fa-solid fa-wifi text-2xl"></i>
            <p>Server error or network failure.</p>
          </div>
        `;
      }
    });
  </script>
</body>
</html>
"""

@app.route('/', methods=['GET'])
def home():
    return render_template_string(HTML_TEMPLATE)

@app.route('/predict', methods=['POST'])
def predict():
    if model is None:
        return jsonify({
            'success': False,
            'error': f'Model file ({MODEL_FILE}) could not be loaded. Ensure it exists in the root directory.'
        }), 200

    try:
        # Extract features in the exact expected order matching training data
        gender = int(request.form.get('gender', 0))
        age = float(request.form.get('age', 0))
        study_hours = float(request.form.get('study_hours_per_week', 0))
        attendance = float(request.form.get('attendance_rate', 0))
        parent_edu = int(request.form.get('parent_education', 0))
        internet = int(request.form.get('internet_access', 0))
        extracurricular = int(request.form.get('extracurricular', 0))
        previous_score = float(request.form.get('previous_score', 0))
        final_score = float(request.form.get('final_score', 0))

        # Build feature array (1x9 matrix)
        features = np.array([[
            gender, age, study_hours, attendance,
            parent_edu, internet, extracurricular,
            previous_score, final_score
        ]])

        # Execute model prediction
        prediction = model.predict(features)[0]
        result_text = "High / Fast Learner Performance" if prediction == 1 else "Low / Slow Learner At-Risk"

        return jsonify({
            'success': True,
            'prediction': int(prediction),
            'result_text': result_text
        })

    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 400

if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5000))
    app.run(host='0.0.0.0', port=port, debug=False)
