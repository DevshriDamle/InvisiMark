# app.py
from flask import Flask, render_template, request, redirect, url_for
from werkzeug.utils import secure_filename
import os
from utils.predict import predict_skin_cancer
import subprocess
import logging

def ask_ollama(prompt: str, model: str = "tinyllama") -> str:
    try:
        result = subprocess.run(
            ["ollama", "run", model],
            input=prompt.encode(),
            capture_output=True,
            check=True,
            timeout=120
        )
        return result.stdout.decode()
    except subprocess.CalledProcessError as e:
        logging.error(f"Ollama subprocess error: {e}")
        return "Error: Failed to get response from Ollama."
    except subprocess.TimeoutExpired:
        logging.error("Ollama subprocess timed out.")
        return "Error: Ollama request timed out."
    except Exception as e:
        logging.error(f"Unexpected error: {e}")
        return "Error: Unexpected error occurred while contacting Ollama."


app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'static/uploads'

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if 'image' not in request.files:
        return redirect(request.url)
    
    file = request.files['image']
    if file.filename == '':
        return redirect(request.url)

    filename = secure_filename(file.filename)
    file_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
    file.save(file_path)

    label, confidence = predict_skin_cancer(file_path)

    return render_template('result.html', image_path=file_path, label=label, confidence=confidence)



@app.route('/detect')
def detect():
    return render_template('detect.html')  # this will show your image detection interface

# @app.route('/symptoms')
# def symptoms():
#     return render_template('symptoms.html')  # this will be a symptom-based form or checker

@app.route('/roadmap')
def roadmap():
    return render_template('roadmap.html')  # static content with steps after detection

@app.route('/doctors')
def doctors():
    return render_template('doctors.html')  # list of nearby dermatologists or dummy info

@app.route("/symptoms", methods=["GET", "POST"])
def symptoms():
    bot_response = ""
    user_input = ""

    if request.method == 'POST':
        user_input = request.form.get('user_input')
        prompt = f"A user is describing symptoms: {user_input}. Help assess if it might relate to skin cancer, based on ABCDE rules. Respond carefully."
        bot_response = ask_ollama(prompt)

    

    return render_template("symptoms.html", bot_response=bot_response, user_input=user_input)

if __name__ == '__main__':
    app.run(debug=True)
