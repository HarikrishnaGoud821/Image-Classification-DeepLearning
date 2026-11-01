import os
import json
import numpy as np

from flask import Flask, request, render_template, jsonify

from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image

from werkzeug.utils import secure_filename


# =========================================================
# FLASK APP
# =========================================================

app = Flask(__name__)

app.config['UPLOAD_FOLDER'] = 'static/uploads/'

os.makedirs(
    app.config['UPLOAD_FOLDER'],
    exist_ok=True
)


# =========================================================
# GLOBAL VARIABLES
# =========================================================

MODEL = None

CLASS_NAMES = {}

CLASS_INFO = {}

PERFORMANCE = {}


# =========================================================
# LOAD MODEL AND DATA
# =========================================================

def load_resources():

    global MODEL
    global CLASS_NAMES
    global CLASS_INFO
    global PERFORMANCE

    try:

        # -----------------------------------------
        # Load trained model
        # -----------------------------------------

        MODEL = load_model(
            'models/image_classifier.keras'
        )

        print("Model loaded successfully.")


        # -----------------------------------------
        # Load class names
        # -----------------------------------------

        with open(
            'models/class_names.json',
            'r'
        ) as f:

            CLASS_NAMES = json.load(f)

        print("Class names loaded successfully.")


        # -----------------------------------------
        # Load fruit information
        # -----------------------------------------

        with open(
            'utils/class_information.json',
            'r'
        ) as f:

            CLASS_INFO = json.load(f)

        print("Class information loaded successfully.")


        # -----------------------------------------
        # Load performance information
        # -----------------------------------------

        with open(
            'models/performance.json',
            'r'
        ) as f:

            PERFORMANCE = json.load(f)

        print("Performance data loaded successfully.")


    except Exception as e:

        print(
            f"Loading Error: {e}"
        )


# =========================================================
# HOME PAGE
# =========================================================

@app.route('/')
def index():

    return render_template(
        'index.html'
    )


# =========================================================
# CNN INFORMATION PAGE
# =========================================================

@app.route('/cnn')
def cnn():

    return render_template(
        'CNN.html'
    )


# =========================================================
# CLASSIFIER PAGE
# =========================================================

@app.route('/classifier')
def classifier():

    return render_template(
        'classifier.html'
    )


# =========================================================
# PERFORMANCE PAGE
# =========================================================

@app.route('/performance')
def performance():

    return render_template(
        'performance.html'
    )


# =========================================================
# PERFORMANCE DATA API
# =========================================================

@app.route('/performance-data')
def performance_data():

    return jsonify(
        PERFORMANCE
    )


# =========================================================
# IMAGE PREDICTION
# =========================================================

@app.route(
    '/predict',
    methods=['POST']
)
def predict():

    # -----------------------------------------
    # Check file
    # -----------------------------------------

    if 'file' not in request.files:

        return jsonify({
            'success': False,
            'error': 'No image file uploaded.'
        }), 400


    file = request.files['file']


    if file.filename == '':

        return jsonify({
            'success': False,
            'error': 'No image selected.'
        }), 400


    # -----------------------------------------
    # Secure filename
    # -----------------------------------------

    filename = secure_filename(
        file.filename
    )


    filepath = os.path.join(
        app.config['UPLOAD_FOLDER'],
        filename
    )


    # -----------------------------------------
    # Save image
    # -----------------------------------------

    file.save(
        filepath
    )


    # -----------------------------------------
    # Load image
    # -----------------------------------------

    img = image.load_img(
        filepath,
        target_size=(224, 224)
    )


    # -----------------------------------------
    # Convert image to array
    # -----------------------------------------

    img_array = image.img_to_array(
        img
    )


    # -----------------------------------------
    # Normalize image
    # -----------------------------------------

    img_array = img_array / 255.0


    # -----------------------------------------
    # Add batch dimension
    # -----------------------------------------

    img_array = np.expand_dims(
        img_array,
        axis=0
    )


    # -----------------------------------------
    # Prediction
    # -----------------------------------------

    preds = MODEL.predict(
        img_array,
        verbose=0
    )[0]


    # -----------------------------------------
    # Find highest probability
    # -----------------------------------------

    top_idx = np.argmax(
        preds
    )


    # -----------------------------------------
    # Confidence
    # -----------------------------------------

    conf = float(
        round(
            preds[top_idx] * 100,
            2
        )
    )


    # -----------------------------------------
    # Class name
    # -----------------------------------------

    name = CLASS_NAMES[
        str(top_idx)
    ]


    # -----------------------------------------
    # Information
    # -----------------------------------------

    info = CLASS_INFO.get(
        name,
        {
            "about": "Information not available.",
            "characteristics": []
        }
    )


    # -----------------------------------------
    # Image URL
    # -----------------------------------------

    image_url = '/' + filepath.replace(
        '\\',
        '/'
    )


    # -----------------------------------------
    # Return result
    # -----------------------------------------

    return jsonify({

        'success': True,

        'prediction': name,

        'confidence': conf,

        'info': info,

        'image_url': image_url

    })


# =========================================================
# RUN APPLICATION
# =========================================================

if __name__ == '__main__':

    load_resources()

    app.run(
        debug=True
    )