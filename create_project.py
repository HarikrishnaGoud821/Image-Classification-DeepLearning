import os

# Define the project structure and file contents
project_files = {
    "requirements.txt": """tensorflow
flask
numpy
pillow
scikit-learn
matplotlib
seaborn""",

    "train.py": """import tensorflow as tf
from tensorflow.keras import layers, models, callbacks
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import json
import os

IMG_SIZE = (224, 224)
BATCH_SIZE = 32
DATASET_DIR = 'dataset'
MODEL_PATH = 'models/image_classifier.keras'
CLASS_NAMES_PATH = 'models/class_names.json'

def build_model(num_classes):
    base_model = MobileNetV2(input_shape=(224, 224, 3), include_top=False, weights='imagenet')
    base_model.trainable = False
    model = models.Sequential([
        base_model,
        layers.GlobalAveragePooling2D(),
        layers.BatchNormalization(),
        layers.Dropout(0.3),
        layers.Dense(256, activation='relu'),
        layers.Dense(num_classes, activation='softmax')
    ])
    model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
    return model

def train():
    if not os.path.exists(os.path.join(DATASET_DIR, 'train')):
        print("Error: dataset/train folder not found!")
        return

    train_datagen = ImageDataGenerator(rescale=1./255, rotation_range=20, horizontal_flip=True)
    val_datagen = ImageDataGenerator(rescale=1./255)

    train_gen = train_datagen.flow_from_directory(os.path.join(DATASET_DIR, 'train'), target_size=IMG_SIZE, batch_size=BATCH_SIZE)
    val_gen = val_datagen.flow_from_directory(os.path.join(DATASET_DIR, 'validation'), target_size=IMG_SIZE, batch_size=BATCH_SIZE)

    os.makedirs('models', exist_ok=True)
    class_names = {v: k for k, v in train_gen.class_indices.items()}
    with open(CLASS_NAMES_PATH, 'w') as f:
        json.dump(class_names, f)

    model = build_model(len(class_names))
    model.fit(train_gen, validation_data=val_gen, epochs=5, callbacks=[callbacks.ModelCheckpoint(MODEL_PATH, save_best_only=True)])
    print("Training complete. Model saved.")

if __name__ == "__main__":
    train()
""",

    "app.py": """import os
import json
import numpy as np
from flask import Flask, request, render_template, jsonify
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
from werkzeug.utils import secure_filename

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'static/uploads/'
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

MODEL = None
CLASS_NAMES = {}
CLASS_INFO = {}

def load_resources():
    global MODEL, CLASS_NAMES, CLASS_INFO
    try:
        MODEL = load_model('models/image_classifier.keras')
        with open('models/class_names.json', 'r') as f:
            CLASS_NAMES = json.load(f)
        with open('utils/class_information.json', 'r') as f:
            CLASS_INFO = json.load(f)
    except Exception as e:
        print(f"Loading Error: {e}")

@app.route('/')
def index(): return render_template('index.html')

@app.route('/classifier')
def classifier(): return render_template('classifier.html')

@app.route('/performance')
def performance(): return render_template('performance.html')

@app.route('/predict', methods=['POST'])
def predict():
    file = request.files['file']
    filename = secure_filename(file.filename)
    filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
    file.save(filepath)

    img = image.load_img(filepath, target_size=(224, 224))
    img_array = image.img_to_array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    preds = MODEL.predict(img_array)[0]
    top_idx = np.argmax(preds)
    conf = float(round(preds[top_idx] * 100, 2))
    name = CLASS_NAMES[str(top_idx)]
    
    return jsonify({
        'success': True,
        'prediction': name,
        'confidence': conf,
        'info': CLASS_INFO.get(name, {"about": "N/A", "characteristics": []}),
        'image_url': filepath
    })

if __name__ == '__main__':
    load_resources()
    app.run(debug=True)
""",

    "utils/class_information.json": """{
    "cat": {"about": "Domestic feline.", "characteristics": ["Meows", "Purrs"]},
    "dog": {"about": "Mans best friend.", "characteristics": ["Barks", "Loyal"]}
}""",

    "static/css/style.css": """body { background: #f4f7f6; font-family: sans-serif; }
.hero { background: #4361ee; color: white; padding: 60px 0; text-align: center; }
.drop-zone { border: 2px dashed #4361ee; padding: 40px; text-align: center; border-radius: 15px; cursor: pointer; }
.result-card { display: none; margin-top: 20px; }""",

    "templates/index.html": """<!DOCTYPE html>
<html>
<head><link href="https://cdn.jsdelivr.net/npm/bootstrap@5.3.0/dist/css/bootstrap.min.css" rel="stylesheet"><link rel="stylesheet" href="/static/css/style.css"></head>
<body>
    <div class="hero"><h1>AI Image Classifier</h1><p>CNN Deep Learning Project</p><a href="/classifier" class="btn btn-light">Get Started</a></div>
</body>
</html>""",

    "templates/classifier.html": """<!DOCTYPE html>
<html>
<head><link href="https://cdn.jsdelivr.net/npm/bootstrap@5.3.0/dist/css/bootstrap.min.css" rel="stylesheet"><link rel="stylesheet" href="/static/css/style.css"></head>
<body class="container py-5">
    <div class="row justify-content-center">
        <div class="col-md-6 card p-4">
            <h3>Upload Image</h3>
            <div class="drop-zone" id="drop-zone">Click to upload image</div>
            <input type="file" id="file-input" hidden>
            <button id="btn" class="btn btn-primary mt-3" style="display:none">Predict</button>
        </div>
        <div class="col-md-5 ms-3 card p-4 result-card" id="result">
            <h2 id="res-name" class="text-primary"></h2>
            <p>Confidence: <span id="res-conf"></span>%</p>
            <p id="res-about"></p>
        </div>
    </div>
    <script>
        const dz = document.getElementById('drop-zone');
        const fi = document.getElementById('file-input');
        const btn = document.getElementById('btn');
        dz.onclick = () => fi.click();
        fi.onchange = () => btn.style.display = 'block';
        btn.onclick = async () => {
            const fd = new FormData(); fd.append('file', fi.files[0]);
            const res = await fetch('/predict', {method:'POST', body:fd});
            const data = await res.json();
            document.getElementById('result').style.display = 'block';
            document.getElementById('res-name').innerText = data.prediction;
            document.getElementById('res-conf').innerText = data.confidence;
            document.getElementById('res-about').innerText = data.info.about;
        };
    </script>
</body>
</html>"""
}

# Create folders and files
for path, content in project_files.items():
    folder = os.path.dirname(path)
    if folder: os.makedirs(folder, exist_ok=True)
    with open(path, "w") as f:
        f.write(content)

print("Project created successfully! Please add your 'dataset' folder now.")