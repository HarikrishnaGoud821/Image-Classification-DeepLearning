import os
import json

train_path = 'dataset/train'
output_path = 'utils/class_information.json'

os.makedirs('utils', exist_ok=True)
classes = [f for f in os.listdir(train_path) if os.path.isdir(os.path.join(train_path, f))]

class_info = {item: {"about": f"A variety of {item}.", "characteristics": ["Fresh", "Organic"]} for item in classes}

with open(output_path, 'w') as f:
    json.dump(class_info, f, indent=4)
print("JSON Information updated.")