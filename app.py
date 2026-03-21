from flask import Flask, request, jsonify
from ultralytics import YOLO
import os

app = Flask(__name__)

# Try to load best trained model.
MODEL_PATH = 'runs/classify/runs/crop_disease/weights/best.pt'
if not os.path.exists(MODEL_PATH):
    print(f"Warning: {MODEL_PATH} not found. Please train the model using train_model.py!")

target_model = MODEL_PATH

try:
    model = YOLO(target_model)
    print(f"\nLoaded YOLO model: {target_model}")
except Exception as e:
    print(f"Error loading YOLO model: {e}")
    model = None


@app.route('/predict', methods=['POST'])
def predict():
    if model is None:
        return jsonify({'prediction': 'not trained yet', 'confidence': 0}), 200

    if 'file' not in request.files:
        return jsonify({'error': 'No file part'}), 400

    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'No selected file'}), 400

    if file:
        temp_dir = 'temp_uploads'
        os.makedirs(temp_dir, exist_ok=True)
        img_path = os.path.join(temp_dir, file.filename)
        file.save(img_path)

        try:
            # Run YOLO classification inference
            results = model.predict(img_path)
            
            # The classification results are in results[0].probs
            top1_index = results[0].probs.top1
            top1_conf = float(results[0].probs.top1conf.item()) * 100
            
            class_name = results[0].names[top1_index]
            
            # Format the disease class name (e.g. Tomato___Late_blight -> Tomato Late blight)
            readable_name = class_name.replace('___', ' ').replace('_', ' ')
            
            # Clean up uploaded image
            if os.path.exists(img_path):
                os.remove(img_path)
                
            return jsonify({
                'prediction': readable_name,
                'confidence': round(top1_conf, 1)
            })

        except Exception as e:
            if os.path.exists(img_path):
                os.remove(img_path)
            print(f"Prediction Error: {e}")
            return jsonify({'error': 'Prediction failed', 'details': str(e)}), 500

if __name__ == '__main__':
    print("="*50)
    print("  CropAI Local YOLO Classification Server (Port 5002)")
    print("="*50)
    app.run(host='0.0.0.0', port=5002, debug=False)
