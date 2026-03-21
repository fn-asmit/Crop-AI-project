from ultralytics import YOLO
import os

def train():
    print("Starting YOLOv8 Classification Training...")
    
    # Make sure yolo_data exists
    if not os.path.exists('yolo_data') or not os.path.exists('yolo_data/train'):
        print("Error: yolo_data/train not found. Please run prepare_data.py first.")
        return

    # Load the base model (will download if it doesn't exist)
    model = YOLO('yolov8n-cls.pt')  # Nano classification model

    # Train the model
    # Note: For testing quickly, you can lower epochs to 3. For serious training, use 20+
    results = model.train(
        data='yolo_data',
        epochs=3, 
        imgsz=224,
        batch=16,
        project='runs',
        name='crop_disease'
    )
    
    print("Training complete! Your best model is saved in runs/crop_disease/weights/best.pt")
    
if __name__ == '__main__':
    train()
