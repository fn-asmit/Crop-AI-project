"""
CropAI - Groundnut Disease Detection Model Training
Trains YOLOv8 nano detection model on Groundnut disease dataset.
"""

from ultralytics import YOLO
import os

def train():
    # Path to the dataset config
    data_yaml = r'D:\shi\CropAI\groundnut_disease_yolo\data.yaml'

    if not os.path.exists(data_yaml):
        print(f"Error: data.yaml not found at {data_yaml}")
        return

    print("=" * 50)
    print("  Groundnut Disease YOLOv8 Detection Training")
    print("=" * 50)
    print(f"Dataset config: {data_yaml}")

    # Load YOLOv8 nano detection model (pretrained on COCO)
    model = YOLO('yolov8n.pt')

    # Train the model
    results = model.train(
        data=data_yaml,
        epochs=50,
        imgsz=640,
        batch=8,
        project='runs',
        name='groundnut_disease',
        patience=10,       # Early stopping if no improvement for 10 epochs
        save=True,
        plots=True,
        verbose=True,
    )

    print("\n" + "=" * 50)
    print("  Training Complete!")
    print("=" * 50)
    print("Best model saved at: runs/groundnut_disease/weights/best.pt")
    print("Last model saved at: runs/groundnut_disease/weights/last.pt")
    print("Training plots saved in: runs/groundnut_disease/")

if __name__ == '__main__':
    train()
