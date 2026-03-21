import os
import shutil
import random
from pathlib import Path

# Paths
source_dir = Path("disease_dataset/Crop Diseases")
output_dir = Path("yolo_data")
train_ratio = 0.8  # 80% for training, 20% for validation

def prepare_yolo_dataset():
    if not source_dir.exists():
        print(f"Error: Source directory {source_dir} not found!")
        return
        
    print(f"Preparing YOLO classification dataset into {output_dir}...")
    
    # Create output directories
    train_dir = output_dir / "train"
    val_dir = output_dir / "val"
    train_dir.mkdir(parents=True, exist_ok=True)
    val_dir.mkdir(parents=True, exist_ok=True)
    
    # Process each class (folder)
    classes = [d for d in source_dir.iterdir() if d.is_dir()]
    print(f"Found {len(classes)} classes.")
    
    for cls_dir in classes:
        cls_name = cls_dir.name
        
        # Create class folders in train and val
        (train_dir / cls_name).mkdir(exist_ok=True)
        (val_dir / cls_name).mkdir(exist_ok=True)
        
        images = list(cls_dir.glob("*.jpg")) + list(cls_dir.glob("*.png")) + list(cls_dir.glob("*.jpeg")) + list(cls_dir.glob("*.JPG"))
        random.shuffle(images)
        
        # Split images
        split_idx = int(len(images) * train_ratio)
        train_imgs = images[:split_idx]
        val_imgs = images[split_idx:]
        
        print(f"Copying {cls_name}: {len(train_imgs)} train, {len(val_imgs)} val...")
        
        for img in train_imgs:
            shutil.copy(img, train_dir / cls_name / img.name)
            
        for img in val_imgs:
            shutil.copy(img, val_dir / cls_name / img.name)
            
    print("Dataset preparation complete! You can now run train_model.py")

if __name__ == "__main__":
    prepare_yolo_dataset()
