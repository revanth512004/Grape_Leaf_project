from ultralytics import YOLO
import os

def main():
    # Load the base model (the starting point for the AI)
    model = YOLO('yolov8n.pt')

    # Start the training session
    # We tell it where our map (data.yaml) is and how many times to study (epochs)
    model.train(
        data='datasets/data.yaml', 
        epochs=50, 
        imgsz=640, 
        batch=6,
        lr0=0.01,   # 4 images at a time to keep your computer stable
        name='coconut_disease_model'
    )

if __name__ == '__main__':
    main()
