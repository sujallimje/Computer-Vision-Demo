from ultralytics import YOLO
import cv2

# Load your trained YOLOv8 model
model = YOLO("yolov8n.pt")  # replace with your custom model path if needed

# Path to the image or video you want to test
source = "image.png"  # can be an image, video, or 0 for webcam

# Run detection
results = model.predict(source=source, show=True, conf=0.5)

# Optional: Save the results to a folder
for r in results:
    boxes = r.boxes  # boxes with coordinates and confidence
    print(boxes)
    r.save(filename="output_image.jpg")  # save annotated image
