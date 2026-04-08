import cv2
import os
from ultralytics import YOLO

# Build the correct model path relative to this script
model_path = os.path.join(os.path.dirname(__file__), "runs", "detect", "train3", "weights", "best.pt")
if not os.path.exists(model_path):
    raise FileNotFoundError(f"Model file not found: {model_path}")

# Load model
model = YOLO(model_path)

def analyze_safety(detected_classes):
    items = ["helmet", "vest", "gloves"]
    found = [item for item in items if item in detected_classes]
    missing = [item for item in items if item not in detected_classes]
    
    if not found:
        return "NOT SAFE: The person is not wearing any protective gear."
    
    response = f"In the image, the person is wearing {', '.join(found)}"
    if missing:
        response += f" but NOT {', '.join(missing)}."
    else:
        response += ". They are fully protected."
    return response

# --- RECTIFIED INPUT SECTION ---
# .strip() removes spaces, .replace('"', '') removes pasted quotation marks
raw_path = input("Enter path: ").strip().replace('"', '')

# Convert to absolute path to be safe
file_path = os.path.abspath(raw_path)

if not os.path.exists(file_path):
    print(f"Error: File not found at {file_path}")
    print("Double check if the drive letter (E:) and folder names are correct.")
else:
    ext = os.path.splitext(file_path)[1].lower()
    
    if ext in ['.jpg', '.jpeg', '.png', '.bmp']:
        results = model(file_path)[0]
        detected_classes = [model.names[int(cls)] for cls in results.boxes.cls]
        print("\n--- Image Analysis Result ---")
        print(analyze_safety(detected_classes))

    elif ext in ['.mp4', '.avi', '.mov']:
        cap = cv2.VideoCapture(file_path)
        all_detected_items = set()
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret: break
            results = model(frame)[0]
            for cls in results.boxes.cls:
                all_detected_items.add(model.names[int(cls)])
        cap.release()
        print("\n--- Video Analysis Result ---")
        print(analyze_safety(list(all_detected_items)))
    else:
        print(f"Error: Unsupported file type '{ext}'. Provide an image (.jpg/.jpeg/.png/.bmp) or video (.mp4/.avi/.mov).")
