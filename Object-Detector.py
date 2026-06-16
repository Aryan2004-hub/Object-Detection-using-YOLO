import cv2
import numpy as np
import os
from datetime import datetime

print("=" * 70)
print("OBJECT DETECTION SYSTEM (YOLO)")
print("=" * 70)
print("Starting object detection...")

# Check if YOLO files exist
required_files = ['yolov3.weights', 'yolov3.cfg', 'coco.names']
missing_files = [f for f in required_files if not os.path.exists(f)]

if missing_files:
    print(f"ERROR: Missing files: {', '.join(missing_files)}")
    print("Run setup.py to download them first!")
    exit()

# Load YOLO
print("Loading YOLO model...")
net = cv2.dnn.readNet("yolov3.weights", "yolov3.cfg")
layer_names = net.getLayerNames()
output_layers = [layer_names[i - 1] for i in net.getUnconnectedOutLayers()]

# Load class names
with open("coco.names", "r") as f:
    classes = [line.strip() for line in f.readlines()]

print(f"✓ Loaded {len(classes)} object classes")
print("-" * 70)

# Initialize webcam
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("ERROR: Cannot access webcam")
    exit()

cv2.namedWindow('Object Detection (YOLO)', cv2.WINDOW_NORMAL)

print("Controls:")
print("  'q' - Quit")
print("  's' - Save screenshot")
print("-" * 70)

frame_count = 0
total_detections = {}

while True:
    ret, frame = cap.read()
    if not ret:
        print("ERROR: Failed to capture frame")
        break
    
    frame_count += 1
    height, width, channels = frame.shape
    
    # ==================== OBJECT DETECTION ====================
    
    # Create blob from frame
    blob = cv2.dnn.blobFromImage(frame, 0.00392, (416, 416), (0, 0, 0), True, crop=False)
    net.setInput(blob)
    outs = net.forward(output_layers)
    
    # Parse detections
    class_ids = []
    confidences = []
    boxes = []
    detected_objects = {}
    
    for out in outs:
        for detection in out:
            scores = detection[5:]
            class_id = np.argmax(scores)
            confidence = scores[class_id]
            
            # Confidence threshold
            if confidence > 0.5:
                center_x = int(detection[0] * width)
                center_y = int(detection[1] * height)
                w = int(detection[2] * width)
                h = int(detection[3] * height)
                
                x = int(center_x - w / 2)
                y = int(center_y - h / 2)
                
                boxes.append([x, y, w, h])
                confidences.append(float(confidence))
                class_ids.append(class_id)
    
    # Non-maximum suppression to remove overlapping boxes
    indexes = cv2.dnn.NMSBoxes(boxes, confidences, 0.5, 0.4)
    
    # Draw boxes and labels
    for i in range(len(boxes)):
        if i in indexes:
            x, y, w, h = boxes[i]
            label = str(classes[class_ids[i]])
            confidence = confidences[i]
            
            # Count objects
            if label not in detected_objects:
                detected_objects[label] = 0
            detected_objects[label] += 1
            
            # Update total statistics
            if label not in total_detections:
                total_detections[label] = 0
            total_detections[label] += 1
            
            # Draw rectangle
            color = (0, 255, 255)  # Yellow
            cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
            
            # Draw label with confidence
            text = f"{label} {confidence:.2f}"
            cv2.rectangle(frame, (x, y - 30), (x + len(text) * 8, y), color, cv2.FILLED)
            cv2.putText(
                frame, text, (x, y - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2
            )
    
    # ==================== DISPLAY INFO ====================
    
    # Title
    cv2.putText(
        frame, "=== OBJECT DETECTION ===", (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 0, 255), 2
    )
    
    # Detected objects count
    y_pos = 70
    cv2.putText(
        frame, f"Total objects: {len(detected_objects)}", (10, y_pos),
        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2
    )
    
    # Object list
    y_pos = 110
    if len(detected_objects) > 0:
        cv2.putText(
            frame, "Detected:", (10, y_pos),
            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1
        )
        y_pos += 30
        
        for obj_name, count in sorted(detected_objects.items(), key=lambda x: x[1], reverse=True):
            text = f"• {obj_name}: {count}"
            cv2.putText(
                frame, text, (20, y_pos),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1
            )
            y_pos += 25
    else:
        cv2.putText(
            frame, "No objects detected", (10, y_pos),
            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 1
        )
    
    # Timestamp
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    cv2.putText(
        frame, timestamp, (10, frame.shape[0] - 10),
        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1
    )
    
    # Frame counter
    cv2.putText(
        frame, f"Frame: {frame_count}", (width - 200, 30),
        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1
    )
    
    # FPS indicator
    cv2.putText(
        frame, "Confidence threshold: 0.5", (width - 300, 60),
        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (100, 100, 100), 1
    )
    
    # Display frame
    cv2.imshow('Object Detection (YOLO)', frame)
    
    # Console output
    if len(detected_objects) > 0:
        obj_text = ", ".join([f"{k}:{v}" for k, v in sorted(detected_objects.items())[:3]])
        print(f"[Frame {frame_count}] Objects: {obj_text}")
    
    # Keyboard input
    key = cv2.waitKey(1) & 0xFF
    
    if key == ord('q'):
        print("\nApplication closed by user")
        break
    
    elif key == ord('s'):
        filename = f"detection_screenshot_{datetime.now().strftime('%Y%m%d_%H%M%S')}.jpg"
        cv2.imwrite(filename, frame)
        print(f"✓ Screenshot saved: {filename}")

# Cleanup
cap.release()
cv2.destroyAllWindows()

print("\n" + "=" * 70)
print("Object Detection System Closed")
print("=" * 70)
print(f"Total frames processed: {frame_count}")
print(f"Total unique object types detected: {len(total_detections)}")
if total_detections:
    print("\nAll detected objects:")
    for obj, count in sorted(total_detections.items(), key=lambda x: x[1], reverse=True):
        print(f"  • {obj}: {count}")
print("=" * 70)
