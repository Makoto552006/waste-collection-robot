from ultralytics import YOLO

# Load a pretrained YOLO model
model = YOLO("yolo26n.pt")

# Run object detection
results = model("images/bottle.jpg")

# Display detection results
for result in results:
    for box in result.boxes:

        #Get bounding box coordinates
        x1, y1, x2, y2 = box.xyxy[0].tolist()

        #Calculate object center
        center_x = (x1 + x2) / 2
        center_y = (y1 + y2) / 2

        #Get confidence and class
        confidence = box.conf[0].item()
        class_id = int(box.cls[0].item())
        class_name = model.names[class_id]
        
        # Display detection information
        if class_name in ["bottle", "person"]:
            print(f"Class: {class_name}")
            print(f"Confidence: {confidence:.2f}")
            print(f"Bounding Box: ({x1:.1f}, {y1:.1f}, {x2:.1f}, {y2:.1f})")
            print(f"Center: ({center_x:.1f}, {center_y:.1f})")
            print("--------------------")

    # Save detection image
    result.save(filename="images/results/bottle_detection.PNG")
            