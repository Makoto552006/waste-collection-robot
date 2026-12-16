from ultralytics import YOLO

# Load a pretrained YOLO model
model = YOLO("yolo26n.pt")

# Run object detection
results = model("images/person_bottle2.jpg",conf = 0.1)

# Display detection results
for result in results:
    # Initialize object counters
    person_count = 0
    bottle_count = 0

    # Store detected bottle candidates
    bottle_candidates = []
    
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
            # Count detected objects
            if class_name == "bottle":
                bottle_count += 1
                bottle_candidates.append({
                    "confidence": confidence,
                    "center_x": center_x,
                    "center_y": center_y
                })
            elif class_name == "person":
                person_count += 1
            print(f"Class: {class_name}")
            print(f"Confidence: {confidence:.2f}")
            print(f"Bounding Box: ({x1:.1f}, {y1:.1f}, {x2:.1f}, {y2:.1f})")
            print(f"Center: ({center_x:.1f}, {center_y:.1f})")
            print("--------------------")

    
    # Save detection image
    result.save(filename="images/results/bottle_detection.PNG")
# Display object counts
print("========== Detection Summary ==========")
print(f"Person: {person_count}")
print(f"Bottle: {bottle_count}")
print("=======================================")

# Select the bottle with the highest confidence
if bottle_candidates:
    target_bottle = max(
        bottle_candidates,
        key=lambda bottle: bottle["confidence"]
    )

    print("========== Target Bottle ==========")
    print(f"Confidence: {target_bottle['confidence']:.2f}")
    print(f"Center: ({target_bottle['center_x']:.1f}, "
          f"{target_bottle['center_y']:.1f})")
    print("===================================")
else:
    print("No bottle detected.")
    
            