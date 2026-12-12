from ultralytics import YOLO

# Load a pretrained YOLO model
model = YOLO("yolo26n.pt")

# Run object detection
results = model("images/bottle.jpg")

# Display detection results
for result in results:
    result.show()
    