import cv2

# Load the pre-trained Haar Cascade for face detection
# This XML file is usually included when you install OpenCV
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

# Start video capture
video_capture = cv2.VideoCapture(0)

print("Starting OpenCV Detector. Press 'q' to quit.")

while True:
    # Read the frame
    ret, frame = video_capture.read()
    if not ret:
        break

    # Convert to grayscale (detection works better in grayscale)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # Detect faces
    # The detectMultiScale function is the core of this method
    faces = face_cascade.detectMultiScale(
        gray, 
        scaleFactor=1.1,  # How much the image size is reduced at each image scale
        minNeighbors=5,   # How many neighbors each candidate rectangle should have to retain it
        minSize=(30, 30)  # Minimum possible object size. Objects smaller than that are ignored.
    )

    # Draw rectangles around the detected faces
    for (x, y, w, h) in faces:
        cv2.rectangle(frame, (x, y), (x + w, y + h), (255, 0, 0), 2)
        cv2.putText(frame, 'Face Detected', (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)

    # Display the result
    cv2.imshow('OpenCV Face Detector - Press Q to Quit', frame)

    # Exit loop on 'q' press
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Cleanup
video_capture.release()
cv2.destroyAllWindows()
print("Detector process stopped.")