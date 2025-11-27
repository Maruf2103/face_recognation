import cv2
import face_recognition
import numpy as np
import os

# --- Configuration ---
# Folder path where your known images are stored
IMAGE_DIR = 'images' 

# Lists to store the encoded faces and their corresponding names
known_face_encodings = []
known_face_names = []

def load_and_encode_faces():
    """Loads images from the directory, encodes faces, and populates known_face lists."""
    print("Loading and encoding known faces...")
    
    for filename in os.listdir(IMAGE_DIR):
        if filename.endswith(('.jpg', '.jpeg', '.png')):
            # 1. Extract the name from the filename (e.g., 'maruf.jpg' -> 'maruf')
            name = os.path.splitext(filename)[0].replace("_", " ").title()
            
            # 2. Load the image
            image_path = os.path.join(IMAGE_DIR, filename)
            image = face_recognition.load_image_file(image_path)
            
            # 3. Get the face encoding
            try:
                # We assume only one clear face per known image
                encoding = face_recognition.face_encodings(image)[0]
                known_face_encodings.append(encoding)
                known_face_names.append(name)
                print(f"Encoded: {name}")
            except IndexError:
                print(f"Warning: No face found in {filename}. Skipping.")
    
    print(f"Done loading {len(known_face_names)} unique faces.\n")


# --- Main Recognition Logic ---
def run_recognition():
    """Opens the webcam and performs real-time face recognition."""
    
    # Initialize webcam (usually 0 for the default camera)
    video_capture = cv2.VideoCapture(0)

    # Variables for performance optimization
    process_this_frame = True

    print("Starting video stream. Place a known face in the camera. Press 'q' to quit.")

    while True:
        # Grab a single frame of video
        ret, frame = video_capture.read()
        
        if not ret:
            print("Error: Could not read frame from webcam.")
            break

        # Only process every other frame to speed up performance
        if process_this_frame:
            # Resize frame to 1/4 size for faster processing
            small_frame = cv2.resize(frame, (0, 0), fx=0.25, fy=0.25)

            # Convert BGR (OpenCV) to RGB (face_recognition)
            rgb_small_frame = cv2.cvtColor(small_frame, cv2.COLOR_BGR2RGB)
            
            # Find all the faces and face encodings in the current frame
            face_locations = face_recognition.face_locations(rgb_small_frame)
            face_encodings = face_recognition.face_encodings(rgb_small_frame, face_locations)

            face_names = []
            for face_encoding in face_encodings:
                name = "Unknown"
                
                # Compare face against known faces (tolerance=0.6 is typical)
                matches = face_recognition.compare_faces(known_face_encodings, face_encoding, tolerance=0.6)
                
                # Use the known face with the smallest distance
                face_distances = face_recognition.face_distance(known_face_encodings, face_encoding)
                best_match_index = np.argmin(face_distances)
                
                if matches[best_match_index]:
                    name = known_face_names[best_match_index]

                face_names.append(name)

        process_this_frame = not process_this_frame

        # --- Display Results ---
        for (top, right, bottom, left), name in zip(face_locations, face_names):
            # Scale back up face locations since the frame was resized
            top *= 4
            right *= 4
            bottom *= 4
            left *= 4

            # Draw box and label
            cv2.rectangle(frame, (left, top), (right, bottom), (0, 255, 0), 2)
            cv2.rectangle(frame, (left, bottom - 35), (right, bottom), (0, 255, 0), cv2.FILLED)
            font = cv2.FONT_HERSHEY_DUPLEX
            cv2.putText(frame, name, (left + 6, bottom - 6), font, 1.0, (255, 255, 255), 1)

        # Display the resulting image
        cv2.imshow('Face Recognition System', frame)

        # Hit 'q' on the keyboard to quit
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    # Cleanup
    video_capture.release()
    cv2.destroyAllWindows()
    print("Recognition process stopped.")


# --- Execution ---
if __name__ == "__main__":
    load_and_encode_faces()
    if known_face_encodings:
        run_recognition()
    else:
        print("Cannot run recognition: No faces were successfully encoded.")