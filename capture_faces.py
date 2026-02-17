"""
Face Capture Module
Captures face images from webcam and stores them in dataset folder
Run this file first to create face samples for each person
"""

import cv2
import os
from utils import create_directory, validate_name


def capture_faces():
    """
    Main function to capture face images from webcam
    """
    print("\n" + "="*50)
    print("     FACE CAPTURE MODULE")
    print("="*50)
    
    # Get person's name
    while True:
        name = input("\n👤 Enter the person's name (or 'quit' to exit): ").strip()
        
        if name.lower() == 'quit':
            print("👋 Exiting...")
            return
        
        # Validate name
        if not validate_name(name):
            print("❌ Invalid name! Use only letters, numbers, spaces, and underscores.")
            continue
        
        break
    
    # Create dataset directory for this person
    person_folder = os.path.join("dataset", name)
    create_directory("dataset")
    create_directory(person_folder)
    
    # Check if images already exist
    existing_images = len([f for f in os.listdir(person_folder) if f.endswith('.jpg')])
    if existing_images > 0:
        print(f"ℹ️  Found {existing_images} existing images for {name}")
        choice = input("Do you want to add more images? (yes/no): ").lower()
        if choice != 'yes':
            print("👋 Exiting...")
            return
    
    # Number of images to capture
    num_images = 50  # Capture 50 images for better accuracy
    
    print(f"\n📸 Preparing to capture {num_images} images for {name}")
    print("💡 Tips:")
    print("   - Look directly at the camera")
    print("   - Move your face slightly in different positions")
    print("   - Try different expressions")
    print("   - Ensure good lighting")
    print("\nPress 's' to start capturing or 'q' to quit\n")
    
    # Initialize webcam
    cap = cv2.VideoCapture(0)
    
    # Check if webcam opened successfully
    if not cap.isOpened():
        print("❌ Error: Could not open webcam!")
        print("💡 Make sure your webcam is connected and not being used by another application")
        return
    
    # Load face detection classifier (Haar Cascade)
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
    
    count = existing_images
    capturing = False
    
    print("📹 Webcam opened successfully!")
    
    while True:
        # Read frame from webcam
        ret, frame = cap.read()
        
        if not ret:
            print("❌ Error: Failed to capture frame")
            break
        
        # Convert to grayscale for face detection
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # Detect faces
        faces = face_cascade.detectMultiScale(gray, scaleFactor=1.3, minNeighbors=5, minSize=(50, 50))
        
        # Draw rectangles around detected faces
        for (x, y, w, h) in faces:
            cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
            
            # If capturing, save the face
            if capturing and count < num_images:
                # Extract face region
                face_img = frame[y:y+h, x:x+w]
                
                # Save image
                img_name = f"{name}_{count}.jpg"
                img_path = os.path.join(person_folder, img_name)
                cv2.imwrite(img_path, face_img)
                
                count += 1
                print(f"✅ Captured image {count}/{num_images}")
                
                # Add a small delay to avoid capturing too many similar images
                cv2.waitKey(100)
        
        # Display instructions on frame
        if not capturing:
            cv2.putText(frame, "Press 'S' to start capturing", (10, 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        else:
            cv2.putText(frame, f"Capturing: {count}/{num_images}", (10, 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        
        cv2.putText(frame, "Press 'Q' to quit", (10, 60), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        
        # Show frame
        cv2.imshow('Face Capture - Press S to start, Q to quit', frame)
        
        # Check for key press
        key = cv2.waitKey(1) & 0xFF
        
        if key == ord('s') or key == ord('S'):
            if len(faces) == 0:
                print("⚠️  No face detected! Please position your face in front of the camera.")
            else:
                capturing = True
                print("📸 Started capturing...")
        
        elif key == ord('q') or key == ord('Q'):
            print("\n⚠️  Capture cancelled by user")
            break
        
        # Stop when we have enough images
        if count >= num_images:
            print(f"\n🎉 Successfully captured {count} images for {name}!")
            break
    
    # Release resources
    cap.release()
    cv2.destroyAllWindows()
    
    if count > 0:
        print(f"\n✅ Images saved in: {person_folder}")
        print("➡️  Next step: Run 'train_model.py' to train the recognition model")
    else:
        print("\n⚠️  No images were captured")


if __name__ == "__main__":
    try:
        capture_faces()
    except KeyboardInterrupt:
        print("\n\n⚠️  Program interrupted by user")
    except Exception as e:
        print(f"\n❌ An error occurred: {e}")
