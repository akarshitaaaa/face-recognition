"""
Real-Time Face Recognition and Attendance Marking Module
Recognizes faces in real-time and marks attendance automatically
Run this after training the model with train_model.py
"""

import cv2
import face_recognition
import pickle
import os
from utils import mark_attendance, initialize_attendance_file, get_today_attendance


def recognize_and_mark():
    """
    Main function for real-time face recognition and attendance marking
    """
    print("\n" + "="*50)
    print("     FACE RECOGNITION ATTENDANCE SYSTEM")
    print("="*50 + "\n")
    
    # Check if trained model exists
    if not os.path.exists('face_encodings.pkl'):
        print("❌ Error: Trained model not found!")
        print("💡 Please run 'train_model.py' first to train the model")
        return
    
    # Load trained model
    print("📂 Loading trained model...")
    try:
        with open('face_encodings.pkl', 'rb') as f:
            model_data = pickle.load(f)
        
        known_face_encodings = model_data['encodings']
        known_face_names = model_data['names']
        
        # Get unique names
        unique_names = list(set(known_face_names))
        print(f"✅ Model loaded successfully!")
        print(f"📊 Registered persons: {len(unique_names)}")
        for name in unique_names:
            print(f"   - {name}")
    
    except Exception as e:
        print(f"❌ Error loading model: {e}")
        return
    
    # Initialize attendance file
    initialize_attendance_file()
    
    # Get today's attendance
    today_attendance = get_today_attendance()
    if len(today_attendance) > 0:
        print(f"\n📋 Attendance already marked today for:")
        for name in today_attendance:
            print(f"   - {name}")
    
    print("\n📹 Starting webcam...")
    
    # Initialize webcam
    cap = cv2.VideoCapture(0)
    
    # Check if webcam opened successfully
    if not cap.isOpened():
        print("❌ Error: Could not open webcam!")
        print("💡 Make sure your webcam is connected and not being used by another application")
        return
    
    print("✅ Webcam opened successfully!")
    print("\n💡 Instructions:")
    print("   - Position your face in front of the camera")
    print("   - Attendance will be marked automatically when face is recognized")
    print("   - Press 'Q' to quit\n")
    
    # Set to keep track of who we've seen in this session
    seen_in_session = set()
    
    # Frame processing counter (to improve performance)
    frame_count = 0
    process_every_n_frames = 2  # Process every 2nd frame for better performance
    
    while True:
        # Read frame from webcam
        ret, frame = cap.read()
        
        if not ret:
            print("❌ Error: Failed to capture frame")
            break
        
        frame_count += 1
        
        # Process only every Nth frame to improve performance
        if frame_count % process_every_n_frames == 0:
            # Resize frame for faster processing (small frame)
            small_frame = cv2.resize(frame, (0, 0), fx=0.25, fy=0.25)
            
            # Convert from BGR (OpenCV) to RGB (face_recognition)
            rgb_small_frame = cv2.cvtColor(small_frame, cv2.COLOR_BGR2RGB)
            
            # Find all face locations and encodings in current frame
            face_locations = face_recognition.face_locations(rgb_small_frame)
            face_encodings = face_recognition.face_encodings(rgb_small_frame, face_locations)
            
            # Loop through each face found in the frame
            for face_encoding, face_location in zip(face_encodings, face_locations):
                # Compare face with known faces
                matches = face_recognition.compare_faces(known_face_encodings, face_encoding, tolerance=0.6)
                name = "Unknown"
                
                # If match found
                if True in matches:
                    # Find the best match
                    face_distances = face_recognition.face_distance(known_face_encodings, face_encoding)
                    best_match_index = face_distances.argmin()
                    
                    if matches[best_match_index]:
                        name = known_face_names[best_match_index]
                        
                        # Mark attendance if not already marked today
                        if name not in seen_in_session:
                            attendance_marked = mark_attendance(name)
                            if attendance_marked:
                                seen_in_session.add(name)
                
                # Scale back up face locations (since we processed a smaller frame)
                top, right, bottom, left = face_location
                top *= 4
                right *= 4
                bottom *= 4
                left *= 4
                
                # Draw rectangle around face
                if name == "Unknown":
                    color = (0, 0, 255)  # Red for unknown
                else:
                    color = (0, 255, 0)  # Green for recognized
                
                cv2.rectangle(frame, (left, top), (right, bottom), color, 2)
                
                # Draw label with name
                cv2.rectangle(frame, (left, bottom - 35), (right, bottom), color, cv2.FILLED)
                cv2.putText(frame, name, (left + 6, bottom - 6), 
                           cv2.FONT_HERSHEY_DUPLEX, 0.6, (255, 255, 255), 1)
        
        # Display instructions on frame
        cv2.putText(frame, "Press 'Q' to quit", (10, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        
        # Display attendance count
        attendance_text = f"Attendance marked: {len(seen_in_session)}"
        cv2.putText(frame, attendance_text, (10, 60), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        
        # Show frame
        cv2.imshow('Face Recognition Attendance System - Press Q to quit', frame)
        
        # Check for 'q' key press
        if cv2.waitKey(1) & 0xFF == ord('q'):
            print("\n👋 Exiting...")
            break
    
    # Release resources
    cap.release()
    cv2.destroyAllWindows()
    
    # Final summary
    print("\n" + "="*50)
    print("     SESSION SUMMARY")
    print("="*50)
    print(f"✅ Attendance marked for {len(seen_in_session)} person(s) in this session:")
    for name in seen_in_session:
        print(f"   - {name}")
    print("\n💾 Check 'attendance/attendance.csv' for full attendance records")


if __name__ == "__main__":
    try:
        recognize_and_mark()
    except KeyboardInterrupt:
        print("\n\n⚠️  Program interrupted by user")
    except Exception as e:
        print(f"\n❌ An error occurred: {e}")
        import traceback
        traceback.print_exc()
