"""
Face Recognition Model Training Module
Trains the face recognition model using captured face images
Run this after capturing face images with capture_faces.py
"""

import face_recognition
import os
import pickle
import cv2


def train_model():
    """
    Train face recognition model using images in dataset folder
    """
    print("\n" + "="*50)
    print("     FACE RECOGNITION MODEL TRAINING")
    print("="*50 + "\n")
    
    # Path to dataset folder
    dataset_path = "dataset"
    
    # Check if dataset folder exists
    if not os.path.exists(dataset_path):
        print("❌ Error: 'dataset' folder not found!")
        print("💡 Please run 'capture_faces.py' first to create face samples")
        return
    
    # Get list of all persons (subdirectories in dataset)
    persons = [d for d in os.listdir(dataset_path) if os.path.isdir(os.path.join(dataset_path, d))]
    
    if len(persons) == 0:
        print("❌ Error: No person folders found in dataset!")
        print("💡 Please run 'capture_faces.py' first to create face samples")
        return
    
    print(f"📂 Found {len(persons)} person(s) in dataset:")
    for person in persons:
        num_images = len([f for f in os.listdir(os.path.join(dataset_path, person)) if f.endswith('.jpg')])
        print(f"   - {person}: {num_images} images")
    
    print("\n🔄 Starting training process...\n")
    
    # Lists to store face encodings and corresponding names
    known_face_encodings = []
    known_face_names = []
    
    # Process each person's folder
    for person_name in persons:
        person_folder = os.path.join(dataset_path, person_name)
        
        # Get all image files for this person
        image_files = [f for f in os.listdir(person_folder) if f.endswith('.jpg')]
        
        print(f"⏳ Processing {person_name}...")
        
        successful_encodings = 0
        
        # Process each image
        for img_file in image_files:
            img_path = os.path.join(person_folder, img_file)
            
            try:
                # Load image
                image = face_recognition.load_image_file(img_path)
                
                # Get face encodings (128-dimensional face embedding)
                encodings = face_recognition.face_encodings(image)
                
                # Check if face was found
                if len(encodings) > 0:
                    # Take the first face encoding (assuming one face per image)
                    encoding = encodings[0]
                    
                    # Store encoding and name
                    known_face_encodings.append(encoding)
                    known_face_names.append(person_name)
                    
                    successful_encodings += 1
                else:
                    print(f"   ⚠️  No face found in {img_file}")
            
            except Exception as e:
                print(f"   ❌ Error processing {img_file}: {e}")
        
        print(f"   ✅ Successfully encoded {successful_encodings}/{len(image_files)} images\n")
    
    # Check if we have any encodings
    if len(known_face_encodings) == 0:
        print("❌ Error: No face encodings could be generated!")
        print("💡 Make sure your images contain clear, visible faces")
        return
    
    print(f"📊 Training Summary:")
    print(f"   - Total persons: {len(set(known_face_names))}")
    print(f"   - Total face encodings: {len(known_face_encodings)}")
    
    # Save the trained model (encodings and names)
    print("\n💾 Saving trained model...")
    
    model_data = {
        'encodings': known_face_encodings,
        'names': known_face_names
    }
    
    # Save to pickle file
    with open('face_encodings.pkl', 'wb') as f:
        pickle.dump(model_data, f)
    
    print("✅ Model saved successfully as 'face_encodings.pkl'")
    print("\n🎉 Training completed!")
    print("➡️  Next step: Run 'recognize_and_mark.py' to start attendance system")


if __name__ == "__main__":
    try:
        train_model()
    except KeyboardInterrupt:
        print("\n\n⚠️  Training interrupted by user")
    except Exception as e:
        print(f"\n❌ An error occurred: {e}")
        import traceback
        traceback.print_exc()
