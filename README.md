# 📸 Face-Based Attendance System

A complete Python-based attendance system that uses facial recognition to automatically mark attendance. Perfect for beginners learning computer vision and Python!

## 🎯 Project Overview

This system automates attendance marking using real-time face recognition through your webcam. It can:
- Capture and store face samples
- Train a face recognition model
- Recognize faces in real-time
- Automatically mark attendance
- Prevent duplicate entries on the same day

## ✨ Features

- **Easy Face Registration**: Capture face samples through webcam with a simple interface
- **High Accuracy**: Uses the `face_recognition` library for reliable face detection
- **Real-Time Recognition**: Instant face recognition and attendance marking
- **Duplicate Prevention**: Automatically prevents multiple attendance entries for the same person on the same day
- **CSV Storage**: Simple and portable attendance records
- **User-Friendly**: Clear console messages and visual feedback
- **Beginner-Friendly**: Well-commented code with helpful error messages

## 🛠 Technologies Used

- **Python 3.7+**: Main programming language
- **OpenCV**: Video capture and image processing
- **face_recognition**: Face detection and recognition (built on dlib)
- **NumPy**: Numerical operations
- **Pandas**: CSV file handling and data management

## 📁 Project Structure

```
Face_Attendance_System/
│
├── dataset/                    # Stores face images for each person
│   ├── Person1/               # Folder for Person 1's images
│   ├── Person2/               # Folder for Person 2's images
│   └── ...
│
├── attendance/                 # Attendance records
│   └── attendance.csv         # CSV file with attendance data
│
├── capture_faces.py           # Step 1: Capture face samples
├── train_model.py             # Step 2: Train face recognition model
├── recognize_and_mark.py      # Step 3: Real-time recognition & attendance
├── utils.py                   # Helper functions
├── face_encodings.pkl         # Trained model (generated after training)
├── requirements.txt           # Required Python packages
└── README.md                  # This file
```

## 🚀 Installation Steps

### 1. Prerequisites

Make sure you have Python 3.7 or higher installed. You can check by running:
```bash
python --version
```

### 2. Install CMake (Required for dlib)

**Windows:**
- Download and install CMake from: https://cmake.org/download/
- Or install via pip: `pip install cmake`

**Mac:**
```bash
brew install cmake
```

**Linux:**
```bash
sudo apt-get install cmake
```

### 3. Install Visual Studio Build Tools (Windows Only)

Download and install from: https://visualstudio.microsoft.com/visual-cpp-build-tools/
- Select "Desktop development with C++"

### 4. Clone or Download This Project

```bash
git clone <repository-url>
cd Face_Attendance_System
```

### 5. Install Python Dependencies

```bash
pip install -r requirements.txt
```

**Note**: Installation may take 5-10 minutes as `dlib` needs to be compiled.

## 📖 How to Use

### Step 1: Capture Face Samples

Run the face capture script:
```bash
python capture_faces.py
```

**What it does:**
- Opens your webcam
- Asks for the person's name
- Captures 50 face images from different angles
- Saves images in `dataset/[Name]/` folder

**Tips for best results:**
- Ensure good lighting
- Look directly at the camera
- Move your face slightly to capture different angles
- Try different expressions (neutral, smiling)

### Step 2: Train the Model

After capturing faces, train the recognition model:
```bash
python train_model.py
```

**What it does:**
- Loads all face images from the `dataset/` folder
- Generates face encodings (128-dimensional vectors)
- Saves the trained model as `face_encodings.pkl`

**Expected output:**
```
Found 2 person(s) in dataset:
   - John: 50 images
   - Sarah: 50 images

Training Summary:
   - Total persons: 2
   - Total face encodings: 100
```

### Step 3: Run Attendance System

Start the real-time face recognition and attendance system:
```bash
python recognize_and_mark.py
```

**What it does:**
- Opens your webcam
- Detects and recognizes faces in real-time
- Automatically marks attendance when a face is recognized
- Prevents duplicate entries for the same day
- Shows a green bounding box and name label for recognized faces

**Controls:**
- Press **'Q'** to quit

## 📊 Attendance CSV Format

The attendance is stored in `attendance/attendance.csv` with the following format:

```csv
Name,Date,Time
John,2024-02-12,09:15:23
Sarah,2024-02-12,09:16:45
John,2024-02-13,09:10:12
```

## 🔧 Common Issues and Fixes

### Issue 1: "Could not open webcam"
**Solution:**
- Check if your webcam is connected
- Close other applications using the webcam (Zoom, Teams, etc.)
- Try changing `cv2.VideoCapture(0)` to `cv2.VideoCapture(1)` in the code

### Issue 2: "dlib installation failed"
**Solution:**
- Install CMake first: `pip install cmake`
- Windows: Install Visual Studio Build Tools
- Mac: Install Xcode command line tools: `xcode-select --install`

### Issue 3: "No face detected during capture"
**Solution:**
- Ensure good lighting
- Position your face directly in front of the camera
- Make sure the camera is not blocked
- Try adjusting the `minNeighbors` parameter in `capture_faces.py`

### Issue 4: "Face not recognized"
**Solution:**
- Capture more face samples (50+ images)
- Ensure good lighting during both capture and recognition
- Try adjusting the `tolerance` parameter in `recognize_and_mark.py` (lower = stricter)

### Issue 5: "Module not found" errors
**Solution:**
```bash
pip install --upgrade pip
pip install -r requirements.txt
```

### Issue 6: Slow performance
**Solution:**
- The code already processes every 2nd frame
- Increase `process_every_n_frames` in `recognize_and_mark.py` to 3 or 4
- Reduce webcam resolution in the code

## 💡 Tips for Better Accuracy

1. **Capture Quality**: Capture face samples in similar lighting conditions to where you'll use the system
2. **Multiple Angles**: During capture, slowly move your head to different positions
3. **Consistent Environment**: Use the system in similar lighting to training
4. **Regular Updates**: Re-train the model if someone's appearance changes significantly
5. **Camera Quality**: A better quality webcam gives better results

## 🎓 Learning Resources

### Understanding the Code

**Face Recognition Pipeline:**
1. **Face Detection**: Finds face locations in an image (using Haar Cascade in capture, HOG in recognition)
2. **Face Encoding**: Converts face into a 128-dimensional vector
3. **Face Comparison**: Compares encodings using Euclidean distance
4. **Identification**: Matches faces with known encodings

**Key Libraries:**
- `cv2.VideoCapture()`: Captures video from webcam
- `face_recognition.face_locations()`: Finds faces in an image
- `face_recognition.face_encodings()`: Creates 128-D face encodings
- `face_recognition.compare_faces()`: Compares face encodings

### Want to Learn More?

- **OpenCV Tutorial**: https://docs.opencv.org/master/d9/df8/tutorial_root.html
- **Face Recognition Library**: https://github.com/ageitgey/face_recognition
- **Python for Computer Vision**: https://www.pyimagesearch.com/

## 🔮 Future Enhancements

Want to expand this project? Try adding:
- [ ] Multiple camera support
- [ ] Email notifications when attendance is marked
- [ ] Web dashboard for attendance viewing
- [ ] Database support (SQLite/MySQL)
- [ ] Export attendance to Excel
- [ ] Add/remove users without re-training
- [ ] Attendance reports and analytics
- [ ] Anti-spoofing (to prevent photo attacks)

## 🐛 Troubleshooting

If you encounter any issues:

1. Check that all dependencies are installed: `pip list`
2. Verify your Python version: `python --version` (should be 3.7+)
3. Make sure your webcam works in other applications
4. Read error messages carefully - they often indicate the problem
5. Check the console output for helpful hints

## 📝 Sample Usage Workflow

```bash
# 1. Capture faces for John
python capture_faces.py
# Enter name: John
# (Captures 50 images)

# 2. Capture faces for Sarah
python capture_faces.py
# Enter name: Sarah
# (Captures 50 images)

# 3. Train the model
python train_model.py
# (Generates face_encodings.pkl)

# 4. Run attendance system
python recognize_and_mark.py
# (Recognition starts, attendance marked automatically)
```

## 📄 License

This project is created for educational purposes. Feel free to use and modify it for your learning!

## 🤝 Contributing

This is a learning project! Feel free to:
- Report bugs
- Suggest features
- Improve documentation
- Share your enhancements

## ⚠️ Important Notes

- This system is for educational purposes
- Face recognition accuracy depends on lighting and camera quality
- Always get consent before capturing someone's face data
- Keep face data secure and respect privacy
- The system works best with 2-10 registered people

## 📞 Support

If you have questions or need help:
1. Read this README carefully
2. Check the "Common Issues" section
3. Review the error messages - they're designed to be helpful!
4. Look at the comments in the code files

---

**Happy Learning! 🎉**

Built with ❤️ for beginners learning Computer Vision and Python
