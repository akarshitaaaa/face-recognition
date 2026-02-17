"""
Utility Functions for Face Attendance System
Contains helper functions used across the project
"""

import os
import pandas as pd
from datetime import datetime


def create_directory(path):
    """
    Create a directory if it doesn't exist
    
    Args:
        path (str): Directory path to create
    """
    if not os.path.exists(path):
        os.makedirs(path)
        print(f"✅ Created directory: {path}")
    else:
        print(f"ℹ️  Directory already exists: {path}")


def get_attendance_file_path():
    """
    Get the path to the attendance CSV file
    
    Returns:
        str: Path to attendance.csv
    """
    return os.path.join("attendance", "attendance.csv")


def initialize_attendance_file():
    """
    Create attendance CSV file with headers if it doesn't exist
    """
    create_directory("attendance")
    attendance_file = get_attendance_file_path()
    
    if not os.path.exists(attendance_file):
        # Create a new CSV file with headers
        df = pd.DataFrame(columns=["Name", "Date", "Time"])
        df.to_csv(attendance_file, index=False)
        print(f"✅ Created attendance file: {attendance_file}")
    else:
        print(f"ℹ️  Attendance file already exists: {attendance_file}")


def is_already_marked(name, date):
    """
    Check if attendance is already marked for a person on a given date
    
    Args:
        name (str): Person's name
        date (str): Date in YYYY-MM-DD format
    
    Returns:
        bool: True if already marked, False otherwise
    """
    attendance_file = get_attendance_file_path()
    
    try:
        # Read the attendance CSV
        df = pd.read_csv(attendance_file)
        
        # Check if this person has attendance marked today
        already_marked = ((df['Name'] == name) & (df['Date'] == date)).any()
        return already_marked
    
    except Exception as e:
        print(f"⚠️  Error checking attendance: {e}")
        return False


def mark_attendance(name):
    """
    Mark attendance for a person
    
    Args:
        name (str): Person's name
    
    Returns:
        bool: True if attendance marked successfully, False if already marked
    """
    # Get current date and time
    now = datetime.now()
    date_str = now.strftime("%Y-%m-%d")
    time_str = now.strftime("%H:%M:%S")
    
    # Check if already marked today
    if is_already_marked(name, date_str):
        print(f"ℹ️  Attendance already marked for {name} today!")
        return False
    
    # Mark attendance
    try:
        attendance_file = get_attendance_file_path()
        
        # Create new entry
        new_entry = pd.DataFrame({
            "Name": [name],
            "Date": [date_str],
            "Time": [time_str]
        })
        
        # Append to CSV
        new_entry.to_csv(attendance_file, mode='a', header=False, index=False)
        print(f"✅ Attendance marked for {name} at {time_str}")
        return True
    
    except Exception as e:
        print(f"❌ Error marking attendance: {e}")
        return False


def get_today_attendance():
    """
    Get list of people who have marked attendance today
    
    Returns:
        list: List of names
    """
    attendance_file = get_attendance_file_path()
    today = datetime.now().strftime("%Y-%m-%d")
    
    try:
        df = pd.read_csv(attendance_file)
        today_attendance = df[df['Date'] == today]['Name'].tolist()
        return today_attendance
    except Exception as e:
        print(f"⚠️  Error reading attendance: {e}")
        return []


def validate_name(name):
    """
    Validate that the name is not empty and contains only valid characters
    
    Args:
        name (str): Name to validate
    
    Returns:
        bool: True if valid, False otherwise
    """
    if not name or name.strip() == "":
        return False
    
    # Check if name contains only letters, numbers, spaces, and underscores
    if not all(c.isalnum() or c.isspace() or c == '_' for c in name):
        return False
    
    return True
