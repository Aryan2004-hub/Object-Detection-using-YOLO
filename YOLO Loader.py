import subprocess
import os
import urllib.request

print("=" * 700)
print("SETUP: Object Detection (YOLO)")
print("=" * 700)

# Download YOLO files
files_to_download = [
    ("https://pjreddie.com/media/files/yolov3.weights", "yolov3.weights"),
    ("https://raw.githubusercontent.com/pjreddie/darknet/master/cfg/yolov3.cfg", "yolov3.cfg"),
    ("https://raw.githubusercontent.com/pjreddie/darknet/master/data/coco.names", "coco.names"),
]

print("\nDownloading YOLO model files...")
print("-" * 700)

for url, filename in files_to_download:
    if os.path.exists(filename):
        print(f"✓ {filename} already exists")
    else:
        print(f"Downloading {filename} (this may take 2-3 minutes)...")
        try:
            urllib.request.urlretrieve(url, filename)
            print(f"✓ {filename} downloaded")
        except Exception as e:
            print(f"✗ Failed to download {filename}: {e}")

print("\n" + "=" * 700)
print("Installing Python packages...")
print("-" * 700)

packages = [
    "opencv-python",
    "numpy",
]

for package in packages:
    print(f"Installing {package}...")
    subprocess.run(["pip", "install", package, "-q"], check=False)

print("\n" + "=" * 700)
print("✓ SETUP COMPLETE!")
print("=" * 700)
print("\nYou can now run:")
print("  python object_detection_only.py")
print("\nFeatures:")
print("  • Real-time object detection with YOLO")
print("  • 80+ object classes (person, car, dog, etc.)")
print("  • Confidence scores for each detection")
print("  • Object count display")
print("=" * 700)
