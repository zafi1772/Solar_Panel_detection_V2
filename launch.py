#!/usr/bin/env python3
"""
Solar Panel Fault Detection - Smart Launcher
This script checks for dependencies, installs them if missing, and launches the GUI
"""

import subprocess
import sys
import os
import importlib
import platform

def print_status(message):
    """Print status message with formatting"""
    print(f"[INFO] {message}")

def print_success(message):
    """Print success message with formatting"""
    print(f"[SUCCESS] {message}")

def print_warning(message):
    """Print warning message with formatting"""
    print(f"[WARNING] {message}")

def print_error(message):
    """Print error message with formatting"""
    print(f"[ERROR] {message}")

def check_python_version():
    """Check if Python version is compatible"""
    version = sys.version_info
    if version.major < 3 or (version.major == 3 and version.minor < 8):
        print_error(f"Python 3.8+ required. Current version: {version.major}.{version.minor}")
        return False
    print_success(f"Python version: {version.major}.{version.minor}.{version.micro}")
    return True

def check_package(package_name, import_name=None):
    """Check if a package is installed"""
    if import_name is None:
        import_name = package_name
    
    try:
        importlib.import_module(import_name)
        return True
    except ImportError:
        return False

def install_package(package_name):
    """Install a package using pip"""
    try:
        print_status(f"Installing {package_name}...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", package_name])
        print_success(f"{package_name} installed successfully")
        return True
    except subprocess.CalledProcessError as e:
        print_error(f"Failed to install {package_name}: {e}")
        return False

def check_cuda():
    """Check if CUDA is available"""
    try:
        import torch
        if torch.cuda.is_available():
            cuda_version = torch.version.cuda
            gpu_count = torch.cuda.device_count()
            print_success(f"CUDA available: Version {cuda_version}, {gpu_count} GPU(s)")
            return True
        else:
            print_warning("CUDA not available - will use CPU")
            return False
    except ImportError:
        print_warning("PyTorch not installed - cannot check CUDA")
        return False

def check_model_file():
    """Check if the model file exists"""
    model_path = "best.pt"
    if os.path.exists(model_path):
        print_success(f"Model file found: {model_path}")
        return True
    else:
        print_warning(f"Model file not found: {model_path}")
        print_warning("Please ensure the model file is in the current directory")
        return False

def install_dependencies():
    """Install all required dependencies"""
    print_status("Checking and installing dependencies...")
    
    # Required packages with their import names
    packages = {
        'torch': 'torch',
        'torchvision': 'torchvision', 
        'ultralytics': 'ultralytics',
        'opencv-python': 'cv2',
        'Pillow': 'PIL',
        'numpy': 'numpy'
    }
    
    # Check and install packages
    for package, import_name in packages.items():
        if not check_package(package, import_name):
            print_status(f"{package} not found, installing...")
            if not install_package(package):
                print_error(f"Failed to install {package}")
                return False
        else:
            print_success(f"{package} is already installed")
    
    return True

def verify_installation():
    """Verify that all packages can be imported"""
    print_status("Verifying installation...")
    
    try:
        import torch
        print_success(f"PyTorch: {torch.__version__}")
        
        import cv2
        print_success(f"OpenCV: {cv2.__version__}")
        
        import ultralytics
        print_success(f"Ultralytics: {ultralytics.__version__}")
        
        from PIL import Image
        print_success("PIL/Pillow: Available")
        
        import numpy as np
        print_success(f"NumPy: {np.__version__}")
        
        import tkinter
        print_success("Tkinter: Available")
        
        return True
        
    except ImportError as e:
        print_error(f"Import verification failed: {e}")
        return False

def launch_gui():
    """Launch the main GUI application"""
    print_status("Launching Solar Panel Fault Detection GUI...")
    
    try:
        # Import and run the main application
        from Infer import main
        main()
    except ImportError as e:
        print_error(f"Failed to import Infer.py: {e}")
        return False
    except Exception as e:
        print_error(f"Failed to launch GUI: {e}")
        return False
    
    return True

def main():
    """Main launcher function"""
    print("=" * 50)
    print("Solar Panel Fault Detection - Smart Launcher")
    print("=" * 50)
    print()
    
    # Check Python version
    if not check_python_version():
        input("Press Enter to exit...")
        return
    
    # Check if we're in the right directory
    if not os.path.exists("Infer.py"):
        print_error("Infer.py not found in current directory")
        print_error("Please run this script from the SolarPanel-Fault directory")
        input("Press Enter to exit...")
        return
    
    # Install dependencies
    if not install_dependencies():
        print_error("Failed to install dependencies")
        input("Press Enter to exit...")
        return
    
    # Verify installation
    if not verify_installation():
        print_error("Installation verification failed")
        input("Press Enter to exit...")
        return
    
    # Check CUDA
    check_cuda()
    
    # Check model file
    check_model_file()
    
    print()
    print("=" * 50)
    print_success("All checks completed! Launching GUI...")
    print("=" * 50)
    print()
    
    # Launch GUI
    if not launch_gui():
        print_error("Failed to launch GUI")
        input("Press Enter to exit...")
        return

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n[INFO] Launch cancelled by user")
    except Exception as e:
        print_error(f"Unexpected error: {e}")
        input("Press Enter to exit...")
