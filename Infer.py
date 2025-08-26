import tkinter as tk
from tkinter import filedialog, messagebox
from ultralytics import YOLO
import cv2
import os
from PIL import Image, ImageTk
import numpy as np

class SolarPanelFaultDetector:
    def __init__(self):
        self.model = None
        self.root = tk.Tk()
        self.root.title("Solar Panel Fault Detector")
        self.root.geometry("800x600")
        
        # Load the model
        self.load_model()
        
        # Create GUI
        self.create_gui()
        
    def load_model(self):
        """Load the YOLO model from best.pt"""
        try:
            model_path = "best.pt"
            if not os.path.exists(model_path):
                messagebox.showerror("Error", f"Model file {model_path} not found!")
                return
                
            self.model = YOLO(model_path)
            print(f"Model loaded successfully from {model_path}")
        except Exception as e:
            messagebox.showerror("Error", f"Failed to load model: {str(e)}")
            print(f"Error loading model: {e}")
    
    def create_gui(self):
        """Create the graphical user interface"""
        # Main frame
        main_frame = tk.Frame(self.root)
        main_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        # Title
        title_label = tk.Label(main_frame, text="Solar Panel Fault Detection", 
                             font=("Arial", 16, "bold"))
        title_label.pack(pady=(0, 20))
        
        # Button frame
        button_frame = tk.Frame(main_frame)
        button_frame.pack(pady=20)
        
        # Select Image button
        self.select_btn = tk.Button(button_frame, text="Select Image", 
                                  command=self.select_image, 
                                  font=("Arial", 12), 
                                  bg="#4CAF50", fg="white",
                                  relief=tk.RAISED, bd=3)
        self.select_btn.pack(side=tk.LEFT, padx=10)
        
        # Detect button
        self.detect_btn = tk.Button(button_frame, text="Detect Faults", 
                                  command=self.detect_faults, 
                                  font=("Arial", 12), 
                                  bg="#2196F3", fg="white",
                                  relief=tk.RAISED, bd=3,
                                  state=tk.DISABLED)
        self.detect_btn.pack(side=tk.LEFT, padx=10)
        
        # Clear button
        self.clear_btn = tk.Button(button_frame, text="Clear", 
                                 command=self.clear_display, 
                                 font=("Arial", 12), 
                                 bg="#FF9800", fg="white",
                                 relief=tk.RAISED, bd=3)
        self.clear_btn.pack(side=tk.LEFT, padx=10)
        
        # Toggle View button
        self.toggle_btn = tk.Button(button_frame, text="Toggle View", 
                                  command=self.toggle_view, 
                                  font=("Arial", 12), 
                                  bg="#9C27B0", fg="white",
                                  relief=tk.RAISED, bd=3,
                                  state=tk.DISABLED)
        self.toggle_btn.pack(side=tk.LEFT, padx=10)
        
        # Image display frame
        self.image_frame = tk.Frame(main_frame, bg="lightgray", relief=tk.SUNKEN, bd=2)
        self.image_frame.pack(fill=tk.BOTH, expand=True, pady=20)
        
        # Image label
        self.image_label = tk.Label(self.image_frame, text="No image selected", 
                                  font=("Arial", 12), bg="lightgray")
        self.image_label.pack(expand=True)
        
        # Results frame
        self.results_frame = tk.Frame(main_frame)
        self.results_frame.pack(fill=tk.X, pady=(10, 0))
        
        # Results text
        self.results_text = tk.Text(self.results_frame, height=8, width=80, 
                                   font=("Arial", 10), wrap=tk.WORD)
        self.results_text.pack(fill=tk.X)
        
        # Scrollbar for results
        scrollbar = tk.Scrollbar(self.results_frame, orient=tk.VERTICAL, command=self.results_text.yview)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        self.results_text.config(yscrollcommand=scrollbar.set)
        
        self.selected_image_path = None
        self.original_image = None
        self.detection_image = None
        self.showing_detection = False
        
    def select_image(self):
        """Open file dialog to select an image"""
        file_types = [
            ("Image files", "*.jpg *.jpeg *.png *.bmp *.tiff *.tif"),
            ("JPEG files", "*.jpg *.jpeg"),
            ("PNG files", "*.png"),
            ("All files", "*.*")
        ]
        
        file_path = filedialog.askopenfilename(
            title="Select an image file",
            filetypes=file_types
        )
        
        if file_path:
            self.selected_image_path = file_path
            self.display_image(file_path)
            self.detect_btn.config(state=tk.NORMAL)
            self.toggle_btn.config(state=tk.DISABLED)
            self.detection_image = None
            self.showing_detection = False
            self.results_text.delete(1.0, tk.END)
            self.results_text.insert(tk.END, f"Image selected: {os.path.basename(file_path)}\n")
    
    def display_image(self, image_path):
        """Display the selected image in the GUI"""
        try:
            # Load image with PIL
            image = Image.open(image_path)
            
            # Resize image to fit in the display frame (max 400x400)
            display_size = (400, 400)
            image.thumbnail(display_size, Image.Resampling.LANCZOS)
            
            # Convert to PhotoImage for tkinter
            photo = ImageTk.PhotoImage(image)
            
            # Update the label
            self.image_label.config(image=photo, text="")
            self.image_label.image = photo  # Keep a reference
            
            # Store original image for detection
            self.original_image = cv2.imread(image_path)
            
        except Exception as e:
            messagebox.showerror("Error", f"Failed to load image: {str(e)}")
            print(f"Error loading image: {e}")
    
    def detect_faults(self):
        """Perform fault detection on the selected image"""
        if not self.model or self.original_image is None:
            messagebox.showerror("Error", "Model not loaded or no image selected!")
            return
        
        try:
            # Perform inference
            results = self.model(self.original_image)
            
            # Process results
            self.process_results(results)
            
            # Display image with bounding boxes
            self.display_detection_image(results)
            
        except Exception as e:
            messagebox.showerror("Error", f"Detection failed: {str(e)}")
            print(f"Error during detection: {e}")
    
    def process_results(self, results):
        """Process and display the detection results"""
        self.results_text.delete(1.0, tk.END)
        
        if not results or len(results) == 0:
            self.results_text.insert(tk.END, "No detections found.\n")
            return
        
        result = results[0]  # Get first result
        
        # Display detection summary
        self.results_text.insert(tk.END, f"Detection Results:\n")
        self.results_text.insert(tk.END, f"{'='*50}\n\n")
        
        if result.boxes is not None:
            num_detections = len(result.boxes)
            self.results_text.insert(tk.END, f"Total detections: {num_detections}\n\n")
            
            # Get class names
            class_names = result.names
            
            # Process each detection
            for i, (box, conf, cls) in enumerate(zip(result.boxes.xyxy, result.boxes.conf, result.boxes.cls)):
                class_id = int(cls.item())
                class_name = class_names.get(class_id, f"Class {class_id}")
                confidence = conf.item()
                
                # Format coordinates
                x1, y1, x2, y2 = box.tolist()
                
                self.results_text.insert(tk.END, f"Detection {i+1}:\n")
                self.results_text.insert(tk.END, f"  Class: {class_name}\n")
                self.results_text.insert(tk.END, f"  Confidence: {confidence:.3f}\n")
                self.results_text.insert(tk.END, f"  Bounding Box: ({x1:.1f}, {y1:.1f}) to ({x2:.1f}, {y2:.1f})\n")
                self.results_text.insert(tk.END, f"  Area: {(x2-x1)*(y2-y1):.1f} pixels²\n\n")
        else:
            self.results_text.insert(tk.END, "No objects detected in the image.\n")
        
        # Display model info
        self.results_text.insert(tk.END, f"{'='*50}\n")
        self.results_text.insert(tk.END, f"Model: best.pt\n")
        self.results_text.insert(tk.END, f"Image processed successfully!\n")
    
    def display_detection_image(self, results):
        """Display the image with detection bounding boxes drawn on it"""
        if not results or len(results) == 0:
            return
        
        try:
            # Get the first result
            result = results[0]
            
            # Create a copy of the original image for drawing
            detection_image = self.original_image.copy()
            
            # Draw bounding boxes if detections exist
            if result.boxes is not None and len(result.boxes) > 0:
                # Get class names
                class_names = result.names
                
                # Draw each detection
                for box, conf, cls in zip(result.boxes.xyxy, result.boxes.conf, result.boxes.cls):
                    class_id = int(cls.item())
                    class_name = class_names.get(class_id, f"Class {class_id}")
                    confidence = conf.item()
                    
                    # Get coordinates
                    x1, y1, x2, y2 = map(int, box.tolist())
                    
                    # Draw bounding box
                    cv2.rectangle(detection_image, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    
                    # Create label text
                    label = f"{class_name}: {confidence:.2f}"
                    
                    # Calculate label position
                    label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)[0]
                    label_y = y1 - 10 if y1 - 25 > 0 else y1 + 25
                    
                    # Draw label background
                    cv2.rectangle(detection_image, (x1, label_y - label_size[1] - 10), 
                                 (x1 + label_size[0], label_y), (0, 255, 0), -1)
                    
                    # Draw label text
                    cv2.putText(detection_image, label, (x1, label_y - 5), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 2)
            
            # Convert BGR to RGB for PIL
            detection_image_rgb = cv2.cvtColor(detection_image, cv2.COLOR_BGR2RGB)
            
            # Convert to PIL Image
            pil_image = Image.fromarray(detection_image_rgb)
            
            # Resize for display (max 400x400)
            display_size = (400, 400)
            pil_image.thumbnail(display_size, Image.Resampling.LANCZOS)
            
            # Convert to PhotoImage for tkinter
            photo = ImageTk.PhotoImage(pil_image)
            
            # Update the image label
            self.image_label.config(image=photo, text="")
            self.image_label.image = photo  # Keep a reference
            
            # Store the detection image for toggle functionality
            self.detection_image = detection_image
            self.toggle_btn.config(state=tk.NORMAL)
            
        except Exception as e:
            print(f"Error displaying detection image: {e}")
            messagebox.showerror("Error", f"Failed to display detection image: {str(e)}")
    
    def toggle_view(self):
        """Toggle between original image and detection image"""
        if not self.original_image or not self.detection_image:
            return
        
        try:
            if self.showing_detection:
                # Show original image
                self.display_image(self.selected_image_path)
                self.showing_detection = False
                self.toggle_btn.config(text="Show Detections")
            else:
                # Show detection image
                pil_image = Image.fromarray(cv2.cvtColor(self.detection_image, cv2.COLOR_BGR2RGB))
                display_size = (400, 400)
                pil_image.thumbnail(display_size, Image.Resampling.LANCZOS)
                photo = ImageTk.PhotoImage(pil_image)
                self.image_label.config(image=photo, text="")
                self.image_label.image = photo
                self.showing_detection = True
                self.toggle_btn.config(text="Show Original")
                
        except Exception as e:
            print(f"Error toggling view: {e}")
            messagebox.showerror("Error", f"Failed to toggle view: {str(e)}")
    
    def clear_display(self):
        """Clear the current image and results"""
        self.selected_image_path = None
        self.original_image = None
        self.detection_image = None
        self.showing_detection = False
        self.image_label.config(image="", text="No image selected")
        self.results_text.delete(1.0, tk.END)
        self.detect_btn.config(state=tk.DISABLED)
        self.toggle_btn.config(state=tk.DISABLED)
    
    def run(self):
        """Start the GUI application"""
        self.root.mainloop()

def main():
    """Main function to run the application"""
    try:
        app = SolarPanelFaultDetector()
        app.run()
    except Exception as e:
        print(f"Application error: {e}")
        messagebox.showerror("Fatal Error", f"Application failed to start: {str(e)}")

if __name__ == "__main__":
    main()
