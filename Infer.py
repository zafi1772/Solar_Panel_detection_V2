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
        self.root.title("Solar Panel Fault Detector - Multi Image")
        self.root.geometry("1200x800")
        
        # Load the model
        self.load_model()
        
        # Initialize image storage
        self.selected_images = [None, None, None]  # 3 image slots
        self.original_images = [None, None, None]  # CV2 images
        self.detection_images = [None, None, None]  # Detection results
        self.showing_detection = False
        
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
        title_label = tk.Label(main_frame, text="Solar Panel Fault Detection - Multi Image", 
                             font=("Arial", 16, "bold"))
        title_label.pack(pady=(0, 20))
        
        # Upload section
        upload_frame = tk.LabelFrame(main_frame, text="Image Upload (At least 1 required)", 
                                   font=("Arial", 12, "bold"), padx=10, pady=10)
        upload_frame.pack(fill=tk.X, pady=(0, 20))
        
        # Upload buttons frame
        upload_buttons_frame = tk.Frame(upload_frame)
        upload_buttons_frame.pack(fill=tk.X)
        
        # Upload buttons
        self.upload_buttons = []
        self.image_labels = []
        
        for i in range(3):
            # Button frame for each upload
            btn_frame = tk.Frame(upload_buttons_frame)
            btn_frame.pack(side=tk.LEFT, padx=10, fill=tk.X, expand=True)
            
            # Upload button
            btn_text = f"Upload Image {i+1}" + (" (Required)" if i == 0 else " (Optional)")
            btn = tk.Button(btn_frame, text=btn_text, 
                          command=lambda idx=i: self.select_image(idx),
                          font=("Arial", 10), 
                          bg="#4CAF50" if i == 0 else "#2196F3", 
                          fg="white",
                          relief=tk.RAISED, bd=2)
            btn.pack(fill=tk.X, pady=2)
            self.upload_buttons.append(btn)
            
            # Image preview label
            img_label = tk.Label(btn_frame, text=f"No image {i+1}", 
                               font=("Arial", 8), bg="lightgray", 
                               width=15, height=3)
            img_label.pack(fill=tk.X, pady=2)
            self.image_labels.append(img_label)
        
        # Control buttons frame
        control_frame = tk.Frame(main_frame)
        control_frame.pack(pady=20)
        
        # Detect button
        self.detect_btn = tk.Button(control_frame, text="Detect Faults", 
                                  command=self.detect_faults, 
                                  font=("Arial", 12), 
                                  bg="#FF5722", fg="white",
                                  relief=tk.RAISED, bd=3,
                                  state=tk.DISABLED)
        self.detect_btn.pack(side=tk.LEFT, padx=10)
        
        # Clear button
        self.clear_btn = tk.Button(control_frame, text="Clear All", 
                                 command=self.clear_display, 
                                 font=("Arial", 12), 
                                 bg="#FF9800", fg="white",
                                 relief=tk.RAISED, bd=3)
        self.clear_btn.pack(side=tk.LEFT, padx=10)
        
        # Toggle View button
        self.toggle_btn = tk.Button(control_frame, text="Toggle View", 
                                  command=self.toggle_view, 
                                  font=("Arial", 12), 
                                  bg="#9C27B0", fg="white",
                                  relief=tk.RAISED, bd=3,
                                  state=tk.DISABLED)
        self.toggle_btn.pack(side=tk.LEFT, padx=10)
        
        # Results display frame
        results_frame = tk.LabelFrame(main_frame, text="Detection Results", 
                                    font=("Arial", 12, "bold"), padx=10, pady=10)
        results_frame.pack(fill=tk.BOTH, expand=True, pady=(0, 10))
        
        # Images display frame
        self.images_display_frame = tk.Frame(results_frame)
        self.images_display_frame.pack(fill=tk.BOTH, expand=True, pady=(0, 10))
        
        # Results text frame
        text_frame = tk.Frame(results_frame)
        text_frame.pack(fill=tk.X)
        
        # Results text
        self.results_text = tk.Text(text_frame, height=6, width=80, 
                                   font=("Arial", 10), wrap=tk.WORD)
        self.results_text.pack(fill=tk.X, side=tk.LEFT)
        
        # Scrollbar for results
        scrollbar = tk.Scrollbar(text_frame, orient=tk.VERTICAL, command=self.results_text.yview)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        self.results_text.config(yscrollcommand=scrollbar.set)
        
    def select_image(self, index):
        """Open file dialog to select an image for the specified slot"""
        file_types = [
            ("Image files", "*.jpg *.jpeg *.png *.bmp *.tiff *.tif"),
            ("JPEG files", "*.jpg *.jpeg"),
            ("PNG files", "*.png"),
            ("All files", "*.*")
        ]
        
        file_path = filedialog.askopenfilename(
            title=f"Select Image {index + 1}",
            filetypes=file_types
        )
        
        if file_path:
            self.selected_images[index] = file_path
            self.display_image_preview(file_path, index)
            self.update_detect_button_state()
            self.results_text.delete(1.0, tk.END)
            self.results_text.insert(tk.END, f"Image {index + 1} selected: {os.path.basename(file_path)}\n")
    
    def display_image_preview(self, image_path, index):
        """Display a small preview of the selected image"""
        try:
            # Load image with PIL
            image = Image.open(image_path)
            
            # Resize to small preview (100x100)
            preview_size = (100, 100)
            image.thumbnail(preview_size, Image.Resampling.LANCZOS)
            
            # Convert to PhotoImage for tkinter
            photo = ImageTk.PhotoImage(image)
            
            # Update the preview label
            self.image_labels[index].config(image=photo, text="")
            self.image_labels[index].image = photo  # Keep a reference
            
            # Store original image for detection
            self.original_images[index] = cv2.imread(image_path)
            
        except Exception as e:
            messagebox.showerror("Error", f"Failed to load image {index + 1}: {str(e)}")
            print(f"Error loading image {index + 1}: {e}")
    
    def update_detect_button_state(self):
        """Update the detect button state based on whether at least one image is selected"""
        has_image = any(img is not None for img in self.selected_images)
        self.detect_btn.config(state=tk.NORMAL if has_image else tk.DISABLED)
    
    def detect_faults(self):
        """Perform fault detection on all selected images"""
        if not self.model:
            messagebox.showerror("Error", "Model not loaded!")
            return
        
        # Get list of images to process
        images_to_process = []
        for i, (img_path, cv_img) in enumerate(zip(self.selected_images, self.original_images)):
            if img_path is not None and cv_img is not None:
                images_to_process.append((i, img_path, cv_img))
        
        if not images_to_process:
            messagebox.showerror("Error", "No images selected!")
            return
        
        try:
            # Clear previous results
            self.clear_results_display()
            
            # Process each image
            all_results = []
            for idx, img_path, cv_img in images_to_process:
                # Perform inference
                results = self.model(cv_img)
                all_results.append((idx, img_path, cv_img, results))
                
                # Process results for this image
                self.process_results_for_image(idx, img_path, results)
            
            # Display all images with results
            self.display_all_images(all_results)
            
            # Enable toggle button
            self.toggle_btn.config(state=tk.NORMAL)
            
        except Exception as e:
            messagebox.showerror("Error", f"Detection failed: {str(e)}")
            print(f"Error during detection: {e}")
    
    def process_results_for_image(self, index, image_path, results):
        """Process and display results for a single image"""
        if not results or len(results) == 0:
            self.results_text.insert(tk.END, f"Image {index + 1}: No detections found.\n\n")
            return
        
        result = results[0]  # Get first result
        
        # Display detection summary for this image
        self.results_text.insert(tk.END, f"Image {index + 1} ({os.path.basename(image_path)}):\n")
        self.results_text.insert(tk.END, f"{'='*40}\n")
        
        if result.boxes is not None:
            num_detections = len(result.boxes)
            self.results_text.insert(tk.END, f"Total detections: {num_detections}\n")
            
            # Get class names
            class_names = result.names
            
            # Process each detection
            for i, (box, conf, cls) in enumerate(zip(result.boxes.xyxy, result.boxes.conf, result.boxes.cls)):
                class_id = int(cls.item())
                class_name = class_names.get(class_id, f"Class {class_id}")
                confidence = conf.item()
                
                # Format coordinates
                x1, y1, x2, y2 = box.tolist()
                
                self.results_text.insert(tk.END, f"  Detection {i+1}: {class_name} (Conf: {confidence:.3f})\n")
        else:
            self.results_text.insert(tk.END, "No objects detected.\n")
        
        self.results_text.insert(tk.END, "\n")
    
    def display_all_images(self, all_results):
        """Display all processed images in a grid layout"""
        # Clear previous images
        for widget in self.images_display_frame.winfo_children():
            widget.destroy()
        
        num_images = len(all_results)
        if num_images == 0:
            return
        
        # Create grid layout based on number of images
        if num_images == 1:
            cols = 1
        elif num_images == 2:
            cols = 2
        else:  # 3 images
            cols = 3
        
        # Display each image
        for i, (idx, img_path, cv_img, results) in enumerate(all_results):
            # Create frame for this image
            img_frame = tk.Frame(self.images_display_frame, relief=tk.RAISED, bd=2)
            img_frame.grid(row=0, column=i, padx=5, pady=5, sticky="nsew")
            
            # Configure grid weights
            self.images_display_frame.grid_columnconfigure(i, weight=1)
            
            # Image title
            title_label = tk.Label(img_frame, text=f"Image {idx + 1}: {os.path.basename(img_path)}", 
                                 font=("Arial", 10, "bold"))
            title_label.pack(pady=(5, 0))
            
            # Display original image
            self.display_single_image(cv_img, img_frame, "Original")
            
            # Display detection image
            if results and len(results) > 0:
                detection_img = self.create_detection_image(cv_img, results[0])
                self.display_single_image(detection_img, img_frame, "Detection")
                self.detection_images[idx] = detection_img
    
    def display_single_image(self, cv_image, parent_frame, title):
        """Display a single image in the given frame"""
        try:
            # Convert BGR to RGB for PIL
            if len(cv_image.shape) == 3:
                rgb_image = cv2.cvtColor(cv_image, cv2.COLOR_BGR2RGB)
            else:
                rgb_image = cv_image
            
            # Convert to PIL Image
            pil_image = Image.fromarray(rgb_image)
            
            # Resize for display (max 200x200)
            display_size = (200, 200)
            pil_image.thumbnail(display_size, Image.Resampling.LANCZOS)
            
            # Convert to PhotoImage for tkinter
            photo = ImageTk.PhotoImage(pil_image)
            
            # Create label for image
            img_label = tk.Label(parent_frame, image=photo, text=title, 
                               compound=tk.TOP, font=("Arial", 8))
            img_label.image = photo  # Keep a reference
            img_label.pack(pady=5)
            
        except Exception as e:
            print(f"Error displaying image: {e}")
    
    def create_detection_image(self, original_image, result):
        """Create detection image with bounding boxes"""
        detection_image = original_image.copy()
        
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
        
        return detection_image
    
    def clear_results_display(self):
        """Clear the results display area"""
        for widget in self.images_display_frame.winfo_children():
            widget.destroy()
        self.results_text.delete(1.0, tk.END)
    
    def toggle_view(self):
        """Toggle between original and detection images"""
        # This would require storing both original and detection images
        # For now, we'll just show a message
        messagebox.showinfo("Toggle View", "Toggle functionality will be implemented in the next version")
    
    def clear_display(self):
        """Clear all images and results"""
        # Clear image storage
        self.selected_images = [None, None, None]
        self.original_images = [None, None, None]
        self.detection_images = [None, None, None]
        self.showing_detection = False
        
        # Clear preview labels
        for label in self.image_labels:
            label.config(image="", text="No image")
            label.image = None
        
        # Clear results display
        self.clear_results_display()
        
        # Update button states
        self.update_detect_button_state()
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