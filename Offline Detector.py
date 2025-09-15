import os
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from PIL import Image, ImageTk, ImageFilter
import cv2
from ultralytics import YOLO
import threading
import time

# ------------------------ Configuration ------------------------
# Path to the trained YOLOv8 model
MODEL_PATH = r"D:\Drone Detection\runs\detect\train\weights\best.pt"

# Output directories for images and videos
OUTPUT_DIR = "outputs"
IMAGE_OUTPUT = os.path.join(OUTPUT_DIR, "images")
VIDEO_OUTPUT = os.path.join(OUTPUT_DIR, "videos")
os.makedirs(IMAGE_OUTPUT, exist_ok=True)
os.makedirs(VIDEO_OUTPUT, exist_ok=True)

# Load the YOLO model
try:
    model = YOLO(MODEL_PATH)
    model_loaded = True
except Exception as e:
    model_loaded = False
    print(f"Model loading error: {e}")


# ------------------------ Modern Theme Colors ------------------------
class Theme:
    # Dark theme with gradients
    BG_PRIMARY = "#0F172A"  # Dark blue-gray
    BG_SECONDARY = "#1E293B"  # Lighter blue-gray
    BG_TERTIARY = "#334155"  # Even lighter
    ACCENT_PRIMARY = "#3B82F6"  # Blue
    ACCENT_SECONDARY = "#8B5CF6"  # Purple
    SUCCESS = "#10B981"  # Green
    WARNING = "#F59E0B"  # Amber
    ERROR = "#EF4444"  # Red
    TEXT_PRIMARY = "#F8FAFC"  # Light gray
    TEXT_SECONDARY = "#CBD5E1"  # Medium gray
    BORDER = "#475569"  # Border gray


# ------------------------ Custom Widgets ------------------------
class ModernButton(tk.Button):
    def __init__(self, parent, text, command=None, style="primary", **kwargs):
        # Set default styles based on button type
        if style == "primary":
            bg_color = Theme.ACCENT_PRIMARY
            hover_color = "#2563EB"
        elif style == "secondary":
            bg_color = Theme.ACCENT_SECONDARY
            hover_color = "#7C3AED"
        elif style == "success":
            bg_color = Theme.SUCCESS
            hover_color = "#059669"
        else:
            bg_color = Theme.BG_TERTIARY
            hover_color = Theme.BORDER

        super().__init__(
            parent,
            text=text,
            command=command,
            bg=bg_color,
            fg=Theme.TEXT_PRIMARY,
            font=("Segoe UI", 11, "bold"),
            relief="flat",
            borderwidth=0,
            cursor="hand2",
            padx=30,
            pady=12,
            **kwargs
        )

        # Hover effects
        self.default_bg = bg_color
        self.hover_bg = hover_color
        self.bind("<Enter>", self._on_enter)
        self.bind("<Leave>", self._on_leave)

    def _on_enter(self, e):
        self.config(bg=self.hover_bg)

    def _on_leave(self, e):
        self.config(bg=self.default_bg)


class ModernFrame(tk.Frame):
    def __init__(self, parent, **kwargs):
        super().__init__(
            parent,
            bg=Theme.BG_SECONDARY,
            relief="flat",
            borderwidth=1,
            highlightbackground=Theme.BORDER,
            highlightthickness=1,
            **kwargs
        )


class StatusIndicator(tk.Frame):
    def __init__(self, parent):
        super().__init__(parent, bg=Theme.BG_PRIMARY)
        self.status_label = tk.Label(
            self,
            text="● Ready",
            font=("Segoe UI", 10),
            fg=Theme.SUCCESS,
            bg=Theme.BG_PRIMARY
        )
        self.status_label.pack(side=tk.LEFT, padx=10)

    def update_status(self, message, status_type="info"):
        color_map = {
            "success": Theme.SUCCESS,
            "warning": Theme.WARNING,
            "error": Theme.ERROR,
            "info": Theme.ACCENT_PRIMARY
        }
        self.status_label.config(text=f"● {message}", fg=color_map.get(status_type, Theme.TEXT_PRIMARY))
        self.update()


# ------------------------ Main Application ------------------------
class DroneDetectionApp:
    def __init__(self, root):
        self.root = root
        self.setup_window()
        self.create_ui()

    def setup_window(self):
        """Setup the main window with modern styling"""
        self.root.title("🛸 Drone Detection AI - Advanced Computer Vision")
        self.root.geometry("1200x800")
        self.root.minsize(1000, 700)
        self.root.configure(bg=Theme.BG_PRIMARY)

        # Center the window
        self.root.update_idletasks()
        x = (self.root.winfo_screenwidth() // 2) - (1200 // 2)
        y = (self.root.winfo_screenheight() // 2) - (800 // 2)
        self.root.geometry(f"1200x800+{x}+{y}")

    def create_ui(self):
        """Create the modern user interface"""
        # Header
        self.create_header()

        # Main content area
        self.create_main_content()

        # Status bar
        self.create_status_bar()

        # Initial status check
        if not model_loaded:
            self.status.update_status("Model failed to load! Check MODEL_PATH", "error")
        else:
            self.status.update_status("AI Model loaded successfully", "success")

    def create_header(self):
        """Create the header section"""
        header = tk.Frame(self.root, bg=Theme.BG_PRIMARY, height=80)
        header.pack(fill=tk.X, padx=20, pady=(20, 0))
        header.pack_propagate(False)

        # Title
        title = tk.Label(
            header,
            text="🛸 DRONE DETECTION AI",
            font=("Segoe UI", 24, "bold"),
            fg=Theme.TEXT_PRIMARY,
            bg=Theme.BG_PRIMARY
        )
        title.pack(side=tk.LEFT, pady=20)

        # Subtitle
        subtitle = tk.Label(
            header,
            text="Advanced Computer Vision • Real-time Detection • YOLOv8 Powered",
            font=("Segoe UI", 11),
            fg=Theme.TEXT_SECONDARY,
            bg=Theme.BG_PRIMARY
        )
        subtitle.pack(side=tk.LEFT, padx=(20, 0), pady=25)

    def create_main_content(self):
        """Create the main content area with tabs"""
        # Modern notebook style
        style = ttk.Style()
        style.theme_use("clam")

        # Configure tab styles
        style.configure("TNotebook", background=Theme.BG_PRIMARY, borderwidth=0)
        style.configure("TNotebook.Tab",
                        background=Theme.BG_SECONDARY,
                        foreground=Theme.TEXT_SECONDARY,
                        padding=[20, 10],
                        font=("Segoe UI", 11, "bold"))
        style.map("TNotebook.Tab",
                  background=[("selected", Theme.ACCENT_PRIMARY)],
                  foreground=[("selected", Theme.TEXT_PRIMARY)])

        # Tab control
        self.tab_control = ttk.Notebook(self.root)
        self.tab_control.pack(fill=tk.BOTH, expand=True, padx=20, pady=10)

        # Create tabs
        self.create_image_tab()
        self.create_video_tab()

    def create_image_tab(self):
        """Create the image detection tab"""
        tab_frame = tk.Frame(self.tab_control, bg=Theme.BG_PRIMARY)
        self.tab_control.add(tab_frame, text="📸 Image Detection")

        # Left panel for controls
        left_panel = ModernFrame(tab_frame, width=300)
        left_panel.pack(side=tk.LEFT, fill=tk.Y, padx=(0, 10), pady=10)
        left_panel.pack_propagate(False)

        # Controls title
        controls_title = tk.Label(
            left_panel,
            text="Image Detection Controls",
            font=("Segoe UI", 14, "bold"),
            fg=Theme.TEXT_PRIMARY,
            bg=Theme.BG_SECONDARY
        )
        controls_title.pack(pady=20)

        # Select image button
        self.btn_select_image = ModernButton(
            left_panel,
            text="📁 Select Image",
            command=self.select_image,
            style="primary"
        )
        self.btn_select_image.pack(pady=10)

        # Process button
        self.btn_process_image = ModernButton(
            left_panel,
            text="🔍 Detect Drones",
            command=self.process_image,
            style="success"
        )
        self.btn_process_image.pack(pady=10)
        self.btn_process_image.config(state="disabled")

        # Image info
        self.image_info_frame = tk.Frame(left_panel, bg=Theme.BG_SECONDARY)
        self.image_info_frame.pack(fill=tk.X, padx=10, pady=20)

        # Right panel for image display
        right_panel = ModernFrame(tab_frame)
        right_panel.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True, padx=(0, 0), pady=10)

        # Image display area
        self.img_display_frame = tk.Frame(right_panel, bg=Theme.BG_TERTIARY)
        self.img_display_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)

        self.img_label = tk.Label(
            self.img_display_frame,
            text="🖼️ No image selected\n\nSelect an image to begin drone detection",
            font=("Segoe UI", 14),
            fg=Theme.TEXT_SECONDARY,
            bg=Theme.BG_TERTIARY,
            justify=tk.CENTER
        )
        self.img_label.pack(expand=True)

        self.current_image_path = None

    def create_video_tab(self):
        """Create the video detection tab"""
        tab_frame = tk.Frame(self.tab_control, bg=Theme.BG_PRIMARY)
        self.tab_control.add(tab_frame, text="🎥 Video Detection")

        # Left panel for controls
        left_panel = ModernFrame(tab_frame, width=300)
        left_panel.pack(side=tk.LEFT, fill=tk.Y, padx=(0, 10), pady=10)
        left_panel.pack_propagate(False)

        # Controls title
        controls_title = tk.Label(
            left_panel,
            text="Video Detection Controls",
            font=("Segoe UI", 14, "bold"),
            fg=Theme.TEXT_PRIMARY,
            bg=Theme.BG_SECONDARY
        )
        controls_title.pack(pady=20)

        # Select video button
        self.btn_select_video = ModernButton(
            left_panel,
            text="📁 Select Video",
            command=self.select_video,
            style="primary"
        )
        self.btn_select_video.pack(pady=10)

        # Process button
        self.btn_process_video = ModernButton(
            left_panel,
            text="🎬 Process Video",
            command=self.process_video,
            style="success"
        )
        self.btn_process_video.pack(pady=10)
        self.btn_process_video.config(state="disabled")

        # Progress section
        progress_frame = tk.Frame(left_panel, bg=Theme.BG_SECONDARY)
        progress_frame.pack(fill=tk.X, padx=10, pady=20)

        tk.Label(
            progress_frame,
            text="Processing Progress:",
            font=("Segoe UI", 10, "bold"),
            fg=Theme.TEXT_PRIMARY,
            bg=Theme.BG_SECONDARY
        ).pack(anchor=tk.W, pady=(0, 5))

        self.video_progress = ttk.Progressbar(
            progress_frame,
            length=250,
            mode='determinate'
        )
        self.video_progress.pack(fill=tk.X, pady=5)

        self.progress_label = tk.Label(
            progress_frame,
            text="Ready",
            font=("Segoe UI", 9),
            fg=Theme.TEXT_SECONDARY,
            bg=Theme.BG_SECONDARY
        )
        self.progress_label.pack(anchor=tk.W)

        # Right panel for video info
        right_panel = ModernFrame(tab_frame)
        right_panel.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True, pady=10)

        self.video_info_label = tk.Label(
            right_panel,
            text="🎥 No video selected\n\nSelect a video file to begin processing",
            font=("Segoe UI", 14),
            fg=Theme.TEXT_SECONDARY,
            bg=Theme.BG_SECONDARY,
            justify=tk.CENTER
        )
        self.video_info_label.pack(expand=True)

        self.current_video_path = None

    def create_status_bar(self):
        """Create the status bar"""
        status_frame = tk.Frame(self.root, bg=Theme.BG_PRIMARY, height=40)
        status_frame.pack(fill=tk.X, side=tk.BOTTOM)
        status_frame.pack_propagate(False)

        self.status = StatusIndicator(status_frame)
        self.status.pack(side=tk.LEFT, pady=8)

        # Version info
        version_label = tk.Label(
            status_frame,
            text="v2.0 • YOLOv8 • Python 3.x",
            font=("Segoe UI", 9),
            fg=Theme.TEXT_SECONDARY,
            bg=Theme.BG_PRIMARY
        )
        version_label.pack(side=tk.RIGHT, padx=10, pady=10)

    def select_image(self):
        """Select an image file"""
        if not model_loaded:
            messagebox.showerror("Error", "Model not loaded! Please check the MODEL_PATH.")
            return

        file_path = filedialog.askopenfilename(
            title="Select Image for Drone Detection",
            filetypes=[
                ("All Image Files", "*.jpg *.jpeg *.png *.bmp *.tiff"),
                ("JPEG Files", "*.jpg *.jpeg"),
                ("PNG Files", "*.png"),
                ("All Files", "*.*")
            ]
        )

        if not file_path:
            return

        self.current_image_path = file_path
        self.btn_process_image.config(state="normal")
        self.status.update_status(f"Image selected: {os.path.basename(file_path)}", "info")

        # Display the selected image
        self.display_image(file_path)

        # Update image info
        self.update_image_info(file_path)

    def display_image(self, image_path, processed=False):
        """Display image in the GUI"""
        try:
            # Load and resize image
            img = Image.open(image_path)

            # Calculate display size maintaining aspect ratio
            display_width = 600
            display_height = 400
            img_ratio = img.width / img.height
            display_ratio = display_width / display_height

            if img_ratio > display_ratio:
                new_width = display_width
                new_height = int(display_width / img_ratio)
            else:
                new_height = display_height
                new_width = int(display_height * img_ratio)

            img = img.resize((new_width, new_height), Image.Resampling.LANCZOS)
            img_tk = ImageTk.PhotoImage(img)

            # Update label
            self.img_label.config(image=img_tk, text="")
            self.img_label.image = img_tk

        except Exception as e:
            self.status.update_status(f"Error displaying image: {str(e)}", "error")

    def update_image_info(self, image_path):
        """Update image information display"""
        try:
            img = Image.open(image_path)
            file_size = os.path.getsize(image_path)

            # Clear previous info
            for widget in self.image_info_frame.winfo_children():
                widget.destroy()

            tk.Label(
                self.image_info_frame,
                text="Image Information:",
                font=("Segoe UI", 10, "bold"),
                fg=Theme.TEXT_PRIMARY,
                bg=Theme.BG_SECONDARY
            ).pack(anchor=tk.W, pady=(5, 10))

            info_text = f"""📏 Dimensions: {img.width} × {img.height}
📁 File Size: {file_size / 1024:.1f} KB
🎨 Format: {img.format}
📂 Name: {os.path.basename(image_path)}"""

            tk.Label(
                self.image_info_frame,
                text=info_text,
                font=("Segoe UI", 9),
                fg=Theme.TEXT_SECONDARY,
                bg=Theme.BG_SECONDARY,
                justify=tk.LEFT
            ).pack(anchor=tk.W)

        except Exception as e:
            self.status.update_status(f"Error reading image info: {str(e)}", "error")

    def process_image(self):
        """Process the selected image for drone detection"""
        if not self.current_image_path or not model_loaded:
            return

        self.status.update_status("Processing image...", "info")
        self.btn_process_image.config(state="disabled", text="Processing...")

        # Run processing in thread to prevent GUI freeze
        thread = threading.Thread(target=self._process_image_thread)
        thread.daemon = True
        thread.start()

    def _process_image_thread(self):
        """Thread function for image processing"""
        try:
            # Read the image using OpenCV
            img = cv2.imread(self.current_image_path)

            # Perform object detection using YOLO
            results = model(img)

            # Annotate image with bounding boxes and labels
            annotated_img = results[0].plot()

            # Save the annotated image
            output_filename = f"detected_{os.path.basename(self.current_image_path)}"
            output_path = os.path.join(IMAGE_OUTPUT, output_filename)
            cv2.imwrite(output_path, annotated_img)

            # Convert BGR to RGB for PIL
            img_rgb = cv2.cvtColor(annotated_img, cv2.COLOR_BGR2RGB)
            temp_path = "temp_processed.jpg"
            Image.fromarray(img_rgb).save(temp_path)

            # Update GUI in main thread
            self.root.after(0, lambda: self._update_processed_image(temp_path, output_path, results[0]))

        except Exception as e:
            self.root.after(0, lambda: self.status.update_status(f"Processing error: {str(e)}", "error"))
            self.root.after(0, lambda: self.btn_process_image.config(state="normal", text="🔍 Detect Drones"))

    def _update_processed_image(self, temp_path, output_path, results):
        """Update GUI with processed image results"""
        try:
            # Display processed image
            self.display_image(temp_path, processed=True)

            # Count detections
            detection_count = len(results.boxes) if results.boxes is not None else 0

            # Update status
            self.status.update_status(f"Detection complete! Found {detection_count} drone(s)", "success")

            # Reset button
            self.btn_process_image.config(state="normal", text="🔍 Detect Drones")

            # Clean up temp file
            if os.path.exists(temp_path):
                os.remove(temp_path)

            # Show success message
            messagebox.showinfo(
                "Detection Complete!",
                f"Drone detection completed!\n\nDetections found: {detection_count}\nResult saved to: {output_path}"
            )

        except Exception as e:
            self.status.update_status(f"Error updating results: {str(e)}", "error")

    def select_video(self):
        """Select a video file"""
        if not model_loaded:
            messagebox.showerror("Error", "Model not loaded! Please check the MODEL_PATH.")
            return

        file_path = filedialog.askopenfilename(
            title="Select Video for Drone Detection",
            filetypes=[
                ("Video Files", "*.mp4 *.avi *.mov *.mkv *.wmv"),
                ("MP4 Files", "*.mp4"),
                ("AVI Files", "*.avi"),
                ("All Files", "*.*")
            ]
        )

        if not file_path:
            return

        self.current_video_path = file_path
        self.btn_process_video.config(state="normal")
        self.status.update_status(f"Video selected: {os.path.basename(file_path)}", "info")

        # Update video info
        self.update_video_info(file_path)

    def update_video_info(self, video_path):
        """Update video information display"""
        try:
            cap = cv2.VideoCapture(video_path)
            frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            fps = cap.get(cv2.CAP_PROP_FPS)
            duration = frame_count / fps if fps > 0 else 0
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            file_size = os.path.getsize(video_path)
            cap.release()

            info_text = f"""🎥 Video Ready for Processing

📏 Resolution: {width} × {height}
⏱️ Duration: {duration:.1f} seconds
🎞️ Frame Rate: {fps:.1f} FPS
📊 Total Frames: {frame_count:,}
📁 File Size: {file_size / (1024 * 1024):.1f} MB
📂 Name: {os.path.basename(video_path)}

Click "Process Video" to begin drone detection."""

            self.video_info_label.config(text=info_text)

        except Exception as e:
            self.status.update_status(f"Error reading video info: {str(e)}", "error")

    def process_video(self):
        """Process the selected video for drone detection"""
        if not self.current_video_path or not model_loaded:
            return

        self.status.update_status("Processing video...", "info")
        self.btn_process_video.config(state="disabled", text="Processing...")
        self.video_progress['value'] = 0
        self.progress_label.config(text="Initializing...")

        # Run processing in thread
        thread = threading.Thread(target=self._process_video_thread)
        thread.daemon = True
        thread.start()

    def _process_video_thread(self):
        """Thread function for video processing"""
        try:
            # Open video file
            cap = cv2.VideoCapture(self.current_video_path)
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            fps = cap.get(cv2.CAP_PROP_FPS)
            frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

            # Setup output video writer
            output_filename = f"detected_{os.path.basename(self.current_video_path)}"
            output_path = os.path.join(VIDEO_OUTPUT, output_filename)
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

            current_frame = 0
            total_detections = 0

            # Process video frame by frame
            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break

                results = model(frame)
                annotated_frame = results[0].plot()
                out.write(annotated_frame)

                # Count detections in this frame
                if results[0].boxes is not None:
                    total_detections += len(results[0].boxes)

                current_frame += 1
                progress = (current_frame / frame_count) * 100

                # Update progress in main thread
                self.root.after(0, lambda p=progress, f=current_frame, t=frame_count:
                self._update_video_progress(p, f, t))

                # Small delay to prevent GUI freezing
                if current_frame % 10 == 0:
                    time.sleep(0.001)

            # Release resources
            cap.release()
            out.release()

            # Update GUI in main thread
            self.root.after(0, lambda: self._video_processing_complete(output_path, total_detections, frame_count))

        except Exception as e:
            self.root.after(0, lambda: self.status.update_status(f"Processing error: {str(e)}", "error"))
            self.root.after(0, lambda: self.btn_process_video.config(state="normal", text="🎬 Process Video"))

    def _update_video_progress(self, progress, current_frame, total_frames):
        """Update video processing progress"""
        self.video_progress['value'] = progress
        self.progress_label.config(text=f"Processing frame {current_frame:,} of {total_frames:,}")
        self.root.update_idletasks()

    def _video_processing_complete(self, output_path, total_detections, total_frames):
        """Handle video processing completion"""
        self.status.update_status(f"Video processing complete! {total_detections} total detections", "success")
        self.btn_process_video.config(state="normal", text="🎬 Process Video")
        self.video_progress['value'] = 100
        self.progress_label.config(text="Complete!")

        messagebox.showinfo(
            "Processing Complete!",
            f"Video processing completed!\n\n"
            f"Total detections: {total_detections:,}\n"
            f"Frames processed: {total_frames:,}\n"
            f"Output saved to: {output_path}"
        )


# ------------------------ Run Application ------------------------
if __name__ == "__main__":
    root = tk.Tk()
    app = DroneDetectionApp(root)
    root.mainloop()