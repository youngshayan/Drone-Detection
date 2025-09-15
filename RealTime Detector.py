import cv2
import torch
from ultralytics import YOLO
from tkinter import Tk, Label, Button, Scale, HORIZONTAL, StringVar, Frame, messagebox
from PIL import Image, ImageTk, ImageDraw, ImageFont
import time
from tkinter import ttk
import threading
import os
from datetime import datetime
import numpy as np

# ------------------------ Configuration ------------------------
MODEL_PATH = r"D:\Drone Detection\runs\detect\train\weights\best.pt"
OUTPUT_DIR = "recordings"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Load YOLO model
device = "cuda" if torch.cuda.is_available() else "cpu"
try:
    model = YOLO(MODEL_PATH)
    model.to(device)
    model_loaded = True
    print(f"✓ Model loaded successfully on {device.upper()}")
except Exception as e:
    model_loaded = False
    print(f"✗ Model loading failed: {e}")


# ------------------------ Modern Theme Colors ------------------------
class Theme:
    # Cyberpunk-inspired dark theme
    BG_PRIMARY = "#0a0e1a"  # Deep dark blue
    BG_SECONDARY = "#1a1f2e"  # Dark blue-gray
    BG_TERTIARY = "#2d3748"  # Medium gray-blue
    BG_CARD = "#1e2a3a"  # Card background

    # Accent colors
    ACCENT_PRIMARY = "#00d4ff"  # Cyan blue
    ACCENT_SECONDARY = "#7c3aed"  # Purple
    SUCCESS = "#00ff88"  # Bright green
    WARNING = "#ffaa00"  # Orange
    ERROR = "#ff4757"  # Red

    # Text colors
    TEXT_PRIMARY = "#ffffff"  # White
    TEXT_SECONDARY = "#94a3b8"  # Light gray
    TEXT_MUTED = "#64748b"  # Medium gray

    # UI elements
    BORDER = "#374151"  # Border color
    SHADOW = "#000000"  # Shadow


# ------------------------ Custom Widgets ------------------------
class ModernButton(Button):
    def __init__(self, parent, text, command=None, style="primary", **kwargs):
        # Set button styles
        styles = {
            "primary": {"bg": Theme.ACCENT_PRIMARY, "hover": "#0099cc"},
            "success": {"bg": Theme.SUCCESS, "hover": "#00cc66"},
            "warning": {"bg": Theme.WARNING, "hover": "#cc8800"},
            "error": {"bg": Theme.ERROR, "hover": "#cc3344"},
            "secondary": {"bg": Theme.BG_TERTIARY, "hover": Theme.BORDER}
        }

        style_config = styles.get(style, styles["primary"])

        super().__init__(
            parent,
            text=text,
            command=command,
            bg=style_config["bg"],
            fg=Theme.TEXT_PRIMARY,
            font=("Segoe UI", 10, "bold"),
            relief="flat",
            borderwidth=0,
            cursor="hand2",
            padx=20,
            pady=10,
            **kwargs
        )

        self.default_bg = style_config["bg"]
        self.hover_bg = style_config["hover"]
        self.bind("<Enter>", self._on_enter)
        self.bind("<Leave>", self._on_leave)

    def _on_enter(self, e):
        self.config(bg=self.hover_bg)

    def _on_leave(self, e):
        self.config(bg=self.default_bg)


class ModernFrame(Frame):
    def __init__(self, parent, **kwargs):
        super().__init__(
            parent,
            bg=kwargs.pop('bg', Theme.BG_CARD),
            relief="flat",
            bd=1,
            highlightbackground=Theme.BORDER,
            highlightthickness=1,
            **kwargs
        )


class StatusPanel(Frame):
    def __init__(self, parent):
        super().__init__(parent, bg=Theme.BG_SECONDARY)
        self.create_widgets()

    def create_widgets(self):
        # Title
        title = Label(
            self,
            text="🔴 LIVE DETECTION STATUS",
            font=("Segoe UI", 12, "bold"),
            fg=Theme.ACCENT_PRIMARY,
            bg=Theme.BG_SECONDARY
        )
        title.pack(pady=(10, 5))

        # Status indicators
        self.fps_var = StringVar(value="FPS: 0.0")
        self.fps_label = Label(
            self,
            textvariable=self.fps_var,
            font=("Segoe UI", 11),
            fg=Theme.TEXT_PRIMARY,
            bg=Theme.BG_SECONDARY
        )
        self.fps_label.pack(pady=2)

        self.status_var = StringVar(value="● Standby")
        self.status_label = Label(
            self,
            textvariable=self.status_var,
            font=("Segoe UI", 11),
            fg=Theme.WARNING,
            bg=Theme.BG_SECONDARY
        )
        self.status_label.pack(pady=2)

        self.detection_var = StringVar(value="Detections: 0")
        self.detection_label = Label(
            self,
            textvariable=self.detection_var,
            font=("Segoe UI", 11),
            fg=Theme.TEXT_SECONDARY,
            bg=Theme.BG_SECONDARY
        )
        self.detection_label.pack(pady=2)

        self.device_var = StringVar(value=f"Device: {device.upper()}")
        self.device_label = Label(
            self,
            textvariable=self.device_var,
            font=("Segoe UI", 10),
            fg=Theme.TEXT_MUTED,
            bg=Theme.BG_SECONDARY
        )
        self.device_label.pack(pady=(10, 5))

        # Camera status
        self.camera_var = StringVar(value="Camera: Not Selected")
        self.camera_label = Label(
            self,
            textvariable=self.camera_var,
            font=("Segoe UI", 10),
            fg=Theme.TEXT_MUTED,
            bg=Theme.BG_SECONDARY
        )
        self.camera_label.pack(pady=2)


class ControlPanel(Frame):
    def __init__(self, parent, app):
        super().__init__(parent, bg=Theme.BG_SECONDARY)
        self.app = app
        self.create_widgets()

    def create_widgets(self):
        # Title
        title = Label(
            self,
            text="🎛️ CONTROL CENTER",
            font=("Segoe UI", 12, "bold"),
            fg=Theme.ACCENT_PRIMARY,
            bg=Theme.BG_SECONDARY
        )
        title.pack(pady=(10, 15))

        # Camera selection
        cam_select_frame = ModernFrame(self)
        cam_select_frame.pack(fill="x", padx=10, pady=5)

        Label(
            cam_select_frame,
            text="📱 Camera Selection",
            font=("Segoe UI", 10, "bold"),
            fg=Theme.TEXT_PRIMARY,
            bg=Theme.BG_CARD
        ).pack(pady=(10, 5))

        # Camera selection buttons
        button_frame = Frame(cam_select_frame, bg=Theme.BG_CARD)
        button_frame.pack(pady=5)

        self.laptop_cam_btn = ModernButton(
            button_frame,
            text="💻 Laptop Camera",
            command=lambda: self.app.select_camera(0, "Laptop Camera"),
            style="secondary",
            width=12
        )
        self.laptop_cam_btn.pack(side="left", padx=5)

        self.phone_cam_btn = ModernButton(
            button_frame,
            text="📱 iPhone (DroidCam)",
            command=lambda: self.app.select_camera(1, "iPhone DroidCam"),
            style="secondary",
            width=12
        )
        self.phone_cam_btn.pack(side="right", padx=5)

        # Manual camera index input
        manual_frame = Frame(cam_select_frame, bg=Theme.BG_CARD)
        manual_frame.pack(pady=5)

        Label(
            manual_frame,
            text="Manual Camera Index:",
            font=("Segoe UI", 9),
            fg=Theme.TEXT_SECONDARY,
            bg=Theme.BG_CARD
        ).pack(side="left", padx=5)

        self.manual_entry = ttk.Entry(manual_frame, width=5, font=("Segoe UI", 9))
        self.manual_entry.pack(side="left", padx=5)
        self.manual_entry.insert(0, "2")

        ModernButton(
            manual_frame,
            text="Set",
            command=self.set_manual_camera,
            style="secondary",
            width=5
        ).pack(side="left", padx=5)

        # Camera controls
        cam_frame = ModernFrame(self)
        cam_frame.pack(fill="x", padx=10, pady=5)

        Label(
            cam_frame,
            text="📹 Camera Controls",
            font=("Segoe UI", 10, "bold"),
            fg=Theme.TEXT_PRIMARY,
            bg=Theme.BG_CARD
        ).pack(pady=(10, 5))

        # Start/Stop camera buttons
        self.start_btn = ModernButton(
            cam_frame,
            text="▶ Start Camera",
            command=self.app.start_camera,
            style="success",
            width=15,
            state="disabled"  # Initially disabled until camera is selected
        )
        self.start_btn.pack(pady=5)

        self.stop_btn = ModernButton(
            cam_frame,
            text="⏹ Stop Camera",
            command=self.app.stop_camera,
            style="error",
            width=15,
            state="disabled"
        )
        self.stop_btn.pack(pady=5)

        # Recording controls
        rec_frame = ModernFrame(self)
        rec_frame.pack(fill="x", padx=10, pady=10)

        Label(
            rec_frame,
            text="🎥 Recording Controls",
            font=("Segoe UI", 10, "bold"),
            fg=Theme.TEXT_PRIMARY,
            bg=Theme.BG_CARD
        ).pack(pady=(10, 5))

        self.record_btn = ModernButton(
            rec_frame,
            text="🔴 Start Recording",
            command=self.app.toggle_recording,
            style="warning",
            width=15,
            state="disabled"
        )
        self.record_btn.pack(pady=5)

        # Resolution control
        res_frame = ModernFrame(self)
        res_frame.pack(fill="x", padx=10, pady=10)

        Label(
            res_frame,
            text="📐 Resolution Settings",
            font=("Segoe UI", 10, "bold"),
            fg=Theme.TEXT_PRIMARY,
            bg=Theme.BG_CARD
        ).pack(pady=(10, 5))

        # Style the scale
        style = ttk.Style()
        style.configure("Modern.Horizontal.TScale",
                        background=Theme.BG_CARD,
                        troughcolor=Theme.BG_TERTIARY,
                        borderwidth=0,
                        lightcolor=Theme.ACCENT_PRIMARY,
                        darkcolor=Theme.ACCENT_PRIMARY)

        self.resolution_var = StringVar(value="Width: 640px")
        Label(
            res_frame,
            textvariable=self.resolution_var,
            font=("Segoe UI", 9),
            fg=Theme.TEXT_SECONDARY,
            bg=Theme.BG_CARD
        ).pack(pady=2)

        self.scale = ttk.Scale(
            res_frame,
            from_=320,
            to=1280,
            orient=HORIZONTAL,
            style="Modern.Horizontal.TScale",
            command=self.update_resolution_label
        )
        self.scale.set(640)
        self.scale.pack(fill="x", padx=10, pady=(5, 10))

        # Performance settings
        perf_frame = ModernFrame(self)
        perf_frame.pack(fill="x", padx=10, pady=10)

        Label(
            perf_frame,
            text="⚡ Performance",
            font=("Segoe UI", 10, "bold"),
            fg=Theme.TEXT_PRIMARY,
            bg=Theme.BG_CARD
        ).pack(pady=(10, 5))

        # Confidence threshold
        self.conf_var = StringVar(value="Confidence: 0.50")
        Label(
            perf_frame,
            textvariable=self.conf_var,
            font=("Segoe UI", 9),
            fg=Theme.TEXT_SECONDARY,
            bg=Theme.BG_CARD
        ).pack(pady=2)

        self.conf_scale = ttk.Scale(
            perf_frame,
            from_=0.1,
            to=0.9,
            orient=HORIZONTAL,
            style="Modern.Horizontal.TScale",
            command=self.update_confidence_label
        )
        self.conf_scale.set(0.5)
        self.conf_scale.pack(fill="x", padx=10, pady=(5, 10))

    def set_manual_camera(self):
        """Set manual camera index"""
        try:
            camera_index = int(self.manual_entry.get())
            camera_name = f"Manual Camera {camera_index}"
            self.app.select_camera(camera_index, camera_name)
        except ValueError:
            messagebox.showerror("Error", "Please enter a valid number for camera index!")

    def update_resolution_label(self, value):
        width = int(float(value))
        self.resolution_var.set(f"Width: {width}px")

    def update_confidence_label(self, value):
        conf = float(value)
        self.conf_var.set(f"Confidence: {conf:.2f}")


# ------------------------ Main Application ------------------------
class RealTimeDroneDetection:
    def __init__(self, root):
        self.root = root
        self.setup_window()
        self.init_variables()
        self.create_ui()

    def setup_window(self):
        """Setup the main window"""
        self.root.title("🛸 Real-Time Drone Detection System - AI Surveillance")
        self.root.geometry("1400x900")
        self.root.configure(bg=Theme.BG_PRIMARY)
        self.root.resizable(True, True)

        # Center window
        self.root.update_idletasks()
        x = (self.root.winfo_screenwidth() // 2) - (1400 // 2)
        y = (self.root.winfo_screenheight() // 2) - (900 // 2)
        self.root.geometry(f"1400x900+{x}+{y}")

    def init_variables(self):
        """Initialize application variables"""
        self.cap = None
        self.out = None
        self.recording = False
        self.camera_active = False
        self.prev_time = time.time()
        self.detection_count = 0
        self.total_detections = 0
        self.selected_camera = None
        self.selected_camera_name = "Not Selected"

    def create_ui(self):
        """Create the user interface"""
        # Header
        self.create_header()

        # Main content
        self.create_main_content()

        # Footer
        self.create_footer()

    def create_header(self):
        """Create header section"""
        header = Frame(self.root, bg=Theme.BG_PRIMARY, height=80)
        header.pack(fill="x", padx=20, pady=(20, 0))
        header.pack_propagate(False)

        # Main title
        title = Label(
            header,
            text="🛸 REAL-TIME DRONE DETECTION",
            font=("Segoe UI", 24, "bold"),
            fg=Theme.TEXT_PRIMARY,
            bg=Theme.BG_PRIMARY
        )
        title.pack(side="left", pady=20)

        # Status indicator
        if model_loaded:
            status_text = "🟢 AI READY"
            status_color = Theme.SUCCESS
        else:
            status_text = "🔴 MODEL ERROR"
            status_color = Theme.ERROR

        status = Label(
            header,
            text=status_text,
            font=("Segoe UI", 14, "bold"),
            fg=status_color,
            bg=Theme.BG_PRIMARY
        )
        status.pack(side="right", pady=25)

    def create_main_content(self):
        """Create main content area"""
        main_frame = Frame(self.root, bg=Theme.BG_PRIMARY)
        main_frame.pack(fill="both", expand=True, padx=20, pady=10)

        # Left panel (video feed)
        left_panel = ModernFrame(main_frame)
        left_panel.pack(side="left", fill="both", expand=True, padx=(0, 10))

        # Video display area
        video_header = Frame(left_panel, bg=Theme.BG_CARD)
        video_header.pack(fill="x", pady=(10, 0))

        Label(
            video_header,
            text="📺 LIVE VIDEO FEED",
            font=("Segoe UI", 12, "bold"),
            fg=Theme.ACCENT_PRIMARY,
            bg=Theme.BG_CARD
        ).pack(pady=10)

        # Video frame
        self.video_frame = Frame(left_panel, bg=Theme.BG_TERTIARY)
        self.video_frame.pack(fill="both", expand=True, padx=10, pady=10)

        self.video_label = Label(
            self.video_frame,
            text="📷 Camera Not Selected\n\nSelect a camera source first,\nthen click 'Start Camera'",
            font=("Segoe UI", 16),
            fg=Theme.TEXT_SECONDARY,
            bg=Theme.BG_TERTIARY,
            justify="center"
        )
        self.video_label.pack(expand=True)

        # Right panel (controls and status)
        right_panel = Frame(main_frame, bg=Theme.BG_PRIMARY, width=350)
        right_panel.pack(side="right", fill="y")
        right_panel.pack_propagate(False)

        # Status panel
        self.status_panel = StatusPanel(right_panel)
        self.status_panel.pack(fill="x", pady=(0, 10))

        # Control panel
        self.control_panel = ControlPanel(right_panel, self)
        self.control_panel.pack(fill="both", expand=True)

    def create_footer(self):
        """Create footer section"""
        footer = Frame(self.root, bg=Theme.BG_SECONDARY, height=40)
        footer.pack(fill="x", side="bottom")
        footer.pack_propagate(False)

        # Version info
        Label(
            footer,
            text="Real-Time Detection v2.1 | YOLOv8 | PyTorch | Camera Selection",
            font=("Segoe UI", 9),
            fg=Theme.TEXT_MUTED,
            bg=Theme.BG_SECONDARY
        ).pack(side="left", padx=20, pady=10)

        # Device info
        Label(
            footer,
            text=f"Running on {device.upper()} | Python {torch.__version__}",
            font=("Segoe UI", 9),
            fg=Theme.TEXT_MUTED,
            bg=Theme.BG_SECONDARY
        ).pack(side="right", padx=20, pady=10)

    def select_camera(self, camera_index, camera_name):
        """Select camera source"""
        # Test camera availability
        test_cap = cv2.VideoCapture(camera_index)
        if test_cap.isOpened():
            test_cap.release()
            self.selected_camera = camera_index
            self.selected_camera_name = camera_name

            # Update UI
            self.status_panel.camera_var.set(f"Camera: {camera_name}")
            self.control_panel.start_btn.config(state="normal")

            # Update video label
            self.video_label.config(
                text=f"📷 {camera_name} Selected\n\nClick 'Start Camera' to begin detection"
            )

            # Update button colors to show selection
            self.control_panel.laptop_cam_btn.config(
                bg=Theme.SUCCESS if camera_index == 0 else Theme.BG_TERTIARY
            )
            self.control_panel.phone_cam_btn.config(
                bg=Theme.SUCCESS if camera_index == 1 else Theme.BG_TERTIARY
            )

            messagebox.showinfo("Success", f"{camera_name} selected successfully!")
        else:
            messagebox.showerror("Error",
                                 f"Cannot access {camera_name}!\n\nFor iPhone with DroidCam:\n1. Install DroidCam on your iPhone\n2. Install DroidCam client on Windows\n3. Connect via WiFi or USB\n4. Make sure DroidCam is running")

    def start_camera(self):
        """Start camera capture"""
        if not model_loaded:
            messagebox.showerror("Error", "AI model not loaded! Please check MODEL_PATH.")
            return

        if self.selected_camera is None:
            messagebox.showerror("Error", "Please select a camera first!")
            return

        try:
            self.cap = cv2.VideoCapture(self.selected_camera)
            if not self.cap.isOpened():
                messagebox.showerror("Error",
                                     f"Cannot access {self.selected_camera_name}!\n\nPlease check:\n- Camera is not in use by another application\n- DroidCam is properly connected (for iPhone)\n- Camera index is correct")
                return

            self.camera_active = True
            self.detection_count = 0

            # Update UI
            self.control_panel.start_btn.config(state="disabled")
            self.control_panel.stop_btn.config(state="normal")
            self.control_panel.record_btn.config(state="normal")

            self.status_panel.status_var.set(f"● Live Detection Active ({self.selected_camera_name})")
            self.status_panel.status_label.config(fg=Theme.SUCCESS)

            # Start video thread
            self.video_thread = threading.Thread(target=self.update_frame, daemon=True)
            self.video_thread.start()

        except Exception as e:
            messagebox.showerror("Error", f"Failed to start camera: {str(e)}")

    def stop_camera(self):
        """Stop camera capture"""
        self.camera_active = False

        if self.recording:
            self.toggle_recording()

        if self.cap:
            self.cap.release()

        # Update UI
        self.control_panel.start_btn.config(state="normal")
        self.control_panel.stop_btn.config(state="disabled")
        self.control_panel.record_btn.config(state="disabled")

        self.status_panel.status_var.set("● Camera Stopped")
        self.status_panel.status_label.config(fg=Theme.WARNING)

        # Reset video display
        self.video_label.config(
            text=f"📷 {self.selected_camera_name} Selected\n\nClick 'Start Camera' to begin detection",
            image=""
        )
        self.video_label.image = None

    def toggle_recording(self):
        """Toggle video recording"""
        if not self.recording:
            # Start recording
            try:
                width = int(self.control_panel.scale.get())
                if self.cap:
                    ret, frame = self.cap.read()
                    if ret:
                        height = int(frame.shape[0] * (width / frame.shape[1]))

                        # Create output filename with timestamp
                        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                        output_path = os.path.join(OUTPUT_DIR, f"drone_detection_{timestamp}.avi")

                        fourcc = cv2.VideoWriter_fourcc(*'XVID')
                        self.out = cv2.VideoWriter(output_path, fourcc, 20.0, (width, height))

                        self.recording = True
                        self.control_panel.record_btn.config(
                            text="⏹ Stop Recording",
                            style="error"
                        )
                        self.control_panel.record_btn.config(bg=Theme.ERROR)

                        self.status_panel.status_var.set(f"● Recording Active ({self.selected_camera_name})")

            except Exception as e:
                messagebox.showerror("Error", f"Failed to start recording: {str(e)}")
        else:
            # Stop recording
            self.recording = False
            if self.out:
                self.out.release()

            self.control_panel.record_btn.config(
                text="🔴 Start Recording"
            )
            self.control_panel.record_btn.config(bg=Theme.WARNING)

            self.status_panel.status_var.set(f"● Live Detection Active ({self.selected_camera_name})")

    def update_frame(self):
        """Update video frame with detection"""
        while self.camera_active:
            try:
                if not self.cap:
                    break

                ret, frame = self.cap.read()
                if not ret:
                    time.sleep(0.01)
                    continue

                # Get current settings
                width = int(self.control_panel.scale.get())
                confidence = float(self.control_panel.conf_scale.get())
                height = int(frame.shape[0] * (width / frame.shape[1]))

                # Resize frame
                frame_resized = cv2.resize(frame, (width, height))

                # YOLO detection
                results = model(frame_resized, device=device, conf=confidence)[0]

                # Count detections in this frame
                frame_detections = 0
                if results.boxes is not None:
                    frame_detections = len(results.boxes)
                    self.total_detections += frame_detections

                # Draw detections
                for box in (results.boxes or []):
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    conf = box.conf[0].item()

                    # Draw bounding box
                    cv2.rectangle(frame_resized, (x1, y1), (x2, y2), (0, 255, 255), 3)

                    # Draw label with background
                    label_text = f"DRONE {conf:.2f}"
                    label_size = cv2.getTextSize(label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)[0]
                    cv2.rectangle(frame_resized, (x1, y1 - 30), (x1 + label_size[0] + 10, y1), (0, 255, 255), -1)
                    cv2.putText(frame_resized, label_text, (x1 + 5, y1 - 10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)

                # Add detection info overlay
                info_text = f"Detections: {frame_detections} | Total: {self.total_detections} | {self.selected_camera_name}"
                cv2.putText(frame_resized, info_text, (10, height - 20),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

                # Record if active
                if self.recording and self.out:
                    self.out.write(frame_resized)

                # Update GUI
                self.root.after(0, lambda f=frame_resized, d=frame_detections:
                self.update_gui_frame(f, d))

                # Calculate FPS
                curr_time = time.time()
                fps = 1.0 / max(curr_time - self.prev_time, 0.001)
                self.prev_time = curr_time

                self.root.after(0, lambda f=fps: self.update_fps(f))

                time.sleep(0.01)  # Small delay to prevent excessive CPU usage

            except Exception as e:
                print(f"Frame update error: {e}")
                time.sleep(0.1)

    def update_gui_frame(self, frame, detections):
        """Update GUI with new frame"""
        try:
            # Convert frame to RGB and create PhotoImage
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            img = Image.fromarray(frame_rgb)

            # Resize for display
            display_width = 800
            display_height = 600
            img.thumbnail((display_width, display_height), Image.Resampling.LANCZOS)

            imgtk = ImageTk.PhotoImage(image=img)

            # Update label
            self.video_label.config(image=imgtk, text="")
            self.video_label.image = imgtk

            # Update detection count
            self.status_panel.detection_var.set(f"Detections: {detections}")

        except Exception as e:
            print(f"GUI update error: {e}")

    def update_fps(self, fps):
        """Update FPS display"""
        self.status_panel.fps_var.set(f"FPS: {fps:.1f}")

        # Color code FPS
        if fps > 25:
            color = Theme.SUCCESS
        elif fps > 15:
            color = Theme.WARNING
        else:
            color = Theme.ERROR

        self.status_panel.fps_label.config(fg=color)


# ------------------------ Run Application ------------------------
if __name__ == "__main__":
    root = Tk()
    app = RealTimeDroneDetection(root)
    root.protocol("WM_DELETE_WINDOW", lambda: (app.stop_camera(), root.destroy()))
    root.mainloop()