import datetime
import os
import threading
import time
from pathlib import Path
import glob
import cv2
import numpy as np
import tkinter as tk
from PIL import Image, ImageTk
from tkinter import messagebox


def _open_camera(camera_index):
    """Match the simple camera-open behavior used by the working `motion10.py` script."""
    return cv2.VideoCapture(camera_index)


def list_available_cameras(max_index=5):
    """Return camera indices that can be opened and read from."""
    devices = []
    for index in range(max_index + 1):
        cap = _open_camera(index)
        try:
            if cap.isOpened():
                ok, _ = cap.read()
                if ok:
                    devices.append(index)
        finally:
            cap.release()
    return devices

""" def get_usb_camera(max_index=5):
    devices = list_available_cameras(max_index=max_index)
    print(f"Available camera indices: {devices}")
    return devices[-1] if devices else 0 """
def get_usb_camera():
    devices = []
    for node in sorted(glob.glob('/dev/video*')):
        cap = cv2.VideoCapture(node)
        if cap.isOpened():
            devices.append(node)
            cap.release()
    return devices[-1] if devices else 0

def capture_single_frame(
    camera_index=None,
    width=640,
    height=480,
    warmup_frames=15,
    output_path=None,
    filename_prefix="d6",
):
    """Capture one frame from the selected camera and save it to disk."""
    selected_index = get_usb_camera() if camera_index is None else camera_index
    cap = _open_camera(selected_index)
    if not cap.isOpened():
        cap.release()
        raise RuntimeError(f"Could not open camera index {selected_index}.")

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)

    frame = None
    ok = False
    for _ in range(max(1, warmup_frames)):
        ok, frame = cap.read()
        if not ok:
            time.sleep(0.05)
            continue
        time.sleep(0.02)
    cap.release()

    if not ok or frame is None:
        raise RuntimeError(f"Camera index {selected_index} opened, but no frame could be read.")

    if output_path is None:
        capture_dir = Path(__file__).resolve().parent / "die_rolls"
        capture_dir.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.datetime.now().strftime("%Y-%m-%d-%H-%M-%S")
        output_path = capture_dir / f"{filename_prefix}_camera-{timestamp}.jpg"
    else:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

    cv2.imwrite(str(output_path), frame)
    return Path(output_path).resolve()


class VideoCaptureApp:
    def __init__(self, window_title, camera_index=0, width=640, height=320, video_dir="die_rolls", filename_prefix="d6"):
        self.window = tk.Tk()
        self.window.title(window_title)

        self.width = width
        self.height = height
        self.video_dir = Path(video_dir)
        self.video_dir.mkdir(parents=True, exist_ok=True)
        self.filename_prefix = filename_prefix
        self.last_snapshot_path: Path | None = None

        # --- Adjustable Parameters ---
        self.motion_threshold = 150000 
        self.startup_delay = 5         
        self.post_snap_delay = 15      
        self.stop_confidence = 10      # Number of static frames to wait before snapping

        # --- Threading Variables ---
        self.vcap = _open_camera(camera_index)
        self.vcap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        self.vcap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        
        self.frame = None
        self.ret = False
        self.running = True
        
        self.thread = threading.Thread(target=self.capture_loop, daemon=True)
        self.thread.start()

        # --- Internal States ---
        self.monitoring_active = False   
        self.previous_frame = None
        self.is_moving = False          
        self.stop_counter = 0          # NEW: Tracks how long motion has been absent
        self.start_time = time.time()  
        self.last_snap_time = 0        
        
        # --- UI Layout ---
        self.canvas = tk.Canvas(self.window, width=self.width, height=self.height, bg="black", highlightthickness=0)
        self.canvas.pack(side="top", pady=10)
        self.image_id = self.canvas.create_image(0, 0, anchor=tk.NW)

        self.control_panel = tk.Frame(self.window)
        self.control_panel.pack(side="bottom", fill="x", pady=10)

        # 1. Fixed Width Status Label
        # Setting width=30 ensures the label occupies the same space 
        # even if the text is short or long. anchor="w" keeps text left-aligned.
        self.status_label = tk.Label(
            self.control_panel, 
            text="Starting...", 
            fg="blue", 
            font=("Arial", 10, "bold"),
            width=30,           # Fixed width in characters
            anchor="w"          # Anchor text to the West (left)
        )
        self.status_label.pack(side="left", padx=10)

        # 2. Toggle Button
        self.toggle_btn = tk.Button(self.control_panel, text="Stop Detection", command=self.toggle_monitoring, width=15)
        self.toggle_btn.pack(side="left", padx=10)

        # 3. Manual Snapshot Button
        self.snap_button = tk.Button(self.control_panel, text="Manual Snapshot", command=self.take_snapshot)
        self.snap_button.pack(side="right", padx=20)

        self.window.protocol("WM_DELETE_WINDOW", self.on_closing)
        self.update_video_stream()
        self.window.mainloop()

    def capture_loop(self):
        while self.running:
            self.ret, self.frame = self.vcap.read()
            time.sleep(0.01)


    def update_video_stream(self):
        current_time = time.time()

        if not self.ret or self.frame is None:
            self.status_label.config(text="Waiting for camera frame...", fg="blue")
            self.window.after(30, self.update_video_stream)
            return

        frame = self.frame.copy()
        in_startup = (current_time - self.start_time) < self.startup_delay
        in_cooldown = (current_time - self.last_snap_time) < self.post_snap_delay

        if self.monitoring_active:
            if in_startup or in_cooldown:
                # Update status labels
                if in_startup:
                    rem = int(self.startup_delay - (current_time - self.start_time))
                    self.status_label.config(text=f"Initializing... ({rem}s)", fg="blue")
                else:
                    rem = int(self.post_snap_delay - (current_time - self.last_snap_time))
                    self.status_label.config(text=f"Cooling down... ({rem}s)", fg="blue")

                # Refresh background logic
                if (in_startup and (self.startup_delay - (current_time - self.start_time) < 0.5)) or (
                    in_cooldown and (self.post_snap_delay - (current_time - self.last_snap_time) < 0.5)
                ):
                    self.refresh_background(frame)

                self.is_moving = False
                self.stop_counter = 0
            else:
                # --- REFINED MOTION LOGIC ---
                motion_now = self.detect_motion(frame)
                if motion_now:
                    self.status_label.config(text="● MOVEMENT IN PROGRESS", fg="orange")
                    self.is_moving = True
                    self.stop_counter = 0  # Reset counter because movement is active
                else:
                    if self.is_moving:
                        self.stop_counter += 1
                        self.status_label.config(text=f"○ Processing Stop... ({self.stop_counter})", fg="purple")

                        # Only snap if we've seen enough "quiet" frames
                        if self.stop_counter >= self.stop_confidence:
                            self.take_snapshot(is_auto=True)
                            self.last_snap_time = time.time()
                            self.is_moving = False
                            self.stop_counter = 0
                    else:
                        self.status_label.config(text="○ Monitoring...", fg="green")

        # --- Optimized Rendering ---
        cv2image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        resample = Image.Resampling.LANCZOS if hasattr(Image, "Resampling") else Image.LANCZOS
        img = Image.fromarray(cv2image).resize((self.width, self.height), resample)
        imgtk = ImageTk.PhotoImage(image=img)

        # Instead of create_image, we UPDATE the existing image_id
        self.canvas.itemconfig(self.image_id, image=imgtk)
        self.canvas.imgtk = imgtk  # Critical: prevents garbage collection

        self.window.after(10, self.update_video_stream)


    # (Previous methods refresh_background, detect_motion, take_snapshot, toggle_monitoring, on_closing remain the same)
    def refresh_background(self, frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        self.previous_frame = cv2.GaussianBlur(gray, (21, 21), 0)

    def detect_motion(self, frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (21, 21), 0)
        if self.previous_frame is None:
            self.previous_frame = gray
            return False
        frame_delta = cv2.absdiff(self.previous_frame, gray)
        thresh = cv2.threshold(frame_delta, 25, 255, cv2.THRESH_BINARY)[1]
        thresh = cv2.dilate(thresh, None, iterations=2)
        score = np.sum(thresh)
        self.previous_frame = gray 
        return score > self.motion_threshold

    def take_snapshot(self, is_auto=False):
        if self.ret and self.frame is not None:
            frame = cv2.resize(self.frame.copy(), (self.width, self.height))
            timestamp = datetime.datetime.now().strftime("%Y-%m-%d-%H-%M-%S")
            mode = "auto" if is_auto else "manual"
            filename = self.video_dir / f"{self.filename_prefix}_{mode}-{timestamp}.jpg"
            cv2.imwrite(str(filename), frame)
            self.last_snapshot_path = filename.resolve()
            print(f"Captured: {self.last_snapshot_path}")
            if not is_auto:
                messagebox.showinfo("Snapshot", f"Saved to {self.last_snapshot_path}")

    def toggle_monitoring(self):
        self.monitoring_active = not self.monitoring_active
        if self.monitoring_active:
            self.toggle_btn.config(text="Stop Detection")
            self.previous_frame = None
        else:
            self.toggle_btn.config(text="Start Detection")
            self.status_label.config(text="Detection Paused", fg="gray")
            self.is_moving = False 

    def on_closing(self):
        self.running = False
        self.vcap.release()
        self.window.destroy()

if __name__ == "__main__":
    app = VideoCaptureApp("Security Monitor (Threaded + Confidence)", camera_index=get_usb_camera())