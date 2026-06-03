import os
import cv2
import time
import sqlite3
import threading
from datetime import datetime
from flask import Flask, render_template, request, redirect, url_for, session, Response, jsonify
from flask_socketio import SocketIO

# Try to import YOLO for person detection
try:
    from ultralytics import YOLO
    YOLO_AVAILABLE = True
except ImportError:
    YOLO_AVAILABLE = False

# Flask app initialization
app = Flask(__name__)
app.secret_key = "sems_secret_key_2024"
socketio = SocketIO(app, cors_allowed_origins="*", async_mode="threading")

# Database configuration
DB_PATH = os.path.join(os.path.dirname(__file__), "database.db")

# Global application state
state = {
    "occupant_count": 0,
    "relay_on": True,
    "relay_off_time": None,
    "energy_saved_kwh": 0.0,
    "cost_saved_php": 0.0,
    "vacancy_start": None,
    "countdown_active": False,
    "countdown_remaining": 0,
    "chart_labels": [],
    "chart_energy": [],
    "chart_cost": [],
}
state_lock = threading.Lock()

# Video capture and YOLO model
model = None
cap = None
frame_bytes = b""
frame_lock = threading.Lock()


def get_db():
    """Create and return a database connection."""
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    """Initialize database tables and insert default data if needed."""
    conn = get_db()
    c = conn.cursor()
    
    # Create users table
    c.execute("""
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT UNIQUE NOT NULL,
            password TEXT NOT NULL,
            role TEXT NOT NULL
        )
    """)
    
    # Create config table for system settings
    c.execute("""
        CREATE TABLE IF NOT EXISTS config (
            id INTEGER PRIMARY KEY,
            room_name TEXT DEFAULT 'Main Office',
            confidence_threshold REAL DEFAULT 0.4,
            electricity_rate REAL DEFAULT 14.3345,
            appliance_wattage REAL DEFAULT 60.0,
            relay_delay INTEGER DEFAULT 10
        )
    """)
    
    # Create logs table for audit trail
    c.execute("""
        CREATE TABLE IF NOT EXISTS logs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT NOT NULL,
            category TEXT NOT NULL,
            description TEXT NOT NULL,
            username TEXT NOT NULL
        )
    """)
    
    # Insert default users if none exist
    c.execute("SELECT COUNT(*) FROM users")
    if c.fetchone()[0] == 0:
        c.execute("INSERT INTO users (username, password, role) VALUES (?, ?, ?)",
                  ("admin", "admin123", "admin"))
        c.execute("INSERT INTO users (username, password, role) VALUES (?, ?, ?)",
                  ("viewer", "viewer123", "viewer"))
    
    # Insert default config if none exist
    c.execute("SELECT COUNT(*) FROM config")
    if c.fetchone()[0] == 0:
        c.execute("INSERT INTO config (id) VALUES (1)")
    
    conn.commit()
    conn.close()


def get_config():
    """Retrieve system configuration from database."""
    conn = get_db()
    row = conn.execute("SELECT * FROM config WHERE id = 1").fetchone()
    conn.close()
    return dict(row)


def add_log(category, description, username):
    """Log an event to the audit trail.
    
    Args:
        category: Log category (e.g., 'Auth', 'System', 'Automation')
        description: Detailed description of the event
        username: User who triggered the event
    """
    conn = get_db()
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    conn.execute(
        "INSERT INTO logs (timestamp, category, description, username) VALUES (?, ?, ?, ?)",
        (ts, category, description, username)
    )
    conn.commit()
    conn.close()


def load_model():
    """Load YOLOv8 nano model for person detection."""
    global model
    if YOLO_AVAILABLE:
        try:
            model = YOLO("yolov8n.pt")
            add_log("System", "YOLOv8n model loaded successfully.", "system")
        except Exception as e:
            add_log("System", f"Model load failed: {e}", "system")


def open_camera():
    """Initialize camera capture device."""
    global cap
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        cap = None


def detection_loop():
    """Main detection loop that continuously processes video frames.
    
    - Captures video frames from camera
    - Runs YOLO person detection
    - Processes relay logic
    - Broadcasts state updates to clients
    """
    global frame_bytes, cap, model
    open_camera()
    if not cap:
        return
    load_model()
    cfg = get_config()
    last_cfg_reload = time.time()

    while True:
        # Check camera status
        if not cap or not cap.isOpened():
            time.sleep(1)
            continue

        # Read frame from camera
        ret, frame = cap.read()
        if not ret:
            time.sleep(0.05)
            continue

        # Reload config periodically
        if time.time() - last_cfg_reload > 5:
            cfg = get_config()
            last_cfg_reload = time.time()

        # Run person detection
        count = 0
        if model and YOLO_AVAILABLE:
            results = model(frame, conf=cfg["confidence_threshold"], classes=[0], verbose=False)
            for r in results:
                boxes = r.boxes
                count = len(boxes)
                # Draw detection boxes
                for box in boxes:
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 51, 102), 2)
                    cv2.putText(frame, "Person", (x1, y1 - 8),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 51, 102), 2)

        # Add overlay information to frame
        overlay = frame.copy()
        cv2.putText(overlay, f"Occupants: {count}", (12, 32),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)

        relay_text = "Relay: ON" if state["relay_on"] else "Relay: OFF"
        relay_color = (0, 220, 100) if state["relay_on"] else (51, 102, 255)
        cv2.putText(overlay, relay_text, (12, 64),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, relay_color, 2)

        # Show countdown if active
        if state["countdown_active"] and state["countdown_remaining"] > 0:
            cv2.putText(overlay, f"Off in: {state['countdown_remaining']}s",
                        (12, 96), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 200, 0), 2)

        # Update state with current occupant count
        with state_lock:
            state["occupant_count"] = count

        # Process relay control logic
        process_relay_logic(count, cfg)

        # Encode frame to JPEG and store
        _, buffer = cv2.imencode(".jpg", overlay, [cv2.IMWRITE_JPEG_QUALITY, 75])
        with frame_lock:
            frame_bytes = buffer.tobytes()

        # Broadcast state update to all connected clients
        socketio.emit("state_update", {
            "occupant_count": state["occupant_count"],
            "relay_on": state["relay_on"],
            "energy_saved_kwh": round(state["energy_saved_kwh"], 4),
            "cost_saved_php": round(state["cost_saved_php"], 4),
            "countdown_remaining": state["countdown_remaining"],
        })

        time.sleep(0.05)


def process_relay_logic(count, cfg):
    """Process relay control logic based on occupancy count.
    
    - Turns relay ON when occupants detected
    - Initiates countdown for relay OFF when vacant
    - Calculates energy and cost savings
    - Updates chart data
    
    Args:
        count: Number of people detected
        cfg: Configuration dictionary
    """
    delay = cfg["relay_delay"]
    wattage = cfg["appliance_wattage"]
    rate = cfg["electricity_rate"]

    with state_lock:
        if count > 0:
            if not state["relay_on"]:
                state["relay_on"] = True
                state["relay_off_time"] = None
                add_log("Automation", f"Relay turned ON — occupant detected ({count} person(s)).", "system")
                socketio.emit("relay_event", {"status": "ON", "count": count})
            state["vacancy_start"] = None
            state["countdown_active"] = False
            state["countdown_remaining"] = 0
        else:
            if state["vacancy_start"] is None:
                state["vacancy_start"] = time.time()

            elapsed = time.time() - state["vacancy_start"]
            remaining = max(0, int(delay - elapsed))
            state["countdown_remaining"] = remaining
            state["countdown_active"] = remaining > 0

            if elapsed >= delay and state["relay_on"]:
                state["relay_on"] = False
                state["relay_off_time"] = time.time()
                state["countdown_active"] = False
                state["countdown_remaining"] = 0
                add_log("Automation",
                        f"Relay turned OFF — room vacant for {delay}s.", "system")
                socketio.emit("relay_event", {"status": "OFF", "count": 0})

        if not state["relay_on"] and state["relay_off_time"]:
            off_duration_hours = (time.time() - state["relay_off_time"]) / 3600.0
            kwh = (wattage / 1000.0) * off_duration_hours
            php = kwh * rate
            state["energy_saved_kwh"] = kwh
            state["cost_saved_php"] = php

            now_label = datetime.now().strftime("%H:%M:%S")
            if (not state["chart_labels"] or
                    state["chart_labels"][-1] != now_label):
                state["chart_labels"].append(now_label)
                state["chart_energy"].append(round(kwh, 4))
                state["chart_cost"].append(round(php, 4))
                if len(state["chart_labels"]) > 60:
                    state["chart_labels"].pop(0)
                    state["chart_energy"].pop(0)
                    state["chart_cost"].pop(0)
                socketio.emit("chart_update", {
                    "labels": state["chart_labels"],
                    "energy": state["chart_energy"],
                    "cost": state["chart_cost"],
                })


def gen_frames():
    """Generator function for video stream frames (MJPEG format)."""
    while True:
        with frame_lock:
            data = frame_bytes
        if data:
            yield (b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + data + b"\r\n")
        time.sleep(0.04)


@app.route("/", methods=["GET", "POST"])
def login():
    """Handle user login."""
    if "username" in session:
        return redirect(url_for("dashboard"))
    error = None
    if request.method == "POST":
        username = request.form.get("username", "").strip()
        password = request.form.get("password", "").strip()
        conn = get_db()
        user = conn.execute(
            "SELECT * FROM users WHERE username = ? AND password = ?",
            (username, password)
        ).fetchone()
        conn.close()
        if user:
            session["username"] = user["username"]
            session["role"] = user["role"]
            add_log("Auth", f"User '{username}' logged in.", username)
            return redirect(url_for("dashboard"))
        error = "Invalid credentials. Try again."
    return render_template("login.html", error=error)


@app.route("/logout")
def logout():
    """Handle user logout."""
    username = session.get("username", "unknown")
    add_log("Auth", f"User '{username}' logged out.", username)
    session.clear()
    return redirect(url_for("login"))


@app.route("/dashboard")
def dashboard():
    """Render main dashboard page."""
    if "username" not in session:
        return redirect(url_for("login"))
    cfg = get_config()
    return render_template("dashboard.html",
                           username=session["username"],
                           role=session["role"],
                           config=cfg,
                           state=state)


@app.route("/logs")
def logs():
    """Display activity logs."""
    if "username" not in session:
        return redirect(url_for("login"))
    conn = get_db()
    entries = conn.execute(
        "SELECT * FROM logs ORDER BY id DESC"
    ).fetchall()
    conn.close()
    return render_template("logs.html",
                           username=session["username"],
                           role=session["role"],
                           entries=entries,
                           state=state)


@app.route("/api/logs/<int:log_id>", methods=["DELETE"])
def delete_log(log_id):
    """Delete a log entry (admin only)."""
    if "username" not in session or session["role"] != "admin":
        return jsonify({"error": "Unauthorized"}), 403
    conn = get_db()
    conn.execute("DELETE FROM logs WHERE id = ?", (log_id,))
    conn.commit()
    conn.close()
    return jsonify({"success": True})


@app.route("/api/logs/<int:log_id>", methods=["PUT"])
def edit_log(log_id):
    """Edit a log entry (admin only)."""
    if "username" not in session or session["role"] != "admin":
        return jsonify({"error": "Unauthorized"}), 403
    data = request.get_json()
    new_description = data.get("description", "").strip()
    if not new_description:
        return jsonify({"error": "Description cannot be empty"}), 400
    conn = get_db()
    conn.execute("UPDATE logs SET description = ? WHERE id = ?", (new_description, log_id))
    conn.commit()
    conn.close()
    return jsonify({"success": True})


@app.route("/settings", methods=["GET", "POST"])
def settings():
    """Display and handle system settings updates (admin only)."""
    if "username" not in session:
        return redirect(url_for("login"))
    cfg = get_config()
    saved = False
    error = None
    if request.method == "POST":
        if session["role"] != "admin":
            error = "Viewer accounts cannot modify settings."
        else:
            try:
                room_name = request.form.get("room_name", "Main Office").strip()
                conf_thresh = float(request.form.get("confidence_threshold", 0.4))
                elec_rate = float(request.form.get("electricity_rate", 14.3345))
                wattage = float(request.form.get("appliance_wattage", 60.0))
                relay_delay = int(request.form.get("relay_delay", 10))

                conn = get_db()
                conn.execute("""
                    UPDATE config SET
                        room_name = ?,
                        confidence_threshold = ?,
                        electricity_rate = ?,
                        appliance_wattage = ?,
                        relay_delay = ?
                    WHERE id = 1
                """, (room_name, conf_thresh, elec_rate, wattage, relay_delay))
                conn.commit()
                conn.close()

                add_log("Config",
                        f"Settings updated — Room: {room_name}, Rate: {elec_rate} PHP/kWh, "
                        f"Wattage: {wattage}W, Delay: {relay_delay}s, Conf: {conf_thresh}",
                        session["username"])
                cfg = get_config()
                saved = True
            except ValueError as e:
                error = f"Invalid input: {e}"

    return render_template("settings.html",
                           username=session["username"],
                           role=session["role"],
                           config=cfg,
                           saved=saved,
                           error=error)


@app.route("/video_feed")
def video_feed():
    """Stream live video feed (MJPEG format)."""
    if "username" not in session:
        return redirect(url_for("login"))
    return Response(gen_frames(),
                    mimetype="multipart/x-mixed-replace; boundary=frame")


@app.route("/api/state")
def api_state():
    """API endpoint to retrieve current system state."""
    if "username" not in session:
        return jsonify({"error": "unauthorized"}), 401
    return jsonify({
        "occupant_count": state["occupant_count"],
        "relay_on": state["relay_on"],
        "energy_saved_kwh": round(state["energy_saved_kwh"], 4),
        "cost_saved_php": round(state["cost_saved_php"], 4),
        "countdown_remaining": state["countdown_remaining"],
        "chart_labels": state["chart_labels"],
        "chart_energy": state["chart_energy"],
        "chart_cost": state["chart_cost"],
    })


if __name__ == "__main__":
    # Initialize database
    init_db()
    add_log("System", "Application started.", "system")
    
    # Start detection loop in daemon thread
    detection_thread = threading.Thread(target=detection_loop, daemon=True)
    detection_thread.start()
    
    # Run Flask-SocketIO server
    socketio.run(app, host="0.0.0.0", port=5000, debug=False, allow_unsafe_werkzeug=True)
