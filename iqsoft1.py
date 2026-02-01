import asyncio
import websockets
import json
import socket
import threading
import uuid
import cv2
import numpy as np
import pyaudio
import tkinter as tk
from tkinter import messagebox
from PIL import Image, ImageTk
from aiortc import RTCPeerConnection, RTCSessionDescription, VideoStreamTrack
from av import VideoFrame
import time
import traceback
from collections import deque
import os
from datetime import datetime

# ================= CONFIG =================
WS_PORT = 8888
UDP_AUDIO_PORT = 5005
SAMPLE_RATE = 44100
CHUNK_SIZE = 4096

TILE_W = 450
TILE_H = 600
TILE_PAD = 12

# Video settings
VIDEO_SETTINGS = {
    "target_fps": 15,
    "buffer_ms": 4000,
    "frame_queue_size": 45,
}

# ================= GLOBAL STATE =================
frames = {}
frame_buffers = {}
streams = {}
fullscreen_id = None
server_running = False
tile_positions = {}
status_label = None
conn_count_label = None

# Recording state
recording = False
recorded_frames = []
record_start_time = None
video_writer = None
record_button = None

# ================= UTILS =================
def get_local_ip():
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except:
        return "127.0.0.1"

# ================= RECORDING FUNCTIONS =================
def toggle_recording():
    global recording, recorded_frames, record_start_time, video_writer
    
    if not recording:
        # Start recording
        recording = True
        recorded_frames = []
        record_start_time = time.time()
        
        # Create recordings directory if it doesn't exist
        if not os.path.exists("recordings"):
            os.makedirs("recordings")
        
        # Generate filename with timestamp
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"recordings/stream_{timestamp}.avi"
        
        # Determine frame size from first active stream
        frame_size = (854, 480)  # Default 480p
        for cid in streams:
            if cid in frames and frames[cid] is not None:
                frame = frames[cid]
                frame_size = (frame.shape[1], frame.shape[0])
                break
        
        # Create video writer
        fourcc = cv2.VideoWriter_fourcc(*'XVID')
        video_writer = cv2.VideoWriter(filename, fourcc, 10.0, frame_size)
        
        record_button.config(text="⏺️ STOP RECORDING", bg="red", fg="white")
        print(f"🔴 Recording started: {filename}")
        
    else:
        # Stop recording
        recording = False
        
        if video_writer is not None:
            video_writer.release()
            video_writer = None
        
        duration = time.time() - record_start_time
        record_button.config(text="⏺️ START RECORDING", bg="#2196F3", fg="white")
        print(f"⏹️ Recording stopped. Duration: {duration:.1f}s")
        print(f"📁 Saved to recordings folder")

def save_recorded_frame(frame):
    """Save a frame to the recording if recording is active"""
    global recording, video_writer
    
    if recording and video_writer is not None and frame is not None:
        try:
            if len(frame.shape) == 3:
                video_writer.write(frame)
        except Exception as e:
            print(f"❌ Recording error: {e}")

# ================= VIDEO BUFFER =================
class VideoBuffer:
    """Video buffer for smoothing"""
    def __init__(self, client_id):
        self.client_id = client_id
        self.buffer = deque(maxlen=VIDEO_SETTINGS["frame_queue_size"])
        self.last_frame = None
        self.last_display_time = 0
        self.frame_counter = 0
        self.target_interval = 1.0 / VIDEO_SETTINGS["target_fps"]
        
        self.buffer_window = VIDEO_SETTINGS["buffer_ms"] / 1000.0
        
        print(f"📹 Buffer for {client_id}: {self.buffer_window*1000}ms buffer")
    
    def add_frame(self, frame, timestamp):
        """Add frame with timestamp"""
        self.buffer.append((timestamp, frame))
        self.frame_counter += 1
        
        if len(self.buffer) > VIDEO_SETTINGS["frame_queue_size"]:
            self.buffer.popleft()
    
    def get_frame(self):
        """Get frame for display - fixed FPS"""
        current_time = time.time()
        
        if current_time - self.last_display_time < self.target_interval:
            return self.last_frame
        
        if self.buffer:
            timestamp, frame = self.buffer.popleft()
            self.last_frame = frame
            self.last_display_time = current_time
            return frame
        
        return self.last_frame

# ================= UDP AUDIO MANAGER =================
class UDPAudioManager:
    def __init__(self):
        self.audio = pyaudio.PyAudio()
        self.output_stream = None
        self.input_stream = None
        self.sock = None
        self.running = False
        self.client_ports = {}

    def start(self):
        try:
            self.output_stream = self.audio.open(
                format=pyaudio.paInt16,
                channels=1,
                rate=SAMPLE_RATE,
                output=True,
                frames_per_buffer=CHUNK_SIZE
            )
            
            self.input_stream = self.audio.open(
                format=pyaudio.paInt16,
                channels=1,
                rate=SAMPLE_RATE,
                input=True,
                frames_per_buffer=CHUNK_SIZE
            )
            
            self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            self.sock.bind(("0.0.0.0", UDP_AUDIO_PORT))
            self.sock.settimeout(0.1)
            
            self.running = True
            
            threading.Thread(target=self.listen_for_client_audio, daemon=True).start()
            threading.Thread(target=self.send_audio_to_clients, daemon=True).start()
            
            print(f"🎧 UDP Audio Server running on port {UDP_AUDIO_PORT}")

        except Exception as e:
            print(f"❌ Failed to start audio: {e}")
            traceback.print_exc()

    def add_client(self, client_id, udp_send_port, udp_receive_port):
        self.client_ports[client_id] = (udp_send_port, udp_receive_port)

    def remove_client(self, client_id):
        if client_id in self.client_ports:
            del self.client_ports[client_id]

    def listen_for_client_audio(self):
        while self.running:
            try:
                data, addr = self.sock.recvfrom(4096)
                if data:
                    for cid, (send_port, receive_port) in self.client_ports.items():
                        if addr[1] == send_port:
                            if streams.get(cid, {}).get("active") and not streams[cid]["muted"]:
                                self.output_stream.write(data)
                                
                                for other_cid, other_ports in self.client_ports.items():
                                    if other_cid != cid and streams.get(other_cid, {}).get("active"):
                                        try:
                                            self.sock.sendto(data, (addr[0], other_ports[1]))
                                        except:
                                            pass
                            break
            except socket.timeout:
                continue
            except Exception as e:
                if "10054" not in str(e) and self.running:
                    print(f"❌ Audio receive error: {e}")

    def send_audio_to_clients(self):
        while self.running:
            try:
                audio_data = self.input_stream.read(CHUNK_SIZE, exception_on_overflow=False)
                
                for cid, (send_port, receive_port) in self.client_ports.items():
                    if streams.get(cid, {}).get("active"):
                        try:
                            self.sock.sendto(audio_data, (get_local_ip(), receive_port))
                        except Exception as e:
                            if "10054" not in str(e):
                                print(f"🎧 Send error to {cid}: {e}")
            except Exception as e:
                print(f"❌ Audio send error: {e}")
                time.sleep(0.01)

    def stop(self):
        self.running = False
        try:
            if self.output_stream:
                self.output_stream.stop_stream()
                self.output_stream.close()
            if self.input_stream:
                self.input_stream.stop_stream()
                self.input_stream.close()
            if self.sock:
                self.sock.close()
            self.audio.terminate()
            self.client_ports.clear()
        except:
            pass
        print("🎧 Audio server stopped")

audio_manager = UDPAudioManager()

# ================= VIDEO TRACK HANDLER =================
class VideoTrackHandler(VideoStreamTrack):
    def __init__(self, client_id):
        super().__init__()
        self.client_id = client_id
        self.last_frame = None
        self.last_frame_time = 0
        self.frame_counter = 0
        self.start_time = time.time()

    async def recv(self):
        pts, time_base = await self.next_timestamp()
        
        if self.client_id in frames and frames[self.client_id] is not None:
            frame = frames[self.client_id]
            
            video_frame = VideoFrame.from_ndarray(frame, format="bgr24")
            video_frame.pts = pts
            video_frame.time_base = time_base
            
            self.last_frame = video_frame
            self.last_frame_time = time.time()
            self.frame_counter += 1
            
            if self.frame_counter % 30 == 0:
                fps = self.frame_counter / (time.time() - self.start_time)
                print(f"📹 {self.client_id}: {fps:.1f} fps | Resolution: {frame.shape[1]}x{frame.shape[0]}")
                
            return video_frame
        elif self.last_frame is not None:
            self.last_frame.pts = pts
            self.last_frame.time_base = time_base
            return self.last_frame
        else:
            blank_frame = np.zeros((480, 854, 3), dtype=np.uint8)
            video_frame = VideoFrame.from_ndarray(blank_frame, format="bgr24")
            video_frame.pts = pts
            video_frame.time_base = time_base
            return video_frame

# ================= WEBSOCKET / WEBRTC =================
async def handle_client(ws, path=None):
    client_id = str(uuid.uuid4())[:8]
    client_ip = ws.remote_address[0] if hasattr(ws, 'remote_address') else "unknown"
    
    print(f"📱 New connection: {client_id} from {client_ip}")
    print(f"   - Indian Navy Streaming Server")

    streams[client_id] = {
        "muted": False,
        "active": True,
        "pc": None,
        "has_audio": False,
        "udp_send_port": 0,
        "udp_receive_port": 0,
        "video_track": None,
        "connected_at": time.time(),
        "quality": "480p"
    }

    try:
        async for msg in ws:
            try:
                data = json.loads(msg)
                msg_type = data.get("type")
                
                if msg_type == "register":
                    has_audio = data.get("has_audio", False)
                    has_video = data.get("has_video", True)
                    udp_send_port = data.get("udp_send_port", 0)
                    udp_receive_port = data.get("udp_receive_port", 0)
                    
                    streams[client_id]["has_audio"] = has_audio
                    streams[client_id]["udp_send_port"] = udp_send_port
                    streams[client_id]["udp_receive_port"] = udp_receive_port
                    
                    print(f"📝 Registration from {client_id}:")
                    print(f"   - Audio: {'✅ Yes' if has_audio else '❌ No'}")
                    print(f"   - Video: {'✅ Yes' if has_video else '❌ No'}")
                    print(f"   - UDP Send Port: {udp_send_port}")
                    print(f"   - UDP Receive Port: {udp_receive_port}")
                    
                    if has_audio and udp_send_port > 0 and udp_receive_port > 0:
                        audio_manager.add_client(client_id, udp_send_port, udp_receive_port)
                    
                    welcome_msg = json.dumps({
                        "type": "welcome",
                        "message": f"Welcome {client_id}! Streaming at High Quality",
                        "audio_port": UDP_AUDIO_PORT
                    })
                    await ws.send(welcome_msg)
                    print(f"✅ Registration complete for {client_id}")
                    
                elif msg_type == "offer":
                    print(f"🎬 Processing WebRTC offer from {client_id}")
                    
                    pc = RTCPeerConnection()
                    streams[client_id]["pc"] = pc
                    
                    video_track = VideoTrackHandler(client_id)
                    streams[client_id]["video_track"] = video_track
                    
                    pc.addTrack(video_track)
                    
                    @pc.on("track")
                    async def on_track(track):
                        print(f"🎬 Track received from {client_id}: {track.kind}")
                        if track.kind == "video":
                            print(f"✅ Video track established with {client_id}")
                            
                            # Initialize buffer for this client
                            frame_buffers[client_id] = VideoBuffer(client_id)
                            
                            frame_count = 0
                            while streams.get(client_id, {}).get("active"):
                                try:
                                    frame = await track.recv()
                                    frame_count += 1
                                    
                                    img = frame.to_ndarray(format="bgr24")
                                    
                                    if frame_count == 1:
                                        h, w = img.shape[:2]
                                        print(f"✅ First frame received from {client_id}: {w}x{h}")
                                    
                                    # Add to buffer
                                    frame_buffers[client_id].add_frame(img, time.time())
                                    
                                    # Also store in frames dict for backward compatibility
                                    frames[client_id] = img
                                    
                                    if frame_count % 30 == 0:
                                        print(f"📹 {client_id}: Received {frame_count} frames")
                                    
                                except Exception as e:
                                    if "track ended" in str(e).lower():
                                        print(f"🎬 Video track ended for {client_id}")
                                    else:
                                        print(f"❌ Video track error for {client_id}: {e}")
                                    break
                    
                    offer = RTCSessionDescription(sdp=data["sdp"], type="offer")
                    await pc.setRemoteDescription(offer)
                    print(f"✅ Remote description set for {client_id}")
                    
                    answer = await pc.createAnswer()
                    await pc.setLocalDescription(answer)
                    
                    answer_msg = json.dumps({
                        "type": "answer",
                        "sdp": pc.localDescription.sdp
                    })
                    await ws.send(answer_msg)
                    
                    print(f"✅ Answer sent to {client_id}")
                    print(f"✅ WebRTC connection established for {client_id}")
                    
                elif msg_type == "ice_candidate":
                    if streams[client_id]["pc"]:
                        candidate = data.get("candidate")
                        sdpMid = data.get("sdpMid")
                        sdpMLineIndex = data.get("sdpMLineIndex")
                        
                        if candidate and sdpMid is not None and sdpMLineIndex is not None:
                            await streams[client_id]["pc"].addIceCandidate({
                                "candidate": candidate,
                                "sdpMid": sdpMid,
                                "sdpMLineIndex": sdpMLineIndex
                            })
                            print(f"✅ ICE candidate added for {client_id}")
                            
                elif msg_type == "heartbeat":
                    pong_msg = json.dumps({
                        "type": "pong",
                        "timestamp": data.get("timestamp")
                    })
                    await ws.send(pong_msg)
                    
                elif msg_type == "stream_end":
                    print(f"⏹️ Stream end received from {client_id}")
                    remove_stream(client_id)
                    break
                    
                elif msg_type == "quality_change":
                    new_quality = data.get("quality", "480p")
                    streams[client_id]["quality"] = new_quality
                    print(f"🔄 Quality changed for {client_id}: {new_quality}")
                    
            except json.JSONDecodeError as e:
                print(f"❌ JSON decode error from {client_id}: {e}")
            except Exception as e:
                print(f"❌ Error processing message from {client_id}: {e}")

    except websockets.exceptions.ConnectionClosed as e:
        print(f"❌ Connection closed for {client_id}: {e.code} - {e.reason}")
    except Exception as e:
        print(f"❌ Error with client {client_id}: {e}")
    finally:
        remove_stream(client_id)
        print(f"🗑️ Cleaned up connection for {client_id}")

# ================= SERVER THREAD =================
def server_thread():
    async def run():
        server = await websockets.serve(
            handle_client, 
            "0.0.0.0", 
            WS_PORT,
            ping_interval=20,
            ping_timeout=30,
            close_timeout=10
        )
        
        print("=" * 60)
        print(f"✅ INDIAN NAVY STREAMING SERVER STARTED")
        print("=" * 60)
        print(f"🌐 WebSocket Server: ws://{get_local_ip()}:{WS_PORT}")
        print(f"🎧 UDP Audio Server: udp://{get_local_ip()}:{UDP_AUDIO_PORT}")
        print("=" * 60)
        print(f"📊 Waiting for connections...")
        print("=" * 60)
        
        await server.wait_closed()

    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    loop.run_until_complete(run())

# ================= STREAM CONTROL =================
def remove_stream(cid):
    if cid in streams:
        print(f"⏹️ Stopping stream from device {cid}")
        streams[cid]["active"] = False
        
        if streams[cid]["pc"]:
            try:
                loop = asyncio.new_event_loop()
                asyncio.set_event_loop(loop)
                loop.run_until_complete(streams[cid]["pc"].close())
                print(f"✅ WebRTC connection closed for {cid}")
            except Exception as e:
                print(f"❌ Error closing WebRTC for {cid}: {e}")
        
        audio_manager.remove_client(cid)
        frames.pop(cid, None)
        
        if "connected_at" in streams[cid]:
            duration = time.time() - streams[cid]["connected_at"]
            mins, secs = divmod(int(duration), 60)
            hours, mins = divmod(mins, 60)
            print(f"⏱️  Connection duration for {cid}: {hours:02d}:{mins:02d}:{secs:02d}")
        
        streams.pop(cid, None)
        
        if cid in frame_buffers:
            del frame_buffers[cid]
        
        global fullscreen_id
        if fullscreen_id == cid:
            fullscreen_id = None
        
        print(f"✅ Removed stream {cid}")

# ================= UI - VIDEO WALL WITH PROPER FULLSCREEN =================
class VideoWall(tk.Canvas):
    def __init__(self, master):
        super().__init__(master, bg="#0b1220", highlightthickness=0)
        self.images = {}
        self.bind("<Double-Button-1>", self.toggle_fullscreen)
        self.after(33, self.refresh)
        self.click_time = 0
        self.fullscreen_mode = False

    def toggle_fullscreen(self, event):
        global fullscreen_id
        current_time = time.time()
        
        if current_time - self.click_time < 0.3:
            for cid, (x, y, w, h) in tile_positions.items():
                if x <= event.x <= x + w and y <= event.y <= y + h:
                    if fullscreen_id == cid:
                        fullscreen_id = None
                        self.fullscreen_mode = False
                        print(f"🖥️ Exited fullscreen mode")
                    else:
                        fullscreen_id = cid
                        self.fullscreen_mode = True
                        print(f"🖥️ Entered fullscreen mode for {cid}")
                    break
            self.click_time = 0
        else:
            self.click_time = current_time

    def refresh(self):
        self.delete("all")
        tile_positions.clear()

        active = list(streams.keys())

        if fullscreen_id and fullscreen_id in active:
            # FULLSCREEN: FILL ENTIRE CANVAS, no black borders
            self.draw_tile(
                fullscreen_id,
                0, 0,
                self.winfo_width(),
                self.winfo_height(),
                is_fullscreen=True
            )
        else:
            if active:
                cols = max(1, int(np.sqrt(len(active))))
                rows = (len(active) + cols - 1) // cols
                
                canvas_width = self.winfo_width()
                canvas_height = self.winfo_height()
                
                tile_width = min(TILE_W, (canvas_width - (cols + 1) * TILE_PAD) // cols)
                tile_height = min(TILE_H, (canvas_height - (rows + 1) * TILE_PAD) // rows)
                
                for i, cid in enumerate(active):
                    r, c = divmod(i, cols)
                    x = TILE_PAD + c * (tile_width + TILE_PAD)
                    y = TILE_PAD + r * (tile_height + TILE_PAD)
                    self.draw_tile(cid, x, y, tile_width, tile_height)
            else:
                self.create_text(
                    self.winfo_width() // 2,
                    self.winfo_height() // 2,
                    text="Waiting for streams...",
                    fill="#94a3b8",
                    font=("Arial", 14)
                )

        self.after(33, self.refresh)

    def draw_tile(self, cid, x, y, w, h, is_fullscreen=False):
        tile_positions[cid] = (x, y, w, h)

        self.create_rectangle(x, y, x + w, y + h, fill="#1a1a1a", outline="#334155", width=2)

        # Get frame from buffer or direct
        frame_to_display = None
        
        if cid in frame_buffers:
            frame_to_display = frame_buffers[cid].get_frame()
        
        if frame_to_display is None and cid in frames and frames[cid] is not None:
            frame_to_display = frames[cid]
        
        if frame_to_display is not None:
            try:
                # Save frame for recording if recording is active
                if recording:
                    save_recorded_frame(frame_to_display)
                
                frame = frame_to_display
                frame_height, frame_width = frame.shape[:2]
                frame_aspect = frame_width / frame_height
                
                if is_fullscreen:
                    # FULLSCREEN: STRETCH TO FILL ENTIRE CANVAS
                    # Cut from bottom if needed, minimal width stretch
                    canvas_aspect = w / h
                    
                    if canvas_aspect > frame_aspect:
                        # Canvas is wider than video
                        # Stretch height to fill, cut from sides
                        scale_height = h / frame_height
                        new_height = h
                        new_width = int(frame_width * scale_height)
                        
                        # If width is too small, stretch a bit (max 20%)
                        if new_width < w:
                            max_stretch = int(new_width * 2.5)
                            if max_stretch < w:
                                new_width = max_stretch
                            else:
                                new_width = w
                        
                        # Resize
                        resized = cv2.resize(frame, (new_width, new_height))
                        
                        # Center horizontally
                        x_offset = (w - new_width) // 2
                        y_offset = 0
                        
                        if x_offset > 0:
                            # Draw black side bars
                            self.create_rectangle(x, y, x + x_offset, y + h, fill="black", outline="")
                            self.create_rectangle(x + x_offset + new_width, y, x + w, y + h, fill="black", outline="")
                            
                    else:
                        # Canvas is taller than video
                        # Stretch width to fill, cut from bottom
                        scale_width = w / frame_width
                        new_width = w
                        new_height = int(frame_height * scale_width)
                        
                        # If height is too small, stretch a bit (max 25%)
                        if new_height < h:
                            max_stretch = int(new_height * 1.5)
                            if max_stretch < h:
                                new_height = max_stretch
                            else:
                                new_height = h
                        
                        # Resize
                        resized = cv2.resize(frame, (new_width, new_height))
                        
                        # If still not tall enough, center vertically
                        if new_height < h:
                            y_offset = (h - new_height) // 2
                            x_offset = 0
                            
                            # Draw black top/bottom bars
                            self.create_rectangle(x, y, x + w, y + y_offset, fill="black", outline="")
                            self.create_rectangle(x, y + y_offset + new_height, x + w, y + h, fill="black", outline="")
                        else:
                            # Cut from bottom
                            resized = resized[:h, :]
                            x_offset = 0
                            y_offset = 0
                    
                    img = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
                    imgtk = ImageTk.PhotoImage(Image.fromarray(img))
                    self.images[cid] = imgtk
                    self.create_image(x + x_offset + new_width//2, y + y_offset + new_height//2, image=imgtk)
                        
                else:
                    # Normal tile
                    img = cv2.resize(frame, (w, h))
                    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                    imgtk = ImageTk.PhotoImage(Image.fromarray(img))
                    self.images[cid] = imgtk
                    self.create_image(x + w//2, y + h//2, image=imgtk)
                
                if not is_fullscreen:
                    info_text = f"{frame_width}x{frame_height}"
                    self.create_text(
                        x + 10, y + h - 25,
                        text=info_text,
                        fill="#22c55e",
                        font=("Arial", 9),
                        anchor="w"
                    )
                    
            except Exception as e:
                error_text = f"Error: {str(e)[:30]}..."
                self.create_text(
                    x + w//2, y + h//2,
                    text=error_text,
                    fill="#ef4444",
                    font=("Arial", 10)
                )
        else:
            wait_text = "Waiting for video..." if not is_fullscreen else "Waiting for video stream..."
            self.create_text(
                x + w//2, y + h//2,
                text=wait_text,
                fill="#94a3b8",
                font=("Arial", 11 if not is_fullscreen else 16)
            )

        # Stream info
        stream_info = streams[cid]
        info_text = f"Device: {cid[:6]}"
        
        if stream_info["has_audio"]:
            mute_text = "🔇" if stream_info["muted"] else "🔊"
            info_text += f" {mute_text}"
        
        if "connected_at" in stream_info:
            duration = int(time.time() - stream_info["connected_at"])
            mins, secs = divmod(duration, 60)
            info_text += f" [{mins:02d}:{secs:02d}]"
        
        info_height = 40 if is_fullscreen else 30
        info_color = "#000000" if is_fullscreen else "#1e293b"
        
        self.create_rectangle(
            x, y, x + w, y + info_height,
            fill=info_color,
            outline=""
        )
        
        font_size = 14 if is_fullscreen else 10
        
        self.create_text(
            x + w//2, y + info_height//2,
            text=info_text,
            fill="white",
            font=("Arial", font_size, "bold")
        )

        button_size = 30 if is_fullscreen else 20
        
        # Mute button
        mute_btn = self.create_text(
            x + button_size, y + info_height//2,
            text="🔇" if stream_info["muted"] else "🔊",
            fill="white",
            font=("Arial", 12 if is_fullscreen else 10),
            tags=("mute", cid)
        )
        self.tag_bind(mute_btn, "<Button-1>", lambda e, c=cid: self.toggle_mute(c))

        # Close button
        close_btn = self.create_text(
            x + w - button_size, y + info_height//2,
            text="✖",
            fill="#ef4444",
            font=("Arial", 14 if is_fullscreen else 11, "bold"),
            tags=("close", cid)
        )
        self.tag_bind(close_btn, "<Button-1>", lambda e, c=cid: self.close_stream(c))

    def toggle_mute(self, cid):
        if cid in streams:
            streams[cid]["muted"] = not streams[cid]["muted"]
            status = "muted" if streams[cid]["muted"] else "unmuted"
            print(f"🔊 Stream {cid} {status}")

    def close_stream(self, cid):
        if cid in streams:
            response = messagebox.askyesno(
                "Confirm Stop",
                f"Stop stream from device {cid[:6]}?"
            )
            if response:
                remove_stream(cid)

# ================= MAIN WINDOW =================
def create_ui():
    root = tk.Tk()
    root.title("Indian Navy Streaming Server")
    root.geometry("1400x900")
    root.configure(bg="#0b1220")
    
    root.grid_rowconfigure(1, weight=1)
    root.grid_columnconfigure(0, weight=1)

    main_container = tk.Frame(root, bg="#0b1220")
    main_container.pack(fill="both", expand=True, padx=20, pady=10)

    # Header
    header = tk.Frame(main_container, bg="#0b1220", height=80)
    header.pack(fill="x", pady=(0, 10))
    
    # Title and controls in same row
    top_row = tk.Frame(header, bg="#0b1220")
    top_row.pack(fill="x")
    
    # Title with status
    title_frame = tk.Frame(top_row, bg="#0b1220")
    title_frame.pack(side="left", expand=True, fill="x")
    
    title = tk.Label(
        title_frame,
        text="🇮🇳 INDIAN NAVY STREAMING SERVER",
        fg="white",
        bg="#0b1220",
        font=("Arial", 18, "bold")
    )
    title.pack(side="left", padx=(0, 20))
    
    global status_label
    status_label = tk.Label(
        title_frame,
        text="● STOPPED",
        fg="#ef4444",
        bg="#0b1220",
        font=("Arial", 12, "bold")
    )
    status_label.pack(side="left", padx=(0, 20))
    
    # Controls
    controls_frame = tk.Frame(top_row, bg="#0b1220")
    controls_frame.pack(side="right")
    
    def start_server():
        global server_running
        if server_running:
            return
        server_running = True
        audio_manager.start()
        threading.Thread(target=server_thread, daemon=True).start()
        status_label.config(text="● RUNNING", fg="#22c55e")
        print("🚀 Server starting...")
    
    def stop_server():
        global server_running, fullscreen_id, recording
        server_running = False
        fullscreen_id = None
        
        # Stop recording if active
        if recording:
            toggle_recording()
        
        for cid in list(streams.keys()):
            remove_stream(cid)
        
        audio_manager.stop()
        frames.clear()
        streams.clear()
        status_label.config(text="● STOPPED", fg="#ef4444")
        print("⏹️ Server stopped")
    
    start_btn = tk.Button(
        controls_frame, text="▶ START",
        width=8, bg="#22c55e", fg="white",
        font=("Arial", 10, "bold"),
        relief="raised",
        bd=2,
        command=start_server
    )
    start_btn.pack(side="left", padx=(0, 10))
    
    stop_btn = tk.Button(
        controls_frame, text="⏹ STOP",
        width=8, bg="#ef4444", fg="white",
        font=("Arial", 10, "bold"),
        relief="raised",
        bd=2,
        command=stop_server
    )
    stop_btn.pack(side="left")
    
    # Add recording button
    global record_button
    record_button = tk.Button(
        controls_frame, text="⏺️ RECORD",
        width=8, bg="#2196F3", fg="white",
        font=("Arial", 10, "bold"),
        relief="raised",
        bd=2,
        command=toggle_recording
    )
    record_button.pack(side="left", padx=(10, 0))
    
    # Server info
    info_frame = tk.Frame(header, bg="#0b1220")
    info_frame.pack(fill="x", pady=(5, 0))
    
    server_ip = get_local_ip()
    server_info = tk.Label(
        info_frame,
        text=f"IP: {server_ip}:{WS_PORT}",
        fg="#94a3b8",
        bg="#0b1220",
        font=("Arial", 10)
    )
    server_info.pack(side="left")
    
    audio_info = tk.Label(
        info_frame,
        text=f" | Audio: {SAMPLE_RATE}Hz (Clear CD Quality)",
        fg="#94a3b8",
        bg="#0b1220",
        font=("Arial", 10)
    )
    audio_info.pack(side="left", padx=(10, 0))

    # Stats
    stats_frame = tk.Frame(main_container, bg="#0b1220")
    stats_frame.pack(fill="x", pady=(0, 10))
    
    global conn_count_label
    conn_count_label = tk.Label(
        stats_frame,
        text="Streams: 0",
        fg="#94a3b8",
        bg="#0b1220",
        font=("Arial", 10)
    )
    conn_count_label.pack(side="left")

    # Instructions
    instructions = tk.Label(
        main_container,
        text="Double-click stream for fullscreen | Click RECORD to save video | Click ✖ to stop stream",
        fg="#64748b",
        bg="#0b1220",
        font=("Arial", 9)
    )
    instructions.pack(pady=(0, 10))

    # Video wall
    wall_frame = tk.Frame(main_container, bg="#0b1220")
    wall_frame.pack(fill="both", expand=True)
    
    wall_frame.grid_rowconfigure(0, weight=1)
    wall_frame.grid_columnconfigure(0, weight=1)
    
    wall = VideoWall(wall_frame)
    wall.pack(fill="both", expand=True)

    # Footer
    footer = tk.Label(
        main_container,
        text="Indian Navy Streaming Server | Video Buffer: 4000ms | Audio: CD Quality 44100Hz | Recordings saved to 'recordings' folder",
        fg="#475569",
        bg="#0b1220",
        font=("Arial", 8)
    )
    footer.pack(side="bottom", pady=5)

    # Update stats
    def update_stats():
        active_count = len([cid for cid in streams if streams[cid]["active"]])
        conn_count_label.config(text=f"Streams: {active_count}")
        
        # Update recording button if recording
        if recording and record_start_time:
            elapsed = time.time() - record_start_time
            mins, secs = divmod(int(elapsed), 60)
            record_button.config(text=f"⏺️ {mins:02d}:{secs:02d}")
        
        root.after(1000, update_stats)

    root.after(1000, update_stats)
    root.protocol("WM_DELETE_WINDOW", lambda: [stop_server(), root.quit()])
    
    return root

# ================= MAIN =================
if __name__ == "__main__":
    print("=" * 60)
    print("INDIAN NAVY STREAMING SERVER")
    print("=" * 60)
    print("Starting server UI...")
    print("=" * 60)
    
    root = create_ui()
    
    print("\n" + "=" * 60)
    print("CONNECTION INSTRUCTIONS:")
    print("=" * 60)
    print("1. Start the server using the 'START' button")
    print(f"2. Connect to: ws://{get_local_ip()}:{WS_PORT}")
    print("3. Make sure both devices are on the same Wi-Fi network")
    print("=" * 60)
    print("FEATURES:")
    print(f"   • Video Buffer: {VIDEO_SETTINGS['buffer_ms']}ms")
    print(f"   • Sample Rate: {SAMPLE_RATE} Hz (CD Quality)")
    print(f"   • Buffer Size: {CHUNK_SIZE} bytes")
    print(f"   • Audio Port: {UDP_AUDIO_PORT}")
    print(f"   • Recording: Saved to 'recordings' folder")
    print("=" * 60)
    print("FULLSCREEN: Fills entire screen, minimal width stretch, cuts from bottom")
    print("=" * 60)
    
    root.mainloop()