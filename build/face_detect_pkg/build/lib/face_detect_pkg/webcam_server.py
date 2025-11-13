#!/usr/bin/env python3
from flask import Flask, Response
import cv2
import socket

app = Flask(__name__)
ip = socket.gethostbyname(socket.gethostname())

# Auto-find your USB webcam
cam = None
for i in range(10):
    cam = cv2.VideoCapture(i)
    if cam.isOpened():
        cam.set(3, 640)
        cam.set(4, 480)
        print(f"WEBCAM FOUND @ /dev/video{i}")
        break
if not cam:
    print("NO WEBCAM — plug it in!")
    exit()

def gen():
    while True:
        ret, frame = cam.read()
        if not ret: continue
        _, jpeg = cv2.imencode('.jpg', frame)
        yield (b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' + jpeg.tobytes() + b'\r\n')

@app.route('/')
def video(): 
    return Response(gen(), mimetype='multipart/x-mixed-replace; boundary=frame')

print(f"\nWEBCAM LIVE → http://{ip}:5000")
app.run(host='0.0.0.0', port=5000, threaded=True)

