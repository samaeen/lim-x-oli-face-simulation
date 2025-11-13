#!/usr/bin/env python3
import cv2
import mediapipe as mp
import numpy as np
import rclpy
from rclpy.node import Node
from std_msgs.msg import Float64MultiArray

class FaceDetector(Node):
    def __init__(self):
        super().__init__('face_detector')
        self.publisher = self.create_publisher(Float64MultiArray, '/head_pose', 10)
        self.cap = cv2.VideoCapture(0)
        mp_face_mesh = mp.solutions.face_mesh
        self.face_mesh = mp_face_mesh.FaceMesh(min_detection_confidence=0.5, min_tracking_confidence=0.5)
        self.timer = self.create_timer(0.033, self.timer_callback)  # ~30 FPS

    def timer_callback(self):
        success, image = self.cap.read()
        if not success:
            return
        image = cv2.cvtColor(cv2.flip(image, 1), cv2.COLOR_BGR2RGB)  # Flip for selfie view
        image.flags.writeable = False
        results = self.face_mesh.process(image)
        image.flags.writeable = True
        img_h, img_w, _ = image.shape
        face_2d = []
        face_3d = []

        if results.multi_face_landmarks:
            for face_landmarks in results.multi_face_landmarks:
                for idx, lm in enumerate(face_landmarks.landmark):
                    if idx in [33, 263, 1, 61, 291, 199]:
                        if idx == 1:
                            nose_2d = (lm.x * img_w, lm.y * img_h)
                            nose_3d = (lm.x * img_w, lm.y * img_h, lm.z * 3000)
                        x, y = int(lm.x * img_w), int(lm.y * img_h)
                        face_2d.append([x, y])
                        face_3d.append([x, y, lm.z * 3000])  # Scale all z for consistency

            face_2d = np.array(face_2d, dtype=np.float64)
            face_3d = np.array(face_3d, dtype=np.float64)

            focal_length = 1 * img_w
            cam_matrix = np.array([[focal_length, 0, img_h / 2],
                                   [0, focal_length, img_w / 2],
                                   [0, 0, 1]])
            dist_matrix = np.zeros((4, 1), dtype=np.float64)

            success, rot_vec, trans_vec = cv2.solvePnP(face_3d, face_2d, cam_matrix, dist_matrix)
            rmat, jac = cv2.Rodrigues(rot_vec)
            angles, mtxR, mtxQ, Qx, Qy, Qz = cv2.RQDecomp3x3(rmat)

            pitch = angles[0]  # Corrected: angles are in degrees (no *360)
            yaw = angles[1]
            roll = angles[2]

            if yaw < -10:
                direction = "Moving/Looking Left"
            elif yaw > 10:
                direction = "Moving/Looking Right"
            elif pitch < -10:
                direction = "Moving/Looking Down"
            elif pitch > 10:
                direction = "Moving/Looking Up"
            else:
                direction = "Centered/Forward"

            print(f"Direction: {direction} | Yaw: {yaw:.2f} deg | Pitch: {pitch:.2f} deg | Roll: {roll:.2f} deg")

            # Publish in radians (adjust scale/sign if needed; e.g., multiply by -1 if yaw direction is inverted in model)
            msg = Float64MultiArray()
            msg.data = [np.deg2rad(yaw), np.deg2rad(pitch)]  # [yaw_rad, pitch_rad]
            self.publisher.publish(msg)

def main(args=None):
    rclpy.init(args=args)
    node = FaceDetector()
    rclpy.spin(node)
    node.cap.release()
    rclpy.shutdown()

if __name__ == '__main__':
    main()