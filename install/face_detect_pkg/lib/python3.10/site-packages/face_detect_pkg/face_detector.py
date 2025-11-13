#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
from std_msgs.msg import Float64MultiArray
import cv2
import mediapipe as mp
import numpy as np

class FaceDetector(Node):
    def __init__(self):
        super().__init__('face_detector')

        # DROIDCAM URL — CHANGE ONLY THIS LINE!
        droidcam_url = "http://192.168.0.101:4747/mjpegfeed"   # ← YOUR IP HERE
        self.get_logger().info(f'DroidCam stream → {droidcam_url}')

        self.cap = cv2.VideoCapture(droidcam_url)
        if not self.cap.isOpened():
            self.get_logger().fatal('Cannot open DroidCam! Start DroidCam on Windows + phone first.')
            raise RuntimeError('DroidCam not reachable')

        # MediaPipe FaceMesh
        self.mesh = mp.solutions.face_mesh.FaceMesh(
            static_image_mode=False,
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5)
        self.mp_draw = mp.solutions.drawing_utils
        self.draw_spec = self.mp_draw.DrawingSpec(thickness=1, circle_radius=1, color=(0,255,0))

        # 3D model points (nose, chin, eyes, mouth)
        self.model_pts = np.array([
            [  0.0,   0.0,   0.0],   # nose tip
            [  0.0, -330.0, -65.0],   # chin
            [-225.0,  170.0, -135.0], # left eye left
            [ 225.0,  170.0, -135.0], # right eye right
            [-150.0, -150.0, -125.0], # left mouth
            [ 150.0, -150.0, -125.0]  # right mouth
        ], dtype=np.float64)

        self.pub = self.create_publisher(Float64MultiArray, '/head_pose', 10)
        self.timer = self.create_timer(1/30.0, self.process)

    def process(self):
        ret, frame = self.cap.read()
        if not ret: return

        frame = cv2.flip(frame, 1)
        h, w = frame.shape[:2]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.mesh.process(rgb)

        if results.multi_face_landmarks:
            lm = results.multi_face_landmarks[0]

            # 1. Draw full face mesh
            self.mp_draw.draw_landmarks(
                image=frame,
                landmark_list=lm,
                connections=mp.solutions.face_mesh.FACEMESH_TESSELATION,
                landmark_drawing_spec=None,
                connection_drawing_spec=self.mp_draw.DrawingSpec(color=(0,100,0), thickness=1))

            # 2. Draw key landmarks (6 points)
            key_indices = [1, 152, 226, 446, 57, 287]
            for idx in key_indices:
                p = lm.landmark[idx]
                x, y = int(p.x * w), int(p.y * h)
                cv2.circle(frame, (x, y), 5, (0, 255, 255), -1)  # Yellow

            # 3. Solve 3D head pose
            img_pts = np.array([[lm.landmark[i].x * w, lm.landmark[i].y * h] for i in key_indices], dtype=np.float64)
            focal = w
            cam = np.array([[focal, 0, w/2], [0, focal, h/2], [0, 0, 1]], dtype=np.float64)
            dist = np.zeros((4, 1))
            success, rot_vec, _ = cv2.solvePnP(self.model_pts, img_pts, cam, dist)

            if success:
                rmat, _ = cv2.Rodrigues(rot_vec)
                proj_mat = np.hstack((rmat, np.zeros((3,1))))
                _, _, _, _, _, _, euler = cv2.decomposeProjectionMatrix(proj_mat)
                yaw = np.deg2rad(euler[1][0])
                pitch = np.deg2rad(euler[0][0])

                # 4. Draw 3D axes (Red=X, Green=Y, Blue=Z)
                nose_3d = np.array([(lm.landmark[1].x * w, lm.landmark[1].y * h, 0)], dtype=np.float64)
                axis = np.float32([[100, 0, 0], [0, 100, 0], [0, 0, 100]])
                imgpts, _ = cv2.projectPoints(axis, rot_vec, np.zeros(3), cam, dist)
                nose = (int(nose_3d[0][0]), int(nose_3d[0][1]))
                p1 = (int(imgpts[0][0][0]), int(imgpts[0][0][1]))
                p2 = (int(imgpts[1][0][0]), int(imgpts[1][0][1]))
                p3 = (int(imgpts[2][0][0]), int(imgpts[2][0][1]))
                cv2.line(frame, nose, p1, (0, 0, 255), 3)   # X = Red
                cv2.line(frame, nose, p2, (0, 255, 0), 3)   # Y = Green
                cv2.line(frame, nose, p3, (255, 0, 0), 3)   # Z = Blue

                # 5. Direction & angles text
                dir_txt = "CENTERED"
                if yaw < -0.25: dir_txt = "LEFT"
                elif yaw > 0.25: dir_txt = "RIGHT"
                if pitch < -0.25: dir_txt = "DOWN" if "LEFT" not in dir_txt and "RIGHT" not in dir_txt else f"{dir_txt}+DOWN"
                elif pitch > 0.25: dir_txt = "UP" if "LEFT" not in dir_txt and "RIGHT" not in dir_txt else f"{dir_txt}+UP"

                cv2.putText(frame, f'{dir_txt}', (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 255), 3)
                cv2.putText(frame, f'Yaw: {yaw:+.2f}', (20, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)
                cv2.putText(frame, f'Pitch: {pitch:+.2f}', (20, 140), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)

                self.get_logger().info(f'{dir_txt} | yaw:{yaw:+.3f} | pitch:{pitch:+.3f}')

                # Publish to robot
                msg = Float64MultiArray()
                msg.data = [float(yaw), float(pitch)]
                self.pub.publish(msg)

        cv2.imshow('DroidCam Face + Annotations', frame)
        cv2.waitKey(1)


def main():
    rclpy.init()
    node = FaceDetector()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.cap.release()
        cv2.destroyAllWindows()
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()