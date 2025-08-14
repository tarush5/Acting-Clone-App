import cv2
import mediapipe as mp
import numpy as np
import time
import math

# Mediapipe setup
mp_pose = mp.solutions.pose
pose = mp_pose.Pose(
    static_image_mode=False,
    model_complexity=0,
    smooth_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

POSE_CONNECTIONS = [
    (11, 12), (11, 13), (13, 15), (12, 14), (14, 16),
    (11, 23), (12, 24), (23, 24), (23, 25), (24, 26),
    (25, 27), (26, 28), (27, 31), (28, 32)
]

start_time = time.time()
frame_count = 0
trail_points = []
max_trail_length = 8

def get_gradient_color(t):
    hue = (t * 120) % 360
    c = 1
    x = c * (1 - abs((hue / 60) % 2 - 1))
    if 0 <= hue < 60:
        r, g, b = c, x, 0
    elif 60 <= hue < 120:
        r, g, b = x, c, 0
    elif 120 <= hue < 180:
        r, g, b = 0, c, x
    elif 180 <= hue < 240:
        r, g, b = 0, x, c
    elif 240 <= hue < 300:
        r, g, b = x, 0, c
    else:
        r, g, b = c, 0, x
    return (int(r * 255), int(g * 255), int(b * 255))

def draw_smooth_line(img, pt1, pt2, color, thickness):
    cv2.line(img, pt1, pt2, color, thickness)
    cv2.line(img, pt1, pt2, tuple(c // 2 for c in color), thickness + 2)

def draw_smooth_circle(img, center, radius, color):
    cv2.circle(img, center, radius, color, -1)
    cv2.circle(img, center, radius // 2, (255, 255, 255), -1)

def draw_human_silhouette(img, landmarks, color):
    # Convert to numpy for easy processing
    pts = np.array(landmarks, np.int32)

    # Draw torso polygon
    torso_idx = [11, 12, 24, 23]  # Shoulders to hips
    torso_pts = pts[torso_idx]
    cv2.fillPoly(img, [torso_pts], color)

    # Draw head
    left_shoulder = np.array(landmarks[11])
    right_shoulder = np.array(landmarks[12])
    neck_center = ((left_shoulder + right_shoulder) / 2).astype(int)
    shoulder_dist = np.linalg.norm(left_shoulder - right_shoulder)
    head_radius = int(shoulder_dist * 0.5)
    cv2.circle(img, tuple(neck_center), head_radius, color, -1)

    # Draw legs and arms as thick polygons
    limb_pairs = [
        (11, 13), (13, 15),  # Left arm
        (12, 14), (14, 16),  # Right arm
        (23, 25), (25, 27),  # Left leg
        (24, 26), (26, 28)   # Right leg
    ]
    for i, j in limb_pairs:
        p1, p2 = pts[i], pts[j]
        limb_thickness = int(shoulder_dist * 0.25)
        cv2.line(img, tuple(p1), tuple(p2), color, limb_thickness)

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = pose.process(frame_rgb)

    current_time = time.time()
    wave_time = current_time - start_time

    gradient_color = get_gradient_color(wave_time)
    pulse_intensity = 0.8 + 0.2 * math.sin(wave_time * 6)
    neon_color = tuple(int(c * pulse_intensity) for c in gradient_color)

    # Background for clone
    clone_frame = np.zeros_like(frame, dtype=np.uint8)
    clone_frame[:] = (20, 20, 20)

    if results.pose_landmarks:
        height, width, _ = frame.shape
        clone_landmarks_2d = [
            (int((1 - lm.x) * width), int(lm.y * height))
            for lm in results.pose_landmarks.landmark
        ]

        glow_layer = np.zeros_like(frame, dtype=np.uint8)

        # Draw silhouette first (semi-transparent)
        silhouette_layer = np.zeros_like(frame, dtype=np.uint8)
        draw_human_silhouette(silhouette_layer, clone_landmarks_2d, (50, 50, 50))
        clone_frame = cv2.addWeighted(clone_frame, 1, silhouette_layer, 0.7, 0)

        # Draw skeleton connections with glow
        for i, j in POSE_CONNECTIONS:
            x1, y1 = clone_landmarks_2d[i]
            x2, y2 = clone_landmarks_2d[j]
            draw_smooth_line(glow_layer, (x1, y1), (x2, y2), neon_color, 6)

        # Draw joints with glow
        clone_joint_points = []
        for x, y in clone_landmarks_2d:
            if 0 <= x < width and 0 <= y < height:
                clone_joint_points.append((x, y))
                draw_smooth_circle(glow_layer, (x, y), 8, neon_color)

        # Trails for motion effect
        trail_points.append(clone_joint_points.copy())
        if len(trail_points) > max_trail_length:
            trail_points.pop(0)

        for t_idx, trail_frame in enumerate(trail_points[:-1]):
            trail_alpha = (t_idx / len(trail_points)) * 0.4
            trail_color = tuple(int(c * trail_alpha) for c in neon_color)
            for x, y in trail_frame:
                if 0 <= x < width and 0 <= y < height:
                    cv2.circle(glow_layer, (x, y), 3, trail_color, -1)

        # Blend glow on silhouette
        clone_frame = cv2.addWeighted(clone_frame, 1, glow_layer, 0.9, 0)

    else:
        scan_color = get_gradient_color(wave_time * 2)
        cv2.putText(clone_frame, "SCANNING...", (180, 240),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, scan_color, 2)

    # Combine original + clone
    combined = np.hstack((frame, clone_frame))

    # FPS counter
    if frame_count % 30 == 0:
        fps = int(1.0 / (time.time() - current_time + 0.001))
        cv2.putText(combined, f"FPS: {fps}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

    cv2.imshow("Live Feed (Left) | Virtual Human Clone (Right)", combined)
    frame_count += 1

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
