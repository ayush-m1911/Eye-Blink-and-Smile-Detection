import cv2
import mediapipe as mp
import math

def euclidean(p1, p2):
    return math.dist(p1, p2)

def eye_aspect_ratio(eye):
    v1 = euclidean(eye[1], eye[5])
    v2 = euclidean(eye[2], eye[4])
    h = euclidean(eye[0], eye[3])
    return (v1 + v2) / (2.0 * h)

def mouth_aspect_ratio(mouth):
    width = euclidean(mouth[0], mouth[1])
    height = euclidean(mouth[2], mouth[3])
    return height / width

LEFT_EYE = [33, 160, 158, 133, 153, 144]
RIGHT_EYE = [362, 385, 387, 263, 373, 380]
MOUTH = [61, 291, 13, 14]

EAR_THRESHOLD = 0.25
BLINK_FRAMES = 2
MAR_THRESHOLD = 0.35

blink_count = 0
frame_counter = 0

cap = cv2.VideoCapture(0)

mp_face = mp.solutions.face_mesh
face_mesh = mp_face.FaceMesh(
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = face_mesh.process(rgb)

    smile_text = "Not Smiling"

    if result.multi_face_landmarks:
        landmarks = result.multi_face_landmarks[0].landmark

        left_eye = [(int(landmarks[i].x * w), int(landmarks[i].y * h)) for i in LEFT_EYE]
        right_eye = [(int(landmarks[i].x * w), int(landmarks[i].y * h)) for i in RIGHT_EYE]
        mouth = [(int(landmarks[i].x * w), int(landmarks[i].y * h)) for i in MOUTH]

        left_ear = eye_aspect_ratio(left_eye)
        right_ear = eye_aspect_ratio(right_eye)
        ear = (left_ear + right_ear) / 2

        mar = mouth_aspect_ratio(mouth)

        for point in left_eye + right_eye:
            cv2.circle(frame, point, 2, (0, 255, 0), -1)

        for point in mouth:
            cv2.circle(frame, point, 2, (255, 0, 0), -1)

        if ear < EAR_THRESHOLD:
            frame_counter += 1
        else:
            if frame_counter >= BLINK_FRAMES:
                blink_count += 1
            frame_counter = 0

        if mar > MAR_THRESHOLD:
            smile_text = "Smiling :-) "

        cv2.putText(frame, f"Blinks: {blink_count}", (30, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

        cv2.putText(frame, f"Smile: {smile_text}", (30, 80),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)

        cv2.putText(frame, f"EAR: {ear:.2f}", (30, 120),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)

        cv2.putText(frame, f"MAR: {mar:.2f}", (30, 150),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)

    cv2.imshow("Blink + Smile Detection", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
