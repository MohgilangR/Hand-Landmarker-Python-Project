import cv2
import mediapipe as mp

mp_drawing = mp.solutions.drawing_utils
mp_hands = mp.solutions.hands
mp_face_detection = mp.solutions.face_detection
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Error: ngga bisa buka kamera.")
    exit()
with mp_hands.Hands(
        model_complexity=0,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.7) as hands, \
     mp_face_detection.FaceDetection(
        model_selection=0, 
        min_detection_confidence=0.8) as face_detection:
    while cap.isOpened():
        success, image = cap.read()
        if not success:
            print("lewatin frame kamera yang kosong.")
            continue
        image = cv2.flip(image, 1)
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        image.flags.writeable = False
        results_hands = hands.process(image_rgb)
        results_faces = face_detection.process(image_rgb)
        image.flags.writeable = True
        if results_hands.multi_hand_landmarks:
            for hand_landmarks in results_hands.multi_hand_landmarks:
                mp_drawing.draw_landmarks(
                    image,
                    hand_landmarks,
                    mp_hands.HAND_CONNECTIONS,
                    mp_drawing.DrawingSpec(color=(0, 255, 0), thickness=2, circle_radius=4),
                    mp_drawing.DrawingSpec(color=(255, 0, 0), thickness=2, circle_radius=2)
                )
        if results_faces.detections:
            for detection in results_faces.detections:
                mp_drawing.draw_detection(image, detection)
        cv2.imshow('Deteksi Wajah dan Tangan oleh MediaPipe', image)
        if cv2.waitKey(5) & 0xFF == ord('q'):
            break
cap.release()
cv2.destroyAllWindows()