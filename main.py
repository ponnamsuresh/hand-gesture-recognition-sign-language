
import cv2
import mediapipe as mp
import time

# Initialize MediaPipe
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=2,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

# Open webcam
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Error: Webcam not found!")
    exit()

def count_fingers(hand_landmarks, hand_label):
    fingers = []

    # Thumb
    if hand_label == "Right":
        fingers.append(
            1 if hand_landmarks.landmark[4].x <
            hand_landmarks.landmark[3].x else 0
        )
    else:
        fingers.append(
            1 if hand_landmarks.landmark[4].x >
            hand_landmarks.landmark[3].x else 0
        )

    # Four fingers
    tips = [8, 12, 16, 20]
    pips = [6, 10, 14, 18]

    for tip, pip in zip(tips, pips):
        if hand_landmarks.landmark[tip].y < \
                hand_landmarks.landmark[pip].y:
            fingers.append(1)
        else:
            fingers.append(0)

    return sum(fingers)


def recognize_gesture(count):
    gestures = {
        0: "FIST",
        1: "ONE",
        2: "TWO",
        3: "THREE",
        4: "FOUR",
        5: "OPEN PALM"
    }
    return gestures.get(count, "UNKNOWN")


previous_time = 0

print("Hand Gesture Recognition Started")
print("Press Q to exit")

while True:
    success, frame = cap.read()

    if not success:
        print("Unable to read webcam")
        break

    frame = cv2.flip(frame, 1)

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb)

    if results.multi_hand_landmarks:
        for hand_landmarks, handedness in zip(
            results.multi_hand_landmarks,
            results.multi_handedness
        ):

            hand_label = handedness.classification[0].label

            mp_drawing.draw_landmarks(
                frame,
                hand_landmarks,
                mp_hands.HAND_CONNECTIONS
            )

            finger_count = count_fingers(
                hand_landmarks,
                hand_label
            )

            gesture = recognize_gesture(finger_count)

            cv2.putText(
                frame,
                "Gesture: " + gesture,
                (20, 50),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 255, 0),
                2
            )

            cv2.putText(
                frame,
                "Fingers: " + str(finger_count),
                (20, 100),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (255, 0, 0),
                2
            )

    else:
        cv2.putText(
            frame,
            "No Hand Detected",
            (20, 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 0, 255),
            2
        )

    current_time = time.time()
    fps = 1 / (current_time - previous_time) \
        if previous_time else 0
    previous_time = current_time

    cv2.putText(
        frame,
        "FPS: " + str(int(fps)),
        (20, 450),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2
    )

    cv2.imshow(
        "Hand Gesture Recognition in Sign Language",
        frame
    )

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
hands.close()
cv2.destroyAllWindows()
