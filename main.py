
import cv2
import mediapipe as mp
import urllib.request
import os
import time

# Download MediaPipe hand model
MODEL_PATH = "hand_landmarker.task"

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/1/"
    "hand_landmarker.task"
)

if not os.path.exists(MODEL_PATH):
    print("Downloading hand detection model...")
    urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)

# MediaPipe setup
BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
RunningMode = mp.tasks.vision.RunningMode

options = HandLandmarkerOptions(
    base_options=BaseOptions(
        model_asset_path=MODEL_PATH
    ),
    running_mode=RunningMode.VIDEO,
    num_hands=2,
    min_hand_detection_confidence=0.5,
    min_hand_presence_confidence=0.5,
    min_tracking_confidence=0.5
)

# Gesture recognition function
def recognize_gesture(hand, handedness):

    fingers = []

    # Thumb detection
    hand_label = handedness[0].category_name

    if hand_label == "Right":
        fingers.append(1 if hand[4].x < hand[3].x else 0)
    else:
        fingers.append(1 if hand[4].x > hand[3].x else 0)

    # Four finger detection
    for tip in [8, 12, 16, 20]:
        if hand[tip].y < hand[tip - 2].y:
            fingers.append(1)
        else:
            fingers.append(0)

    count = sum(fingers)

    gestures = {
        0: "FIST",
        1: "ONE",
        2: "TWO",
        3: "THREE",
        4: "FOUR",
        5: "OPEN PALM"
    }

    return count, gestures[count]


# Start webcam
camera = cv2.VideoCapture(0)

if not camera.isOpened():
    print("Camera not available!")
    exit()

print("Hand Gesture Recognition Started!")
print("Press Q to quit.")

with HandLandmarker.create_from_options(options) as landmarker:

    while True:

        success, frame = camera.read()

        if not success:
            print("Unable to read camera!")
            break

        # Mirror webcam image
        frame = cv2.flip(frame, 1)

        rgb_frame = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )

        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb_frame
        )

        timestamp = int(time.monotonic() * 1000)

        result = landmarker.detect_for_video(
            mp_image,
            timestamp
        )

        if result.hand_landmarks:

            for index, hand in enumerate(result.hand_landmarks):

                handedness = result.handedness[index]

                count, gesture = recognize_gesture(
                    hand,
                    handedness
                )

                height, width, _ = frame.shape

                # Draw hand landmarks
                for point in hand:

                    x = int(point.x * width)
                    y = int(point.y * height)

                    cv2.circle(
                        frame,
                        (x, y),
                        5,
                        (0, 255, 0),
                        -1
                    )

                # Display gesture
                cv2.putText(
                    frame,
                    f"{gesture} - {count}",
                    (20, 50 + index * 45),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (0, 0, 255),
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

        cv2.imshow(
            "Hand Gesture Recognition",
            frame
        )

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

camera.release()
cv2.destroyAllWindows()
