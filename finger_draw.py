import cv2
import mediapipe as mp
import numpy as np

# Initialize webcam
cap = cv2.VideoCapture(0)
cv2.namedWindow("Finger Drawing AI", cv2.WINDOW_NORMAL)
cv2.setWindowProperty(
    "Finger Drawing AI",
    cv2.WND_PROP_FULLSCREEN,
    cv2.WINDOW_FULLSCREEN
)

# Initialize MediaPipe Hands
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

# Drawing utilities
mp_draw = mp.solutions.drawing_utils

# Canvas for drawing
canvas = np.zeros((480, 640, 3), dtype=np.uint8)

# Previous finger position
prev_x, prev_y = 0, 0


while True:
    success, frame = cap.read()

    if not success:
        break

    # Flip image horizontally
    frame = cv2.flip(frame, 1)

    # Convert BGR to RGB
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # Process hand tracking
    result = hands.process(rgb_frame)

    if result.multi_hand_landmarks:

        for hand_landmarks in result.multi_hand_landmarks:

            # Draw hand landmarks
            mp_draw.draw_landmarks(
                frame,
                hand_landmarks,
                mp_hands.HAND_CONNECTIONS
            )

            # Get index fingertip
            index_finger = hand_landmarks.landmark[8]

            h, w, c = frame.shape

            x = int(index_finger.x * w)
            y = int(index_finger.y * h)

            # Draw fingertip circle
            cv2.circle(frame, (x, y), 10, (0, 255, 0), -1)

            # Draw lines
            if prev_x == 0 and prev_y == 0:
                prev_x, prev_y = x, y

            cv2.line(canvas, (prev_x, prev_y), (x, y), (255, 0, 255), 5)

            prev_x, prev_y = x, y

    else:
        prev_x, prev_y = 0, 0

    # Merge webcam and canvas
    combined = cv2.add(frame, canvas)

    # Show output
    cv2.imshow("Finger Drawing AI", combined)

    key = cv2.waitKey(1)

    # Press C to clear screen
    if key == ord('c'):
        canvas = np.zeros((480, 640, 3), dtype=np.uint8)

    # Press Q to quit
    elif key == ord('q'):
        break

# Release resources
cap.release()
cv2.destroyAllWindows()
