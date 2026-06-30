import cv2
import mediapipe as mp

# MediaPipe hand detection modülünü başlat
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
hands = mp_hands.Hands(
    max_num_hands=4,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

# Her parmağın ucu ve bir alt eklem noktasının landmark ID'leri
# Başparmak hariç: parmak ucu, alttaki eklemden daha yukarıdaysa (y küçükse) açık demektir
finger_tips_ids = [4, 8, 12, 16, 20]  # Başparmak, İşaret, Orta, Yüzük, Serçe

def count_fingers(hand_landmarks, handedness_label):
    fingers_open = []
    landmarks = hand_landmarks.landmark

    # Başparmak: x koordinatına göre kontrol edilir (el sağ/sol olduğuna göre yön değişir)
    if handedness_label == "Right":
        if landmarks[finger_tips_ids[0]].x < landmarks[finger_tips_ids[0] - 1].x:
            fingers_open.append(1)
        else:
            fingers_open.append(0)
    else:
        if landmarks[finger_tips_ids[0]].x > landmarks[finger_tips_ids[0] - 1].x:
            fingers_open.append(1)
        else:
            fingers_open.append(0)

    # Diğer 4 parmak: y koordinatına göre kontrol edilir (ucu eklemden yukarıdaysa açık)
    for tip_id in finger_tips_ids[1:]:
        if landmarks[tip_id].y < landmarks[tip_id - 2].y:
            fingers_open.append(1)
        else:
            fingers_open.append(0)

    return sum(fingers_open)


def main():
    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("Webcam açılamadı!")
        return

    while True:
        success, frame = cap.read()
        if not success:
            break

        # Görüntüyü ayna gibi çevir (daha doğal görünüm için)
        frame = cv2.flip(frame, 1)
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(rgb_frame)

        total_fingers = 0

        if results.multi_hand_landmarks and results.multi_handedness:
            for hand_landmarks, handedness in zip(
                results.multi_hand_landmarks, results.multi_handedness
            ):
                # El iskeletini ekrana çiz
                mp_drawing.draw_landmarks(
                    frame, hand_landmarks, mp_hands.HAND_CONNECTIONS
                )

                handedness_label = handedness.classification[0].label
                total_fingers += count_fingers(hand_landmarks, handedness_label)

        # Toplam parmak sayısını ekrana yaz
        cv2.putText(
            frame,
            f"Fingers: {total_fingers}",
            (20, 70),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.5,
            (0, 255, 0),
            3
        )

        cv2.imshow("Hand Tracking - i2i Academy", frame)

        # 'q' tusuna basinca cik
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
