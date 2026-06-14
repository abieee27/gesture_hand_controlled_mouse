import cv2
import mediapipe as mp
import pyautogui
import numpy as np
import math
import time

screen_w, screen_h = pyautogui.size()

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.7)
mp_draw = mp.solutions.drawing_utils

cap = cv2.VideoCapture(0)
cap.set(3, 320)
cap.set(4, 240)

dragging = False

last_click_time = 0
last_right_click_time = 0
last_scroll_time = 0
last_screenshot_time = 0

# hold detection variables
click_start_time = 0
right_click_start_time = 0

pyautogui.PAUSE = 0
pyautogui.FAILSAFE = False

prev_x, prev_y = 0, 0
smoothening = 7


def fingers_up(lm):
    tips = [8, 12, 16, 20]
    fingers = []

    # thumb detection
    fingers.append(1 if lm.landmark[4].x < lm.landmark[3].x else 0)

    # other fingers
    for tip in tips:
        fingers.append(1 if lm.landmark[tip].y < lm.landmark[tip - 2].y else 0)

    return fingers


while True:
    success, frame = cap.read()
    if not success:
        break

    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb)

    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:

            mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

            lm = hand_landmarks.landmark

            x1, y1 = int(lm[8].x * w), int(lm[8].y * h)
            x2, y2 = int(lm[4].x * w), int(lm[4].y * h)
            x3, y3 = int(lm[12].x * w), int(lm[12].y * h)

            screen_x = np.interp(x1, [0, w], [0, screen_w])
            screen_y = np.interp(y1, [0, h], [0, screen_h])

            curr_x = prev_x + (screen_x - prev_x) / smoothening
            curr_y = prev_y + (screen_y - prev_y) / smoothening
            prev_x, prev_y = curr_x, curr_y

            fingers = fingers_up(hand_landmarks)

            # move mouse
            if fingers == [0, 1, 0, 0, 0]:
                pyautogui.moveTo(curr_x, curr_y)

            # left click (hold fix)
            distance = math.hypot(x2 - x1, y2 - y1)

            if distance < 20:
                if click_start_time == 0:
                    click_start_time = time.time()

                elif time.time() - click_start_time > 0.3:
                    if time.time() - last_click_time > 0.5:
                        pyautogui.click()
                        last_click_time = time.time()
                        click_start_time = 0
            else:
                click_start_time = 0

            # right click (hold fix)
            distance2 = math.hypot(x2 - x3, y2 - y3)

            if distance2 < 20:
                if right_click_start_time == 0:
                    right_click_start_time = time.time()

                elif time.time() - right_click_start_time > 0.3:
                    if time.time() - last_right_click_time > 0.5:
                        pyautogui.rightClick()
                        last_right_click_time = time.time()
                        right_click_start_time = 0
            else:
                right_click_start_time = 0

            # scroll
            if fingers == [0, 1, 1, 0, 0]:
                if time.time() - last_scroll_time > 0.1:
                    if y1 < h // 2:
                        pyautogui.scroll(20)
                    else:
                        pyautogui.scroll(-20)
                    last_scroll_time = time.time()

            # drag
            if fingers == [0, 0, 0, 0, 0]:
                if not dragging:
                    pyautogui.mouseDown()
                    dragging = True
            else:
                if dragging:
                    pyautogui.mouseUp()
                    dragging = False

            # screenshot
            if fingers == [1, 1, 1, 1, 1]:
                if time.time() - last_screenshot_time > 2:
                    pyautogui.screenshot("screenshot.png")
                    last_screenshot_time = time.time()

    cv2.imshow("Hand Mouse Advanced", frame)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()