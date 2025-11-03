import cv2
import numpy as np


cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

point = None

def click(event,x,y,flags,param):
    global mouseX, mouseY, point
    if event == cv2.EVENT_LBUTTONDBLCLK:
        point = [x,y]
        print(point)

while True:
    _, frame = cap.read()

    # print(frame.shape)

    if point is not None:
        cv2.circle(frame, point, 7, (0,0,255), -1)

    cv2.imshow("image", frame)
    cv2.setMouseCallback("image",click)
    
    
    key = cv2.waitKey(1) & 0xFF
    if key == ord('n'):
        coord = []
    if key == ord('q'):
        break

cap.release()
