import cv2
import numpy as np

cam = cv2.VideoCapture('Lane_Detection_Test_Video_01.mp4')

while True:
    ret, frame = cam.read()
    
    if ret is False:
        break

   
    frame = cv2.resize(frame, (400, 250))

   
    gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    height, width = gray_frame.shape 

   
    pt_upper_right = (int(width * 0.55), int(height * 0.78))
    pt_upper_left = (int(width * 0.41), int(height * 0.78))
    pt_lower_left = (0, height)
    pt_lower_right = (width, height)

    trapezoid_points = np.array([pt_upper_right, pt_upper_left, pt_lower_left, pt_lower_right], dtype=np.int32)

    trapezoid_mask = np.zeros((height, width), dtype=np.uint8)

    cv2.fillConvexPoly(trapezoid_mask, trapezoid_points, 1)

    road_only = gray_frame * trapezoid_mask

    cv2.imshow('Original Resized', frame)
    cv2.imshow('Grayscale', gray_frame)
    cv2.imshow('Road Only', road_only)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cam.release()
cv2.destroyAllWindows()
