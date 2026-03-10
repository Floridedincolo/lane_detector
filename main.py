import cv2
import numpy as np

# Initializam punctele cu 0 inainte de bucla 
left_top = (0, 0)
left_bottom = (0, 0)
right_top = (0, 0)
right_bottom = (0, 0)

# 1. Deschidem fisierul video [cite: 52]
cam = cv2.VideoCapture('Lane_Detection_Test_Video_01.mp4') # [cite: 53]

while True:
    ret, frame = cam.read() # [cite: 53, 58]
    
    if ret is False: # [cite: 53]
        break

    # 2. Redimensionarea [cite: 70]
    frame = cv2.resize(frame, (400, 250)) # [cite: 78]

    # 3. Conversia in Grayscale [cite: 80]
    gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) # [cite: 87]
    height, width = gray_frame.shape # [cite: 79]

    # 4. Selectarea drumului (Trapezoid) [cite: 94]
    pt_upper_right = (int(width * 0.55), int(height * 0.78)) # [cite: 106, 109, 133]
    pt_upper_left = (int(width * 0.41), int(height * 0.78)) # [cite: 106, 109, 133]
    pt_lower_left = (0, height) # [cite: 106]
    pt_lower_right = (width, height) # [cite: 106]

    trapezoid_points = np.array([pt_upper_right, pt_upper_left, pt_lower_left, pt_lower_right], dtype=np.int32) # [cite: 120]
    trapezoid_mask = np.zeros((height, width), dtype=np.uint8) # [cite: 100, 124]
    cv2.fillConvexPoly(trapezoid_mask, trapezoid_points, 1) # [cite: 125, 127]
    
    road_only = gray_frame * trapezoid_mask # [cite: 130, 131]

    # 5. Top-Down View [cite: 135]
    screen_bounds = np.array([[width, 0], [0, 0], [0, height], [width, height]], dtype=np.float32) # [cite: 150]
    trapezoid_bounds = np.float32(trapezoid_points) # [cite: 154]
    
    magic_matrix = cv2.getPerspectiveTransform(trapezoid_bounds, screen_bounds) # [cite: 155]
    top_down = cv2.warpPerspective(road_only, magic_matrix, (width, height)) # [cite: 161]

    # 6. Blur [cite: 164]
    blurred = cv2.blur(top_down, ksize=(5, 5)) # [cite: 177]

    # 7. Edge detection (Sobel) [cite: 181, 183]
    sobel_v = np.float32([[-1, -2, -1], [0, 0, 0], [1, 2, 1]]) # [cite: 209, 210]
    sobel_h = np.transpose(sobel_v) # [cite: 214]

    cv_blurred = np.float32(blurred) # [cite: 220, 222]
    sobel_x = cv2.filter2D(cv_blurred, -1, sobel_h) # [cite: 219]
    sobel_y = cv2.filter2D(cv_blurred, -1, sobel_v) # [cite: 219]

    sobel_final = np.sqrt(sobel_x**2 + sobel_y**2) # [cite: 236, 243]
    sobel_final = cv2.convertScaleAbs(sobel_final) # [cite: 229, 244]

    # 8. Binarize the frame! [cite: 246, 247]
    threshold_value = int(255 / 2) # [cite: 250]
    ret_thresh, binarized_frame = cv2.threshold(sobel_final, threshold_value, 255, cv2.THRESH_BINARY) # [cite: 254]

    # 9. Get the coordinates of street markings [cite: 255]
    clean_binarized = binarized_frame.copy() # [cite: 263]
    col_5_percent = int(width * 0.05) # [cite: 265]
    clean_binarized[:, :col_5_percent] = 0 # [cite: 263]
    clean_binarized[:, -col_5_percent:] = 0 # [cite: 263]

    half_width = width // 2 # [cite: 291, 292]
    left_half = clean_binarized[:, :half_width] # [cite: 256]
    right_half = clean_binarized[:, half_width:] # [cite: 256]

    left_coords = np.argwhere(left_half == 255) # [cite: 275]
    right_coords = np.argwhere(right_half == 255) # [cite: 275]

    left_ys, left_xs = left_coords[:, 0], left_coords[:, 1] # [cite: 296, 300]
    right_ys, right_xs = right_coords[:, 0], right_coords[:, 1] # [cite: 297, 302]
    right_xs = right_xs + half_width # [cite: 292]

    # 10. Find the lines! (Regression) [cite: 303, 306]
    lines_frame = binarized_frame.copy() 

    if len(left_xs) > 0 and len(left_ys) > 0:
        left_b, left_a = np.polynomial.polynomial.polyfit(left_xs, left_ys, deg=1) # [cite: 318, 319]
        left_top_x = (0 - left_b) / left_a 
        left_bottom_x = (height - left_b) / left_a 
        if -10**8 <= left_top_x <= 10**8 and -10**8 <= left_bottom_x <= 10**8: # [cite: 341]
            left_top = (int(left_top_x), 0) # [cite: 337]
            left_bottom = (int(left_bottom_x), height)

    if len(right_xs) > 0 and len(right_ys) > 0:
        right_b, right_a = np.polynomial.polynomial.polyfit(right_xs, right_ys, deg=1) # [cite: 318, 319]
        right_top_x = (0 - right_b) / right_a 
        right_bottom_x = (height - right_b) / right_a 
        if -10**8 <= right_top_x <= 10**8 and -10**8 <= right_bottom_x <= 10**8: # [cite: 341]
            right_top = (int(right_top_x), 0) # [cite: 337]
            right_bottom = (int(right_bottom_x), height)

    # 11. Create a final visualization! [cite: 358]
    final_frame = frame.copy() # [cite: 380]
    
    # Desenam liniile DOAR daca am gasit coordonate valide (scapam de glitch-ul de la inceput)
    if left_top != (0, 0) and right_top != (0, 0):
        # pt fereastra Lines [cite: 362]
        cv2.line(lines_frame, left_top, left_bottom, (200, 0, 0), 5) # [cite: 345, 349, 351]
        cv2.line(lines_frame, right_top, right_bottom, (100, 0, 0), 5) # [cite: 345, 350, 351]
        
        # pt fereastra Final [cite: 364]
        left_line_frame = np.zeros((height, width), dtype=np.uint8) # [cite: 367]
        right_line_frame = np.zeros((height, width), dtype=np.uint8) # [cite: 377]

        cv2.line(left_line_frame, left_top, left_bottom, (255, 0, 0), 3) # [cite: 368, 369]
        cv2.line(right_line_frame, right_top, right_bottom, (255, 0, 0), 3) # [cite: 377]

        magic_matrix_inverse = cv2.getPerspectiveTransform(screen_bounds, trapezoid_bounds) # [cite: 370, 371]
        left_line_warped = cv2.warpPerspective(left_line_frame, magic_matrix_inverse, (width, height)) # [cite: 373]
        right_line_warped = cv2.warpPerspective(right_line_frame, magic_matrix_inverse, (width, height)) # [cite: 377]

        left_final_coords = np.argwhere(left_line_warped == 255) # [cite: 375]
        right_final_coords = np.argwhere(right_line_warped == 255) # [cite: 377]

        left_final_ys, left_final_xs = left_final_coords[:, 0], left_final_coords[:, 1] # [cite: 375]
        right_final_ys, right_final_xs = right_final_coords[:, 0], right_final_coords[:, 1] # [cite: 377]

        final_frame[left_final_ys, left_final_xs] = (50, 50, 250) # [cite: 381]
        final_frame[right_final_ys, right_final_xs] = (50, 250, 50) # [cite: 381]

    # Linia de separare pe centru (o afisam oricum) [cite: 353]
    cv2.line(lines_frame, (width // 2, 0), (width // 2, height), (255, 0, 0), 1) # [cite: 354, 356]

    # Afisam doar ferestrele finale, restul le poti adauga daca vrei pt debug
    cv2.imshow('Lines', lines_frame) # [cite: 357]
    cv2.imshow('Final', final_frame) # [cite: 383]

    if cv2.waitKey(1) & 0xFF == ord('q'):        break

cam.release() # [cite: 53]
cv2.destroyAllWindows() # [cite: 53]