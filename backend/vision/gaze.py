def estimate_head_direction(landmarks, w, h):
    nose = landmarks[1]
    left_eye = landmarks[33]
    right_eye = landmarks[263]
    chin = landmarks[152]
    forehead = landmarks[10]

    nx, ny = int(nose.x * w), int(nose.y * h)
    lx, ly = int(left_eye.x * w), int(left_eye.y * h)
    rx, ry = int(right_eye.x * w), int(right_eye.y * h)
    cx, cy = int(chin.x * w), int(chin.y * h)
    fx, fy = int(forehead.x * w), int(forehead.y * h)

    eye_center_x = (lx + rx) // 2
    eye_center_y = (ly + ry) // 2

    dx = nx - eye_center_x
    dy = ny - eye_center_y

    face_width = abs(rx - lx)
    face_height = abs(cy - fy)

    dx_norm = dx / max(face_width, 1)
    dy_norm = dy / max(face_height, 1)

    if dx_norm > 0.12:
        return "LEFT"
    elif dx_norm < -0.12:
        return "RIGHT"
    elif dy_norm > 0.10:
        return "DOWN"
    else:
        return "FORWARD"