import cv2


def draw_rect(image, pt1, pt2, color, thickness=2, dash_len=8):
    """
    cv2 has no native dashed rectangle -- step along each edge in dash_len segments.
    """

    x1, y1 = pt1
    x2, y2 = pt2
    edges = [((x1, y1), (x2, y1)), ((x2, y1), (x2, y2)),
            ((x2, y2), (x1, y2)), ((x1, y2), (x1, y1))]
    for (ex1, ey1), (ex2, ey2) in edges:
        length = max(abs(ex2 - ex1), abs(ey2 - ey1))
        steps = max(int(length // dash_len), 1)
        for i in range(0, steps, 2):
            sx = int(ex1 + (ex2 - ex1) * i / steps)
            sy = int(ey1 + (ey2 - ey1) * i / steps)
            fx = int(ex1 + (ex2 - ex1) * min(i + 1, steps) / steps)
            fy = int(ey1 + (ey2 - ey1) * min(i + 1, steps) / steps)
            cv2.line(image, (sx, sy), (fx, fy), color, thickness)
