import os
import cv2
import numpy as np

img_path = 'projects/whiteBoardSeg/data/微信截图_20221123105704.png'
name = os.path.splitext(img_path)[0].split('/')[-1]
img = cv2.imread(img_path)
h, w = img.shape[:2]
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
edges = cv2.Canny(gray, 50, 100)

#200 代表应该检测到的行的最小长度
lines = cv2.HoughLines(edges, 1, np.pi / 180, 100)
cv2.imwrite(f'projects/whiteBoardSeg/results/edges/{name}_edge.jpg', edges)
print(len(lines))

for i in range(len(lines)):
    for rho, theta in lines[i]:
        a = np.cos(theta)
        b = np.sin(theta)
        x0 = a * rho
        y0 = b * rho
        x1 = int(x0 + w * (-b))
        y1 = int(y0 + w * (a))
        x2 = int(x0 - w * (-b))
        y2 = int(y0 - w * (a))

        cv2.line(img, (x1, y1), (x2, y2), (0, 0, 255), 2)

cv2.imwrite(f'projects/whiteBoardSeg/results/edges/{name}_img.jpg', img)
