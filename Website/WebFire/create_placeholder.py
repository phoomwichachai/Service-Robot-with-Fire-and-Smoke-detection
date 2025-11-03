import cv2
import numpy as np
import os

save_path = os.path.join('static', 'images', 'placeholder.png')

# สร้างภาพสีเทา ขนาด 640x480
blank = np.full((480, 640, 3), 200, dtype=np.uint8)
os.makedirs(os.path.dirname(save_path), exist_ok=True)
cv2.imwrite(save_path, blank)

print(f"✅ Created placeholder at {save_path}")
