import cv2
import numpy as np

# Points in the CCTV image (pixel coordinates)
map_points = np.array([
    [2.073349952697754, 9.167150497436523],
    [3.6199870109558105, 5.903720855712891],
    [0.4814183712005615, 0.28316399455070496],
    [-3.247748613357544, 1.2296044826507568],
])

# Corresponding points in the map (map coordinates in meters)
image_points = np.array([
    [473, 144],
    [716, 162],
    [882, 320],
    [237, 452],
])

# Calculate homography matrix
H, status = cv2.findHomography(image_points, map_points)

print(H, "\n")
print(status)