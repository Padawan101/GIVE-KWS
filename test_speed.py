import time
import torch
import numpy as np
import face_alignment

fa = face_alignment.FaceAlignment(face_alignment.LandmarksType.TWO_D, face_detector='sfd')

# dummy 100 frames
frames = np.random.randint(0, 255, (100, 224, 224, 3), dtype=np.uint8)
frames_t = torch.from_numpy(frames).permute(0, 3, 1, 2)

t0 = time.time()
preds = fa.get_landmarks_from_batch(frames_t)
t1 = time.time()
print(f"Batch 100 frames: {t1-t0:.2f}s")

frames_sub = frames_t[::4]
t0 = time.time()
preds_sub = fa.get_landmarks_from_batch(frames_sub)
t1 = time.time()
print(f"Batch 25 frames (every 4th): {t1-t0:.2f}s")
