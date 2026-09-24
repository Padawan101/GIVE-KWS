import torch
import numpy as np
import face_alignment

fa = face_alignment.FaceAlignment(face_alignment.LandmarksType.TWO_D, face_detector='sfd')
dummy_frames = torch.randint(0, 255, (2, 3, 224, 224), dtype=torch.uint8)
preds = fa.get_landmarks_from_batch(dummy_frames)
print("Type of preds:", type(preds))
if isinstance(preds, list):
    print("Len of preds:", len(preds))
    if len(preds) > 0:
        print("Type of preds[0]:", type(preds[0]))
        print("preds[0]:", preds[0])
