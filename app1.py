import cv2
import numpy as np
from ultralytics import YOLO
from deep_sort_realtime.deepsort_tracker import DeepSort

model = YOLO("yolov8n.pt")
#tracker = DeepSort(max_age=20)
# change max age to 10 to reduce the time a track is kept without updates
#tracker = DeepSort(max_age=10)
# for stronger tracking, increase n_init to 3 (number of consecutive detections before confirming a track)
tracker = DeepSort(max_age=30, n_init=3)
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    results = model(frame)

    detections = []

    for r in results:
        for box in r.boxes:
            x1, y1, x2, y2 = box.xyxy[0]
            conf = float(box.conf[0])
            cls = int(box.cls[0])

            if conf > 0.5:
                detections.append((
                    [x1.item(), y1.item(), x2.item(), y2.item()],
                    conf,
                    cls
                ))

    # Deep SORT tracking
    tracks = tracker.update_tracks(detections, frame=frame)

    for track in tracks:
        if not track.is_confirmed():
            continue

        track_id = track.track_id
        l, t, r, b = map(int, track.to_ltrb())
        label = model.names[track.det_class] if track.det_class is not None else "object"

         # Draw box
        cv2.rectangle(frame, (l, t), (r, b), (0,255,0), 2)
        # cv2.putText(frame, f"ID: {track_id}",
        #             (l, t - 10),
        #             cv2.FONT_HERSHEY_SIMPLEX,
        #             0.6, (0,255,0), 2)
        cv2.putText(frame, f"{label} ID:{track_id}",
                (l, t - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6, (0,255,0), 2)

    cv2.imshow("Deep SORT Tracking", frame)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()