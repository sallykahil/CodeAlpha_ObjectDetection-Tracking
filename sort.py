import numpy as np
from filterpy.kalman import KalmanFilter

def iou(bb_test, bb_gt):
    xx1 = np.maximum(bb_test[0], bb_gt[0])
    yy1 = np.maximum(bb_test[1], bb_gt[1])
    xx2 = np.minimum(bb_test[2], bb_gt[2])
    yy2 = np.minimum(bb_test[3], bb_gt[3])
    w = np.maximum(0., xx2 - xx1)
    h = np.maximum(0., yy2 - yy1)
    wh = w * h
    return wh / ((bb_test[2]-bb_test[0])*(bb_test[3]-bb_test[1]) +
                 (bb_gt[2]-bb_gt[0])*(bb_gt[3]-bb_gt[1]) - wh)

class KalmanBoxTracker:
    count = 0

    def __init__(self, bbox):
        self.kf = KalmanFilter(dim_x=7, dim_z=4)
        self.kf.x[:4] = np.array(bbox[:4]).reshape((4,1))
        self.id = KalmanBoxTracker.count
        KalmanBoxTracker.count += 1
        self.time_since_update = 0

    def update(self, bbox):
        self.kf.x[:4] = np.array(bbox[:4]).reshape((4,1))
        self.time_since_update = 0

    def predict(self):
        self.kf.predict()
        self.time_since_update += 1
        return self.kf.x

    def get_state(self):
        return self.kf.x[:4].reshape((4,))

class Sort:
    def __init__(self, max_age=10, min_hits=1, iou_threshold=0.3):
        self.trackers = []
        self.frame_count = 0

    def update(self, dets=np.empty((0, 5))):
        self.frame_count += 1

        results = []

        for trk in self.trackers:
            trk.predict()

        if len(dets) > 0:
            for det in dets:
                matched = False
                for trk in self.trackers:
                    if iou(det, trk.get_state()) > 0.3:
                        trk.update(det)
                        matched = True
                        break
                if not matched:
                    self.trackers.append(KalmanBoxTracker(det))

        for trk in self.trackers:
            bbox = trk.get_state()
            results.append([bbox[0], bbox[1], bbox[2], bbox[3], trk.id])

        return np.array(results)