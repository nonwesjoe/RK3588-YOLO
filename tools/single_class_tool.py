import os
import cv2
import numpy as np
import torch
import time
from .coco_utils import COCO_test_helper
import argparse
from ultralytics.trackers import BYTETracker
from ultralytics.utils import YAML

NMS_THRESH=0.5
OBJ_THRESH = 0.6
IMG_SIZE = (640, 640) 
CLASSES = ('head',)

# --- 修正的MockResults类，与官方Results类兼容 ---
class MockResults:
    """修正的MockResults类，确保与官方BYTETracker兼容"""
    def __init__(self, boxes, scores, classes, orig_shape):
        # 使用像素坐标而非归一化坐标
        self.xyxy = boxes
        self.xywh = MockResults.convert_to_xywh(boxes)
        
        # 官方BYTETracker期望[x, y, w, h]格式
        # init_track方法会自己添加idx，所以我们只需要提供4个值的xywh
        if boxes is not None and len(boxes) > 0:
            self.xywh = self.xywh  # 已经是4个值的xywh格式
        else:
            self.xywh = np.array([]).reshape(0, 4)
            
        # 同时提供xywhr属性，作为xywh的别名
        self.xywhr = self.xywh
        self.conf = np.array(scores, dtype=np.float32)
        self.cls = np.array(classes, dtype=np.float32)
        self.orig_shape = orig_shape
        self.feats = np.zeros((len(boxes), 256), dtype=np.float32) if len(boxes) > 0 else np.array([])

    @staticmethod
    def convert_to_xywh(boxes):
        if boxes is None or len(boxes) == 0:
            return np.array([], dtype=np.float32).reshape(0, 4)
        xywh_boxes = np.zeros((len(boxes), 4), dtype=np.float32)
        xywh_boxes[:, 0] = (boxes[:, 0] + boxes[:, 2]) / 2  # center_x
        xywh_boxes[:, 1] = (boxes[:, 1] + boxes[:, 3]) / 2  # center_y
        xywh_boxes[:, 2] = boxes[:, 2] - boxes[:, 0]        # width
        xywh_boxes[:, 3] = boxes[:, 3] - boxes[:, 1]        # height
        return xywh_boxes

    def __getitem__(self, indices):
        if isinstance(indices, (int, slice, np.ndarray)):
            sliced_boxes = self.xyxy[indices] if len(self.xyxy) > 0 else np.array([]).reshape(0, 4)
            sliced_scores = self.conf[indices] if len(self.conf) > 0 else np.array([])
            sliced_classes = self.cls[indices] if len(self.cls) > 0 else np.array([])
            return MockResults(sliced_boxes, sliced_scores, sliced_classes, self.orig_shape)
        return self
        
    def __len__(self):
        return len(self.conf)

# --- 拌线统计类 ---
class TripwireStats:
    def __init__(self, frame_height, position=0.5, margin_ratio=0.15, show=True):
        self.frame_height = frame_height
        self.position = position
        self.show = show
        self.in_count = 0
        self.out_count = 0
        self.track_status = {}
        
        self.center_y_ref = int(frame_height * position)
        margin_pixels = max(int(frame_height * margin_ratio / 2), 20)
        self.line_A_y = self.center_y_ref - margin_pixels
        self.line_B_y = self.center_y_ref + margin_pixels
        
        if self.line_A_y >= self.line_B_y:
            self.line_A_y = self.line_B_y - 1
        print(f"✅ [计数配置] Line A(上): {self.line_A_y}, Line B(下): {self.line_B_y}")

    def update_track(self, track_id, center_y):
        if track_id not in self.track_status:
            self.track_status[track_id] = 'A' if center_y <= self.line_A_y else 'B' if center_y >= self.line_B_y else 'BUF'
            return

        current = self.track_status[track_id]
        if current == 'A' and center_y >= self.line_B_y:
            self.in_count += 1
            self.track_status[track_id] = 'B'
        elif current == 'B' and center_y <= self.line_A_y:
            self.out_count += 1
            self.track_status[track_id] = 'A'
        elif current == 'BUF':
            self.track_status[track_id] = 'A' if center_y <= self.line_A_y else 'B' if center_y >= self.line_B_y else 'BUF'

    def cleanup_old_tracks(self, active_ids):
        for tid in list(self.track_status.keys()):
            if tid not in active_ids:
                del self.track_status[tid]

    def draw_tripwire_and_stats(self, frame):
        if not self.show:
            return
        cv2.line(frame, (0, self.line_A_y), (frame.shape[1], self.line_A_y), (255,0,0), 2)
        cv2.line(frame, (0, self.line_B_y), (frame.shape[1], self.line_B_y), (0,255,0), 2)
        stats = np.zeros((180,400,3), np.uint8)
        cv2.putText(stats, f"A->B: {self.in_count}", (20,50), cv2.FONT_HERSHEY_SIMPLEX,1.2,(0,255,0),2)
        cv2.putText(stats, f"B->A: {self.out_count}", (20,100), cv2.FONT_HERSHEY_SIMPLEX,1.2,(255,0,0),2)
        cv2.putText(stats, f"TOTAL: {self.in_count+self.out_count}", (20,150), cv2.FONT_HERSHEY_SIMPLEX,1.2,(255,255,255),2)
        frame[10:190,10:410] = stats


# ---------- post-process 相关函数（来自你现有代码） ----------
def filter_boxes(boxes, box_confidences, box_class_probs):
    box_confidences = box_confidences.reshape(-1)
    class_max_score = np.max(box_class_probs, axis=-1)
    classes = np.argmax(box_class_probs, axis=-1)
    _class_pos = np.where(class_max_score * box_confidences >= OBJ_THRESH)
    scores = (class_max_score * box_confidences)[_class_pos]
    boxes = boxes[_class_pos]
    classes = classes[_class_pos]
    return boxes, classes, scores


def nms_boxes(boxes, scores):
    x1 = boxes[:, 0]
    y1 = boxes[:, 1]
    x2 = boxes[:, 2]
    y2 = boxes[:, 3]
    areas = (x2 - x1) * (y2 - y1)
    order = scores.argsort()[::-1]
    keep = []
    while order.size > 0:
        i = order[0]
        keep.append(i)
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        w = np.maximum(0.0, xx2 - xx1)
        h = np.maximum(0.0, yy2 - yy1)
        inter = w * h
        ovr = inter / (areas[i] + areas[order[1:]] - inter)
        inds = np.where(ovr <= NMS_THRESH)[0]
        order = order[inds + 1]
    return np.array(keep)


def dfl(position):
    n, c, h, w = position.shape
    p_num, mc = 4, c // 4
    
    y = position.reshape(n, p_num, mc, h, w)
    y_max = np.max(y, axis=2, keepdims=True)
    y_shifted = y - y_max + 2.0
    y_activated = np.maximum(0, y_shifted)
    y_sum = np.sum(y_activated, axis=2, keepdims=True)
    y_sum = np.maximum(y_sum, 1e-6)
    weights = y_activated / y_sum
    
    acc_metrix = np.arange(mc, dtype=np.float32).reshape(1, 1, mc, 1, 1)
    return np.sum(weights * acc_metrix, axis=2)


def box_process(position):
    grid_h, grid_w = position.shape[2:4]
    col, row = np.meshgrid(np.arange(0, grid_w), np.arange(0, grid_h))
    col = col.reshape(1, 1, grid_h, grid_w)
    row = row.reshape(1, 1, grid_h, grid_w)
    grid = np.concatenate((col, row), axis=1)
    stride = np.array([IMG_SIZE[1]//grid_h, IMG_SIZE[0]//grid_w]).reshape(1,2,1,1)

    position = dfl(position)

    box_xy  = grid +0.5 - position[:,0:2,:,:]
    box_xy2 = grid +0.5 + position[:,2:4,:,:]
    xyxy = np.concatenate((box_xy*stride, box_xy2*stride), axis=1)
    return xyxy

def sp_flatten(_in):
    ch = _in.shape[1]
    _in = _in.transpose(0,2,3,1)
    return _in.reshape(-1, ch)

def post_process(input_data):
    boxes, scores = [], []
    defualt_branch = 3
    pair_per_branch = len(input_data) // defualt_branch

    for i in range(defualt_branch):
        # --- box 解码 ---
        b = box_process(input_data[pair_per_branch*i])
        b = sp_flatten(b)

        # --- conf 只有一类 ---
        conf = sp_flatten(input_data[pair_per_branch*i+1])  # shape (N,1)
        conf = conf.reshape(-1)
        # --- 筛选 ---
        mask = conf >= OBJ_THRESH
        boxes.append(b[mask])
        scores.append(conf[mask])

    if not boxes:
        return None, None, None

    boxes = np.concatenate(boxes)
    scores = np.concatenate(scores)
    classes = np.zeros_like(scores, dtype=np.int32)  # 单类：全是 0
    # --- NMS ---
    keep = nms_boxes(boxes, scores)

    if len(keep) == 0:
        return None, None, None
    
    return boxes[keep], classes[keep], scores[keep]


def draw(image, boxes, scores, classes):
    for box, score, cl in zip(boxes, scores, classes):
        top, left, right, bottom = [int(_b) for _b in box]
        cv2.rectangle(image, (top, left), (right, bottom), (0, 255, 0), 2)
        cv2.putText(image, f'{CLASSES[cl]} {score:.2f}', (top, left - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

def setup_model(model_path,npu='auto'):
    from tools.rknn_executor import RKNN_model_container
    return RKNN_model_container(model_path,target='rk3588',core_mask=npu)



class YOLORK:
    def __init__(self, model_path, track_yaml='/home/orangepi/yolo/post/bytetrack.yaml', trip_pos=0.4, margin=0.05,npu='auto'):
        self.model= setup_model(model_path,npu)
        self.co = COCO_test_helper(enable_letter_box=True)
        self.track_cfg = YAML.load(track_yaml)
        self.trip_pos = trip_pos
        self.margin = margin

    @staticmethod
    def bgr2rgb(img):
        return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    def preprocess(self, frame):
        img = self.co.letter_box(frame, (640, 640), (0, 0, 0))
        return self.bgr2rgb(img)

    def image(self, img_path):
        frame = cv2.imread(img_path)
        img = self.preprocess(frame)
        boxes, classes, scores = post_process(self.model.run([img]))

        if boxes is not None:
            draw(frame, self.co.get_real_box(boxes), scores, classes)

        cv2.imwrite(img_path.replace(".", "_out."), frame)
        print("✅ Saved.")

    def video(self, path):
        cap = cv2.VideoCapture(path)
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            img = self.preprocess(frame)
            boxes, classes, scores = post_process(self.model.run([img]))

            if boxes is not None:
                draw(frame, self.co.get_real_box(boxes), scores, classes)

            cv2.imshow("YOLO", frame)
            if cv2.waitKey(1) == 27:
                break

        cap.release()
        cv2.destroyAllWindows()
        self.model.release()

    def count(self, video_path, save_path=None):
        start_time=time.time()
        cap = cv2.VideoCapture(video_path)
        fps = cap.get(cv2.CAP_PROP_FPS)
        w, h = int(cap.get(3)), int(cap.get(4))

        frame_idx = 0
        t_dec=t_pre = t_infer = t_post = t_track = t_draw = 0

        # Tracker init
        args = argparse.Namespace()
        for k, v in self.track_cfg.items():
            setattr(args, k, v)
        tracker = BYTETracker(args, frame_rate=int(fps))
        preprocess=self.preprocess
        model_run=self.model.run
        co=self.co
        # Tripwire
        trip = TripwireStats(frame_height=h, position=self.trip_pos, margin_ratio=self.margin)

        # Optional video save
        writer = None
        if save_path:
            writer = cv2.VideoWriter(save_path,
                                    cv2.VideoWriter_fourcc(*'mp4v'),
                                    fps, (w, h))
            print(f"📹 Save to {save_path}")

        while True:
            ts=time.time()
            ret, frame = cap.read()
            frame_idx += 1
            if not ret: break
            t0=time.time()
            img = preprocess(frame)
            t1=time.time()
            out = model_run([img])
            t2=time.time()
            boxes, classes, scores = post_process(out)
            t3=time.time()
            # ---- Tracking ----
            if boxes is not None and len(boxes) > 0:
                real = co.get_real_box(boxes)
                det = MockResults(real, scores, classes, (h, w))
            else:
                det = MockResults(np.zeros((0, 4)), [], [], (h, w))
            tracks = tracker.update(det, frame)
            t4=time.time()
            # ---- Draw + Count ----
            active_ids = []
            for t in tracks:
                x1, y1, x2, y2, tid = map(int, t[:5])
                cy = (y1 + y2) // 2
                trip.update_track(tid, cy)
                active_ids.append(tid)
                cv2.rectangle(frame, (x1,y1), (x2,y2), (0,255,0), 2)
                cv2.putText(frame, f"ID:{tid}", (x1, y1-5), 0, 0.6, (255,255,0), 2)
            trip.draw_tripwire_and_stats(frame)
            t5=time.time()

            if writer: writer.write(frame)
            cv2.imshow("COUNT", frame)
            if cv2.waitKey(1)==27: break

            if frame_idx % 100 == 0:
                t_dec += (t0-ts) * 1000
                t_pre   += (t1 - t0) * 1000
                t_infer += (t2 - t1) * 1000
                t_post  += (t3 - t2) * 1000
                t_track += (t4 - t3) * 1000
                t_draw  += (t5 - t4) * 1000

                print(f"\n📊 Frame {frame_idx}")
                print(f"  Decode: {t_dec:.2f} ms")
                print(f"  Preprocess: {t_pre:.2f} ms")
                print(f"  Inference: {t_infer:.2f} ms")
                print(f"  Postprocess: {t_post:.2f} ms")
                print(f"  Tracking: {t_track:.2f} ms")
                print(f"  Draw/Count: {t_draw:.2f} ms")

                # 清零
                t_dec=t_pre = t_infer = t_post = t_track = t_draw = 0

        end_time=time.time()
        elapsed = end_time - start_time
        print(f"运行时间: {elapsed:.2f} 秒")        
        print(f"✅ IN={trip.in_count}, OUT={trip.out_count}, TOTAL={trip.in_count+trip.out_count}")
        cap.release()
        if writer: writer.release()
        cv2.destroyAllWindows()


