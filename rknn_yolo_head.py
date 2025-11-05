from tools.coco_utils import COCO_test_helper
import cv2
import numpy as np
import tools.single_class_tool as tool
from tools.single_class_tool import *
import time
import os
import argparse
from ultralytics.trackers import BYTETracker
from ultralytics.utils import YAML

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

def main(
MODEL_PATH = "/home/orangepi/yolo/post/1010-v8n_fp16.rknn",
VIDEO_PATH = "/home/orangepi/yolo/post/10.mp4",
SAVE_VIDEO = True,
OUTPUT_PATH = "/home/orangepi/yolo/post/10-o-fp.mp4",TRIPWIRE_POSITION = 0.4,MARGIN_RATIO = 0.05,SHOW_TRIPWIRE = True,fps=25):
    model, platform = setup_model(MODEL_PATH)
    co_helper = COCO_test_helper(enable_letter_box=True)
    cap = cv2.VideoCapture(VIDEO_PATH)

    writer = None
    if SAVE_VIDEO:
        fps = cap.get(cv2.CAP_PROP_FPS)
        w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        writer = cv2.VideoWriter(OUTPUT_PATH, cv2.VideoWriter_fourcc(*'mp4v'), fps, (w, h))
        print(f"📹 输出视频: {w}x{h} @ {fps} FPS")

    # 3. 初始化跟踪器（使用track.yaml配置文件）
    track_cfg = YAML.load('/home/orangepi/yolo/post/bytetrack.yaml')
    track_args = argparse.Namespace()
    for k, v in track_cfg.items():
        setattr(track_args, k, v)
    tracker = BYTETracker(track_args, frame_rate=int(fps))
    # 4. 初始化计数类
    tripwire_stats = TripwireStats(frame_height=h, position=TRIPWIRE_POSITION, margin_ratio=MARGIN_RATIO)

    # 5. 帧处理循环
    total_frames, total_time, frame_count = 0, 0.0, 0
    while cap.isOpened():

        ret, frame = cap.read()
        if not ret:
            break
        start = time.time()
        total_frames += 1
        frame_count += 1

        # ---------------------- 原始检测流程 ----------------------
        t1 = time.time()
        img = co_helper.letter_box(frame.copy(), new_shape=(IMG_SIZE[1], IMG_SIZE[0]), pad_color=(0,0,0))
        preprocess_time = (time.time()-t1)*1000

        t2 = time.time()
        outputs = model.run([img])
        inference_time = (time.time()-t2)*1000

        t3 = time.time()
        boxes, classes, scores = post_process(outputs)
        postprocess_time = (time.time()-t3)*1000

        # ---------------------- 跟踪与计数 ----------------------
        t4 = time.time()
        active_ids = []
        
        # 步骤1：处理检测结果和跟踪预测
        # 重要：即使检测为空也要调用跟踪器，让跟踪器进行轨迹预测
        
        # 检查检测结果是否为空
        if boxes is not None and len(boxes) > 0:
            # 有检测结果：进行坐标转换
            real_boxes = co_helper.get_real_box(boxes)
            mock_results = MockResults(
                boxes=real_boxes,  # 使用 co_helper 转换后的正确坐标
                scores=scores,
                classes=classes,
                orig_shape=(h, w)
            )
        else:
            # 无检测结果：创建空的MockResults对象
            # 跟踪器会根据历史轨迹进行预测
            mock_results = MockResults(
                boxes=np.array([]).reshape(0, 4),  # 空检测结果
                scores=np.array([]),
                classes=np.array([]),
                orig_shape=(h, w)
            )

        # 步骤3：调用跟踪器（使用与官方一致的调用方式）
        tracks = tracker.update(mock_results, frame)
        
        # 步骤4：处理跟踪结果
        if len(tracks) > 0:
            for track in tracks:
                # BYTETracker返回格式：[x1, y1, x2, y2, track_id, score, cls, idx] (像素坐标)
                if len(track) >= 8:
                    x1, y1, x2, y2, tid, score, cls, idx = track[:8]
                    
                    # 直接使用像素坐标（官方跟踪器返回像素坐标）
                    # 确保坐标有效性
                    x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
                    
                    # # # 获取图像尺寸
                    height, width = frame.shape[:2]
                    
                    # 检查坐标有效性并限制在图像范围内
                    x1 = max(0, min(x1, width - 1))
                    y1 = max(0, min(y1, height - 1))
                    x2 = max(x1 + 1, min(x2, width))
                    y2 = max(y1 + 1, min(y2, height))
                    
                    # 检查坐标有效性
                    if x2 <= x1 or y2 <= y1:
                        continue
                    
                    tid = int(tid)

                    center_y = (y1 + y2) // 2
                    tripwire_stats.update_track(tid, center_y)
                    active_ids.append(tid)

                    # 绘制边界框和ID（使用转换后的真实坐标）
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    current_status = tripwire_stats.track_status.get(tid, '-')
                    cv2.putText(frame, f"ID:{tid}({current_status})", (x1+5, y1-10), 
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,255), 2)

        # tripwire_stats.cleanup_old_tracks(active_ids)
        tripwire_stats.draw_tripwire_and_stats(frame)
        track_time = (time.time()-t4)*1000
        total= (time.time()-t1)*1000
        print(f"total: {total},preprocess_time: {preprocess_time}, inference_time: {inference_time}, postprocess_time: {postprocess_time}, track_time: {track_time}")
        # ---------------------- 保存与显示 ----------------------
        if SAVE_VIDEO and writer:
            writer.write(frame)

        frame_time = time.time() - start
        total_time += frame_time
        
        if frame_count % 100 == 0:
            print(f"处理帧: {frame_count}, IN: {tripwire_stats.in_count}, OUT: {tripwire_stats.out_count}")


    # 资源释放
    cap.release()
    model.release()
    writer.release()
    cv2.destroyAllWindows()

    avg_fps = total_frames / total_time if total_time > 0 else 0

    total_count = tripwire_stats.in_count + tripwire_stats.out_count
    print(f"✅ 处理完成。输出视频：{OUTPUT_PATH}")
    print(f"✅ 最终计数：IN={tripwire_stats.in_count}, OUT={tripwire_stats.out_count}, TOTAL={tripwire_stats.in_count + tripwire_stats.out_count}")

main()
