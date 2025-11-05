import cv2
import numpy as np
from copy import copy

class LetterBoxInfo:
    def __init__(self, shape, new_shape, ratio, dw, dh):
        self.origin_h, self.origin_w = shape
        self.new_h, self.new_w = new_shape
        self.ratio = ratio
        self.dw = dw 
        self.dh = dh


class COCO_test_helper:
    def __init__(self, enable_letter_box=False):
        self.enable_letter_box = enable_letter_box
        self.letter_box_info = None  # Only keep last frame


    def letter_box(self, im, new_shape, pad_color=(0,0,0)):
        """Resize + pad like YOLO and save transform info"""
        shape = im.shape[:2]  # (h, w)

        if isinstance(new_shape, int):
            new_shape = (new_shape, new_shape)

        # Compute scale ratio & new image size
        r = min(new_shape[0] / shape[0], new_shape[1] / shape[1])
        new_w, new_h = int(shape[1] * r), int(shape[0] * r)

        # Compute padding
        dw = (new_shape[1] - new_w) / 2
        dh = (new_shape[0] - new_h) / 2

        # Resize
        im_resized = cv2.resize(im, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

        # Padding
        top, bottom = int(dh), int(new_shape[0] - new_h - int(dh))
        left, right = int(dw), int(new_shape[1] - new_w - int(dw))
        im_padded = cv2.copyMakeBorder(im_resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=pad_color)

        # Save info for reverse transform
        if self.enable_letter_box:
            self.letter_box_info = LetterBoxInfo(shape, new_shape, r, left, top)

        return im_padded


    def get_real_box(self, boxes):
        """Reverse letterbox transform xyxy boxes back to original image coords"""
        if not self.enable_letter_box or self.letter_box_info is None:
            return boxes  # nothing to do

        info = self.letter_box_info

        boxes = np.asarray(boxes, dtype=np.float32)

        # x: (x - dw) / r, y: (y - dh) / r
        boxes[:, [0, 2]] = (boxes[:, [0, 2]] - info.dw) / info.ratio
        boxes[:, [1, 3]] = (boxes[:, [1, 3]] - info.dh) / info.ratio

        # Clip to original image
        boxes[:, [0, 2]] = np.clip(boxes[:, [0, 2]], 0, info.origin_w)
        boxes[:, [1, 3]] = np.clip(boxes[:, [1, 3]], 0, info.origin_h)

        return boxes
