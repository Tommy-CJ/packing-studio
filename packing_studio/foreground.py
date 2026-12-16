from pathlib import Path

import cv2
import numpy as np

from .compute_device import torch_accelerator


CHECKPOINT = Path(__file__).resolve().parents[1] / 'weights' / 'mobile_sam.pt'


class Foreground:
    def __init__(self):
        if not CHECKPOINT.is_file():
            raise ValueError('缺少 MobileSAM 权重。请按 README 配置实拍目标分割。')
        import torch
        from mobile_sam import SamPredictor, sam_model_registry
        from mobile_sam.modeling.tiny_vit_sam import Conv2d_BN

        torch.set_num_threads(4)
        _, device = torch_accelerator()
        device = device or torch.device('cpu')
        model = sam_model_registry['vit_t']()
        model.load_state_dict(torch.load(CHECKPOINT, map_location='cpu', weights_only=True))
        model.eval()
        for name, layer in list(model.image_encoder.named_modules()):
            if isinstance(layer, Conv2d_BN):
                parent, _, child = name.rpartition('.')
                setattr(model.image_encoder.get_submodule(parent), child, layer.fuse())
        self.model = model.to(device)
        self.device_name = 'CPU' if device.type == 'cpu' else (
            f'{device.type.upper()} · {getattr(torch, device.type).get_device_name(device)}'
        )
        self.predictor_type = SamPredictor
        self.predictor = SamPredictor(self.model)
        self.encoded_frame = None

    def encode(self, frame):
        if frame is not self.encoded_frame:
            self.predictor.set_image(frame.rgb)
            self.encoded_frame = frame

    def masks_for_point(self, frame, point):
        self.encode(frame)
        return self.predictor.predict(
            point_coords=np.asarray([point]), point_labels=np.ones(1, dtype=int),
            multimask_output=True,
        )[:2]

    def component_at(self, frame, point):
        masks, scores = self.masks_for_point(frame, point)
        x, y = point
        eligible = np.flatnonzero(masks[:, y, x])
        if not len(eligible):
            return None
        # Prefer a whole part when the prompt lies inside both a small
        # detail and a similarly confident, larger segmentation.
        eligible = eligible[scores[eligible] >= scores[eligible].max() - .12]
        return max(masks[eligible], key=np.count_nonzero)

    def masks_for_box(self, frame, box):
        self.encode(frame)
        return self.predictor.predict(
            box=np.asarray(box), multimask_output=True,
        )[:2]

    def prepare_frame(self, frame):
        predictor = self.predictor_type(self.model)
        predictor.set_image(frame.rgb)
        # The registration thread consumes this embedding on its own stream.
        device = predictor.device
        if device.type != 'cpu':
            import torch
            getattr(torch, device.type).current_stream(device).synchronize()
        return predictor

    def select(self, frame, target, pixels, plausible, match):
        pose = frame.camera_to_world
        optical = (target - pose[:3, 3]) @ pose[:3, :3]
        fx, fy, cx, cy = frame.intrinsics
        height, width = frame.depth.shape
        if match is None:
            if optical[2] <= .12:
                return None
            prompt = [fx * optical[0] / optical[2] + cx, fy * optical[1] / optical[2] + cy]
            if not (0 <= prompt[0] < width and 0 <= prompt[1] < height):
                return None
        else:
            if match.sum() < 45:
                return None
            supported_pixels = np.zeros((height, width), dtype=np.uint8)
            supported_pixels[pixels] = match
            distance = cv2.distanceTransform(supported_pixels, cv2.DIST_L2, 3)
            row, column = np.unravel_index(distance.argmax(), distance.shape)
            prompt = [column, row]

        masks, estimates = self.masks_for_point(frame, prompt)
        best, best_score = None, -np.inf
        for mask, estimate in zip(masks, estimates):
            area = mask.sum()
            if not 80 <= area <= height * width * .60:
                continue
            inside = mask[pixels]
            supported = (inside & plausible).sum()
            if supported < 80:
                continue
            purity = supported / area
            if purity < .38:
                continue
            score = float(estimate) + .35 * purity
            if match is not None:
                overlap = (inside & match).sum()
                if overlap < 45:
                    continue
                score += .45 * overlap / match.sum() + .35 * overlap / supported
            if score > best_score:
                best, best_score = mask, score
        return best
