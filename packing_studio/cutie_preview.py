from importlib.resources import as_file, files
from pathlib import Path
from unittest.mock import patch

import numpy as np

from .compute_device import torch_accelerator


WEIGHTS = Path(__file__).resolve().parents[1] / 'weights' / 'cutie-small-mega.pth'


class CutiePreview:
    def __init__(self):
        if not WEIGHTS.is_file():
            raise FileNotFoundError('缺少 Cutie Small Mega 权重')

        import torch
        from cutie.inference.inference_core import InferenceCore
        from cutie.inference.utils.args_utils import get_dataset_cfg
        from cutie.model.cutie import CUTIE
        from cutie.model.utils import resnet
        from hydra import compose, initialize_config_dir

        _, device = torch_accelerator()
        self.device = device or torch.device('cpu')
        self.torch = torch
        self.processor_type = InferenceCore
        with as_file(files('cutie') / 'config' / 'eval_config.yaml') as config:
            with initialize_config_dir(version_base='1.3', config_dir=str(config.parent)):
                self.cfg = compose(config_name='eval_config', overrides=['model=small'])
        get_dataset_cfg(self.cfg)
        self.cfg.max_internal_size = 240

        # Both ResNet encoders are included in the complete Cutie checkpoint.
        resnet18 = resnet.resnet18
        with patch.object(resnet, 'resnet18', lambda **kwargs: resnet18(**dict(kwargs, pretrained=False))):
            network = CUTIE(self.cfg)
        network.load_state_dict(torch.load(WEIGHTS, map_location='cpu', weights_only=True))
        self.network = network.eval().to(self.device)
        self.processor = None

    def segment(self, frame, seed=None):
        torch = self.torch
        with torch.inference_mode():
            rgb = np.ascontiguousarray(frame.rgb)
            image = torch.from_numpy(rgb).to(self.device).permute(2, 0, 1).float().div_(255)
            if seed is not None:
                self.processor = self.processor_type(self.network, self.cfg)
                mask = torch.from_numpy(seed.astype(np.uint8)).to(self.device)
                self.processor.step(image, mask, objects=[1])
                return seed
            probs = self.processor.step(image)
            return self.processor.output_prob_to_mask(probs).cpu().numpy() == 1
