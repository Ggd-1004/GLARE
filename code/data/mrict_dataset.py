import csv
import os
import random
from typing import List, Tuple

import cv2
import numpy as np
import torch
import torch.utils.data as data


def _ensure_3d(img: np.ndarray) -> np.ndarray:
    if img.ndim == 2:
        return img[:, :, None]
    return img


def _to_tensor(img: np.ndarray) -> torch.Tensor:
    img = img.astype(np.float32) / 255.0
    img = _ensure_3d(img)
    img = np.transpose(img, (2, 0, 1))
    return torch.from_numpy(img)


class MRICSVPairedDataset(data.Dataset):
    """Dataset that loads paired MRI/CT slices from a CSV file.

    The CSV file must contain at least two columns that point to the MRI input
    and the CT target image respectively.  By default we look for columns named
    ``mri`` and ``ct`` but alternative column names can be provided via the
    ``input_key`` and ``gt_key`` options in the dataset configuration.
    """

    def __init__(self, opt, train: bool, all_opt):
        super().__init__()
        if 'csv' not in opt:
            raise ValueError('Dataset option must provide a "csv" entry with the path to the annotation file.')
        self.csv_path = os.path.expanduser(opt['csv'])
        self.root = opt.get('root', None)
        self.train = train
        self.gt_size = opt.get('GT_size', None)
        self.use_flip = train and opt.get('use_flip', False)
        self.use_rot = train and opt.get('use_rot', False)
        self.use_crop = train and opt.get('use_crop', False)
        self.use_resize_crop = train and opt.get('use_resize_crop', False)
        self.log_low = opt.get('log_low', False)
        self.gamma_aug = train and opt.get('gamma_aug', False)
        self.color = opt.get('color', 'GRAY').upper()
        if self.color != 'GRAY':
            raise ValueError('MRICSVPairedDataset currently supports only single-channel (GRAY) images.')

        self.input_key = opt.get('input_key', None)
        self.gt_key = opt.get('gt_key', None)

        self.pairs = self._load_pairs()
        if len(self.pairs) == 0:
            raise RuntimeError(f'No valid image pairs were found in {self.csv_path}.')

    def __len__(self) -> int:
        return len(self.pairs)

    def _resolve_path(self, path: str) -> str:
        path = path.strip()
        if self.root and not os.path.isabs(path):
            path = os.path.join(self.root, path)
        return os.path.expanduser(path)

    def _infer_column(self, fieldnames: List[str], candidates: List[str]) -> str:
        lower_fields = {name.lower(): name for name in fieldnames}
        for candidate in candidates:
            if candidate in lower_fields:
                return lower_fields[candidate]
        return None

    def _load_pairs(self) -> List[Tuple[str, str]]:
        if not os.path.isfile(self.csv_path):
            raise FileNotFoundError(f'CSV file not found: {self.csv_path}')

        pairs: List[Tuple[str, str]] = []
        with open(self.csv_path, newline='', encoding='utf-8') as csv_file:
            reader = csv.DictReader(csv_file)
            if reader.fieldnames is None:
                raise ValueError(f'CSV file {self.csv_path} does not contain a header row.')

            fieldnames = [name.strip() for name in reader.fieldnames if name]
            if self.input_key is None:
                self.input_key = self._infer_column(fieldnames, ['mri', 'input', 'source', 'lq', 'low'])
            if self.gt_key is None:
                self.gt_key = self._infer_column(fieldnames, ['ct', 'target', 'gt', 'hq', 'high'])
            if self.input_key is None or self.gt_key is None:
                raise ValueError(
                    f'Unable to determine input/gt columns in {self.csv_path}. '
                    'Please set "input_key" and "gt_key" in the dataset options.')

            for row in reader:
                lq_path = row.get(self.input_key, '').strip()
                gt_path = row.get(self.gt_key, '').strip()
                if not lq_path or not gt_path:
                    continue
                pairs.append((self._resolve_path(lq_path), self._resolve_path(gt_path)))
        return pairs

    def _read_image(self, path: str) -> np.ndarray:
        img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
        if img is None:
            raise FileNotFoundError(f'Unable to read image: {path}')
        if img.ndim == 3:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        return img

    def _apply_gamma(self, img: np.ndarray) -> np.ndarray:
        if not self.gamma_aug:
            return img
        gamma = random.uniform(0.7, 1.5)
        img = img.astype(np.float32) / 255.0
        img = np.power(np.clip(img, 0.0, 1.0), gamma)
        return (img * 255.0).astype(np.float32)

    def _maybe_resize_and_crop(self, lq: np.ndarray, gt: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        if self.gt_size is None:
            return lq, gt

        target = int(self.gt_size)
        h, w = gt.shape[:2]

        if self.use_resize_crop:
            min_hw = min(h, w)
            if min_hw <= 0:
                raise ValueError('Invalid image size encountered while augmenting data.')
            if min_hw < target:
                scale = target / min_hw
            else:
                scale = random.uniform(target / min_hw, 1.0)
            new_h = max(target, int(round(h * scale)))
            new_w = max(target, int(round(w * scale)))
            gt = cv2.resize(gt, (new_w, new_h), interpolation=cv2.INTER_CUBIC)
            lq = cv2.resize(lq, (new_w, new_h), interpolation=cv2.INTER_CUBIC)
            h, w = new_h, new_w

        if self.use_crop:
            if h > target and w > target:
                top = random.randint(0, h - target)
                left = random.randint(0, w - target)
                gt = gt[top:top + target, left:left + target]
                lq = lq[top:top + target, left:left + target]
            else:
                gt = cv2.resize(gt, (target, target), interpolation=cv2.INTER_CUBIC)
                lq = cv2.resize(lq, (target, target), interpolation=cv2.INTER_CUBIC)
        elif self.train and (h < target or w < target):
            gt = cv2.resize(gt, (target, target), interpolation=cv2.INTER_CUBIC)
            lq = cv2.resize(lq, (target, target), interpolation=cv2.INTER_CUBIC)

        return lq, gt

    def _maybe_flip_or_rotate(self, lq: np.ndarray, gt: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        if self.use_flip and random.random() < 0.5:
            lq = np.fliplr(lq).copy()
            gt = np.fliplr(gt).copy()
        if self.use_rot:
            k = random.randint(0, 3)
            if k:
                lq = np.rot90(lq, k).copy()
                gt = np.rot90(gt, k).copy()
        return lq, gt

    def __getitem__(self, index: int):
        lq_path, gt_path = self.pairs[index]
        lq = self._read_image(lq_path)
        gt = self._read_image(gt_path)

        if self.train:
            lq, gt = self._maybe_resize_and_crop(lq, gt)
            lq, gt = self._maybe_flip_or_rotate(lq, gt)
        else:
            if self.gt_size is not None and (gt.shape[0] != self.gt_size or gt.shape[1] != self.gt_size):
                gt = cv2.resize(gt, (self.gt_size, self.gt_size), interpolation=cv2.INTER_CUBIC)
                lq = cv2.resize(lq, (self.gt_size, self.gt_size), interpolation=cv2.INTER_CUBIC)

        lq = self._apply_gamma(lq)

        lq_tensor = _to_tensor(lq)
        gt_tensor = _to_tensor(gt)

        if self.log_low:
            lq_tensor = torch.log(torch.clamp(lq_tensor + 1e-3, min=1e-3))

        sample_name = os.path.splitext(os.path.basename(gt_path))[0]
        return {
            'LQ': lq_tensor,
            'GT': gt_tensor,
            'LQ_path': lq_path,
            'GT_path': gt_path,
            'name': sample_name
        }
