from semantic_aug.generative_augmentation import GenerativeAugmentation
from typing import Any, Tuple
from torch.utils.data import Dataset
from collections import defaultdict
from itertools import product
from tqdm import tqdm
from PIL import Image

import torchvision.transforms as transforms
import torch
import numpy as np
import abc
import random
import os


class FewShotDataset(Dataset):

    num_classes: int = None
    class_names: int = None

    def __init__(self, examples_per_class: int = None,
                 generative_aug: GenerativeAugmentation = None,
                 synthetic_probability: float = 0.5,
                 synthetic_dir: str = None):

        self.examples_per_class = examples_per_class
        self.generative_aug = generative_aug

        self.synthetic_probability = synthetic_probability
        self.synthetic_dir = synthetic_dir
        self.synthetic_examples = defaultdict(list)

        self.transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.ConvertImageDtype(torch.float),
            transforms.Normalize(mean=[0.5, 0.5, 0.5],
                                  std=[0.5, 0.5, 0.5]),
        ])

        if synthetic_dir is not None:
            os.makedirs(synthetic_dir, exist_ok=True)

    def load_synthetic_examples_from_dir(self):
        """
        扫描 synthetic_dir/{class_name}/*.png，
        文件名格式：{global_idx:06d}_{num:04d}.png
        将找到的图片路径加载进 self.synthetic_examples[idx]。
        """
        if self.synthetic_dir is None or \
                not os.path.isdir(self.synthetic_dir):
            return

        self.synthetic_examples.clear()

        for label_idx, class_name in enumerate(self.class_names):
            class_dir = os.path.join(self.synthetic_dir, class_name)
            if not os.path.isdir(class_dir):
                continue

            for fname in os.listdir(class_dir):
                if not fname.endswith(".png"):
                    continue
                # 格式: {global_idx:06d}_{num:04d}.png
                try:
                    stem       = fname[:-4]           # strip .png
                    global_idx = int(stem.split("_")[0])
                    fpath      = os.path.join(class_dir, fname)
                    self.synthetic_examples[global_idx].append(
                        (fpath, label_idx))
                except (IndexError, ValueError):
                    continue

        total = sum(len(v) for v in self.synthetic_examples.values())
        print(f"[FewShotDataset] Loaded {total} synthetic examples "
              f"from '{self.synthetic_dir}' "
              f"({len(self.synthetic_examples)} base images covered)")

    def generate_augmentations(self, num_repeats: int):

        self.synthetic_examples.clear()
        options = product(range(len(self)), range(num_repeats))

        for idx, num in tqdm(list(
                options), desc="Generating Augmentations"):

            image = self.get_image_by_idx(idx)
            label = self.get_label_by_idx(idx)

            image, label = self.generative_aug(
                image, label, self.get_metadata_by_idx(idx))

            if self.synthetic_dir is not None:

                pil_image, image = image, os.path.join(
                    self.synthetic_dir, f"aug-{idx}-{num}.png")

                pil_image.save(image)

            self.synthetic_examples[idx].append((image, label))

    @abc.abstractmethod
    def get_image_by_idx(self, idx: int) -> Image.Image:
        return NotImplemented

    @abc.abstractmethod
    def get_label_by_idx(self, idx: int) -> int:
        return NotImplemented

    @abc.abstractmethod
    def get_metadata_by_idx(self, idx: int) -> dict:
        return NotImplemented

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:

        if len(self.synthetic_examples[idx]) > 0 and \
                np.random.uniform() < self.synthetic_probability:

            image, label = random.choice(self.synthetic_examples[idx])
            if isinstance(image, str):
                image = Image.open(image)

        else:

            image = self.get_image_by_idx(idx)
            label = self.get_label_by_idx(idx)

        return self.transform(image), label