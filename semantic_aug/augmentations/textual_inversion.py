# 🔧 关键：在 ANY import 之前设置离线环境变量
import os
os.environ['HF_DATASETS_OFFLINE'] = '1'
os.environ['TRANSFORMERS_OFFLINE'] = '1'
os.environ['DIFFUSERS_OFFLINE'] = '1'
os.environ['HF_HUB_OFFLINE'] = '1'

from semantic_aug.generative_augmentation import GenerativeAugmentation
from diffusers import StableDiffusionImg2ImgPipeline
from diffusers import StableDiffusionInpaintPipeline
from transformers import (
    CLIPFeatureExtractor,
    CLIPTextModel,
    CLIPTokenizer
)
from diffusers.utils import logging
from PIL import Image, ImageOps

from typing import Any, Tuple, Callable, Dict
from torch import autocast
from scipy.ndimage import maximum_filter

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


ERROR_MESSAGE = "Tokenizer already contains the token {token}. \
Please pass a different `token` that is not already in the tokenizer."


# 🔧 硬编码你的本地 SD1.5 路径
LOCAL_SD_PATH = "/home/public/stable-diffusion-v1-5"


def load_embeddings(embed_path: str,
                    model_path: str = LOCAL_SD_PATH):

    # 🔧 验证本地路径存在
    if not os.path.isdir(model_path):
        raise ValueError(
            f"Local model path does not exist: {model_path}")
    if not os.path.isfile(
            os.path.join(model_path, "model_index.json")):
        raise ValueError(
            f"model_index.json not found in: {model_path}")

    tokenizer = CLIPTokenizer.from_pretrained(
        os.path.join(model_path, "tokenizer"),
        local_files_only=True,
        token=None)

    text_encoder = CLIPTextModel.from_pretrained(
        os.path.join(model_path, "text_encoder"),
        local_files_only=True,
        token=None)

    for token, token_embedding in torch.load(
            embed_path, map_location="cpu").items():

        num_added_tokens = tokenizer.add_tokens(token)
        assert num_added_tokens > 0, \
            ERROR_MESSAGE.format(token=token)

        text_encoder.resize_token_embeddings(len(tokenizer))
        added_token_id = tokenizer.convert_tokens_to_ids(token)
        embeddings = text_encoder.get_input_embeddings()
        embeddings.weight.data[added_token_id] = \
            token_embedding.to(embeddings.weight.dtype)

    return tokenizer, text_encoder.to('cuda')


def format_name(name):
    return f"<{name.replace(' ', '_')}>"


class TextualInversion(GenerativeAugmentation):

    pipe = None

    def __init__(self,
                 embed_path: str,
                 model_path: str = LOCAL_SD_PATH,
                 prompt: str = "a photo of a {name}",
                 format_name: Callable = format_name,
                 strength: float = 0.5,
                 guidance_scale: float = 7.5,
                 mask: bool = False,
                 inverted: bool = False,
                 mask_grow_radius: int = 16,
                 erasure_ckpt_path: str = None,
                 disable_safety_checker: bool = True,
                 **kwargs):

        super(TextualInversion, self).__init__()

        if TextualInversion.pipe is None:

            PipelineClass = (StableDiffusionInpaintPipeline
                             if mask else
                             StableDiffusionImg2ImgPipeline)

            tokenizer, text_encoder = load_embeddings(
                embed_path, model_path=model_path)

            # 🔧 验证路径 + 加载 Pipeline
            if not os.path.isdir(model_path):
                raise ValueError(
                    f"Local model path does not exist: {model_path}")

            TextualInversion.pipe = PipelineClass.from_pretrained(
                model_path,
                torch_dtype=torch.float16,
                local_files_only=True,
                token=None
            ).to('cuda')

            self.pipe.tokenizer    = tokenizer
            self.pipe.text_encoder = text_encoder

            logging.disable_progress_bar()
            self.pipe.set_progress_bar_config(disable=True)

            if disable_safety_checker:
                self.pipe.safety_checker = None

        self.prompt           = prompt
        self.strength         = strength
        self.guidance_scale   = guidance_scale
        self.format_name      = format_name

        self.mask             = mask
        self.inverted         = inverted
        self.mask_grow_radius = mask_grow_radius

        self.erasure_ckpt_path = erasure_ckpt_path
        self.erasure_word_name = None

    def forward(
        self,
        image    : Image.Image,
        label    : int,
        metadata : dict,          # ← 修复：原来是 "meta dict" 语法错误
    ) -> Tuple[Image.Image, int]:

        canvas = image.resize((512, 512), Image.BILINEAR)
        name   = self.format_name(metadata.get("name", ""))
        prompt = self.prompt.format(name=name)

        if self.mask:
            assert "mask" in metadata, \
                "mask=True but no mask present in metadata"

        word_name = metadata.get("name", "").replace(" ", "")

        if self.erasure_ckpt_path is not None and (
                self.erasure_word_name is None
                or self.erasure_word_name != word_name):

            self.erasure_word_name = word_name
            ckpt_name = (
                "method_full-sg_3-ng_1-iter_1000-lr_1e-05")

            ckpt_path = os.path.join(
                self.erasure_ckpt_path,
                f"compvis-word_{word_name}-{ckpt_name}",
                f"diffusers-word_{word_name}-{ckpt_name}.pt")

            self.pipe.unet.load_state_dict(
                torch.load(ckpt_path, map_location='cuda'))

        kwargs = dict(
            image          = canvas,
            prompt         = [prompt],
            strength       = self.strength,
            guidance_scale = self.guidance_scale,
        )

        if self.mask:
            mask_image = Image.fromarray((
                np.where(metadata["mask"], 255, 0)
            ).astype(np.uint8)).resize(
                (512, 512), Image.NEAREST)
            mask_image = Image.fromarray(
                maximum_filter(
                    np.array(mask_image),
                    size=self.mask_grow_radius))
            if self.inverted:
                mask_image = ImageOps.invert(
                    mask_image.convert('L')).convert('1')
            kwargs["mask_image"] = mask_image

        has_nsfw_concept = True
        while has_nsfw_concept:
            with autocast("cuda"):
                outputs = self.pipe(**kwargs)
            has_nsfw_concept = (
                self.pipe.safety_checker is not None
                and outputs.nsfw_content_detected[0]
            )

        canvas = outputs.images[0].resize(
            image.size, Image.BILINEAR)

        return canvas, label