"""LAION 학습 CLIP 모델을 HuggingFace 경유로 로드하는 얇은 래퍼.

OpenAI CLIP 공식 가중치는 학습 데이터가 비공개이므로, 이 프로젝트는 LAION-2B
로 학습된 공개 가중치(`laion/CLIP-ViT-B-32-laion2B-s34B-b79K`)를 기본으로
씁니다. HuggingFace `transformers`의 `CLIPModel` 아키텍처를 쓰는 이유는 PEFT
LoRA가 `q_proj`/`k_proj`/`v_proj`/`out_proj` 이름을 그대로 타깃할 수 있기
때문입니다 (`open_clip_torch`는 패킹된 `in_proj_weight`를 써서 LoRA 삽입이
까다로움).

파일 구조
---------
1. 상수
   - `DEFAULT_MODEL_ID` : 기본 체크포인트 id
2. 공개 API
   - `load_clip(model_id, device)`                        : (model, processor) 반환
   - `encode_images(model, processor, images, device)`    : 이미지 임베딩(L2 정규화)
   - `encode_texts(model, processor, texts, device)`      : 텍스트 임베딩(L2 정규화)
"""
from __future__ import annotations

from typing import Iterable, Tuple, Union

import torch
import torch.nn.functional as F
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

DEFAULT_MODEL_ID = "laion/CLIP-ViT-B-32-laion2B-s34B-b79K"


def load_clip(
    model_id: str = DEFAULT_MODEL_ID,
    device: Union[str, torch.device, None] = None,
) -> Tuple[CLIPModel, CLIPProcessor]:
    """CLIP 모델과 전처리기를 로드합니다.

    Args:
        model_id: HuggingFace Hub의 CLIP 체크포인트 id.
        device: 배치할 디바이스. None이면 cuda 가능 시 cuda, 아니면 cpu.

    Returns:
        `(CLIPModel, CLIPProcessor)` 튜플. 모델은 eval 모드.
    """
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    model = CLIPModel.from_pretrained(model_id).to(device).eval()
    processor = CLIPProcessor.from_pretrained(model_id)
    return model, processor


@torch.no_grad()
def encode_images(
    model: CLIPModel,
    processor: CLIPProcessor,
    images: Union[Iterable[Image.Image], torch.Tensor],
    device: Union[str, torch.device, None] = None,
) -> torch.Tensor:
    """이미지 배치를 CLIP 이미지 임베딩으로 변환하여 L2 정규화해 반환합니다.

    Args:
        model: `load_clip`에서 받은 CLIP 모델(eval 기대).
        processor: 동일 체크포인트의 `CLIPProcessor`.
        images: PIL 이미지 시퀀스 또는 이미 전처리된 `pixel_values` 텐서.
        device: 입력을 옮길 디바이스. None이면 모델 디바이스.

    Returns:
        `(N, D)` float 텐서. 각 행의 L2 norm == 1.
    """
    target_device = device if device is not None else next(model.parameters()).device
    if isinstance(images, torch.Tensor):
        pixel_values = images.to(target_device)
    else:
        inputs = processor(images=list(images), return_tensors="pt")
        pixel_values = inputs["pixel_values"].to(target_device)
    feats = model.get_image_features(pixel_values=pixel_values)
    feats = _unwrap(feats)
    return F.normalize(feats, dim=-1)


@torch.no_grad()
def encode_texts(
    model: CLIPModel,
    processor: CLIPProcessor,
    texts: Iterable[str],
    device: Union[str, torch.device, None] = None,
) -> torch.Tensor:
    """텍스트 리스트를 CLIP 텍스트 임베딩으로 변환하여 L2 정규화해 반환합니다.

    Args:
        model: CLIP 모델.
        processor: 같은 체크포인트의 processor.
        texts: 문자열 시퀀스. 각 프롬프트가 한 행의 임베딩이 됨.
        device: 입력을 옮길 디바이스. None이면 모델 디바이스.

    Returns:
        `(N, D)` float 텐서. 각 행의 L2 norm == 1.
    """
    target_device = device if device is not None else next(model.parameters()).device
    inputs = processor(text=list(texts), return_tensors="pt", padding=True, truncation=True)
    input_ids = inputs["input_ids"].to(target_device)
    attention_mask = inputs["attention_mask"].to(target_device)
    feats = model.get_text_features(input_ids=input_ids, attention_mask=attention_mask)
    feats = _unwrap(feats)
    return F.normalize(feats, dim=-1)


def _unwrap(out):
    """transformers 5.x는 `BaseModelOutputWithPooling`을 돌려주므로 텐서로 환원.

    - 4.x: 텐서 그대로 반환 → 통과.
    - 5.x: `.pooler_output`이 이미 projection까지 적용된 임베딩(`(N, D)`).
    """
    if isinstance(out, torch.Tensor):
        return out
    if hasattr(out, "pooler_output") and out.pooler_output is not None:
        return out.pooler_output
    raise TypeError(f"Unexpected CLIP output type: {type(out).__name__}")
