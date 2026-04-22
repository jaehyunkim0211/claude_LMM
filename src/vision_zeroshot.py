"""프롬프트 템플릿 앙상블을 통한 CLIP 제로샷 분류 유틸.

CLIP 제로샷은 클래스 이름 c에 대해 여러 템플릿("a photo of a {}" 등)을 채워
각각의 텍스트 임베딩을 얻은 뒤 평균·정규화한 **클래스 프로토타입**을 만들고,
이미지 임베딩과의 코사인 유사도를 로짓처럼 사용합니다. 프롬프트 앙상블은
단일 템플릿 대비 대체로 1~3%p 정확도를 올려줍니다.

파일 구조
---------
1. `build_text_prototypes(model, processor, class_names, templates)` :
   각 클래스에 대해 템플릿별 임베딩을 평균·정규화한 `(C, D)` 프로토타입 생성.
2. `zeroshot_predict(image_feats, prototypes, temperature)` :
   이미지 임베딩과 프로토타입의 코사인 유사도를 로짓으로 반환.
"""
from __future__ import annotations

from typing import Sequence, Union

import torch
import torch.nn.functional as F

from .vision_clip import encode_texts


@torch.no_grad()
def build_text_prototypes(
    model,
    processor,
    class_names: Sequence[str],
    templates: Sequence[str],
    device: Union[str, torch.device, None] = None,
) -> torch.Tensor:
    """템플릿 앙상블로 클래스별 텍스트 프로토타입을 만듭니다.

    Args:
        model: CLIPModel.
        processor: CLIPProcessor.
        class_names: 길이 C의 클래스 이름 시퀀스.
        templates: 포매터. 각 원소는 `"a photo of a {}."`처럼 `{}` 하나를 포함.
        device: 임베딩 계산 디바이스. None이면 모델 디바이스.

    Returns:
        `(C, D)` float 텐서. 각 행의 L2 norm == 1.
    """
    protos = []
    for name in class_names:
        prompts = [t.format(name) for t in templates]
        embeds = encode_texts(model, processor, prompts, device=device)
        mean = embeds.mean(dim=0)
        mean = F.normalize(mean, dim=-1)
        protos.append(mean)
    return torch.stack(protos, dim=0)


def zeroshot_predict(
    image_feats: torch.Tensor,
    prototypes: torch.Tensor,
    temperature: float = 100.0,
) -> torch.Tensor:
    """이미지 임베딩과 클래스 프로토타입의 코사인 유사도를 로짓으로 반환합니다.

    Args:
        image_feats: `(N, D)` L2 정규화된 이미지 임베딩.
        prototypes: `(C, D)` L2 정규화된 클래스 프로토타입.
        temperature: softmax 전 스케일. CLIP의 `logit_scale.exp()` ≈ 100.

    Returns:
        `(N, C)` 로짓 텐서. `argmax(dim=1)`으로 예측 클래스 추출.
    """
    return temperature * image_feats @ prototypes.T
