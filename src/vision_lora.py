"""CLIP vision encoder에 PEFT LoRA를 적용한 분류기.

CIFAR-10처럼 작은 데이터셋에서는 full fine-tune보다 LoRA가 훨씬 가볍고
일반화도 대체로 비슷하거나 좋습니다. 기본 설정은 **vision encoder의**
어텐션 프로젝션 4개(`q_proj/k_proj/v_proj/out_proj`)에만 LoRA를 삽입하며,
text encoder까지 확장하고 싶으면 `include_text=True`를 주면 됩니다.

파일 구조
---------
1. `make_lora_config(r, alpha, dropout, include_text)` : PEFT LoraConfig 생성.
2. `CLIPLoRAClassifier(nn.Module)` : vision encoder(+LoRA) + 선형 분류 헤드.
3. `freeze_except_lora(model)`     : LoRA와 `classifier` 외 파라미터를 고정.
4. `trainable_params_summary(model)`: 학습 가능 파라미터 수·비율 요약.
"""
from __future__ import annotations

from typing import Dict, Optional

import torch
from peft import LoraConfig, get_peft_model
from torch import nn
from transformers import CLIPModel


def make_lora_config(
    r: int = 8,
    alpha: int = 16,
    dropout: float = 0.1,
    include_text: bool = False,
) -> LoraConfig:
    """CLIP에 적용할 LoraConfig를 생성합니다.

    PEFT의 `target_modules`는 문자열이 주어지면 `re.fullmatch`로 module 이름과
    매칭합니다. 기본값은 vision tower에 한정한 regex를 쓰고, `include_text=True`
    이면 `["q_proj", "k_proj", "v_proj", "out_proj"]` 리스트로 바꿔 vision과
    text 양쪽 모두를 잡습니다(이름 기반 매칭이라 양쪽 이름이 겹치기 때문).

    Args:
        r: LoRA rank.
        alpha: LoRA scaling α (실효 학습률 ∝ α/r).
        dropout: LoRA 경로에 적용되는 드롭아웃 확률.
        include_text: True면 text encoder의 프로젝션도 LoRA 타깃에 포함.

    Returns:
        `peft.LoraConfig`.
    """
    if include_text:
        target_modules = ["q_proj", "k_proj", "v_proj", "out_proj"]
    else:
        target_modules = r"vision_model\..*\.(q_proj|k_proj|v_proj|out_proj)"
    return LoraConfig(
        r=r,
        lora_alpha=alpha,
        lora_dropout=dropout,
        bias="none",
        target_modules=target_modules,
    )


class CLIPLoRAClassifier(nn.Module):
    """CLIP vision encoder(+LoRA) 위에 선형 분류 헤드를 올린 모델.

    forward는 `pixel_values` 텐서를 받아 `(N, num_classes)` 로짓을 반환합니다.
    내부적으로 HuggingFace `CLIPModel.vision_model`을 호출하고 pooled output을
    그대로 분류 헤드에 넣습니다.

    Args:
        clip_model: 이미 로드된 `CLIPModel`.
        num_classes: 분류 클래스 수.
        lora_config: PEFT LoraConfig. None이면 `make_lora_config()` 기본값 사용.
    """

    def __init__(
        self,
        clip_model: CLIPModel,
        num_classes: int,
        lora_config: Optional[LoraConfig] = None,
    ) -> None:
        super().__init__()
        cfg = lora_config if lora_config is not None else make_lora_config()
        self.backbone = get_peft_model(clip_model, cfg)
        hidden = clip_model.config.vision_config.hidden_size
        self.classifier = nn.Linear(hidden, num_classes)

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        """`(N, 3, H, W)` pixel_values → `(N, num_classes)` 로짓."""
        vision_outputs = self.backbone.base_model.model.vision_model(
            pixel_values=pixel_values
        )
        pooled = vision_outputs.pooler_output
        return self.classifier(pooled)


def freeze_except_lora(model: nn.Module) -> None:
    """LoRA 파라미터와 이름에 `classifier`가 들어간 파라미터만 학습 가능으로 둡니다.

    `get_peft_model`은 base weight를 자동으로 고정하지만, 바깥에 추가한 분류
    헤드는 PEFT가 관여하지 않으므로 이 함수로 명시적으로 열어줍니다.
    """
    for name, param in model.named_parameters():
        if "lora_" in name or "classifier" in name:
            param.requires_grad = True
        else:
            param.requires_grad = False


def trainable_params_summary(model: nn.Module) -> Dict[str, float]:
    """학습 가능 파라미터 수, 전체 파라미터 수, 비율(%)을 dict로 반환합니다.

    Returns:
        `{"trainable": int, "total": int, "pct": float}`.
    """
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"trainable": trainable, "total": total, "pct": 100.0 * trainable / max(total, 1)}
