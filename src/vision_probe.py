"""CLIP 이미지 임베딩 위에서 선형 분류기(linear probe)를 학습하는 유틸.

CLIP backbone이 고정되어 있으므로 임베딩을 한 번 계산해 캐시하면 이후 학습은
순수 Linear 계층만 돌아 매우 빠릅니다. 대체로 vision 벤치마크에서 zero-shot
대비 3~7%p 성능이 올라갑니다.

파일 구조
---------
1. `LinearProbe(nn.Module)` : `(D,) → (C,)` 선형 분류 헤드.
2. `extract_features(model, processor, loader, device)` :
   DataLoader 전체를 돌며 `(features, labels)` 반환.
3. `fit_linear_probe(features, labels, num_classes, ...)` :
   추출된 임베딩 위에 LinearProbe를 학습.
"""
from __future__ import annotations

from typing import Tuple, Union

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from .vision_clip import encode_images
from .vision_train import TrainHistory, train_model


class LinearProbe(nn.Module):
    """CLIP 임베딩(`D` 차원)을 받아 `num_classes` 로짓을 내는 단일 Linear 분류기.

    Args:
        feature_dim: CLIP 이미지 임베딩 차원 D (ViT-B/32이면 512).
        num_classes: 분류 클래스 수.
    """

    def __init__(self, feature_dim: int, num_classes: int) -> None:
        super().__init__()
        self.fc = nn.Linear(feature_dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """`(N, D)` 임베딩 → `(N, num_classes)` 로짓."""
        return self.fc(x)


@torch.no_grad()
def extract_features(
    model,
    processor,
    loader: DataLoader,
    device: Union[str, torch.device, None] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """DataLoader 전체를 돌며 CLIP 이미지 임베딩과 라벨을 모읍니다.

    `loader`는 배치로 `(images, labels)`를 내야 합니다. `images`는 PIL 리스트
    또는 이미 전처리된 `pixel_values` 텐서 둘 다 허용.

    Args:
        model: CLIPModel (eval).
        processor: CLIPProcessor.
        loader: DataLoader.
        device: 임베딩 계산 디바이스. None이면 모델 디바이스.

    Returns:
        `(features, labels)` 튜플. features: `(N, D)`, labels: `(N,)` (둘 다 CPU).
    """
    target_device = device if device is not None else next(model.parameters()).device
    feats_all, labels_all = [], []
    for images, labels in loader:
        feats = encode_images(model, processor, images, device=target_device)
        feats_all.append(feats.cpu())
        labels_all.append(labels)
    return torch.cat(feats_all, dim=0), torch.cat(labels_all, dim=0)


def fit_linear_probe(
    features: torch.Tensor,
    labels: torch.Tensor,
    num_classes: int,
    val_features: Union[torch.Tensor, None] = None,
    val_labels: Union[torch.Tensor, None] = None,
    epochs: int = 20,
    batch_size: int = 512,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    device: Union[str, torch.device, None] = None,
) -> Tuple[LinearProbe, TrainHistory]:
    """캐시된 임베딩 위에 LinearProbe를 학습합니다.

    Args:
        features: `(N, D)` 학습 임베딩.
        labels: `(N,)` 정수 라벨.
        num_classes: 클래스 수.
        val_features, val_labels: 선택. 있으면 epoch별 val acc를 history에 기록.
        epochs, batch_size, lr, weight_decay: AdamW 하이퍼파라미터.
        device: 학습 디바이스. None이면 cuda 가능 시 cuda.

    Returns:
        `(probe, history)`. probe는 학습 완료된 `LinearProbe`.
    """
    device = device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu")
    feature_dim = features.shape[1]
    probe = LinearProbe(feature_dim, num_classes)
    train_loader = DataLoader(
        TensorDataset(features, labels), batch_size=batch_size, shuffle=True
    )
    val_loader = None
    if val_features is not None and val_labels is not None:
        val_loader = DataLoader(
            TensorDataset(val_features, val_labels), batch_size=batch_size, shuffle=False
        )
    history = train_model(
        probe,
        train_loader,
        val_loader=val_loader,
        epochs=epochs,
        lr=lr,
        weight_decay=weight_decay,
        device=device,
        loss_fn=nn.CrossEntropyLoss(),
    )
    return probe, history
