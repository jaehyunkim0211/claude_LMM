"""CIFAR-10 데이터셋 로딩 및 CLIP 제로샷용 프롬프트 템플릿.

이 모듈은 CIFAR-10을 `torchvision.datasets.CIFAR10`로 내려받아 `data/raw/`에
캐시하고, CLIP 제로샷 벤치마크에서 널리 쓰이는 프롬프트 템플릿 서브셋과
클래스 이름 상수를 함께 제공합니다. 최초 1회만 네트워크가 필요합니다.

파일 구조
---------
1. 상수 정의
   - `PROJECT_ROOT`, `RAW_DIR`       : 절대 경로
   - `CIFAR10_CLASSES`               : 10개 클래스 이름 (영문 소문자)
   - `OPENAI_PROMPT_TEMPLATES`       : CLIP 벤치마크에서 쓰는 간소화 템플릿 7종
2. 공개 API
   - `fetch_cifar10(root, train)`    : torchvision CIFAR10 객체 확보(다운로드 포함)
   - `load_cifar10(split, transform)`: transform 적용된 Dataset 반환
"""
from __future__ import annotations

from pathlib import Path
from typing import Callable, Optional

from torchvision import datasets

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_ROOT / "data" / "raw"

CIFAR10_CLASSES = (
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck",
)

OPENAI_PROMPT_TEMPLATES = (
    "a photo of a {}.",
    "a blurry photo of a {}.",
    "a black and white photo of a {}.",
    "a low contrast photo of a {}.",
    "a high contrast photo of a {}.",
    "a bad photo of a {}.",
    "a good photo of a {}.",
)


def fetch_cifar10(root: Optional[Path] = None, train: bool = True) -> datasets.CIFAR10:
    """CIFAR-10을 로컬에 확보하고 torchvision 객체를 반환합니다.

    최초 호출 시 `data/raw/`에 약 170MB가 다운로드됩니다. 이후에는 캐시 재사용.
    반환 객체는 transform 없이 `(PIL.Image, int)` 튜플을 내놓습니다.

    Args:
        root: 데이터 루트. None이면 `<project>/data/raw/`.
        train: True면 train split(50k), False면 test split(10k).

    Returns:
        `torchvision.datasets.CIFAR10` 인스턴스.
    """
    root = Path(root) if root is not None else RAW_DIR
    root.mkdir(parents=True, exist_ok=True)
    return datasets.CIFAR10(root=str(root), train=train, download=True)


def load_cifar10(
    split: str = "train",
    transform: Optional[Callable] = None,
    root: Optional[Path] = None,
) -> datasets.CIFAR10:
    """전처리(transform) 적용된 CIFAR-10 Dataset을 반환합니다.

    Args:
        split: "train" 또는 "test".
        transform: PIL → Tensor 변환 콜러블. None이면 원본 PIL 반환.
        root: 데이터 루트. None이면 `<project>/data/raw/`.

    Returns:
        `torchvision.datasets.CIFAR10` (transform 적용).
    """
    if split not in {"train", "test"}:
        raise ValueError(f"split must be 'train' or 'test', got {split!r}")
    root = Path(root) if root is not None else RAW_DIR
    root.mkdir(parents=True, exist_ok=True)
    return datasets.CIFAR10(
        root=str(root),
        train=(split == "train"),
        download=True,
        transform=transform,
    )
