"""분류 지표 계산과 혼동행렬·성능 비교 시각화.

노트북은 여기 함수만 호출해서 일관된 스타일의 그림을 얻고, PNG로 저장하고
싶으면 `save_path`만 넘기면 됩니다. 파일 구조·네이밍은 toy 프로젝트의
`src/evaluate.py` + `src/visualize.py`를 합친 형태를 따릅니다.

파일 구조
---------
1. `accuracy(logits, targets)`           : top-1 정확도.
2. `top_k_accuracy(logits, targets, k)`  : top-k 정확도.
3. `classification_summary(...)`         : sklearn `classification_report` dict.
4. `plot_confusion_matrix(...)`          : seaborn heatmap, 선택적 PNG 저장.
5. `plot_comparison_bars(results, ...)`  : 접근법별 정확도 막대 그래프.
"""
from __future__ import annotations

from pathlib import Path
from typing import Iterable, Mapping, Optional

import matplotlib.pyplot as plt
import seaborn as sns
import torch
from sklearn.metrics import classification_report, confusion_matrix


def accuracy(logits: torch.Tensor, targets: torch.Tensor) -> float:
    """top-1 정확도(0~1)."""
    return (logits.argmax(dim=1) == targets).float().mean().item()


def top_k_accuracy(logits: torch.Tensor, targets: torch.Tensor, k: int = 5) -> float:
    """top-k 정확도(0~1). k가 클래스 수 이상이면 1.0."""
    k = min(k, logits.shape[1])
    topk = logits.topk(k, dim=1).indices
    match = (topk == targets.unsqueeze(1)).any(dim=1)
    return match.float().mean().item()


def classification_summary(
    logits: torch.Tensor,
    targets: torch.Tensor,
    class_names: Iterable[str],
) -> dict:
    """sklearn `classification_report`의 dict 출력을 반환합니다.

    Args:
        logits: `(N, C)` 로짓.
        targets: `(N,)` 정수 라벨.
        class_names: 길이 C의 클래스 이름.

    Returns:
        per-class precision/recall/f1/support 와 macro/weighted 평균을 담은 dict.
    """
    preds = logits.argmax(dim=1).cpu().numpy()
    y = targets.cpu().numpy()
    return classification_report(
        y, preds, target_names=list(class_names), output_dict=True, zero_division=0
    )


def plot_confusion_matrix(
    logits: torch.Tensor,
    targets: torch.Tensor,
    class_names: Iterable[str],
    title: str = "Confusion matrix",
    save_path: Optional[Path] = None,
    normalize: bool = True,
) -> plt.Figure:
    """혼동행렬을 heatmap으로 그립니다.

    Args:
        logits: `(N, C)` 로짓.
        targets: `(N,)` 정수 라벨.
        class_names: 길이 C의 클래스 이름.
        title: 그림 제목.
        save_path: PNG 저장 경로(선택).
        normalize: True면 row-normalize (각 row 합 = 1).

    Returns:
        `matplotlib.figure.Figure`.
    """
    preds = logits.argmax(dim=1).cpu().numpy()
    y = targets.cpu().numpy()
    labels = list(class_names)
    cm = confusion_matrix(y, preds, labels=list(range(len(labels))))
    if normalize:
        cm = cm.astype(float) / cm.sum(axis=1, keepdims=True).clip(min=1e-9)
    fig, ax = plt.subplots(figsize=(8, 7))
    sns.heatmap(
        cm,
        annot=True,
        fmt=".2f" if normalize else "d",
        xticklabels=labels,
        yticklabels=labels,
        ax=ax,
        cmap="Blues",
        cbar=True,
    )
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title(title)
    fig.tight_layout()
    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=120)
    return fig


def plot_comparison_bars(
    results: Mapping[str, float],
    title: str = "Accuracy comparison",
    save_path: Optional[Path] = None,
) -> plt.Figure:
    """여러 접근법(zero-shot/linear-probe/LoRA 등)의 정확도를 막대로 비교.

    Args:
        results: `{"zero-shot": 0.89, "linear-probe": 0.95, "lora": 0.96}` 형태.
        title: 그림 제목.
        save_path: PNG 저장 경로(선택).

    Returns:
        `matplotlib.figure.Figure`.
    """
    names = list(results.keys())
    values = [results[n] for n in names]
    fig, ax = plt.subplots(figsize=(6, 4))
    bars = ax.bar(names, values, color=sns.color_palette("viridis", len(names)))
    for bar, v in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 0.005, f"{v:.3f}", ha="center")
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("accuracy")
    ax.set_title(title)
    fig.tight_layout()
    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=120)
    return fig
