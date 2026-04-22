"""공통 PyTorch 학습 루프와 추론 헬퍼 (이미지 분류용).

toy 프로젝트의 `src/train.py`와 같은 규약입니다. 모델이 `forward(x) → logits`
형태만 지키면 loss_fn·metric_fn 주입만으로 동작하므로, linear probe든 LoRA
fine-tune이든 같은 코드를 재사용할 수 있습니다.

파일 구조
---------
1. `get_device()`           : CUDA 가용 시 `cuda`, 아니면 `cpu`.
2. `TrainHistory`           : epoch별 loss/metric을 담는 dataclass.
3. `make_loader(X, y, ...)` : Tensor → TensorDataset → DataLoader.
4. `train_model(...)`       : AdamW(+ cosine LR) + tqdm + val 평가.
5. `predict(model, loader)` : 전 배치 inference 결과를 concat.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, List, Optional, Tuple, Union

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from tqdm.auto import tqdm


def get_device() -> torch.device:
    """사용 가능한 PyTorch 디바이스를 반환합니다.

    Returns:
        `torch.device("cuda")` 또는 `torch.device("cpu")`.
    """
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


@dataclass
class TrainHistory:
    """학습 이력(에폭별 loss/metric 리스트)."""

    train_loss: List[float] = field(default_factory=list)
    val_loss: List[float] = field(default_factory=list)
    train_metric: List[float] = field(default_factory=list)
    val_metric: List[float] = field(default_factory=list)


def make_loader(
    X: torch.Tensor,
    y: torch.Tensor,
    batch_size: int = 128,
    shuffle: bool = True,
) -> DataLoader:
    """텐서 입력 `X`, `y`를 DataLoader로 감쌉니다.

    Args:
        X: 입력 텐서(`(N, ...)`).
        y: 라벨 텐서(`(N,)`).
        batch_size: 배치 크기.
        shuffle: 셔플 여부.

    Returns:
        `torch.utils.data.DataLoader`.
    """
    return DataLoader(TensorDataset(X, y), batch_size=batch_size, shuffle=shuffle)


def _accuracy(logits: torch.Tensor, targets: torch.Tensor) -> float:
    return (logits.argmax(dim=1) == targets).float().mean().item()


def train_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: Optional[DataLoader] = None,
    epochs: int = 5,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    device: Union[str, torch.device, None] = None,
    loss_fn: Optional[Callable] = None,
    metric_fn: Callable = _accuracy,
    use_cosine_schedule: bool = True,
) -> TrainHistory:
    """분류용 학습 루프(AdamW + CrossEntropy + tqdm + 선택적 val 평가).

    학습 가능한 파라미터(`requires_grad=True`)만 optimizer에 전달하므로
    LoRA처럼 일부만 열린 모델에서도 그대로 쓸 수 있습니다.

    Args:
        model: `forward(x) → logits`를 만족하는 `nn.Module`.
        train_loader: `(x, y)` 배치를 내는 DataLoader.
        val_loader: 선택. 있으면 epoch 끝에 평가 후 history에 기록.
        epochs: 에폭 수.
        lr, weight_decay: AdamW 하이퍼파라미터.
        device: 학습 디바이스. None이면 `get_device()`.
        loss_fn: None이면 `nn.CrossEntropyLoss()`.
        metric_fn: `(logits, y) → float`. 기본은 top-1 accuracy.
        use_cosine_schedule: True면 `CosineAnnealingLR(T_max=epochs)` 사용.

    Returns:
        에폭별 loss/metric이 기록된 `TrainHistory`.
    """
    device = device if device is not None else get_device()
    model = model.to(device)
    if loss_fn is None:
        loss_fn = nn.CrossEntropyLoss()
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=lr, weight_decay=weight_decay)
    scheduler = (
        torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
        if use_cosine_schedule
        else None
    )
    history = TrainHistory()

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss, running_metric, n = 0.0, 0.0, 0
        pbar = tqdm(train_loader, desc=f"epoch {epoch}/{epochs}", leave=False)
        for x, y in pbar:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            logits = model(x)
            loss = loss_fn(logits, y)
            loss.backward()
            optimizer.step()
            bs = y.size(0)
            running_loss += loss.item() * bs
            running_metric += metric_fn(logits.detach(), y) * bs
            n += bs
            pbar.set_postfix(loss=f"{running_loss/n:.4f}", acc=f"{running_metric/n:.4f}")
        if scheduler is not None:
            scheduler.step()
        history.train_loss.append(running_loss / n)
        history.train_metric.append(running_metric / n)

        if val_loader is not None:
            vloss, vmetric = _evaluate(model, val_loader, loss_fn, metric_fn, device)
            history.val_loss.append(vloss)
            history.val_metric.append(vmetric)

    return history


@torch.no_grad()
def _evaluate(
    model: nn.Module,
    loader: DataLoader,
    loss_fn: Callable,
    metric_fn: Callable,
    device: Union[str, torch.device],
) -> Tuple[float, float]:
    model.eval()
    total_loss, total_metric, n = 0.0, 0.0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        loss = loss_fn(logits, y)
        bs = y.size(0)
        total_loss += loss.item() * bs
        total_metric += metric_fn(logits, y) * bs
        n += bs
    return total_loss / n, total_metric / n


@torch.no_grad()
def predict(
    model: nn.Module,
    loader: DataLoader,
    device: Union[str, torch.device, None] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """loader 전체를 돌며 `(logits, labels)`을 concat해 반환합니다.

    Args:
        model: `nn.Module` (eval로 전환됨).
        loader: `(x, y)` 배치를 내는 DataLoader.
        device: 추론 디바이스. None이면 `get_device()`.

    Returns:
        `(logits, labels)` 두 텐서. logits는 CPU 텐서로 반환.
    """
    device = device if device is not None else get_device()
    model = model.to(device).eval()
    all_logits, all_y = [], []
    for x, y in loader:
        x = x.to(device)
        logits = model(x)
        all_logits.append(logits.cpu())
        all_y.append(y)
    return torch.cat(all_logits, dim=0), torch.cat(all_y, dim=0)
