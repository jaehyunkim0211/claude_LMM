# LMM — CLIP on CIFAR-10 (Zero-shot / Linear probe / LoRA fine-tune)

Large Multi-Modal 실험용 템플릿 리포. LAION-2B로 학습된 공개 CLIP 가중치를 기반으로,
CIFAR-10에서 세 가지 난이도의 접근법을 비교합니다:

1. **Zero-shot** — 학습 없이 프롬프트 템플릿 앙상블만으로 분류
2. **Linear probe** — CLIP 임베딩 고정 + 선형 분류기만 학습
3. **LoRA fine-tune** — vision encoder의 attention projection에 LoRA 삽입 후 학습

코드 패턴·문서화 규칙은 자매 프로젝트 `~/projects/toy` (시계열 예측/분류)와 동일합니다.

---

## 환경 설치

```bash
# 1) venv
python3 -m venv .venv
source .venv/bin/activate

# 2) PyTorch (GPU 빌드 — CUDA 12.4 기준. CPU only면 --index-url 제거)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124

# 3) 나머지 의존성
pip install -r requirements.txt

# 4) Jupyter 커널 등록
python -m ipykernel install --user --name lmm --display-name "Python (lmm)"
```

> GPU 없이도 zero-shot / linear probe는 돌아갑니다(속도만 느림).
> LoRA fine-tune은 GPU 권장.

---

## 데이터

CIFAR-10은 최초 실행 시 `data/raw/`에 자동으로 받습니다(170MB).
모델 가중치(ViT-B/32, ~600MB)는 HuggingFace 캐시(`~/.cache/huggingface/`)에 저장됩니다.

---

## 노트북 실행 순서

| 파일 | 내용 | 기대 정확도 |
|---|---|---|
| `notebooks/00_overview.ipynb`         | 환경 sanity check + CIFAR-10·CLIP 로드 확인 | — |
| `notebooks/01_clip_zeroshot.ipynb`    | 프롬프트 앙상블 제로샷 분류 | ≥ 88% |
| `notebooks/02_clip_linear_probe.ipynb`| 임베딩 고정 + 선형 분류기 | ≥ 94% |
| `notebooks/03_clip_lora_finetune.ipynb`| LoRA로 vision encoder 튜닝 | ≥ 95% |

각 `.ipynb`에는 같은 이름의 `.md` 페어가 있어 git diff가 읽기 쉽습니다.

---

## 디렉터리 구조

```
LMM/
├── README.md / .ipynb
├── requirements.txt
├── .gitignore
├── doc/
│   └── structure.md / .ipynb      # 모듈·데이터 흐름 상세
├── data/
│   ├── raw/                       # (gitignored) CIFAR-10 캐시
│   └── processed/                 # (gitignored) 캐시된 임베딩 등
├── notebooks/
│   ├── 00_overview.{ipynb,md}
│   ├── 01_clip_zeroshot.{ipynb,md}
│   ├── 02_clip_linear_probe.{ipynb,md}
│   └── 03_clip_lora_finetune.{ipynb,md}
├── src/                           # 재사용 파이썬 모듈
│   ├── vision_data.py
│   ├── vision_clip.py
│   ├── vision_zeroshot.py
│   ├── vision_probe.py
│   ├── vision_lora.py
│   ├── vision_train.py
│   └── vision_eval.py
└── reports/
    └── figures/                   # (PNG만 gitignored) 노트북이 저장하는 결과 그림
```

구조와 모듈별 역할 전체는 `doc/structure.md` 참고.

---

## 트러블슈팅

- **`OSError: [Errno 28] No space left on device`** — HuggingFace 캐시 경로를 디스크
  여유가 있는 곳으로 옮기세요. `export HF_HOME=/path/to/large/disk/.hf`.
- **`CUDA out of memory`** — 노트북 상단의 `BATCH_SIZE`를 줄이세요. LoRA
  fine-tune 기본 128 → 64로.
- **WSL2에서 `RuntimeError: CUDA error: out of memory` (pin_memory thread)** —
  WSL2에서는 DataLoader의 `pin_memory=True` + `num_workers>0` 조합이 가용 GPU
  메모리가 충분해도 종종 실패합니다. 노트북 03의 DataLoader는 이미
  `num_workers=0, pin_memory=False`로 두고 있으니, 새 DataLoader를 추가할 때도
  WSL이라면 같은 설정을 권장합니다. RTX-class에서는 속도 차이 미미.
- **토큰 경고: `The tokenizer is a slow tokenizer...`** — 무시해도 됩니다.
- **LoRA 타깃이 잡히지 않는다는 에러** — `transformers`/`peft` 버전을 확인하세요.
  `requirements.txt`에 명시한 최소 버전 이상이어야 합니다.
