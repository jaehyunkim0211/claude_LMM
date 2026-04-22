# 프로젝트 구조 & 파일 역할

LAION-2B로 학습된 공개 CLIP 가중치(`laion/CLIP-ViT-B-32-laion2B-s34B-b79K`)를
이용해 **CIFAR-10** 분류를 세 가지 방식으로 비교하는 비전/멀티모달 실험 템플릿입니다.

데이터 흐름 요약:

```
vision_data  →  vision_clip  ┬→  vision_zeroshot  ─┐
                              ├→  vision_probe     ─┼→  vision_eval
                              └→  vision_lora      ─┘
                                    │
                                    └→  vision_train (공통 학습 루프)
```

---

## 디렉터리 트리

```
LMM/
├── README.md / README.ipynb        # 환경 설치·실행 방법
├── requirements.txt                # 핵심 의존성 (PyTorch 제외)
├── .gitignore                      # .venv, data/raw, reports/figures PNG 제외
├── doc/                            # 코드 구조·설계 문서 (이 폴더)
│   ├── structure.md                # ← 이 파일
│   └── structure.ipynb             # (페어)
├── data/
│   ├── raw/                        # (gitignore) torchvision CIFAR-10 캐시
│   └── processed/                  # (gitignore) 캐시된 임베딩·특징
├── notebooks/
│   ├── 00_overview.ipynb / .md     # 환경 확인 + CIFAR-10·CLIP 로드 sanity check
│   ├── 01_clip_zeroshot.ipynb / .md
│   ├── 02_clip_linear_probe.ipynb / .md
│   └── 03_clip_lora_finetune.ipynb / .md
├── src/                            # 재사용 파이썬 모듈
│   ├── __init__.py
│   ├── vision_data.py
│   ├── vision_clip.py
│   ├── vision_zeroshot.py
│   ├── vision_probe.py
│   ├── vision_lora.py
│   ├── vision_train.py
│   └── vision_eval.py
└── reports/
    └── figures/                    # (gitignore PNG) 노트북이 저장하는 결과 그림
```

---

## 파일별 역할

### 최상위

| 파일 | 역할 |
|---|---|
| `README.md` | 환경 설치(venv, PyTorch GPU, 커널 등록), 노트북 실행 순서, 트러블슈팅. 처음 저장소를 받은 사람이 이것만 읽고 환경을 세팅할 수 있게 유지. |
| `requirements.txt` | 일반 의존성 핀. **PyTorch는 별도 채널(`--index-url`)로 먼저 설치**해야 GPU 빌드가 잡힘 — 여기 포함 안 됨. |
| `.gitignore` | 로컬 venv, 데이터 원본, 생성된 그림, Jupyter 체크포인트 등 커밋 금지 항목. |

### `doc/`

설계·구조 설명 문서. 코드 자체로는 알기 어려운 "왜 이렇게 구성했는가"를 남기는 곳.
새 모듈이 추가되거나 구조가 바뀌면 `structure.md`를 같이 업데이트.

### `data/`

- `raw/` — torchvision CIFAR-10이 자동으로 받는 원본.
- `processed/` — 현재 비어 있음. linear probe용으로 한 번 계산한 이미지 임베딩을
  캐시하고 싶을 때 쓰세요(노트북에서 `torch.save`로 저장 가능).

### `notebooks/`

- `00_overview.ipynb` — **환경 sanity check**. torch GPU 가용 여부, CIFAR-10
  로드(일부 이미지 그리드), CLIP 모델 로드, 단일 이미지에 대한 제로샷 예측.
- `01_clip_zeroshot.ipynb` — 프롬프트 템플릿 앙상블 제로샷 분류.
  `OPENAI_PROMPT_TEMPLATES` 7종 평균 → test set 정확도, confusion matrix.
- `02_clip_linear_probe.ipynb` — CLIP 이미지 임베딩을 한 번만 계산해 캐시 후,
  `nn.Linear(512, 10)` 선형 분류기를 AdamW로 학습.
- `03_clip_lora_finetune.ipynb` — vision encoder의 attention proj에 LoRA 삽입
  → 5 epoch 학습 → 최종 성능 비교 표·막대 그림 저장.

### `src/` — 재사용 모듈

| 파일 | 한 줄 요약 | 주요 심볼 |
|---|---|---|
| `__init__.py` | 패키지 마커. | — |
| `vision_data.py` | CIFAR-10 다운로드/로드 + 클래스 이름·프롬프트 템플릿 상수. | `CIFAR10_CLASSES`, `OPENAI_PROMPT_TEMPLATES`, `fetch_cifar10`, `load_cifar10` |
| `vision_clip.py` | LAION CLIP을 HF `CLIPModel`/`CLIPProcessor`로 로드. 이미지/텍스트 임베딩 래퍼(L2 정규화 포함). | `DEFAULT_MODEL_ID`, `load_clip`, `encode_images`, `encode_texts` |
| `vision_zeroshot.py` | 템플릿 앙상블로 클래스 프로토타입 생성 → 코사인 유사도 기반 예측. | `build_text_prototypes`, `zeroshot_predict` |
| `vision_probe.py` | CLIP 임베딩 위에 `nn.Linear` 학습. 특징 추출·학습을 분리해서 빠르게 반복. | `LinearProbe`, `extract_features`, `fit_linear_probe` |
| `vision_lora.py` | PEFT `LoraConfig` 생성 + vision encoder에 적용. 분류 헤드와 묶은 래퍼. | `make_lora_config`, `CLIPLoRAClassifier`, `freeze_except_lora`, `trainable_params_summary` |
| `vision_train.py` | 공통 학습 루프. AdamW + cosine LR + tqdm + val 평가. | `get_device`, `TrainHistory`, `make_loader`, `train_model`, `predict` |
| `vision_eval.py` | 분류 지표(top-1/top-k), classification report, confusion matrix plot, 접근법별 비교 막대. | `accuracy`, `top_k_accuracy`, `classification_summary`, `plot_confusion_matrix`, `plot_comparison_bars` |

### `reports/figures/`

노트북이 저장하는 PNG 결과. `.gitignore`로 PNG 자체는 커밋되지 않지만,
`.gitkeep`으로 폴더는 유지되어 경로가 항상 존재합니다.

---

## 모듈 간 의존 관계

```
notebook
  ├─ vision_data (독립, torchvision만 의존)
  ├─ vision_clip (transformers)
  ├─ vision_zeroshot ─ uses: vision_clip
  ├─ vision_probe    ─ uses: vision_clip, vision_train
  ├─ vision_lora     ─ uses: peft + transformers (vision_clip에서 로드한 모델을 인자로 받음)
  ├─ vision_train    ─ uses: torch (독립, 특정 모델 클래스를 import하지 않음)
  └─ vision_eval     ─ uses: sklearn + matplotlib/seaborn
```

순환 의존 없음. `vision_train`은 `nn.Module`을 인자로 받으므로 어떤 분류 모델에도
동일하게 쓰입니다(probe든 LoRA든).

---

## 설계 결정 메모

### 왜 LAION CLIP인가 (OpenAI CLIP 아님)

OpenAI CLIP의 학습 데이터(400M image-text)는 **비공개**입니다. 연구 재현·책임 측면에서
데이터·가중치 둘 다 공개된 LAION 쪽을 기본값으로 삼았습니다. 구조·인터페이스는
OpenAI CLIP과 완전히 호환되므로 필요하면 체크포인트 id만 바꾸면 됩니다.

### 왜 HuggingFace CLIPModel (open_clip_torch 아님)

PEFT LoRA는 `nn.Linear` 모듈을 이름으로 찾아 대체합니다. HF CLIPVisionModel의
어텐션은 `q_proj/k_proj/v_proj/out_proj`가 각각 별개의 `nn.Linear`로 되어 있어
LoRA 삽입이 깔끔합니다. 반면 `open_clip_torch`는 PyTorch 표준 `MultiheadAttention`을
써서 q/k/v가 `in_proj_weight`에 패킹돼 있어 LoRA 적용이 까다롭습니다.

### 왜 LoRA (full fine-tune 아님)

CIFAR-10처럼 작은 데이터에 550M 파라미터를 전부 업데이트하는 건 과적합·메모리
양쪽에서 낭비입니다. LoRA는 학습 파라미터를 1% 미만으로 줄이면서도 유사한 성능을
냅니다. 기본 `r=8, alpha=16`에서 학습 가능 파라미터는 수만~수십만 개 수준.

### md ↔ ipynb 페어

이 프로젝트의 모든 `.md` 파일에는 같은 이름의 `.ipynb` 페어가 있습니다(루트 규칙).
`.md`는 github에서 읽기 편하고, `.ipynb`는 jupyter에서 바로 실행 가능. 편집할 때
둘을 같이 갱신하세요.

---

## 기여 규칙

- 새 `.py` 파일을 만들 때 **파일 상단에 module docstring**(이 파일이 무엇을 하는지 +
  "파일 구조" 번호 목록)을 반드시 쓴다.
- 모든 public 함수·클래스에 docstring(역할·인자·반환·부작용)을 쓴다.
- 구조가 변경되면 **이 `structure.md`도 같은 커밋에서** 갱신한다.
- 노트북에는 복잡한 로직을 두지 말고 `src/`로 뽑아내 테스트·재사용 가능하게 유지한다.
- `.md`를 갱신하면 같은 이름의 `.ipynb`도 같이 갱신해 페어를 유지한다.
