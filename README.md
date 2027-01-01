<p align="center">
  <img src="assets/diagrams/product.ko.svg" alt="Aether-8B-A500M · 전체 8.002B, 토큰당 활성 약 499M, 디코더 32층" width="100%">
</p>

<p align="center">
  <a href="README.en.md">English</a> ·
  <a href="#빠른-시작">빠른 시작</a> ·
  <a href="#모델-구조">모델 구조</a> ·
  <a href="#학습-파이프라인">학습</a> ·
  <a href="#평가와-내보내기">평가</a> ·
  <a href="ARCHITECTURE.md">기술 설계</a>
</p>

**Aether-8B-A500M**은 한국어 중심의 희소 전문가 혼합(MoE) 언어 모델 연구 프로젝트입니다. 하나의 디코더 구조로 사전학습과 지도 미세조정(SFT)을 진행하고, 응답 안에서 검증과 수정을 학습하도록 설계했습니다.

> **연구 단계** · 학습된 8B 가중치는 저장소에 포함되어 있지 않습니다. 축소 실험의 검증기는 틀린 초안의 75~79%를 그대로 통과시켰고, 수정으로 정답률이 오르지 않았습니다. 안정적인 자가수정과 8B 품질은 아직 확인되지 않았습니다.

## 빠른 시작

Python 3.11 이상을 설치하고 저장소 루트에서 실행합니다. 학습에는 GPU 메모리, 충분한 디스크 공간과 인터넷 연결이 필요합니다.

```powershell
python -m pip install -e .
python -m aether test
python -m aether train --dry-run
```

`test`는 다운로드 없이 작은 모델과 학습, 캐시, 데이터, 체크포인트를 검사합니다. `--dry-run`은 학습 계획을 확인합니다.

실제 학습을 시작하려면 다음을 실행합니다.

```powershell
python -m aether train
```

기본 사전학습 토큰 파일은 약 **197GB**입니다. 데이터 준비 중 임시 파일과 체크포인트, 옵티마이저 상태에 추가 공간이 필요합니다. 다중 GPU 및 CPU 오프로딩 설정에는 CUDA와 NCCL을 지원하는 환경이 필요합니다.

학습 완료 후 질문을 입력합니다.

```powershell
python -m aether chat "한국어로 광합성을 설명해 줘."
```

기본 경로는 `checkpoints/sft/model.pt`와 `tokenizer/tokenizer.json`입니다. 가중치와 해당 토크나이저를 함께 보관하세요.

## 모델 구조

<p align="center">
  <img src="assets/diagrams/model.ko.svg" alt="토큰 임베딩, 32개 디코더 블록, 출력 헤드의 구조" width="100%">
</p>

| 구성 | 기본값 |
| --- | --- |
| 전체 파라미터 | 8,001,801,985개 · 검증 사용 시 |
| 토큰당 활성 파라미터 | 약 499M |
| 디코더 | 32층 · 은닉 차원 1,280 |
| 어텐션 | GQA · Q 10개 / KV 2개 · RoPE |
| 전문가 | 층당 라우팅 108개 중 2개 선택 + 공통 1개 |
| 어휘 | 65,536개 · 임베딩 랭크 1,024 |
| 문맥 길이 | 기본 학습 2,048 · 설정상 최대 8,192토큰 |

라우터가 토큰별 전문가를 선택하고 공통 전문가가 함께 연산합니다. 입력과 출력은 어휘 가중치를 공유합니다. 자세한 설계와 메모리 계산은 [기술 설계](ARCHITECTURE.md)를 참고하세요.

## 응답 내부 검증

<p align="center">
  <img src="assets/diagrams/verify-revise.ko.svg" alt="초안 생성 후 검증 경계에서 종료 또는 수정을 선택하는 흐름" width="100%">
</p>

검증기는 앞 문맥의 근거를 다시 참조하고 검증 경계에서 종료 또는 수정 토큰의 예측에 관여합니다. 수정은 같은 응답 흐름에서 이어집니다. 실제 효과는 별도 검증이 필요합니다.

## 학습 파이프라인

<p align="center">
  <img src="assets/diagrams/training.ko.svg" alt="토크나이저, 사전학습, SFT, 평가 단계" width="100%">
</p>

| 단계 | 기본 계획 |
| --- | --- |
| 토크나이저 | 한국어 FineWeb-2·영어 FineWeb 표본으로 학습 |
| 사전학습 | 한국어·영어 토큰 수 균형 혼합 · 약 98.256B 다음 토큰 예측 |
| SFT | 5,000 업데이트 · 160,000회 추출 |
| 평가 | HAE-RAE 한국어 정의 매칭 · 별도 검증 자료 |

SFT는 한국어 지시, 글쓰기, 대화, 번역, 독해, 수학, 코드와 검증 사례를 섞습니다. 데이터 출처와 이용 조건은 [데이터 목록](data/sources.yaml)에 있습니다. 전체 데이터 준비와 8B GPU 학습은 아직 검증하지 않았습니다.

<p align="center">
  <img src="assets/diagrams/mixture.ko.svg" alt="기본 SFT 160,000회 추출의 분야별 구성" width="100%">
</p>

<details>
<summary><strong>학습 옵션과 재개</strong></summary>

```powershell
python -m aether train pretraining --dry-run
python -m aether train sft --dry-run
python -m aether train pretraining --resume
```

기존 출력은 보호됩니다. 재개할 때는 같은 설정과 데이터 매니페스트가 필요합니다. 데이터 준비만 중단됐다면 `--resume-data`로 이어서 준비할 수 있습니다. `--pre-steps`, `--target-tokens`, `--sft-steps`, `--sft-epochs`로 예산을 조정할 수 있습니다.

<p align="center">
  <img src="assets/diagrams/memory.ko.svg" alt="CPU 오프로딩 시 GPU, 호스트 RAM, 저장 장치의 역할" width="100%">
</p>

`--low-vram`은 길이 512와 CPU 오프로딩을 사용합니다. 전체 상태에 100GB 이상의 RAM이 필요할 수 있고 CPU/GPU 전송 때문에 기본 150만 스텝은 대부분의 장비에서 실용적이지 않습니다. 짧은 점검에는 `--pre-steps` 또는 `--target-tokens`로 규모를 줄이세요.

</details>

## 평가와 내보내기

```powershell
python -m aether evaluate --benchmark haerae
python -m aether export hf
```

평가에는 학습된 체크포인트가 필요합니다. HAE-RAE는 [데이터 목록](data/sources.yaml)에 명시된 조건에 따라 비상업적 평가용으로 사용합니다. HF 내보내기는 로컬 Transformers 번들을 생성합니다.

<details>
<summary><strong>추가 명령</strong></summary>

```powershell
python -m aether evaluate --benchmark perplexity --data work/ko-validation.jsonl
python -m aether export ollama --gguf path/to/compatible.gguf
python -m aether help
```

Perplexity 입력은 별도로 분리한 validation 또는 test JSONL입니다. Ollama 명령은 호환 GGUF가 이미 있을 때 Modelfile을 작성합니다.

</details>

## 소규모 파일럿

8B를 학습하기 전에 GPU 한 대에서 구조를 점검하는 축소 실험입니다. 같은 모델 코드, 옵티마이저 구성과 학습률 스케줄로 축소 MoE와 토큰당 활성 FFN 폭을 맞춘 dense 모델을 같은 데이터로 학습하고 비교합니다.

```powershell
python -m experiments.pilot_data --out work/pilot
python -m experiments.pilot_train --arch moe --out work/pilot/moe
python -m experiments.pilot_train --arch dense --out work/pilot/dense
```

`pilot_data`는 FineWeb-2 한국어와 FineWeb 영어에서 언어별로 학습 3천만 토큰과 검증 100만 토큰을 받고 어휘 16,384개 토크나이저를 학습합니다. 검증 문서는 학습 문서와 겹치지 않습니다. `pilot_train`은 한국어·영어를 반씩 섞은 배치로 학습 데이터를 한 번 훑고 언어별 검증 loss, 전문가 사용 분포와 처리량을 출력 폴더의 `result.json`에 기록합니다.

RTX 5090 Laptop(24GB)에서 시드 1개로 실행한 결과입니다. 두 모델 모두 길이 512, 배치 32, 3,669스텝, 최대 학습률 6e-4를 사용했습니다.

| | MoE | dense |
| --- | ---: | ---: |
| 구성 | 8층 · 은닉 512 · 전문가 64개 중 2개 + 공통 1개 | 8층 · 은닉 512 · FFN 폭 960 |
| 전체 / 토큰당 활성 파라미터 | 1.97억 / 2,622만 | 2,597만 / 2,597만 |
| 한국어 / 영어 검증 loss | **4.42** / **4.29** | 4.62 / 4.45 |
| 처리량 | 8.4만 토큰/초 | **12.3만 토큰/초** |
| 학습 시간 · 최대 GPU 메모리 | 12.0분 · 7.1GiB | **8.2분 · 4.2GiB** |

같은 토큰 수에서는 MoE의 검증 loss가 낮고, dense의 최종 loss에 학습량의 약 65%에서 도달했습니다. 하지만 전문가 분배 때문에 1.5배 느려서 dense가 끝난 시간(약 2,500스텝)의 MoE 한국어 loss는 4.59로 dense와 비슷했습니다. 전문가 사용 분포의 정규화 엔트로피는 0.96이었습니다. 시드 1개, 파라미터당 약 2토큰의 짧은 실험이므로 8B 품질이나 응답 내부 검증의 효과는 판단할 수 없습니다.

### 자가검증 파일럿

위 MoE 가중치에서 SFT를 두 번 진행하고 비교합니다. `verify`는 문제마다 정답, 오답 후 수정, 검증기 전용 행까지 6행을 모두 학습합니다. `plain`은 정답 행만 학습해 검증기 라벨이 없습니다. 두 조건 모두 [검증 과제](data/verified_tasks.py)의 산수·Python 2,000문제와 기록 복사 1,000문제, 400스텝, 배치 32를 사용했습니다. 평가는 학습에 없던 문제 100개씩입니다.

```powershell
python -m experiments.pilot_verify --conditions verify plain --seeds 42 --lookup 0 --eval-cases 100
```

| 평가 세트 · 조건 | 검증기 AUROC | 정답 초안 거절 | 오답 초안 통과 | 첫 초안 정답률 | 최종 정답률 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 산수(학습 범위) · verify | 0.61 | 13% | 75% | 11% | 11% |
| 산수(새 범위) · verify | 0.58 | 10% | 79% | 5% | 5% |
| 기록 복사 · verify | 0.45 | 29% | 77% | 100% | 100% |
| 산수(학습 범위) · plain | 0.49 | 13% | 93% | 15% | 0% |
| 기록 복사 · plain | 0.53 | 41% | 67% | 100% | 0% |

검증 학습은 산수에서 약한 구분력(AUROC 0.58~0.61)만 만들었고 복사 과제에서는 무작위 수준이었습니다. 오답 초안의 약 4분의 3을 통과시켰고, 수정(응답의 20~29%)은 정답률을 올리지 못했습니다. `plain` 모델은 검사 토큰 뒤의 EOS를 학습하지 못해 최종 정답률이 0%가 됐습니다. 이는 검증 능력이 아니라 프로토콜 실패를 잰 것이므로, 공정한 비교는 `nocheck`와 해야 합니다. 또 산수의 첫 초안 정답률이 5~15%로 낮아, 모델이 풀지 못하는 문제를 판정하게 한 셈입니다. 검증기는 첫 초안 정답률이 대략 30~70%인 과제에서 재야 의미가 있습니다. 작은 모델과 짧은 SFT의 결과이므로 큰 규모에서는 다시 측정해야 합니다.

## 문서

- [기술 설계 및 학습 상세](ARCHITECTURE.md)
- [데이터 출처와 이용 조건](data/sources.yaml)
- [English README](README.en.md)
- [MIT 라이선스](LICENSE)
