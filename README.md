# APPLE SEED 0.4

APPLE SEED는 작은 Decoder-only Transformer 언어 모델을 직접 학습하는 실험 프로젝트입니다. 외부 사전학습 가중치를 사용하지 않습니다.

## 0.4 변경 사항

- 6개 Transformer layer, 8개 attention head, 256 embedding으로 모델 확장
- 문맥 길이 256으로 확장
- 학습 8,000 steps, warmup 및 cosine learning-rate decay 적용
- 검증 손실이 가장 낮은 best checkpoint 별도 저장
- 한국어 비율, 중복, 제어문자, 반복 문자 등을 고려한 데이터 정리
- 0.3의 데이터·체크포인트·토크나이저를 덮어쓰지 않도록 경로 분리
- 생성 시 top-k와 nucleus(top-p) sampling 지원

## 실행 순서

```bash
pip install -r requirements.txt
python prepare_data.py
python smoke_test.py
python train.py
python generate.py --prompt "대한민국의 수도는" --max-new-tokens 100
```

Kaggle Notebook에서는 명령 앞에 `!`를 붙입니다.

## 데이터

maywell/korean_textbooks 데이터셋의 tiny-textbooks, claude_evol, ko_wikidata 하위 데이터에서 일부 샘플을 streaming 방식으로 수집합니다. 한국어 비율이 낮은 샘플과 중복 샘플을 제외하고, 텍스트를 정리합니다.

원본: https://huggingface.co/datasets/maywell/korean_textbooks

라이선스: 데이터셋 카드에 기재된 Apache-2.0. 데이터셋 원본의 이용 조건을 확인하고 출처를 유지하세요.

주의: 현재 수집 스크립트는 일반 텍스트 언어 모델 학습용입니다. 검증된 실제 질문·답변 쌍 데이터로 별도 instruction fine-tuning을 수행하는 구성은 아직 포함하지 않습니다.

## 주요 설정

- Context length: 256
- Transformer layers: 6
- Attention heads: 8
- Embedding size: 256
- Batch size: 16
- Training steps: 8,000
- Learning rate: 1.5e-4 → 2e-5 (warmup + cosine decay)

## 체크포인트

- 최종 모델: `checkpoints/seed-v0.4.pt`
- 검증 손실 기준 최고 모델: `checkpoints/seed-v0.4-best.pt`
- 토크나이저: `checkpoints/tokenizer-v0.4.json`
- 학습 데이터: `data/train-v0.4.txt`

0.3 체크포인트와 토크나이저는 그대로 유지됩니다. 0.4는 새 설정과 데이터 경로를 사용하므로 처음부터 학습해야 합니다.

## 평가

학습 완료 후 0.3과 0.4에 동일한 프롬프트를 입력하고 생성 품질과 validation loss를 함께 비교하세요. 낮은 validation loss만으로 대화 능력이 보장되지는 않습니다.
