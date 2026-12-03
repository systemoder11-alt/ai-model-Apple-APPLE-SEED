# APPLE SEED 0.3

APPLE SEED는 작은 Decoder-only Transformer 언어 모델을 직접 학습하는 실험 프로젝트입니다. 외부 사전학습 가중치를 사용하지 않습니다.

## 0.3 변경 사항

- 한국어 학습 데이터 준비 스크립트 추가
- maywell/korean_textbooks에서 필요한 일부 샘플만 스트리밍 방식으로 수집
- tiny-textbooks, claude_evol, ko_wikidata 세 가지 하위 데이터만 사용
- 중복 제거 및 텍스트 정리
- 모델 문맥 길이와 임베딩 크기 조정
- 0.3 전용 체크포인트 경로 사용

## 실행 순서

```bash
pip install -r requirements.txt
python prepare_data.py
python smoke_test.py
python train.py
python generate.py --prompt "안녕하세요. 저는"
```

Colab 셀에서는 각 명령 앞에 `!`를 붙여 실행할 수 있습니다.

## 데이터

기본 수집량은 tiny-textbooks 1,200개, claude_evol 500개, ko_wikidata 500개입니다. 전체 데이터셋 6.8GB를 통째로 받지 않고, Hugging Face streaming으로 각 하위 데이터의 일부만 순회합니다.

원본 데이터셋: https://huggingface.co/datasets/maywell/korean_textbooks

라이선스: Apache-2.0. 데이터셋 작성자는 학습 목적에 맞게 추가 가공한 뒤 사용하도록 안내합니다. 이 프로젝트에서는 짧은 텍스트 정리, 길이 제한, 중복 제거를 수행합니다.

## 주요 설정

- Context length: 192
- Transformer layers: 4
- Attention heads: 4
- Embedding size: 160
- Batch size: 16
- Training steps: 4,000

## 체크포인트

학습 결과는 `checkpoints/seed-v0.3.pt`와 `checkpoints/tokenizer.json`에 저장됩니다.

0.3은 학습 데이터와 토크나이저가 바뀌므로 이전 버전 체크포인트와 호환되지 않습니다. 새 데이터로 처음부터 학습해야 합니다.

## 주의

모델은 작은 실험용이며, 데이터 일부만 학습했다고 일반적인 대화 능력이 보장되지는 않습니다. 학습 후 동일한 테스트 문장으로 결과를 비교하세요.
