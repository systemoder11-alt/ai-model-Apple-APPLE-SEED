# APPLE SEED 0.1

APPLE SEED는 무작위 초기화한 언어 모델을 직접 학습하는 실험 프로젝트입니다. 기존 Gemini, GPT, GPT-OSS 등의 사전학습 가중치를 사용하지 않습니다.

## 0.1 목표

- 한국어 문자 단위 토크나이저
- Decoder-only Transformer 언어 모델
- PyTorch 기반 학습 및 텍스트 생성
- Google Colab GPU에서 작은 규모의 학습 실험

> 이 버전은 학습 파이프라인을 검증하기 위한 작은 기초 모델입니다. data/train.txt의 샘플만으로는 자연스러운 범용 대화 능력을 기대할 수 없습니다. 의미 있는 성능을 얻으려면 양질의 학습 텍스트가 충분히 필요합니다.

## 프로젝트 구조

- config.py: 모델 및 학습 설정
- tokenizer.py: 문자 단위 토크나이저
- model.py: Transformer 모델
- train.py: 처음부터 학습하고 체크포인트 저장
- generate.py: 저장된 모델로 텍스트 생성
- smoke_test.py: 데이터, 토크나이저, 모델의 빠른 동작 확인
- data/train.txt: 작은 테스트용 한국어 샘플 데이터

## Google Colab에서 실행

1. 저장소의 apple-seed-v0.1 브랜치를 ZIP으로 내려받아 Colab에 업로드하거나, 인증된 GitHub 연결로 가져옵니다.
2. Colab 런타임 유형에서 GPU를 선택합니다.
3. 저장소 폴더에서 아래 명령을 실행합니다.

    pip install -r requirements.txt
    python smoke_test.py
    python train.py
    python generate.py --prompt "안녕하세요. 저는"

Colab 노트북 셀에서는 명령 앞에 !를 붙여 실행할 수 있습니다.

## 학습 데이터 추가

자신이 작성했거나 학습에 사용할 권한을 받은 한국어 텍스트를 data/train.txt에 추가하세요. 개인정보, 비공개 대화, 무단 수집한 콘텐츠는 넣지 마세요.

문자 단위 토크나이저이므로 학습 데이터에 등장하지 않은 글자는 <unk>로 처리됩니다. 새 글자를 추가한 뒤에는 토크나이저를 새로 만들기 위해 모델을 처음부터 다시 학습해야 합니다.

## 주요 설정

기본 설정은 작은 실험을 위한 값입니다.

- Transformer layers: 4
- Attention heads: 4
- Embedding size: 128
- Context length: 128
- Batch size: 32
- Training steps: 500

GPU 메모리가 부족하면 config.py의 batch_size나 block_size를 줄이세요.

## 체크포인트

학습 결과는 checkpoints/seed-v0.1.pt와 checkpoints/tokenizer.json에 저장됩니다. 체크포인트는 Git에 올리지 않도록 설정되어 있습니다.

## 라이선스와 데이터

코드와 모델의 공개 라이선스는 아직 지정하지 않았습니다. 학습에 사용하는 데이터는 직접 작성했거나 사용 허가를 받은 자료여야 합니다.
