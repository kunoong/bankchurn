# bankchurn

은행 고객 이탈(churn) 예측 모델. 이탈 고객이 전체의 약 20% 뿐이라 SMOTE 로
불균형을 보정한 RandomForest 파이프라인을 학습하고, 어떤 변수가 이탈을
설명하는지 본다.

## 요구 사항

- Python 3.10 이상
- `pip install -r requirements.txt`

## 실행

```bash
pip install -r requirements.txt
python train.py --data data/churn.csv --out artifacts/
```

끝나면 `artifacts/` 에 두 개가 생긴다.

- `model.joblib` — 전처리부터 분류기까지 통째로 직렬화한 파이프라인
- `feature_importance.png` — 변수 중요도 상위 10개

## 데이터

`data/churn.csv` (10,000행). 컬럼은 신용점수·국가·성별·나이·거래기간·잔액·
보유상품수·카드보유·활성회원·추정소득이고, 라벨은 `Exited` 다.
`RowNumber`, `CustomerId`, `Surname` 은 식별자라 학습에서 제외한다.

## 결과

7:3 층화 분할, `random_state=2025` 기준이다.

| 지표 | 값 |
|------|-----|
| ROC-AUC | 0.8467 |
| Accuracy | 0.856 |

중요도 상위는 `Age`, `EstimatedSalary`, `Balance`, `NumOfProducts` 순이다.
나이와 보유 상품 수가 이탈 설명력의 대부분을 차지한다.

## 설계 메모

- SMOTE 를 `imblearn.Pipeline` **안에** 넣었다. 파이프라인 밖에서 미리
  오버샘플링하면 합성 샘플이 검증 데이터로 새서 성능이 부풀려진다.
- 범주형은 `handle_unknown="ignore"` 로 인코딩한다. 서빙 때 학습에 없던
  값이 들어와도 죽지 않게 하기 위함이다.
- 학습 산출물(`artifacts/`)은 커밋하지 않는다. `train.py` 를 돌리면 다시 나온다.

## 한계

- 단일 분할 1회 평가라 성능 수치에 신뢰구간이 없다. 반복 교차검증으로
  바꾸는 것이 다음 할 일이다.
- 하이퍼파라미터를 탐색하지 않은 기본값(`n_estimators=100`)이다.

## 구조

```
├── data/churn.csv   # 입력 데이터
├── train.py         # 학습 + 평가 + 저장
└── requirements.txt
```
