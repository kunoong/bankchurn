# 🏦 Financial Customer Churn Prediction & Analytics Pipeline
> **데이터 불균형 해결을 위한 SMOTE 기법 적용 및 비즈니스 리텐션 전략 도출**

## 📌 Project Architecture
* **데이터 기반 의사결정**: 1만 건의 뱅킹 데이터를 활용하여 이탈 핵심 변수를 식별하고 예측 모델 구축
* **End-to-End 파이프라인**: R을 통한 통계적 EDA 성과를 Python Scikit-learn 기반의 확장 가능한 ML 파이프라인으로 전환
* **성능 지표**: Random Forest Classifier 최적화를 통해 **AUC 0.8467** 및 **Accuracy 85.6%** 달성

## 🛠 Engineering Points
* **Class Imbalance Handling**: 이탈 고객 비율(약 20%)이 낮은 데이터 특성을 고려하여 **SMOTE(Synthetic Minority Over-sampling Technique)** 기법 적용
* **Feature Engineering**: Feature Importance 분석을 통해 **Age(나이)**, **Estimated Salary(추정 소득)** 등이 이탈 의사결정에 미치는 영향력 정량화
* **Model Persistency**: 학습된 파이프라인을 `joblib`을 통해 직렬화(`bank_churn_model.pkl`)하여 API 서빙 환경 구축 대비

## 📊 Business Insights (Prescriptive Analysis)
* **High-Risk Segment**: K-means 군집 분석 결과, 이탈률 44.2%를 기록한 **'Silver Rich(고소득 시니어)'** 계층을 핵심 관리 대상으로 정의
* **Action Plan**:
    1. **VIP 시니어 케어**: 고소득 중장년층 대상의 은퇴 자산 관리 및 세무 상담 서비스 강화 제언
    2. **금융 상품 최적화**: 보유 상품 수 증가에 따른 관리 복잡도가 이탈로 이어지는 패턴을 분석하여 'Simple Portfolio' 전략 제안

## 💻 Environment
* **Language**: Python 3.x, R
* **Libraries**: Scikit-learn, Imbalanced-learn, Pandas, Seaborn
