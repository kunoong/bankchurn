import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# ML 라이브러리
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, roc_auc_score
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
import joblib

# 1. 데이터 로드
# 파일명이 정확히 일치해야 합니다.
try:
    df = pd.read_csv('Churn_Modelling (1).csv')
    print("✅ 데이터 로드 성공!")
except FileNotFoundError:
    print("❌ 'Churn_Modelling (1).csv' 파일을 찾을 수 없습니다. 폴더 위치를 확인하세요.")

# 2. 불필요한 변수 제거 및 전처리
df = df.drop(['RowNumber', 'CustomerId', 'Surname'], axis=1)

# 3. 데이터 분할 (Train/Test 7:3)
X = df.drop('Exited', axis=1)
y = df['Exited']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=2025, stratify=y)

# 4. ML 파이프라인 구축 (전처리 + SMOTE + RandomForest)
numeric_features = ['CreditScore', 'Age', 'Tenure', 'Balance', 'NumOfProducts', 'EstimatedSalary']
categorical_features = ['Geography', 'Gender', 'HasCrCard', 'IsActiveMember']

# 수치형은 표준화, 범주형은 원핫인코딩 처리
preprocessor = ColumnTransformer(
    transformers=[
        ('num', StandardScaler(), numeric_features),
        ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_features)
    ])

# 데이터 불균형 문제를 SMOTE로 해결하는 파이프라인 (엔지니어링 핵심 포인트)
model_pipeline = ImbPipeline(steps=[
    ('preprocessor', preprocessor),
    ('smote', SMOTE(random_state=2025)),
    ('classifier', RandomForestClassifier(n_estimators=100, random_state=2025))
])

# 5. 모델 학습 및 평가
print("🚀 모델 학습 시작...")
model_pipeline.fit(X_train, y_train)
y_pred = model_pipeline.predict(X_test)
y_prob = model_pipeline.predict_proba(X_test)[:, 1]

print("\n### [성능 평가 결과] ###")
print(classification_report(y_test, y_pred))
print(f"ROC-AUC Score: {roc_auc_score(y_test, y_prob):.4f}")

# 6. 변수 중요도(Feature Importance) 시각화
ohe_cols = model_pipeline.named_steps['preprocessor'].transformers_[1][1].get_feature_names_out(categorical_features)
all_cols = numeric_features + list(ohe_cols)
importances = model_pipeline.named_steps['classifier'].feature_importances_
feature_imp = pd.Series(importances, index=all_cols).sort_values(ascending=False)

plt.figure(figsize=(10, 6))
sns.barplot(x=feature_imp.head(10), y=feature_imp.head(10).index, palette='viridis')
plt.title('Top 10 Feature Importances (Bank Churn)')
plt.xlabel('Importance')
plt.ylabel('Features')
plt.show()

# 7. 모델 저장 (향후 서빙용)
joblib.dump(model_pipeline, 'bank_churn_model.pkl')
print("\n✅ 분석 완료! 'bank_churn_model.pkl' 파일이 생성되었습니다.")