# Stroke Risk Prediction | 뇌졸중 위험 예측

**Seojeong Kim (김서정)** · Machine-learning classification on health data · The starting point of a rehabilitation-robot portfolio

## Overview | 개요

**English.** This project revisits the method from my 2024 conference paper (Korean Institute of Communications and Information Sciences, KICS; published under my former name, Kim Jeongeun): logistic regression, random forest and XGBoost with undersampling. I applied it to the Kaggle Stroke Prediction Dataset and extended it with class weighting, SMOTE, threshold tuning, SHAP interpretation and an analysis of missed patients. The goal is to find people at high stroke risk from basic health information, and to understand **which patients the model misses**.

**한국어.** 2024 한국통신학회(KICS) 하계종합학술발표회 논문(구 이름 김정은으로 발표)에서 쓴 방법, 즉 로지스틱 회귀·랜덤포레스트·XGBoost 비교와 언더샘플링을 캐글 뇌졸중 데이터에 다시 적용했습니다. 여기에 클래스 가중치·SMOTE 비교, 임계값 조정, SHAP 해석, 놓친 환자 분석까지 넓혔습니다. 목표는 기본 건강 정보로 뇌졸중 위험이 높은 사람을 찾고, **어떤 환자를 놓치는지**까지 살펴보는 것입니다.

In a screening model, missing a patient (false negative) is the most costly error, so the evaluation focuses on **recall** (share of actual patients found) and **PR-AUC**, not accuracy.
선별 모델에서는 환자를 놓치는 것(거짓 음성)이 가장 큰 손해입니다. 그래서 정확도가 아니라 **재현율**과 **PR-AUC**를 중심으로 평가했습니다.

![Tableau dashboard (EN)](images/dashboard_en.png)

## Dashboards and posts | 대시보드와 게시물

| | Link |
|---|---|
| Tableau Public (한국어) | https://public.tableau.com/views/_17973227457940/sheet4 |
| Tableau Public (English) | https://public.tableau.com/views/StrokeRiskPredictionEN/sheet4 |
| LinkedIn post (한국어) | https://www.linkedin.com/posts/seojeong-kim-0b991b2a4_tableau-svaupqrxgruf-qzustwtpsrxasol-share-7538525388633931776-115S/ |
| LinkedIn post (English) | https://www.linkedin.com/feed/update/urn:li:activity:7538714650369048576/ |
| Tableau Public profile | https://public.tableau.com/app/profile/.28237968 |

## Data | 데이터

- Source | 출처: [Kaggle Stroke Prediction Dataset](https://www.kaggle.com/datasets/fedesoriano/stroke-prediction-dataset) (`data/healthcare-dataset-stroke-data.csv`)
- 5,110 rows × 12 columns. One row with gender "Other" was removed, leaving **5,109 people**. | 5,110명 × 12열에서 성별 "Other" 1명을 빼 **5,109명**으로 분석
- **249 stroke patients (4.9%)**: strongly imbalanced. | 뇌졸중 환자 **249명 (4.9%)**, 심한 불균형
- Features | 변수: gender, age, hypertension, heart disease, ever married, work type, residence type, average glucose level, BMI, smoking status
- BMI is missing for 201 people; their stroke rate is 19.9%, far above the 4.3% of people with BMI recorded. Missing BMI was filled with the training-fold median and a "BMI missing" flag was added. | BMI 결측 201개, 결측자의 뇌졸중 비율 19.9% (기록 있는 사람 4.3%). 학습 폴드 중앙값으로 채우고 결측 표시 열 추가

| Age group 나이대 | Stroke rate 뇌졸중 비율 |
|---|---|
| Under 20 / 20s–30s / 40s | 0.2% / 0.5% / 1.6% |
| 50s / 60s | 5.8% / 7.6% |
| 70s / 80+ | 16.5% / 21.5% |
| Hypertension yes / no | 13.3% / 4.0% |
| Heart disease yes / no | 17.0% / 4.2% |

## Method | 방법

- Preprocessing | 전처리: numeric features imputed with the median and standardized; categorical features one-hot encoded. All preprocessing and resampling were done **inside the training folds only** to avoid leakage. 모든 전처리와 리샘플링은 학습 폴드 안에서만 수행
- Models × imbalance handling | 모델 × 불균형 처리: logistic regression, random forest, XGBoost × none, random undersampling, class weights, SMOTE (12 combinations)
- Evaluation | 평가: stratified 5-fold cross-validation, out-of-fold predictions
- Threshold tuning | 임계값 조정: nested procedure targeting recall 0.80 and 0.90, with the threshold chosen on an inner cross-validation separated from the outer fold
- Interpretation | 해석: SHAP feature importance; failure analysis of false negatives

Predicting "no stroke" for everyone already gives 95.13% accuracy while finding no patients, which is why accuracy is not the headline metric.
모두 "뇌졸중 없음"이라고 찍기만 해도 정확도는 95.13%가 나오지만 환자는 한 명도 찾지 못합니다. 그래서 정확도를 앞세우지 않았습니다.

## Key results | 주요 결과

- **Best model: logistic regression with class weights**: ROC-AUC **0.8472**, PR-AUC 0.2077 (random baseline 0.0487), recall **0.7871**, precision 0.1385, F1 0.2356 at threshold 0.5.
  **최고 모델: 로지스틱 회귀 + 클래스 가중치**, ROC-AUC 0.8472, 재현율 0.7871
- **Imbalance handling matters more than model choice.** Without it, recall was 0.00–0.04; undersampling raised recall to 0.76–0.82. | 불균형 처리 없이는 재현율 0.00~0.04, 언더샘플링으로 0.76~0.82
- **Threshold tuning:** targeting 90% recall reached recall 0.8956 and precision 0.1094, finding 223 of 249 patients at the cost of more false alarms. | 목표 재현율 0.90에서 재현율 0.8956, 249명 중 223명 발견
- **SHAP:** age is by far the strongest factor (mean |SHAP| **1.51**), followed by work type, smoking, sex, hypertension, missing BMI and glucose. | 나이가 가장 큰 변수(평균 |SHAP| 1.51), 다음은 직업, 흡연, 성별, 고혈압, BMI 결측, 혈당
- **Failure analysis:** missed patients are younger (median age 51.5 vs 75.0 for detected patients). All 20 stroke patients under 50 were missed, and 38 of 52 missed patients had no hypertension, heart disease or high glucose. | 놓친 환자는 젊고(나이 중앙값 51.5세), 50세 미만 환자 20명은 모두 놓침
- **Limitations:** few positive cases, low precision (screening use only), no external validation, probabilities not calibrated. | 환자 수 적음, 정밀도 낮음(선별 용도), 외부 검증 없음

![Model comparison](figures/08_model_comparison.png)
![SHAP importance](figures/14_shap_importance.png)

### Model × imbalance handling (stratified 5-fold CV, threshold 0.5)

| Model | Imbalance handling | ROC-AUC | PR-AUC | Recall | Precision | F1 |
|---|---|---|---|---|---|---|
| **Logistic regression** | **Class weights** | **0.8472** | **0.2077** | **0.7871** | **0.1385** | **0.2356** |
| Logistic regression | SMOTE | 0.8425 | 0.2075 | 0.7751 | 0.1387 | 0.2354 |
| Logistic regression | Undersampling | 0.8371 | 0.1827 | 0.7992 | 0.1325 | 0.2273 |
| Random forest | None | 0.8206 | 0.1832 | 0.0040 | 0.2000 | 0.0079 |
| Random forest | Undersampling | 0.8154 | 0.1586 | 0.8233 | 0.1259 | 0.2184 |
| Logistic regression | None | 0.8465 | 0.2044 | 0.0120 | 0.2308 | 0.0229 |
| XGBoost | None | 0.8351 | 0.1999 | 0.0442 | 0.4400 | 0.0803 |
| XGBoost | Undersampling | 0.8018 | 0.1454 | 0.7590 | 0.1172 | 0.2030 |
| XGBoost | Class weights | 0.8259 | 0.1965 | 0.6185 | 0.1482 | 0.2391 |

## Next step | 다음 단계

Gait analysis and wearable/orthosis devices for rehabilitation, then a camera-driven robot hand that imitates human hand motion.
재활 단계의 보행 분석과 보조기·착용형 기기, 이어서 사람의 손동작을 따라 하는 로봇 손으로 이어집니다. (see the companion repository "rehab-orthosis-exoskeleton-trends")

## Folder structure | 폴더 구조

```
.
├── README.md
├── stroke_prediction.ipynb     # full analysis notebook with saved outputs | 전체 분석 노트북
├── build_nb.py                 # script that builds the notebook | 노트북 생성 스크립트
├── data/                       # Kaggle source data | 원본 데이터
├── results/                    # model, threshold, SHAP, failure-analysis results | 결과 CSV
├── figures/                    # 15 charts (PNG) | 그림 15개
├── images/                     # Tableau dashboard screenshots (EN, KO) | 대시보드 화면
└── tableau/                    # Tableau data (KO) and tableau/en/ (EN CSV + workbook)
```

## How to run | 실행 방법

```bash
pip install pandas numpy scikit-learn imbalanced-learn xgboost shap matplotlib seaborn jupyter nbformat
jupyter nbconvert --to notebook --execute --inplace stroke_prediction.ipynb
# or rebuild the notebook: python build_nb.py
```
