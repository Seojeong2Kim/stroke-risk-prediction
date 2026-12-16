import nbformat as nbf
nb = nbf.v4.new_notebook()
C = []
def md(s): C.append(nbf.v4.new_markdown_cell(s.strip()))
def code(s): C.append(nbf.v4.new_code_cell(s.strip()))

md('''
# 포트폴리오 1: 뇌졸중 위험 예측 (캐글 Stroke Prediction Dataset)

**김서정** | 2024 한국통신학회(KICS) 하계종합학술발표회 논문의 방법(로지스틱 회귀 · 랜덤포레스트 · XGBoost + 언더샘플링)을 다시 쓰고 넓힌 프로젝트

- 데이터: [Kaggle Stroke Prediction Dataset](https://www.kaggle.com/datasets/fedesoriano/stroke-prediction-dataset) (5,110명, 뇌졸중 249명 ≈ 4.9%)
- 목표: 뇌졸중 환자를 **놓치지 않고** 찾아내는 것. 그래서 정확도보다 재현율(recall), PR-AUC를 중심으로 봅니다.
- 흐름: 데이터 확인 → 탐색적 분석(시각화) → 전처리 → 3개 모델 × 4가지 불균형 처리 → 5겹 교차검증 → 임계값 조정 → SHAP 해석 → 놓친 환자(거짓 음성) 분석
''')

md('## 0. 준비')
code('''
import warnings, os
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
import matplotlib.pyplot as plt, matplotlib.font_manager as fm, seaborn as sns

# 한글 글꼴 (나눔고딕)
for f in fm.findSystemFonts():
    if "NanumGothic" in f:
        fm.fontManager.addfont(f)
plt.rcParams["font.family"] = "NanumGothic"
plt.rcParams["axes.unicode_minus"] = False
sns.set_theme(style="whitegrid", font="NanumGothic")

SEED = 42
FIG = "figures"; RES = "results"; TAB = "tableau"
for d in (FIG, RES, TAB):
    os.makedirs(d, exist_ok=True)

def save(fig, name):
    fig.savefig(f"{FIG}/{name}.png", dpi=150, bbox_inches="tight")
''')

md('## 1. 데이터 불러오기와 확인')
code('''
df = pd.read_csv("data/healthcare-dataset-stroke-data.csv")
print("행, 열:", df.shape)
print(df["stroke"].value_counts().to_dict(), "→ 뇌졸중 비율 %.2f%%" % (df.stroke.mean()*100))
df.head()
''')
code('''
info = pd.DataFrame({"자료형": df.dtypes.astype(str), "결측": df.isna().sum(), "고유값 수": df.nunique()})
info
''')
code('''
for c in ["gender", "ever_married", "work_type", "Residence_type", "smoking_status"]:
    print(c, df[c].value_counts().to_dict())
''')
md('''
- 결측은 `bmi`에만 201개 있습니다.
- `gender`의 "Other"는 1명뿐이라 분석에서 뺍니다 (5,109명).
- `id`는 사람 번호일 뿐이라 모델에 넣지 않습니다.
''')
code('''
df = df[df.gender != "Other"].copy()
df["bmi_missing"] = df.bmi.isna().astype(int)
print(df.shape, df.stroke.sum())
''')

md('## 2. 탐색적 분석 (EDA)')
md('### 2-1. 클래스 불균형')
code('''
cnt = df.stroke.value_counts().sort_index()
fig, ax = plt.subplots(figsize=(5, 4))
bars = ax.bar(["뇌졸중 없음 (0)", "뇌졸중 (1)"], cnt.values, color=["#9bb7d4", "#d9534f"])
for b, v in zip(bars, cnt.values):
    ax.text(b.get_x()+b.get_width()/2, v+60, f"{v:,}명\\n({v/len(df)*100:.1f}%)", ha="center")
ax.set_ylim(0, 5600); ax.set_ylabel("인원")
ax.set_title("클래스 불균형: 뇌졸중 환자는 약 5%")
save(fig, "01_class_imbalance"); plt.show()
''')
md('### 2-2. 나이대별 뇌졸중 비율')
code('''
bins = [0, 20, 40, 50, 60, 70, 80, 100]
labels = ["20세 미만", "20대~30대", "40대", "50대", "60대", "70대", "80세 이상"]
df["age_group"] = pd.cut(df.age, bins, right=False, labels=labels)

def rate_table(col):
    g = df.groupby(col, observed=True).stroke.agg(인원="count", 뇌졸중="sum")
    g["뇌졸중비율(%)"] = (g["뇌졸중"] / g["인원"] * 100).round(2)
    return g

age_t = rate_table("age_group"); age_t
''')
code('''
fig, ax = plt.subplots(figsize=(8, 4.5))
bars = ax.bar(age_t.index.astype(str), age_t["뇌졸중비율(%)"], color="#d9534f")
for b, (r, n) in zip(bars, age_t[["뇌졸중비율(%)", "인원"]].values):
    ax.text(b.get_x()+b.get_width()/2, r+0.4, f"{r:.1f}%\\n(n={int(n)})", ha="center", fontsize=9)
ax.axhline(df.stroke.mean()*100, ls="--", color="gray", label=f"전체 평균 {df.stroke.mean()*100:.1f}%")
ax.set_ylim(0, 27); ax.set_ylabel("뇌졸중 비율 (%)"); ax.set_xlabel("나이대")
ax.set_title("나이가 많을수록 뇌졸중 비율이 크게 높아짐"); ax.legend()
save(fig, "02_stroke_rate_by_age"); plt.show()
''')
md('### 2-3. 고혈압 · 심장질환 · 성별별 뇌졸중 비율')
code('''
df["고혈압"] = df.hypertension.map({0: "없음", 1: "있음"})
df["심장질환"] = df.heart_disease.map({0: "없음", 1: "있음"})
df["성별"] = df.gender.map({"Female": "여성", "Male": "남성"})
fig, axes = plt.subplots(1, 3, figsize=(13, 4.2))
for ax, col, title in zip(axes, ["고혈압", "심장질환", "성별"], ["고혈압", "심장질환", "성별"]):
    t = rate_table(col)
    bars = ax.bar(t.index.astype(str), t["뇌졸중비율(%)"], color=["#9bb7d4", "#d9534f"][:len(t)])
    for b, (r, n) in zip(bars, t[["뇌졸중비율(%)", "인원"]].values):
        ax.text(b.get_x()+b.get_width()/2, r+0.3, f"{r:.1f}%\\n(n={int(n)})", ha="center", fontsize=9)
    ax.axhline(df.stroke.mean()*100, ls="--", color="gray")
    ax.set_ylim(0, 22); ax.set_title(f"{title}별 뇌졸중 비율"); ax.set_ylabel("뇌졸중 비율 (%)")
save(fig, "03_stroke_rate_by_hypertension_heart_gender"); plt.show()
print(rate_table("고혈압")); print(rate_table("심장질환"))
''')
md('### 2-4. 혈당 · BMI 분포 (뇌졸중 여부별)')
code('''
fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
for s, c, lab in [(0, "#4c78a8", "뇌졸중 없음"), (1, "#d9534f", "뇌졸중")]:
    sns.kdeplot(df.loc[df.stroke == s, "avg_glucose_level"], ax=axes[0], fill=True, alpha=.35, color=c, label=lab)
    sns.kdeplot(df.loc[(df.stroke == s) & df.bmi.notna(), "bmi"], ax=axes[1], fill=True, alpha=.35, color=c, label=lab)
axes[0].set_title("평균 혈당 분포"); axes[0].set_xlabel("평균 혈당"); axes[0].legend()
axes[1].set_xlim(10, 70); axes[1].set_title("BMI 분포 (결측 제외)"); axes[1].legend(); axes[1].set_xlabel("BMI"); axes[0].set_ylabel("밀도"); axes[1].set_ylabel("밀도")
sns.boxplot(data=df, x="stroke", y="age", ax=axes[2], hue="stroke", palette=["#9bb7d4", "#d9534f"], legend=False)
axes[2].set_xticks([0, 1]); axes[2].set_xticklabels(["없음", "뇌졸중"]); axes[2].set_title("나이 분포 (참고)"); axes[2].set_ylabel("나이"); axes[2].set_xlabel("")
save(fig, "04_glucose_bmi_distribution"); plt.show()
print(df.groupby("stroke")[["avg_glucose_level", "bmi", "age"]].median())
''')
md('''
### 2-5. BMI 결측 처리
BMI 결측이 무작위인지 먼저 확인합니다. 결측인 사람의 뇌졸중 비율이 훨씬 높다면, "결측" 자체가 정보이므로 결측 표시 열을 따로 둡니다.
''')
code('''
m = rate_table("bmi_missing"); m.index = ["BMI 있음", "BMI 결측"]; print(m)
fig, ax = plt.subplots(figsize=(5, 4))
bars = ax.bar(m.index, m["뇌졸중비율(%)"], color=["#9bb7d4", "#f0ad4e"])
for b, (r, n) in zip(bars, m[["뇌졸중비율(%)", "인원"]].values):
    ax.text(b.get_x()+b.get_width()/2, r+0.4, f"{r:.1f}%\\n(n={int(n)})", ha="center")
ax.set_ylim(0, 25); ax.set_ylabel("뇌졸중 비율 (%)"); ax.set_title("BMI 결측 여부에 따른 뇌졸중 비율")
save(fig, "05_bmi_missing"); plt.show()
''')
md('''
BMI 결측인 201명 중 40명(약 20%)이 뇌졸중으로, BMI가 있는 사람(약 4%)보다 훨씬 높습니다. 그래서
1. 결측값은 **학습 데이터의 중앙값**으로 채우고 (검증 데이터 정보가 새지 않게 교차검증 안에서 처리),
2. `bmi_missing`(결측이면 1) 열을 추가해 결측 정보를 모델이 쓸 수 있게 했습니다.
''')
md('### 2-6. 상관관계 히트맵')
code('''
num = df[["age", "hypertension", "heart_disease", "avg_glucose_level", "bmi", "bmi_missing", "stroke"]].copy()
num["ever_married"] = (df.ever_married == "Yes").astype(int)
num.columns = ["나이", "고혈압", "심장질환", "평균혈당", "BMI", "BMI결측", "뇌졸중", "기혼"]
corr = num.corr()
fig, ax = plt.subplots(figsize=(7.5, 6))
sns.heatmap(corr, annot=True, fmt=".2f", cmap="RdBu_r", center=0, vmin=-.6, vmax=.6, ax=ax, square=True)
ax.set_title("수치형 변수 상관관계")
save(fig, "06_correlation_heatmap"); plt.show()
corr["뇌졸중"].drop("뇌졸중").sort_values(ascending=False).round(3)
''')
md('### 2-7. 기타 범주형 변수')
code('''
df["결혼"] = df.ever_married.map({"Yes": "기혼 경험 있음", "No": "없음"})
df["직업"] = df.work_type.map({"Private": "민간", "Self-employed": "자영업", "children": "어린이", "Govt_job": "공무원", "Never_worked": "무직"})
df["흡연"] = df.smoking_status.map({"never smoked": "비흡연", "formerly smoked": "과거 흡연", "smokes": "흡연", "Unknown": "모름"})
df["거주"] = df.Residence_type.map({"Urban": "도시", "Rural": "시골"})
fig, axes = plt.subplots(1, 4, figsize=(17, 4.2))
for ax, col in zip(axes, ["결혼", "직업", "흡연", "거주"]):
    t = rate_table(col).sort_values("뇌졸중비율(%)")
    bars = ax.bar(t.index.astype(str), t["뇌졸중비율(%)"], color="#6a9fb5")
    for b, (r, n) in zip(bars, t[["뇌졸중비율(%)", "인원"]].values):
        ax.text(b.get_x()+b.get_width()/2, r+0.15, f"{r:.1f}%\\n(n={int(n)})", ha="center", fontsize=8)
    ax.set_ylim(0, 10); ax.set_title(f"{col}별 뇌졸중 비율"); ax.tick_params(axis="x", rotation=20)
axes[0].set_ylabel("뇌졸중 비율 (%)")
save(fig, "07_stroke_rate_other_categories"); plt.show()
''')

md('''
## 3. 전처리
- 수치형(나이, 혈당, BMI): 중앙값 대치 → 표준화
- 이진형(고혈압, 심장질환, BMI 결측): 그대로
- 범주형(성별, 결혼, 직업, 거주, 흡연): 원-핫 인코딩
- 모든 전처리는 **각 교차검증 학습 폴드 안에서만** 맞춥니다 (데이터 누수 방지).
''')
code('''
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.under_sampling import RandomUnderSampler
from imblearn.over_sampling import SMOTE
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import (roc_auc_score, average_precision_score, recall_score, precision_score,
                             f1_score, accuracy_score, confusion_matrix, roc_curve, precision_recall_curve)
from sklearn.base import clone

NUM = ["age", "avg_glucose_level", "bmi"]
BIN = ["hypertension", "heart_disease", "bmi_missing"]
CAT = ["gender", "ever_married", "work_type", "Residence_type", "smoking_status"]
X = df[NUM + BIN + CAT].copy(); y = df["stroke"].values

def make_pre():
    return ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), NUM),
        ("bin", "passthrough", BIN),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CAT),
    ])
''')

md('''
## 4. 모델과 불균형 처리
| 불균형 처리 | 방법 |
|---|---|
| 처리 없음 | 원래 비율 그대로 학습 |
| 무작위 언더샘플링 | 학습 폴드에서 뇌졸중 없음 사람을 환자 수만큼 무작위로 줄임 (**논문에서 쓴 방법**) |
| 클래스 가중치 | 적은 쪽(뇌졸중)에 더 큰 가중치를 줌 |
| SMOTE (참고) | 학습 폴드에서 뇌졸중 환자 데이터를 합성해 늘림 |

평가는 **층화 5겹 교차검증**(각 겹의 뇌졸중 비율을 같게 유지)으로 하고, 모든 사람의 **교차검증 밖 예측 확률**(자기가 학습에 안 들어간 폴드에서 받은 점수)을 모아 지표를 계산합니다.
''')
code('''
MODELS = {
    "로지스틱 회귀": LogisticRegression(max_iter=2000, random_state=SEED),
    "랜덤포레스트": RandomForestClassifier(n_estimators=400, min_samples_leaf=2, random_state=SEED, n_jobs=-1),
    "XGBoost": XGBClassifier(n_estimators=300, max_depth=3, learning_rate=0.05, subsample=0.8,
                             colsample_bytree=0.8, eval_metric="logloss", random_state=SEED, n_jobs=-1),
}
STRATS = ["처리 없음", "무작위 언더샘플링", "클래스 가중치", "SMOTE"]

def build(model_name, strat):
    m = clone(MODELS[model_name])
    steps = [("pre", make_pre())]
    if strat == "무작위 언더샘플링":
        steps.append(("res", RandomUnderSampler(random_state=SEED)))
    elif strat == "SMOTE":
        steps.append(("res", SMOTE(random_state=SEED)))
    elif strat == "클래스 가중치":
        if model_name == "XGBoost":
            m.set_params(scale_pos_weight=float((y == 0).sum() / (y == 1).sum()))
        else:
            m.set_params(class_weight="balanced")
    steps.append(("clf", m))
    return ImbPipeline(steps)

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
folds = list(cv.split(X, y))

def oof_predict(est):
    oof = np.zeros(len(y)); fold_rows = []
    for k, (tr, te) in enumerate(folds):
        e = clone(est).fit(X.iloc[tr], y[tr])
        p = e.predict_proba(X.iloc[te])[:, 1]
        oof[te] = p
        pred = (p >= 0.5).astype(int)
        fold_rows.append(dict(fold=k+1, roc_auc=roc_auc_score(y[te], p), pr_auc=average_precision_score(y[te], p),
                              recall=recall_score(y[te], pred), precision=precision_score(y[te], pred, zero_division=0),
                              f1=f1_score(y[te], pred)))
    return oof, pd.DataFrame(fold_rows)
''')
code('''
oof_all, fold_all, rows = {}, {}, []
for mn in MODELS:
    for st in STRATS:
        oof, fr = oof_predict(build(mn, st))
        oof_all[(mn, st)] = oof; fold_all[(mn, st)] = fr
        pred = (oof >= 0.5).astype(int)
        tn, fp, fn, tp = confusion_matrix(y, pred).ravel()
        rows.append({
            "모델": mn, "불균형 처리": st,
            "ROC-AUC": roc_auc_score(y, oof), "PR-AUC": average_precision_score(y, oof),
            "재현율": recall_score(y, pred), "정밀도": precision_score(y, pred, zero_division=0),
            "F1": f1_score(y, pred), "정확도": accuracy_score(y, pred),
            "ROC-AUC_폴드표준편차": fr.roc_auc.std(), "PR-AUC_폴드표준편차": fr.pr_auc.std(),
            "TP": tp, "FN": fn, "FP": fp, "TN": tn,
        })
res = pd.DataFrame(rows)
res_r = res.copy()
for c in ["ROC-AUC", "PR-AUC", "재현율", "정밀도", "F1", "정확도", "ROC-AUC_폴드표준편차", "PR-AUC_폴드표준편차"]:
    res_r[c] = res_r[c].round(4)
res_r.to_csv(f"{RES}/model_results.csv", index=False, encoding="utf-8-sig")

# 기준선: 모두 '뇌졸중 없음'으로 예측
base = dict(정확도=(y == 0).mean(), ROC_AUC=0.5, PR_AUC=y.mean())
print("모두 '뇌졸중 없음'으로 찍어도 정확도 %.2f%%, 하지만 재현율 0%%" % (base["정확도"]*100))
print("무작위 분류기의 PR-AUC 기준선 = 양성 비율 %.4f" % y.mean())
res_r.drop(columns=["ROC-AUC_폴드표준편차", "PR-AUC_폴드표준편차"])
''')
md('''
**정확도를 앞세우지 않는 이유:** 뇌졸중 환자가 약 5%뿐이라, 모두 "뇌졸중 없음"이라고 찍어도 정확도는 약 95%가 나옵니다. 하지만 이 경우 환자를 한 명도 찾지 못하므로 쓸모가 없습니다. 그래서 환자가 아닌 사람을 얼마나 잘 맞히는지가 섞인 정확도 대신, 환자를 얼마나 찾아내는지(재현율), 찾아낸 것 중 얼마나 진짜인지(정밀도), 순위 매기기 성능(ROC-AUC, PR-AUC)을 봅니다. 특히 PR-AUC는 불균형 데이터에서 양성 클래스 성능을 더 잘 보여 줍니다.
''')
code('''
fig, axes = plt.subplots(1, 2, figsize=(14, 4.8))
for ax, metric in zip(axes, ["PR-AUC", "재현율"]):
    piv = res.pivot(index="모델", columns="불균형 처리", values=metric).loc[list(MODELS), STRATS]
    piv.plot(kind="bar", ax=ax, colormap="Set2", rot=0)
    for c in ax.containers:
        ax.bar_label(c, fmt="%.2f", fontsize=8)
    ax.set_title(f"모델 × 불균형 처리별 {metric}" + (" (임계값 0.5)" if metric == "재현율" else ""))
    ax.set_ylim(0, 1.18 if metric == "재현율" else 0.35); ax.set_xlabel("")
    if metric == "재현율":
        ax.legend(title="불균형 처리", fontsize=8, loc="upper center", bbox_to_anchor=(0.5, 1.0), ncol=4)
    else:
        ax.legend(title="불균형 처리", fontsize=8, loc="upper right")
axes[0].axhline(y.mean(), ls="--", color="gray"); axes[0].text(2.1, y.mean()+0.005, "무작위 기준선", fontsize=8, color="gray")
save(fig, "08_model_comparison"); plt.show()
''')

md('''
### 4-1. 최고 모델 고르기
순위 매기기 성능인 **PR-AUC**가 가장 높은 조합을 최고 모델로 고릅니다. 재현율은 임계값에 따라 크게 바뀌므로, 모델 선택에는 임계값과 무관한 PR-AUC를 쓰고, 재현율은 다음 단계에서 임계값 조정으로 맞춥니다.
''')
code('''
best_i = res["PR-AUC"].idxmax()
BEST = (res.loc[best_i, "모델"], res.loc[best_i, "불균형 처리"])
print("최고 모델:", BEST)
res_r.sort_values("PR-AUC", ascending=False).head(5).drop(columns=["ROC-AUC_폴드표준편차", "PR-AUC_폴드표준편차"])
''')

md('### 4-2. 혼동 행렬 (임계값 0.5)')
code('''
show = [(mn, st) for mn in MODELS for st in ["처리 없음", "무작위 언더샘플링", "클래스 가중치"]]
fig, axes = plt.subplots(3, 3, figsize=(12, 11))
for ax, key in zip(axes.ravel(), show):
    cm = confusion_matrix(y, (oof_all[key] >= 0.5).astype(int))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax,
                xticklabels=["없음 예측", "뇌졸중 예측"], yticklabels=["실제 없음", "실제 뇌졸중"])
    ax.set_title(f"{key[0]} · {key[1]}\\n재현율 {cm[1,1]/(cm[1,0]+cm[1,1]):.2f}", fontsize=10)
fig.suptitle("혼동 행렬 (교차검증 밖 예측, 임계값 0.5)", y=1.01)
fig.tight_layout(); save(fig, "09_confusion_matrices"); plt.show()
''')

md('### 4-3. ROC 곡선 · PR 곡선')
code('''
fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
colors = {"로지스틱 회귀": "#4c78a8", "랜덤포레스트": "#59a14f", "XGBoost": "#e15759"}
styles = {"처리 없음": "-", "무작위 언더샘플링": "--", "클래스 가중치": ":"}
for mn in MODELS:
    for st in styles:
        p = oof_all[(mn, st)]
        fpr, tpr, _ = roc_curve(y, p)
        axes[0].plot(fpr, tpr, color=colors[mn], ls=styles[st], label=f"{mn}·{st} ({roc_auc_score(y,p):.3f})")
        pr, rc, _ = precision_recall_curve(y, p)
        axes[1].plot(rc, pr, color=colors[mn], ls=styles[st], label=f"{mn}·{st} ({average_precision_score(y,p):.3f})")
axes[0].plot([0, 1], [0, 1], color="gray", lw=1); axes[0].set_xlabel("거짓 양성률"); axes[0].set_ylabel("재현율(참 양성률)")
axes[0].set_title("ROC 곡선 (괄호: ROC-AUC)")
axes[1].axhline(y.mean(), color="gray", lw=1, ls="--"); axes[1].set_xlabel("재현율"); axes[1].set_ylabel("정밀도")
axes[1].set_title("PR 곡선 (괄호: PR-AUC)")
for ax in axes: ax.legend(fontsize=7.5)
save(fig, "10_roc_pr_curves"); plt.show()
''')

md('''
## 5. 임계값 조정: 환자를 덜 놓치도록
기본 임계값 0.5는 "확률이 50% 넘으면 뇌졸중"이라는 기준인데, 불균형 데이터에서는 너무 보수적입니다. 선별(screening) 목적이라면 거짓 경보가 조금 늘더라도 환자를 놓치지 않는 쪽이 중요하므로, 목표 재현율을 정하고 그 재현율을 만족하는 임계값 중 정밀도가 가장 높은 값을 고릅니다.

- 누수를 막기 위해 **중첩 방식**을 씁니다: 각 바깥 폴드마다, 나머지 4개 폴드로 다시 안쪽 교차검증을 해서 임계값을 정하고, 그 임계값을 바깥 폴드에 적용합니다.
- 목표 재현율: 0.80, 0.90
''')
code('''
def pick_threshold(y_true, p, target_recall):
    """목표 재현율 이상을 만족하는 임계값 중 정밀도가 가장 높은 값"""
    pr, rc, th = precision_recall_curve(y_true, p)
    pr, rc = pr[:-1], rc[:-1]
    ok = rc >= target_recall
    if not ok.any():
        return th[np.argmax(rc)]
    cand = np.where(ok)[0]
    return th[cand[np.argmax(pr[cand])]]

def nested_threshold(model_name, strat, target):
    pred = np.zeros(len(y), int); ths = []
    for tr, te in folds:
        inner = np.zeros(len(tr))
        Xtr, ytr = X.iloc[tr], y[tr]
        for itr, ite in StratifiedKFold(5, shuffle=True, random_state=SEED).split(Xtr, ytr):
            e = build(model_name, strat).fit(Xtr.iloc[itr], ytr[itr])
            inner[ite] = e.predict_proba(Xtr.iloc[ite])[:, 1]
        t = pick_threshold(ytr, inner, target); ths.append(t)
        e = build(model_name, strat).fit(Xtr, ytr)
        pred[te] = (e.predict_proba(X.iloc[te])[:, 1] >= t).astype(int)
    return pred, ths

thr_rows = []
def add_thr(name, key, pred, thr_desc):
    tn, fp, fn, tp = confusion_matrix(y, pred).ravel()
    thr_rows.append({"모델": key[0], "불균형 처리": key[1], "임계값 방식": name, "임계값": thr_desc,
                     "재현율": recall_score(y, pred), "정밀도": precision_score(y, pred, zero_division=0),
                     "F1": f1_score(y, pred), "정확도": accuracy_score(y, pred),
                     "찾은 환자(TP)": tp, "놓친 환자(FN)": fn, "거짓 경보(FP)": fp, "맞게 정상(TN)": tn,
                     "경보 인원(TP+FP)": tp + fp})

# 비교용: 세 모델의 논문식 언더샘플링 + 최고 모델
thr_keys = list(dict.fromkeys([(mn, "무작위 언더샘플링") for mn in MODELS] + [BEST]))
for key in thr_keys:
    add_thr("기본", key, (oof_all[key] >= 0.5).astype(int), "0.5")
    for tgt in (0.80, 0.90):
        pred, ths = nested_threshold(*key, tgt)
        add_thr(f"목표 재현율 {tgt:.2f}", key, pred, " / ".join(f"{t:.3f}" for t in ths))
thr = pd.DataFrame(thr_rows)
thr_r = thr.copy()
for c in ["재현율", "정밀도", "F1", "정확도"]: thr_r[c] = thr_r[c].round(4)
thr_r.to_csv(f"{RES}/threshold_results.csv", index=False, encoding="utf-8-sig")
thr_r
''')
code('''
# 최고 모델의 임계값에 따른 재현율·정밀도·F1 곡선 (교차검증 밖 예측 기준, 설명용)
p = oof_all[BEST]
pr, rc, th = precision_recall_curve(y, p)
f1s = 2*pr[:-1]*rc[:-1]/(pr[:-1]+rc[:-1]+1e-12)
t_show = {tgt: pick_threshold(y, p, tgt) for tgt in (0.80, 0.90)}
fig, ax = plt.subplots(figsize=(8, 4.8))
ax.plot(th, rc[:-1], label="재현율", color="#d9534f", lw=2)
ax.plot(th, pr[:-1], label="정밀도", color="#4c78a8", lw=2)
ax.plot(th, f1s, label="F1", color="#59a14f", lw=2)
ax.axvline(0.5, color="gray", ls="--"); ax.text(0.505, 0.05, "기본 0.5", color="gray")
for tgt, t in t_show.items():
    ax.axvline(t, color="#f0ad4e", ls=":"); ax.text(t+0.005, 0.95, f"재현율 {tgt:.2f}\\n임계값 {t:.3f}", fontsize=8)
ax.set_xlim(0, 1); ax.set_xlabel("임계값"); ax.set_ylabel("점수")
ax.set_title(f"임계값에 따른 성능 변화: {BEST[0]} · {BEST[1]}"); ax.legend(loc="center right")
save(fig, "11_threshold_tuning"); plt.show()
print({k: round(v, 4) for k, v in t_show.items()})
''')
code('''
# 최고 모델 혼동 행렬: 기본 vs 목표 재현율 0.80 vs 0.90
fig, axes = plt.subplots(1, 3, figsize=(14, 4.3))
for ax, tgt in zip(axes, [None, 0.80, 0.90]):
    if tgt is None:
        pred = (p >= 0.5).astype(int); title = "기본 임계값 0.5"
    else:
        pred, _ = nested_threshold(*BEST, tgt); title = f"목표 재현율 {tgt:.2f} (중첩 임계값)"
        if tgt == 0.80: pred_best80 = pred
        if tgt == 0.90: pred_best90 = pred
    cm = confusion_matrix(y, pred)
    sns.heatmap(cm, annot=True, fmt="d", cmap="Reds", cbar=False, ax=ax,
                xticklabels=["없음 예측", "뇌졸중 예측"], yticklabels=["실제 없음", "실제 뇌졸중"])
    ax.set_title(f"{title}\\n재현율 {cm[1,1]/cm[1].sum():.2f} · 정밀도 {cm[1,1]/cm[:,1].sum():.2f}", fontsize=10)
fig.suptitle(f"{BEST[0]} · {BEST[1]}: 임계값 조정 전후", y=1.03)
fig.tight_layout(); save(fig, "12_best_model_confusion_thresholds"); plt.show()
''')

md('''
## 6. SHAP: 최고 모델은 무엇을 보고 판단했나
전체 데이터로 최고 모델을 다시 학습해 SHAP 값을 계산합니다. SHAP 값은 각 변수가 한 사람의 예측을 어느 방향으로 얼마나 밀었는지 보여 줍니다.
''')
code('''
import shap
best_est = build(*BEST).fit(X, y)
pre = best_est.named_steps["pre"]; clf = best_est.named_steps["clf"]
feat_names = [n.split("__", 1)[1] for n in pre.get_feature_names_out()]
Xt = pd.DataFrame(pre.transform(X), columns=feat_names)
ko = {"age": "나이", "avg_glucose_level": "평균 혈당", "bmi": "BMI", "hypertension": "고혈압",
      "heart_disease": "심장질환", "bmi_missing": "BMI 결측"}
def ko_name(n):
    if n in ko: return ko[n]
    rep = {"gender_": "성별=", "ever_married_": "결혼=", "work_type_": "직업=", "Residence_type_": "거주=", "smoking_status_": "흡연="}
    for a, b in rep.items():
        n = n.replace(a, b)
    for a, b in {"Female": "여성", "Male": "남성", "Yes": "있음", "No": "없음", "Private": "민간", "Self-employed": "자영업",
                 "children": "어린이", "Govt_job": "공무원", "Never_worked": "무직", "Urban": "도시", "Rural": "시골",
                 "never smoked": "비흡연", "formerly smoked": "과거 흡연", "smokes": "흡연", "Unknown": "모름"}.items():
        if n.endswith("=" + a): n = n[:-len(a)] + b
    return n
Xt.columns = [ko_name(c) for c in Xt.columns]
explainer = shap.Explainer(clf, Xt) if BEST[0] == "로지스틱 회귀" else shap.TreeExplainer(clf)
sv = explainer(Xt)
if sv.values.ndim == 3:  # 랜덤포레스트: (샘플, 변수, 클래스)
    sv = sv[:, :, 1]
shap.summary_plot(sv.values, Xt, show=False, max_display=15)
fig = plt.gcf(); fig.axes[0].set_title(f"SHAP 요약: {BEST[0]} · {BEST[1]}")
save(fig, "13_shap_summary"); plt.show()
''')
code('''
imp = pd.Series(np.abs(sv.values).mean(0), index=Xt.columns).sort_values(ascending=False)
imp.round(4).to_csv(f"{RES}/shap_importance.csv", header=["평균_|SHAP|"], encoding="utf-8-sig")
fig, ax = plt.subplots(figsize=(7, 5))
imp.head(12)[::-1].plot(kind="barh", ax=ax, color="#6a9fb5")
ax.set_xlabel("평균 |SHAP 값|"); ax.set_title(f"변수 중요도 (SHAP): {BEST[0]} · {BEST[1]}")
save(fig, "14_shap_importance"); plt.show()
imp.head(12).round(4)
''')

md('''
## 7. 실패 분석: 놓친 뇌졸중 환자 (거짓 음성)
선별 목적에서는 **목표 재현율 0.80 임계값**을 기준으로 봅니다. 기본 0.5에서의 놓친 환자도 함께 봅니다.
''')
code('''
fa = df.copy()
fa["예측확률"] = p
fa["예측_0.5"] = (p >= 0.5).astype(int)
fa["예측_재현율80"] = pred_best80
def group_of(row, col):
    if row.stroke == 1:
        return "찾음(TP)" if row[col] == 1 else "놓침(FN)"
    return "거짓 경보(FP)" if row[col] == 1 else "정상(TN)"
fa["구분_0.5"] = fa.apply(group_of, axis=1, col="예측_0.5")
fa["구분_재현율80"] = fa.apply(group_of, axis=1, col="예측_재현율80")
print(fa["구분_0.5"].value_counts().to_dict())
print(fa["구분_재현율80"].value_counts().to_dict())

cols = ["age", "avg_glucose_level", "bmi", "hypertension", "heart_disease", "bmi_missing", "예측확률"]
summ = fa[fa.stroke == 1].groupby("구분_재현율80")[cols].agg(["median", "mean"]).round(2)
summ
''')
code('''
pos = fa[fa.stroke == 1]
prof = pos.groupby("구분_재현율80").agg(
    인원=("age", "size"), 나이_중앙값=("age", "median"), 나이_평균=("age", "mean"),
    혈당_중앙값=("avg_glucose_level", "median"), BMI_중앙값=("bmi", "median"),
    고혈압_비율=("hypertension", "mean"), 심장질환_비율=("heart_disease", "mean"),
    BMI결측_비율=("bmi_missing", "mean"), 예측확률_중앙값=("예측확률", "median")).round(3)
prof.loc[:, ["고혈압_비율", "심장질환_비율", "BMI결측_비율"]] *= 100
prof.to_csv(f"{RES}/failure_profile_recall80.csv", encoding="utf-8-sig")
prof
''')
code('''
fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))
order = ["찾음(TP)", "놓침(FN)"]
pal = {"찾음(TP)": "#d9534f", "놓침(FN)": "#f0ad4e"}
sns.boxplot(data=pos, x="구분_재현율80", y="age", order=order, hue="구분_재현율80", palette=pal, legend=False, ax=axes[0])
sns.stripplot(data=pos, x="구분_재현율80", y="age", order=order, color="black", alpha=.4, size=3, ax=axes[0])
axes[0].set_title("뇌졸중 환자의 나이: 찾음 vs 놓침"); axes[0].set_xlabel("")
sns.scatterplot(data=pos, x="age", y="예측확률", hue="구분_재현율80", hue_order=order, palette=pal, ax=axes[1])
axes[1].set_title("나이와 예측 확률 (뇌졸중 환자)"); axes[1].set_xlabel("나이"); axes[1].legend(title="")
# 나이대별 환자 중 놓친 비율
pos = pos.copy()
pos["놓침"] = (pos["구분_재현율80"] == "놓침(FN)").astype(int)
t = pos.groupby("age_group", observed=True)["놓침"].agg(["mean", "sum", "count"])
t = t[t["count"] > 0]
bars = axes[2].bar(t.index.astype(str), t["mean"]*100, color="#f0ad4e")
for b, (r, s, n) in zip(bars, t.values):
    axes[2].text(b.get_x()+b.get_width()/2, r*100+1.5, f"{int(s)}/{int(n)}", ha="center", fontsize=8)
axes[2].set_ylim(0, 110); axes[2].set_ylabel("놓친 비율 (%)"); axes[2].tick_params(axis="x", rotation=20)
axes[2].set_title("나이대별 놓친 환자 비율 (목표 재현율 0.80)")
save(fig, "15_failure_analysis"); plt.show()
print((t.assign(놓친비율=(t["mean"]*100).round(1))).drop(columns="mean"))
''')
code('''
# 놓친 환자 중 위험 요인(고혈압·심장질환·고혈당)이 하나도 없는 사람
risk = (pos.hypertension == 1) | (pos.heart_disease == 1) | (pos.avg_glucose_level >= 140)
pos["위험요인 있음"] = risk.astype(int)
print(pd.crosstab(pos["구분_재현율80"], pos["위험요인 있음"], margins=True))
miss = pos[pos["구분_재현율80"] == "놓침(FN)"]
print("놓친 환자 나이 요약:"); print(miss.age.describe().round(1))
print("놓친 환자 목록:")
miss[["age", "gender", "hypertension", "heart_disease", "avg_glucose_level", "bmi", "bmi_missing", "smoking_status", "예측확률"]].sort_values("age").round(3)
''')
code('''
# 기본 임계값 0.5에서 놓친 환자도 비교
pos05 = fa[fa.stroke == 1]
prof05 = pos05.groupby("구분_0.5").agg(인원=("age", "size"), 나이_중앙값=("age", "median"),
    혈당_중앙값=("avg_glucose_level", "median"), 고혈압_비율=("hypertension", "mean"),
    심장질환_비율=("heart_disease", "mean"), BMI결측_비율=("bmi_missing", "mean")).round(3)
prof05.to_csv(f"{RES}/failure_profile_thr05.csv", encoding="utf-8-sig")
prof05
''')

md('## 8. 타블로용 데이터 내보내기')
code('''
# 모델 결과 (길게 정리: 한 줄 = 모델 × 불균형 처리 × 지표)
long = res.melt(id_vars=["모델", "불균형 처리"], value_vars=["ROC-AUC", "PR-AUC", "재현율", "정밀도", "F1", "정확도"],
                var_name="지표", value_name="값")
long["값"] = long["값"].round(4)
long["임계값"] = "0.5"
long.to_csv(f"{TAB}/model_results_tableau.csv", index=False, encoding="utf-8-sig")

# 임계값 조정 결과도 길게
tl = thr.melt(id_vars=["모델", "불균형 처리", "임계값 방식"], value_vars=["재현율", "정밀도", "F1", "정확도"],
              var_name="지표", value_name="값")
tl["값"] = tl["값"].round(4)
tl.to_csv(f"{TAB}/threshold_results_tableau.csv", index=False, encoding="utf-8-sig")

# 그룹별 뇌졸중 비율
parts = []
for col, name in [("age_group", "나이대"), ("고혈압", "고혈압"), ("심장질환", "심장질환"), ("성별", "성별"),
                  ("결혼", "결혼"), ("직업", "직업"), ("흡연", "흡연"), ("거주", "거주")]:
    t = rate_table(col).reset_index(); t.columns = ["그룹", "인원", "뇌졸중 인원", "뇌졸중 비율(%)"]
    t.insert(0, "구분", name); parts.append(t)
t = rate_table("bmi_missing").reset_index(); t["bmi_missing"] = t["bmi_missing"].map({0: "BMI 있음", 1: "BMI 결측"})
t.columns = ["그룹", "인원", "뇌졸중 인원", "뇌졸중 비율(%)"]; t.insert(0, "구분", "BMI 결측"); parts.append(t)
grp = pd.concat(parts, ignore_index=True)
grp["그룹"] = grp["그룹"].astype(str)
grp.to_csv(f"{TAB}/stroke_rate_by_group.csv", index=False, encoding="utf-8-sig")

# 개인 단위 (타블로에서 자유롭게 그리기용, id 제외)
person = fa[["gender", "age", "hypertension", "heart_disease", "ever_married", "work_type", "Residence_type",
             "avg_glucose_level", "bmi", "bmi_missing", "smoking_status", "stroke", "age_group", "예측확률",
             "구분_0.5", "구분_재현율80"]].rename(columns={
    "gender": "성별", "age": "나이", "hypertension": "고혈압", "heart_disease": "심장질환", "ever_married": "결혼 경험",
    "work_type": "직업", "Residence_type": "거주", "avg_glucose_level": "평균 혈당", "bmi": "BMI", "bmi_missing": "BMI 결측",
    "smoking_status": "흡연", "stroke": "뇌졸중", "age_group": "나이대"})
person["성별"] = person["성별"].map({"Female": "여성", "Male": "남성"})
person.to_csv(f"{TAB}/person_level_tableau.csv", index=False, encoding="utf-8-sig")

# SHAP 중요도
imp.round(5).rename_axis("변수").reset_index(name="평균_|SHAP|").to_csv(f"{TAB}/shap_importance_tableau.csv", index=False, encoding="utf-8-sig")
print(grp.head(8)); print(sorted(os.listdir(TAB)))
''')
code('''
print(sorted(os.listdir(FIG)))
print(sorted(os.listdir(RES)))
''')

nb.cells = C
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nbf.write(nb, "stroke_prediction.ipynb")
print("written", len(C))
