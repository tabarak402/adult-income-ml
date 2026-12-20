# ⚖️ Adult Census Income — Algorithmic Fairness Analysis

> **KADEM Young Red Team** | AI Fairness & Reliability Project
> 🇹🇷 Türkçe özet aşağıda.

A machine learning fairness study that checks whether income classifiers **treat women and men differently**. Three models are trained on the UCI Adult Census Income dataset, and their predictions are then compared across gender groups.

High overall accuracy is not enough: a model can be accurate on average and still reproduce historical inequality.

---

## 📊 Results

### Model performance (test set, 20% split)

| Model | Accuracy |
|---|---|
| Logistic Regression | 82.6% |
| SVM (RBF kernel) | 84.9% |
| **Random Forest** | **85.4%** (AUC ≈ 0.90) |

![Model accuracy](outputs/1_model_accuracy.png)

### Fairness by gender (Random Forest)

| Group | Accuracy | Predicted >50K | True Positive Rate |
|---|---|---|---|
| Women (n = 2,153) | 93.2% | 7.7% | 54.3% |
| Men (n = 4,360) | 81.5% | 25.6% | 61.9% |

**Demographic parity gap (men − women): 0.18** — well above the common 0.1 warning threshold.

![Fairness by gender](outputs/2_fairness_gender.png)

**Key finding:** The model looks *more accurate* for women, but only because it rarely predicts high income for them. Among women who really earn >50K, it identifies just 54%, compared with 62% for men. The model has learned the historical income gap in the data (about 30% of men vs 11% of women earn >50K) and reproduces it.

<details>
<summary>More charts</summary>

![Confusion matrices](outputs/3_confusion_matrix.png)
![Feature importance](outputs/4_feature_importance.png)

</details>

---

## 🧠 Method

1. **Data:** [UCI Adult Census Income](https://www.kaggle.com/datasets/uciml/adult-census-income) — 32,561 rows, 15 columns. Target: is yearly income `>50K`?
2. **Preprocessing:** label encoding for categorical columns, standard scaling for Logistic Regression and SVM.
3. **Models:** Logistic Regression, SVM (RBF), Random Forest (100 trees).
4. **Fairness metrics,** computed separately for each gender:
   - **Positive prediction rate** — how often the model predicts >50K
   - **True Positive Rate** — how many truly high-income people it finds (equal opportunity)
   - **Demographic parity gap** — difference in positive prediction rates between groups

---

## 🚀 Run it

```bash
git clone https://github.com/tabarak402/adult-income-ml.git
cd adult-income-ml
python -m venv venv
source venv/bin/activate      # Windows: venv\Scripts\activate
pip install -r requirements.txt
python src/model.py           # prints metrics and saves charts to outputs/
```

## 📁 Structure

```
adult-income-ml/
├── data/adult.csv        # UCI Adult Census Income dataset
├── src/model.py          # models + fairness analysis + charts
├── outputs/              # generated charts
└── requirements.txt
```

---

## 🇹🇷 Türkçe Özet

Bu proje, gelir tahmini yapan makine öğrenmesi modellerinin **cinsiyete göre farklı davranıp davranmadığını** inceler. En iyi model (Random Forest, %85,4 doğruluk) erkeklerin %25,6'sına, kadınların ise yalnızca %7,7'sine ">50K" tahmini veriyor. Gerçekte yüksek gelirli kadınların sadece %54'ünü yakalıyor (erkeklerde %62). Demographic parity farkı 0,18 — model, verideki tarihsel eşitsizliği öğrenip yeniden üretiyor.
