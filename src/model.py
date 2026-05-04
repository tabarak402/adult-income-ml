import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score
import warnings
warnings.filterwarnings('ignore')

# ── 1. VERİ YÜKLEMEsı ────────────────────────────────────────
df = pd.read_csv("data/adult.csv")
print("Veri boyutu:", df.shape)

# ── 2. ÖN İŞLEME ─────────────────────────────────────────────
# Boşluk temizle
df = df.replace(" ?", np.nan).dropna()

# Kategorik sütunları sayıya çevir
le = LabelEncoder()
for col in df.select_dtypes(include="object").columns:
    df[col] = le.fit_transform(df[col])

# Özellikler ve hedef
X = df.drop("income", axis=1)
y = df["income"]

# Eğitim / test bölme
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42)

# Ölçekleme (SVM ve LR için önemli)
scaler = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)
X_test_sc  = scaler.transform(X_test)

# ── 3. MODELLER ───────────────────────────────────────────────
models = {
    "Logistic Regression": LogisticRegression(max_iter=500),
    "SVM":                 SVC(kernel="rbf"),
    "Random Forest":       RandomForestClassifier(n_estimators=100, random_state=42),
}

for name, model in models.items():
    X_tr = X_train_sc if name != "Random Forest" else X_train
    X_te = X_test_sc  if name != "Random Forest" else X_test
    model.fit(X_tr, y_train)
    preds = model.predict(X_te)
    print(f"\n{'='*40}")
    print(f"  {name}")
    print(f"  Doğruluk: {accuracy_score(y_test, preds):.4f}")
    print(classification_report(y_test, preds,
          target_names=["<=50K", ">50K"]))


# ── 4. CİNSİYET BAZLI FAİRNESS ANALİZİ ──────────────────────
print("\n" + "="*50)
print("  CİNSİYET BAZLI FAİRNESS ANALİZİ (Random Forest)")
print("="*50)

# Test setine orijinal cinsiyet bilgisini geri ekle
X_test_orig = X_test.copy()
X_test_orig["income_pred"] = models["Random Forest"].predict(X_test)
X_test_orig["income_actual"] = y_test.values

# adult.csv'de "sex" sütunu: 0 = Female, 1 = Male (LabelEncoder sıralaması)
# Kontrol etmek için:
# df["sex"].value_counts()  → genellikle 0=Female, 1=Male

for sex_val, sex_label in [(0, "Kadın (Female)"), (1, "Erkek (Male)")]:
    subset = X_test_orig[X_test_orig["sex"] == sex_val]
    if len(subset) == 0:
        continue
    acc = accuracy_score(subset["income_actual"], subset["income_pred"])
    
    # >50K tahmin oranı (pozitif oran)
    pos_rate = (subset["income_pred"] == 1).mean()
    
    # Gerçekte >50K olanlardan kaçına doğru tahmin yapıldı (True Positive Rate)
    tp_mask = subset["income_actual"] == 1
    tpr = (subset.loc[tp_mask, "income_pred"] == 1).mean() if tp_mask.sum() > 0 else 0
    
    print(f"\n  {sex_label} (n={len(subset)})")
    print(f"  Doğruluk          : {acc:.4f}")
    print(f"  >50K tahmin oranı : {pos_rate:.4f}  ← modelin pozitif etiket vermesi")
    print(f"  True Positive Rate: {tpr:.4f}  ← gerçek yüksek gelirlileri yakalama")
    print(classification_report(
        subset["income_actual"], subset["income_pred"],
        target_names=["<=50K", ">50K"]))

# Demographic Parity farkı
male   = X_test_orig[X_test_orig["sex"] == 1]
female = X_test_orig[X_test_orig["sex"] == 0]
dp_gap = (male["income_pred"] == 1).mean() - (female["income_pred"] == 1).mean()
print(f"\n  ⚠️  Demographic Parity Farkı (Erkek - Kadın): {dp_gap:.4f}")
print("  (0'a ne kadar yakınsa o kadar adil; >0.1 ise anlamlı fark var)")



# ── 5. GRAFİKLER ─────────────────────────────────────────────
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix
import os

os.makedirs("outputs", exist_ok=True)

# 1. Model Doğruluk Karşılaştırması
model_names = list(models.keys())
accuracies = []
for name, model in models.items():
    X_tr = X_train_sc if name != "Random Forest" else X_train
    X_te = X_test_sc  if name != "Random Forest" else X_test
    preds = model.predict(X_te)
    accuracies.append(accuracy_score(y_test, preds))

plt.figure(figsize=(8, 5))
bars = plt.bar(model_names, accuracies, color=["#4C72B0", "#DD8452", "#55A868"])
plt.ylim(0.75, 0.90)
plt.title("Model Doğruluk Karşılaştırması", fontsize=14, fontweight="bold")
plt.ylabel("Doğruluk (Accuracy)")
for bar, acc in zip(bars, accuracies):
    plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.002,
             f"{acc:.4f}", ha="center", fontsize=11)
plt.tight_layout()
plt.savefig("outputs/1_model_accuracy.png", dpi=150)
plt.close()
print("✅ 1_model_accuracy.png kaydedildi")

# 2. Kadın vs Erkek >50K Tahmin Oranı
rf_model = models["Random Forest"]
X_test_orig2 = X_test.copy()
X_test_orig2["income_pred"] = rf_model.predict(X_test)
X_test_orig2["income_actual"] = y_test.values

female = X_test_orig2[X_test_orig2["sex"] == 0]
male   = X_test_orig2[X_test_orig2["sex"] == 1]

categories = [">50K Tahmin Oranı", "True Positive Rate"]
female_vals = [
    (female["income_pred"] == 1).mean(),
    (female.loc[female["income_actual"]==1, "income_pred"] == 1).mean()
]
male_vals = [
    (male["income_pred"] == 1).mean(),
    (male.loc[male["income_actual"]==1, "income_pred"] == 1).mean()
]

x = range(len(categories))
width = 0.35
plt.figure(figsize=(8, 5))
plt.bar([i - width/2 for i in x], female_vals, width, label="Kadın", color="#E76F8A")
plt.bar([i + width/2 for i in x], male_vals,   width, label="Erkek", color="#4C72B0")
plt.xticks(list(x), categories)
plt.ylim(0, 0.8)
plt.title("Cinsiyet Bazlı Fairness Analizi (Random Forest)", fontsize=13, fontweight="bold")
plt.ylabel("Oran")
plt.legend()
for i, (fv, mv) in enumerate(zip(female_vals, male_vals)):
    plt.text(i - width/2, fv + 0.01, f"{fv:.2f}", ha="center", fontsize=10)
    plt.text(i + width/2, mv + 0.01, f"{mv:.2f}", ha="center", fontsize=10)
plt.tight_layout()
plt.savefig("outputs/2_fairness_gender.png", dpi=150)
plt.close()
print("✅ 2_fairness_gender.png kaydedildi")

# 3. Confusion Matrix (her model için)
fig, axes = plt.subplots(1, 3, figsize=(15, 4))
for ax, (name, model) in zip(axes, models.items()):
    X_te = X_test_sc if name != "Random Forest" else X_test
    preds = model.predict(X_te)
    cm = confusion_matrix(y_test, preds)
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax,
                xticklabels=["<=50K", ">50K"],
                yticklabels=["<=50K", ">50K"])
    ax.set_title(name, fontweight="bold")
    ax.set_xlabel("Tahmin")
    ax.set_ylabel("Gerçek")
plt.suptitle("Confusion Matrix — Tüm Modeller", fontsize=14, fontweight="bold")
plt.tight_layout()
plt.savefig("outputs/3_confusion_matrix.png", dpi=150)
plt.close()
print("✅ 3_confusion_matrix.png kaydedildi")

# 4. Feature Importance (Random Forest)
rf = models["Random Forest"]
importances = rf.feature_importances_
feat_names = X.columns.tolist()
feat_df = pd.DataFrame({"feature": feat_names, "importance": importances})
feat_df = feat_df.sort_values("importance", ascending=True).tail(10)

plt.figure(figsize=(8, 6))
colors = ["#E76F8A" if f == "sex" else "#4C72B0" for f in feat_df["feature"]]
plt.barh(feat_df["feature"], feat_df["importance"], color=colors)
plt.title("Feature Importance — Random Forest\n(pembe = cinsiyet değişkeni)",
          fontsize=13, fontweight="bold")
plt.xlabel("Önem Skoru")
plt.tight_layout()
plt.savefig("outputs/4_feature_importance.png", dpi=150)
plt.close()
print("✅ 4_feature_importance.png kaydedildi")

print("\n🎉 Tüm grafikler outputs/ klasörüne kaydedildi!")