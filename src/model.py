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