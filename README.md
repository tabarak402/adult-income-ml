# 🤖 Adult Census Income — Algoritmik Adalet Analizi

> **KADEM Genç Kırmızı Takım** | Yapay Zekâ Sistemlerinde Adalet ve Güvenilirlik Projesi

Makine öğrenmesi modellerinin gelir tahmini yaparken **cinsiyete dayalı ayrımcılık yapıp yapmadığını** teknik olarak inceleyen bir fairness (adalet) analizi projesi.

---

## 📌 Proje Hakkında

UCI Adult Census Income veri seti kullanılarak üç farklı sınıflandırma modeli eğitilmiş ve bu modellerin **kadın ve erkek bireylere farklı tahmin yapıp yapmadığı** analiz edilmiştir.

Bu çalışma; algoritmik önyargının, ayrımcılığın ve YZ sistemlerindeki adalet sorunlarının teknik olarak nasıl tespit edileceğini göstermeyi amaçlamaktadır.

---

## 📂 Veri Seti

- **Kaynak:** [Kaggle — UCI Adult Census Income](https://www.kaggle.com/datasets/uciml/adult-census-income)
- **Boyut:** ~48.000 satır, 15 sütun
- **Hedef:** Bir bireyin yıllık geliri `>50K` mi `<=50K` mi?
- **Önemli değişkenler:** `sex`, `education`, `occupation`, `race`, `hours-per-week`

> ⚠️ Veri dosyası (`adult.csv`) repo içinde yer almamaktadır. Yukarıdaki Kaggle bağlantısından indirip `data/` klasörüne koyunuz.

---

## 🧠 Kullanılan Modeller

| Model | Açıklama |
|---|---|
| Logistic Regression | Temel doğrusal sınıflandırıcı |
| SVM (RBF kernel) | Destek vektör makinesi |
| Random Forest | Topluluk öğrenmesi yöntemi |

---

## ⚖️ Fairness (Adalet) Analizi

Sadece genel doğruluk skoru yeterli değildir. Bu projede aşağıdaki metrikler **cinsiyete göre ayrı ayrı** hesaplanmıştır:

- **>50K tahmin oranı** — Model kadınlara ve erkeklere yüksek gelir etiketini ne sıklıkla veriyor?
- **True Positive Rate** — Gerçekten yüksek gelirli olan kadın/erkekleri model yakalayabiliyor mu?
- **Demographic Parity Farkı** — İki grup arasındaki pozitif tahmin uçurumu

> 💡 Veri setinde erkekler %30, kadınlar yalnızca %11 oranında >50K grubundadır.
> Model bu tarihi eşitsizliği öğrenerek yeniden üretmektedir.
> Bu durum, YZ sistemlerinde fırsat eşitliği açısından ciddi bir risk oluşturmaktadır.

---

## 🚀 Kurulum ve Çalıştırma

```bash
# 1. Repoyu klonla
git clone https://github.com/KULLANICI_ADIN/adult-income-ml.git
cd adult-income-ml

# 2. Sanal ortam oluştur
python -m venv venv
source venv/bin/activate        # Mac/Linux
# venv\Scripts\activate         # Windows

# 3. Bağımlılıkları yükle
pip install -r requirements.txt

# 4. Modeli çalıştır
python src/model.py
```

---

## 📁 Klasör Yapısı

```
adult-income-ml/
├── data/
│   └── adult.csv          # Kaggle'dan indirilecek (repoya dahil değil)
├── src/
│   └── model.py           # Modeller + fairness analizi
├── requirements.txt
├── .gitignore
└── README.md
```
