from os.path import exists

import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.pyplot import title
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import confusion_matrix, accuracy_score,precision_score,recall_score,f1_score
from sklearn.tree import DecisionTreeClassifier
from  sklearn.ensemble import RandomForestClassifier
from pathlib import Path




df = pd.read_csv("../data/raw/ai4i2020.csv")

print(df.head()) # ilk beş veriyi okur

#print(df.shape) # boyutunu verir
#df.info()
#df.describe()

failure_ct = df["Machine failure"].value_counts() #0 ve 1 değerlerinin kaç kez bulunduğunu gösterir

failure_prp = df["Machine failure"].value_counts(normalize=True) * 100 #yüzdesel dağılım

# plt.bar(failure_ct.index,failure_ct.values)  #grafiği oluşturma

# plt.title("Makine Arıza Dağılımı") #başlık
# plt.xlabel("Arıza durumu") # x ekseni isimlendirme
# plt.ylabel("Makine sayısı") #y ekseni isimlendirme

# plt.savefig("../reports/figures/machine_failure_distribution.png") #grafiği dosya olarak kaydetme
# plt.show() #grafiği gösterme

X = df[["Air temperature [K]","Process temperature [K]", "Rotational speed [rpm]","Torque [Nm]" ,"Tool wear [min]"]] # x'in değerleri makinenin özellikleridir(Kelvin.rpm vs)
y = df["Machine failure"] #y nin değerleri makine arıza sonucudur 0 || 1


X_train, X_test, y_train, y_test = train_test_split(X,y, test_size=0.2, random_state=42, stratify=y)
X_train_part, X_val, y_train_part, y_val = train_test_split(X_train,y_train, test_size=0.25, random_state=42, stratify=y_train)

#test_size = test verisine ayıracağımız oranı belirler 0.2 = yüzde 20
#random_state = 42 -> verinin rastgele bölünmesini sağlar
# stratify = elimizde arızalı makine sayısı azlıktadır bu veri sayısını eğitim ve test kümelerine dengeli oranla dağıtır

# print(y_train.value_counts()) #eğitim verisindeki arızalı ve arızasız makine sayısı
# print(y_test.value_counts()) #test verisindeki arızalı ve arızasız makine sayısı

scaler = StandardScaler() #nesne

              #Eğitim verisi ölçeklendirme
X_train_part_scaled = scaler.fit_transform(X_train_part)
#fit() = eğitim verisndeki her sütunun ortalamasını ve stnadart sapmasını öğrenir
#transform() = Öğrendiği değerleri kullanrak verileri ölçeklendirir
X_val_scaled = scaler.transform(X_val)
X_test_scaled = scaler.transform(X_test)
FINAL_THRESHOLD = 0.50

print(X_train_part_scaled.shape)
print(X_val_scaled.shape)
print(X_test_scaled.shape)


              #   Logistic Regression modelini eğitme

model = LogisticRegression(max_iter=1000, class_weight="balanced") #LogisticRegression sınıfından oluşturulan model nesnesi

model.fit(X_train_part_scaled, y_train_part)
#fit() = Modelin eğitim verilerindeki örüntüleri öğrenmesini sağlayan metot yani modeli eğitir


#                  Model ile Tahmin Yapma

y_pred = model.predict(X_test_scaled)
#predict() = öğrenilen örüntüleri kullanarak yeni veriler hakkında tahmin yapar
y_val_proba = model.predict_proba(X_val_scaled)[:, 1]
y_val_pred_final = (y_val_proba >= FINAL_THRESHOLD).astype(int)

cm_val_50 = confusion_matrix(y_val, y_val_pred_final)
#confusion_matrix() = tahminleri gerçek sonuçlar ile karşılaştırma işlemi yapar
print("0.50 Eşik matrisi:")
print(cm_val_50)

print("\nOlasılıklar:", y_val_proba[:10])

print("Karşılaştırma:", y_val_proba[:10] >= 0.50)

print("Tahminler:", (y_val_proba[:10] >= 0.50).astype(int))


y_pred = model.predict_proba(X_test_scaled) #her sınıf için olasılık skorlarını verir ilk sütun sınıf 0'ı ikinci sütun sınıf 1 olasılığıdır
print(y_pred[:10])

y_val_pred_040 =(y_val_proba >= 0.40).astype(int)
cm_val_040 = confusion_matrix(y_val,y_val_pred_040)

print("0.40 Eşik matrisi:")
print(cm_val_040)

y_val_pred_030 = (y_val_proba >= 0.30).astype(int)

cm_val_030 = confusion_matrix(y_val,y_val_pred_030)
print("\n0.30 eşik matris:")
print(cm_val_030)

print("Accuracy: ",accuracy_score(y_val,y_val_pred_030))
print("Precision: ", precision_score(y_val,y_val_pred_030))
print("Recall: ",recall_score(y_val,y_val_pred_030))
print("F1: ",f1_score(y_val, y_val_pred_030))

# ------- Nihai Test Tahminleri-------
y_test_proba = model.predict_proba(X_test_scaled)[:,1] # Her makine kaydı için arıza olasılığı

y_test_pred_final = (y_test_proba >= FINAL_THRESHOLD).astype(int) #Modelin nihai 0 ve 1 tahmini

print("EŞİK MATRİS: ")
print(confusion_matrix(y_test,y_test_pred_final))
print("\nAccuracy: ",accuracy_score(y_test,y_test_pred_final)*100)
print("Precision: ",precision_score(y_test,y_test_pred_final)*100)
print("Recall: ",recall_score(y_test,y_test_pred_final)*100)
print("F1: ",f1_score(y_test,y_test_pred_final)*100)


# ---      ---         ---     Decision Tree Modeli    ---      ---      ---

tree_model = DecisionTreeClassifier(class_weight="balanced", random_state=42)

tree_model.fit(X_train_part,y_train_part)

                         #--- Decision Tree Validation Tahminleri ---

tree_val_proba = tree_model.predict_proba(X_val)[:,1]
#predict_proba(X_val)[:,1] = Her makinenin yalnızca arıza sınıfının (1) olma olasılığını hesaplar

tree_val_pred_050 = (tree_val_proba >= 0.50).astype(int)
#arıza olasılığı en az %50 ise tahmini 1 değilse 0 yapar

                        #--- Decisio Tree Confusion Matrix ---

tree_cm_050 = confusion_matrix(y_val, tree_val_pred_050) #y_val = gerçek arıza sonuçları , tree_val_pred_050 = Decision tree modelimizin tahminleri
print("\nDecision tree cm: ")
print(tree_cm_050)
print("\nAccuracy: ",accuracy_score(y_val,  tree_val_pred_050)*100)
print("Precision: ",precision_score(y_val,  tree_val_pred_050)*100)
print("Recall: ",recall_score(y_val,  tree_val_pred_050)*100)
print("F1: ",f1_score(y_val,  tree_val_pred_050)*100)


#-------          -----------              Random Forest Modeli          --------      ---------------

forest_model = RandomForestClassifier(n_estimators=100, class_weight="balanced",  random_state=42,  n_jobs=-1)
#n_estimators=100 -> 100 karar ağacı oluşturur
#class_weight="balanced" = Az sayidaki arızalı örneğin önemini artırır
#random_stata=42 -> Deneyin tekrarlanabilir olmasını sağlar
#n_jobs=-1 -> İşlemcinin kullanabilir çekirdeklerini kullanır

forest_model.fit(X_train_part, y_train_part) #modeli eğitimi


#               ---- Random Forest Validation Tahminleri -----
fores_val_proba=forest_model.predict_proba(X_val)[:,1]

forest_val_pred_050 = (fores_val_proba >= 0.50).astype(int)



#                ---- Random Forest Confusion Matrix ---

fores_cm_050 = confusion_matrix(y_val, forest_val_pred_050)
print("\nRandom Forest -CM:")
print(fores_cm_050)

print("\nAccuracy: ",accuracy_score(y_val, forest_val_pred_050)*100)
print("Precision: ",precision_score(y_val, forest_val_pred_050)*100)
print("Recall: ",recall_score(y_val, forest_val_pred_050)*100)
print("F1: ",f1_score(y_val, forest_val_pred_050)*100)


print("\n En yüksek arıza olasılığı: ",fores_val_proba.max())
print("En düşük arıza olasılığı: ",fores_val_proba.min())

print("0.50 ve üzerindeki olasılık sayisi: ", (fores_val_proba >= 0.50).sum())
print("İlk 10 arıza olasılığı: ",fores_val_proba[:10])

print("Arıza tahhmin sayisi:",(forest_val_pred_050 ==1).sum())



                        #--- Random Forest Nihai Eşik ---

FOREST_FINAL_THRESHOLD = 0.50
forest_test_proba = forest_model.predict_proba(X_test)[:, 1]

forest_test_pred_final = (forest_test_proba >= FOREST_FINAL_THRESHOLD).astype(int)


#              --- Random Forest Nihai Test Değerlendirmesi ---

forest_test_cm = confusion_matrix(y_test, forest_test_pred_final)

print("\nRandom Forest - Test CM:")
print(forest_test_cm)
print("\nAccuracy: ",accuracy_score(y_test,  forest_test_pred_final)*100)
print("Precision: ",precision_score(y_test,  forest_test_pred_final)*100)
print("Recall: ",recall_score(y_test,  forest_test_pred_final)*100)
print("F1: ",f1_score(y_test,  forest_test_pred_final)*100)


# --- Decision Tree Nihai Test Değerlendirmesi ---

tree_test_proba = tree_model.predict_proba(X_test)[:,1]

tree_test_pred_final = (tree_test_proba >= 0.50).astype(int)

tree_test_cm = confusion_matrix(y_test, tree_test_pred_final)


print("\nDecision Tree - Test CM:")
print(tree_test_cm)
print("\nAccuracy: ",accuracy_score(y_test,  tree_test_pred_final)*100)
print("Precision: ",precision_score(y_test,  tree_test_pred_final)*100)
print("Recall: ",recall_score(y_test,  tree_test_pred_final)*100)
print("F1: ",f1_score(y_test,  tree_test_pred_final)*100)



# ----   Üç Modelin Test Performansı ---

comparison_result = pd.DataFrame({
    "Model": [
        "Logistic Regression",
        "Decision Tree",
        "Random Forest"
    ],

    "Accuracy (%)": [
         accuracy_score(y_test, y_test_pred_final) * 100,
        accuracy_score(y_test, tree_test_pred_final) * 100,
        accuracy_score(y_test,  forest_test_pred_final) * 100
    ],

    "Precision (%)": [

        precision_score(y_test, y_test_pred_final) * 100,
        precision_score(y_test, tree_test_pred_final) * 100,
        precision_score(y_test,  forest_test_pred_final)*100
    ],

    "Recall (%)": [
        recall_score(y_test, y_test_pred_final)*100,
        recall_score(y_test, tree_test_pred_final)*100,
        recall_score(y_test,  forest_test_pred_final)*100
    ],

    "F1 (%)": [
        f1_score(y_test, y_test_pred_final)*100,
        f1_score(y_test,  tree_test_pred_final)*100,
        f1_score(y_test,  forest_test_pred_final)*100
    ]

})


print("\n-- MODEL KARŞILAŞTIRMA TABLOSU ---")
print(comparison_result.round(2).to_string(index=False))




#--- Model Performans Karşılaştırma Grafiği ----

import os

os.makedirs("../reports/figures",exist_ok=True)

metrics = comparison_result.set_index("Model")[["Precision (%)", "Recall (%)", "F1 (%)"]]

ax = metrics.plot(kind="bar", figsize=(10, 6))

ax.set_title("Model Performance Comparison")
ax.set_xlabel("Models")
ax.set_ylabel("Score (%)")
ax.set_ylim(0, 100)

plt.xticks(rotation=0)
plt.legend(title="Metrics")
plt.tight_layout()

plt.savefig("../reports/figures/model_metrics_comparision.png", dpi=300)

plt.show()