import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import roc_auc_score, classification_report
import joblib

# 1) Carregar dataset
df = pd.read_csv("datasets/vendas_callcenter.csv", sep=";")

# 2) Alvo: 1 = Pago/Ativo, 0 = Cancelado/Pendente
df["alvo"] = df["Status"].apply(lambda x: 1 if x in ["Pago", "Ativo"] else 0)

# 3) Remover PII e colunas de data do modelo (mantemos no dataset para análise, mas não no treino)
X = df.drop(columns=["CPF", "Nome", "Telefone", "Status", "Data", "Data Pago", "alvo"])
y = df["alvo"]

# 4) Encodar categóricas com LabelEncoder (salvando encoders)
encoders = {}
for col in X.select_dtypes(include="object").columns:
    le = LabelEncoder()
    X[col] = le.fit_transform(X[col].astype(str))
    encoders[col] = le

# 5) Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)

# 6) Treinar modelo
modelo = RandomForestClassifier(n_estimators=300, max_depth=12, random_state=42, n_jobs=-1)
modelo.fit(X_train, y_train)

# 7) Avaliar
y_pred = modelo.predict(X_test)
y_proba = modelo.predict_proba(X_test)[:, 1]
print("\nMétricas do modelo:")
print(classification_report(y_test, y_pred, digits=4))
print("ROC AUC:", round(roc_auc_score(y_test, y_proba), 4))

# 8) Salvar artefatos
joblib.dump(modelo, "modelo_callcenter.pkl")
joblib.dump(encoders, "encoders.pkl")
print("\nArtefatos salvos: modelo_callcenter.pkl, encoders.pkl")
