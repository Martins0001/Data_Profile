import streamlit as st
import pandas as pd
import altair as alt
from sklearn.metrics import roc_curve, auc
import joblib

st.title("Análise de Perfil das Vendas - Call Center")
df = pd.read_csv("datasets/vendas_callcenter.csv", sep=";")
df.columns = df.columns.str.strip()            
df.columns = df.columns.str.replace("ç", "c") 
df.columns = df.columns.str.replace("é", "e") 
df.columns = df.columns.str.replace("á", "a") 
df.columns = df.columns.str.replace("õ", "o") 

st.subheader("📌 Amostra das Vendas")
st.write(df.head())
# Preparar exe roc
df_eval = df.copy()
df_eval["alvo"] = df_eval["Status"].apply(lambda x: 1 if x in ["Pago", "Ativo"] else 0)
modelo = joblib.load("modelo_callcenter.pkl")
encoders = joblib.load("encoders.pkl")
st.success("Modelo e encoders carregados!")

# eXE ROC 
st.subheader("📈 Avaliação ROC")
X_eval = df_eval.drop(columns=["CPF", "Nome", "Telefone", "Status", "Data", "Data Pago", "alvo"], errors='ignore').copy()
for col in X_eval.select_dtypes(include="object").columns:
    if col in encoders:
        X_eval[col] = encoders[col].transform(X_eval[col].astype(str))

y_true = df_eval["alvo"].values
y_proba = modelo.predict_proba(X_eval)[:, 1]

# ROC
roc_df = pd.DataFrame({'fpr': roc_curve(y_true, y_proba)[0], 'tpr': roc_curve(y_true, y_proba)[1]})
roc_chart = alt.Chart(roc_df).mark_line(color='blue').encode(
    x='fpr',
    y='tpr'
).properties(
    width=600,
    height=400,
    title=f'Curva ROC (AUC = {auc(roc_df["fpr"], roc_df["tpr"]):.3f})'
) + alt.Chart(pd.DataFrame({'x':[0,1],'y':[0,1]})).mark_line(strokeDash=[5,5], color='gray').encode(x='x', y='y')

st.altair_chart(roc_chart)

# EDA
st.subheader("📊 Análise Exploratória")

# Filtro
vendedores = ["Todos"] + sorted(df["Vendedor"].astype(str).unique())
vendedor_selecionado = st.selectbox("Filtrar por Vendedor", vendedores)

if vendedor_selecionado != "Todos":
    df_filtrado = df[df["Vendedor"] == vendedor_selecionado]
else:
    df_filtrado = df
status_chart = alt.Chart(df_filtrado).mark_bar().encode(
    x=alt.X('Status', sort='-y'),
    y='count()',
    tooltip=['Status', 'count()']
).properties(width=600, height=300, title=f'Distribuição dos Status ({vendedor_selecionado})')

st.altair_chart(status_chart)

conv_df = df_filtrado.groupby("Especie")["Status"].apply(
    lambda x: (x.isin(["Pago","Ativo"]).mean())
).reset_index()

conv_chart = alt.Chart(conv_df).mark_bar(color='green').encode(
    x='Especie',
    y='Status',
    tooltip=['Especie','Status']
).properties(
    width=600,
    height=300,
    title=f'Taxa de Conversão por Espécie ({vendedor_selecionado})'
)

st.altair_chart(conv_chart)

# Importância das variaveis
st.subheader("📌 Importancia das Variaveis")
importances = modelo.feature_importances_
features = X_eval.columns
imp_df = pd.DataFrame({"Feature": features, "Importancia": importances})
imp_df = imp_df[imp_df["Feature"] != "ADE"].sort_values(by="Importancia", ascending=False)
imp_df = imp_df[imp_df["Feature"] != "Vendedor"].sort_values(by="Importancia", ascending=False)
imp_chart = alt.Chart(imp_df).mark_bar().encode(
    x='Importancia',
    y=alt.Y('Feature', sort='-x'),
    tooltip=['Feature', 'Importancia']
).properties(width=600, height=400, title='Importancia das Features')
st.altair_chart(imp_chart)

# Previsao para nova venda 
st.subheader("Simular nova venda")

produto = st.selectbox("Produto", sorted(df["Produto"].astype(str).unique()))
banco = st.selectbox("Banco", sorted(df["Banco"].astype(str).unique()))
valor_parcela = st.number_input("Valor Parcela", min_value=0, value=int(df["ValorParcela"].median()))
valor = st.number_input("Valor Total", min_value=0, value=int(df["Valor"].median()))
especie = st.selectbox("Especie", sorted(df["Especie"].astype(str).unique()))
estado = st.selectbox("Estado", sorted(df["Estado"].astype(str).unique()))
vendedor = st.selectbox("Vendedor", sorted(df["Vendedor"].astype(str).unique()))
origem = st.selectbox("Origem", sorted(df["Origem"].astype(str).unique()))
parcela_novo = st.slider("Parcelas", 1, 72, int(df["ParcelaNovo"].median()))

novo = pd.DataFrame(columns=modelo.feature_names_in_)
novo.loc[0, "Produto"] = produto
novo.loc[0, "Banco"] = banco
novo.loc[0, "ValorParcela"] = valor_parcela
novo.loc[0, "Valor"] = valor
novo.loc[0, "Especie"] = especie
novo.loc[0, "Estado"] = estado
novo.loc[0, "Vendedor"] = vendedor
novo.loc[0, "Origem"] = origem
novo.loc[0, "ParcelaNovo"] = parcela_novo


for col in novo.columns:
    if pd.isna(novo.loc[0, col]):
        if col in encoders:
            novo.loc[0, col] = df[col].mode()[0] if col in df.columns else "desconhecido"
        else:
            novo.loc[0, col] = 0

for col in novo.select_dtypes(include="object").columns:
    if col in encoders:
        novo[col] = encoders[col].transform(novo[col].astype(str))

prob = modelo.predict_proba(novo)[:, 1][0]
st.markdown(f"**Probabilidade de a venda ser concluída (Pago/Ativo): {prob:.2%}**")

# Exportacao
st.subheader("📤 Exportar Leads Priorizados")
df_eval["probabilidade"] = y_proba
top_leads = df_eval.sort_values(by="probabilidade", ascending=False).head(50)
st.write(top_leads[["Nome","Telefone","Banco","Produto","Vendedor","Origem","probabilidade"]])

csv = top_leads.to_csv(index=False, sep=";").encode("utf-8")
st.download_button("⬇️ Baixar Leads Priorizados", data=csv, file_name="leads_priorizados.csv", mime="text/csv")
