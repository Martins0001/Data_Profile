import pandas as pd

# carregar dataset
df = pd.read_csv("datasets/clientes_adesao.csv")

# ver colunas
print("\nPrimeiras linhas do dataset:")
print(df.head())

print("\nInformações do dataset:")
print(df.info())

# taxa de adesão
print("\nTaxa de adesão:")
print(df['aderiu'].value_counts(normalize=True))

# estatísticas apenas das colunas numéricas
print("\nResumo estatístico (somente numéricas):")
print(df.select_dtypes(include="number").describe())
