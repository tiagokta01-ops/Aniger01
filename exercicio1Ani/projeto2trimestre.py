# ============================================
# 1. INSPEÇÃO E LIMPEZA INICIAL
# ============================================
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, MinMaxScaler

# Carregar dataset
df = pd.read_csv('game_dataset.csv')

print("=== INSPEÇÃO INICIAL ===")
print(f"Dimensões: {df.shape}")
print(f"\nTipos de dados:\n{df.dtypes}")
print(f"\nValores ausentes:\n{df.isnull().sum()}")
print(f"\nDuplicatas: {df.duplicated().sum()}")

# Remover coluna 'Nome do Jogo' - não traz informação preditiva
df.drop(columns=['Nome do Jogo'], inplace=True)

# Remover duplicatas
df.drop_duplicates(inplace=True)
print(f"\nNovas dimensões após remoção de duplicatas: {df.shape}")

# ============================================
# 2. TRATAMENTO DE VALORES AUSENTES (CORRIGIDO)
# ============================================
print("\n=== TRATAMENTO DE MISSING ===")

# Calculando medianas
median_rating = df['Classificação de Usuários'].median()
median_age = df['Idade Recomendada'].median()

# Preenchimento SEM inplace=True (evita ChainedAssignmentError)
df['Classificação de Usuários'] = df['Classificação de Usuários'].fillna(median_rating)
df['Idade Recomendada'] = df['Idade Recomendada'].fillna(median_age)

print(f"Missing após preenchimento:\n{df.isnull().sum()}")

# ============================================
# 3. TRANSFORMAÇÃO DE VARIÁVEIS CATEGÓRICAS
# ============================================
print("\n=== TRANSFORMAÇÃO CATEGÓRICAS ===")

# Label Encoding para binária
le = LabelEncoder()
df['Lançamento no Brasil'] = le.fit_transform(df['Lançamento no Brasil'])

# One-Hot Encoding para multi-categóricas
df = pd.get_dummies(df, columns=['Gênero', 'Plataforma'], drop_first=False)

print(f"Novas colunas após encoding: {df.shape[1]}")

# ============================================
# 4. DIVISÃO TREINO/TESTE ANTES DA NORMALIZAÇÃO
# ============================================
print("\n=== DIVISÃO TREINO/TESTE ===")
X = df.drop('Preço', axis=1)
y = df['Preço']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print(f"Tamanho treino: {X_train.shape[0]} amostras")
print(f"Tamanho teste: {X_test.shape[0]} amostras")

# ============================================
# 5. NORMALIZAÇÃO (MIN-MAX SCALING)
# ============================================
print("\n=== NORMALIZAÇÃO ===")

cols_to_scale = ['Classificação de Usuários', 'Vendas Globais', 'Idade Recomendada']

print(f"Colunas a serem normalizadas: {cols_to_scale}")
print("Faixas originais (treino):")
for col in cols_to_scale:
    print(f"{col}: min={X_train[col].min():.2f}, max={X_train[col].max():.2f}")

# Aplicar Min-Max Scaling
scaler = MinMaxScaler()
X_train[cols_to_scale] = scaler.fit_transform(X_train[cols_to_scale])
X_test[cols_to_scale] = scaler.transform(X_test[cols_to_scale])

print("\nFaixas após normalização (treino):")
for col in cols_to_scale:
    print(f"{col}: min={X_train[col].min():.2f}, max={X_train[col].max():.2f}")

# ============================================
# RESULTADO FINAL
# ============================================
print("\n=== PRONTO PARA MODELAGEM ===")
print(f"Formato X_train: {X_train.shape}")
print(f"Formato y_train: {y_train.shape}")
print(f"Formato X_test: {X_test.shape}")
print(f"Formato y_test: {y_test.shape}")