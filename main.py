import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsRegressor
from sklearn import metrics as me
from sklearn.preprocessing import StandardScaler

target_coluna = "W"
remover_colunas = ["Team", "League", "Year", "Playoffs", "G", "RankPlayoffs", "RankSeason"]

# foco nas vencidas com base nas metricas ofensivas e defensivas
# outras colunas que demostram os resultados, enviesam o modelo

def metricas(texto, y_teste, y_pred):
    mae = me.mean_absolute_error(y_teste, y_pred)
    mse = me.mean_squared_error(y_teste, y_pred)
    rmse = np.sqrt(mse)
    r2 = me.r2_score(y_teste, y_pred)
    print("\n------------------------------------", texto)
    print("------------------------------------")
    print(f"MAE ...............: {mae:.4f}")
    print(f"MSE ...............: {mse:.4f}")
    print(f"RMSE ..............: {rmse:.4f}")
    print(f"R² ................: {r2:.4f}")

def ler_arquivo(arquivo):
    # tratamento de dados sendo feita dentro do código
    df = pd.read_csv(arquivo, na_values=['?'])
    df = df.dropna(subset=[target_coluna])
    target = df[target_coluna].astype(float).values
    df = df.drop(columns=[c for c in remover_colunas if c in df.columns])
    df = df.apply(pd.to_numeric, errors='coerce')
    df = df.fillna(df.median(numeric_only=True))
    atributos = df.values.astype(float)
    df.to_csv('dados_processados.txt', sep=',', index=False)
    return atributos, target

def knn_treino(x_train, y_train):
    knn_model = KNeighborsRegressor(
        n_neighbors=15,
        weights='distance',
        algorithm='auto',
        leaf_size=30,
        p=1,
        metric='minkowski',
        n_jobs=-1
    )
    knn_model.fit(x_train, y_train)
    return knn_model

def knn_teste(x_teste, y_teste, knn_model):
    y_pred = knn_model.predict(x_teste)
    metricas("KNN", y_teste, y_pred)

# ==============================================================
# MÓDULO PRINCIPAL
# ==============================================================
arquivo = "dados.txt"
feat, target = ler_arquivo(arquivo)

x_treino, x_teste, y_treino, y_teste = train_test_split(
    feat, target, test_size=0.2, random_state=42
)

scaler = StandardScaler()
x_treino_sc = scaler.fit_transform(x_treino)
x_teste_sc = scaler.transform(x_teste)

modelo = knn_treino(x_treino_sc, y_treino)
knn_teste(x_teste_sc, y_teste, modelo)