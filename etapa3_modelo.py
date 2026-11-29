import yfinance as yf
import pandas as pd
import numpy as np
from sklearn.model_selection import TimeSeriesSplit, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier

# Coleta e indicadores
ticker = "^BVSP"
dados = yf.download(ticker, period="5y", interval="1d", progress=False)
if isinstance(dados.columns, pd.MultiIndex):
    dados.columns = dados.columns.get_level_values(0)

dados["Retorno_1d"] = dados["Close"].pct_change(1)
dados["Retorno_5d"] = dados["Close"].pct_change(5)
dados["Retorno_21d"] = dados["Close"].pct_change(21)

mm7 = dados["Close"].rolling(7).mean()
mm21 = dados["Close"].rolling(21).mean()
dados["Dist_MM7"] = (dados["Close"] / mm7) - 1
dados["Dist_MM21"] = (dados["Close"] / mm21) - 1

dados["Volatilidade_10d"] = dados["Retorno_1d"].rolling(10).std()
dados["Amplitude"] = (dados["High"] - dados["Low"]) / dados["Close"]

delta = dados["Close"].diff()
ganhos = delta.clip(lower=0).rolling(14).mean()
perdas = (-delta.clip(upper=0)).rolling(14).mean()
rs = ganhos / perdas.replace(0, np.nan)
dados["RSI_14"] = 100 - (100 / (1 + rs))

features = [
    "Retorno_1d", "Retorno_5d", "Retorno_21d",
    "Dist_MM7", "Dist_MM21", "Volatilidade_10d",
    "Amplitude", "RSI_14"
]

# Separa a linha mais recente para prever o próximo pregão
dados["Fechamento_Amanha"] = dados["Close"].shift(-1)
dados_validos = dados.dropna(subset=features).copy()

linha_hoje = dados_validos[features].iloc[[-1]]
data_hoje = dados_validos.index[-1].strftime("%d/%m/%Y")

# Base histórica completa
dados_treino = dados_validos.dropna(subset=["Fechamento_Amanha"]).copy()
X = dados_treino[features]
y = (dados_treino["Fechamento_Amanha"] > dados_treino["Close"]).astype(int)

# Modelos a comparar
modelos = {
    "Baseline (Chute)": DummyClassifier(strategy="most_frequent"),
    "Regressão Logística": Pipeline([
        ("scaler", StandardScaler()),
        ("modelo", LogisticRegression(max_iter=1000))
    ]),
    "Random Forest": RandomForestClassifier(
        n_estimators=200, max_depth=5, min_samples_leaf=20, random_state=42
    ),
    "HistGradientBoosting": HistGradientBoostingClassifier(
        max_depth=4, learning_rate=0.05, random_state=42
    ),
}

# Validação temporal em 5 janelas
tscv = TimeSeriesSplit(n_splits=5)

print(f"{'Modelo':<22} {'Acurácia':>10} {'ROC-AUC':>10}")
print("-" * 44)

melhor_nome = ""
melhor_auc = -1
melhor_modelo = None

for nome, modelo in modelos.items():
    resultados = cross_validate(
        modelo, X, y, cv=tscv, scoring=["accuracy", "roc_auc"]
    )
    acc = resultados["test_accuracy"].mean()
    auc = resultados["test_roc_auc"].mean()
    print(f"{nome:<22} {acc:>10.3f} {auc:>10.3f}")

    if nome != "Baseline (Chute)" and auc > melhor_auc:
        melhor_auc = auc
        melhor_nome = nome
        melhor_modelo = modelo

# Treina o melhor modelo em todo o histórico e estima a chance do próximo pregão
melhor_modelo.fit(X, y)
prob_alta =  melhor_modelo.predict_proba(linha_hoje)[0][1]

print(f"\nMelhor modelo por ROC-AUC: {melhor_nome} ({melhor_auc:.3f})")
print(f"Último pregão analisado: {data_hoje}")
print(f"Probabilidade estimada de ALTA no próximo pregão: {prob_alta:.1%}")