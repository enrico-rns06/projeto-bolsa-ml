import yfinance as yf
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, roc_auc_score, confusion_matrix

FEATURES = [
    "Retorno_1d", "Retorno_5d", "Retorno_21d",
    "Dist_MM7", "Dist_MM21", "Volatilidade_10d",
    "Amplitude", "RSI_14"
]


def baixar_e_preparar_dados(ticker="^BVSP", periodo="5y"):
    dados = yf.download(ticker, period=periodo, interval="1d", progress=False)
    if dados.empty:
        raise ValueError(f"Não foram encontrados dados para o ticker '{ticker}'.")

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

    dados["Fechamento_Amanha"] = dados["Close"].shift(-1)
    return dados


def treinar_e_avaliar(ticker="^BVSP", periodo="5y"):
    dados = baixar_e_preparar_dados(ticker, periodo)
    dados_validos = dados.dropna(subset=FEATURES).copy()

    linha_hoje = dados_validos[FEATURES].iloc[[-1]]
    ultimo_fechamento = float(dados_validos["Close"].iloc[-1])
    variacao_hoje = float(dados_validos["Retorno_1d"].iloc[-1])
    data_hoje = dados_validos.index[-1].strftime("%d/%m/%Y")

    dados_treino = dados_validos.dropna(subset=["Fechamento_Amanha"]).copy()
    X = dados_treino[FEATURES]
    y = (dados_treino["Fechamento_Amanha"] > dados_treino["Close"]).astype(int)

    corte = int(len(X) * 0.8)
    X_treino, X_teste = X.iloc[:corte], X.iloc[corte:]
    y_treino, y_teste = y.iloc[:corte], y.iloc[corte:]

    modelo_eval = RandomForestClassifier(
        n_estimators=200, max_depth=5, min_samples_leaf=20, random_state=42
    )
    modelo_eval.fit(X_treino, y_treino)

    probs_teste = modelo_eval.predict_proba(X_teste)[:, 1]
    preds_teste = (probs_teste >= 0.5).astype(int)

    acc_teste = accuracy_score(y_teste, preds_teste)
    auc_teste = roc_auc_score(y_teste, probs_teste)
    matriz = confusion_matrix(y_teste, preds_teste)

    filtro_conf = (probs_teste >= 0.55) | (probs_teste <= 0.45)
    if filtro_conf.sum() > 0:
        acc_conf = accuracy_score(y_teste[filtro_conf], preds_teste[filtro_conf])
        qtd_conf = int(filtro_conf.sum())
    else:
        acc_conf = None
        qtd_conf = 0

    modelo_final = RandomForestClassifier(
        n_estimators=200, max_depth=5, min_samples_leaf=20, random_state=42
    )
    modelo_final.fit(X, y)
    prob_alta = float(modelo_final.predict_proba(linha_hoje)[0][1])

    importancias = pd.Series(
        modelo_final.feature_importances_, index=FEATURES
    ).sort_values(ascending=False)

    return {
        "ticker": ticker,
        "dados": dados_validos,
        "data_hoje": data_hoje,
        "ultimo_fechamento": ultimo_fechamento,
        "variacao_hoje": variacao_hoje,
        "prob_alta": prob_alta,
        "acc_teste": acc_teste,
        "auc_teste": auc_teste,
        "acc_conf": acc_conf,
        "qtd_conf": qtd_conf,
        "total_teste": len(y_teste),
        "matriz": matriz,
        "importancias": importancias,
    }