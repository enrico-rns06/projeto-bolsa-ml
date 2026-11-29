import yfinance as yf
import pandas as pd
import numpy as np
from scipy.stats import mannwhitneyu

# Coleta dos dados
ticker = "^BVSP"
dados = yf.download(ticker, period="5y", interval="1d", progress=False)
if isinstance(dados.columns, pd.MultiIndex):
    dados.columns = dados.columns.get_level_values(0)

# Engenharia de atributos (apenas dados disponíveis até o fechamento de hoje)
dados["Retorno_1d"] = dados["Close"].pct_change(1)
dados["Retorno_5d"] = dados["Close"].pct_change(5)
dados["Retorno_21d"] = dados["Close"].pct_change(21)

mm7 = dados["Close"].rolling(7).mean()
mm21 = dados["Close"].rolling(21).mean()
dados["Dist_MM7"] = (dados["Close"] / mm7) - 1
dados["Dist_MM21"] = (dados["Close"] / mm21) - 1

dados["Volatilidade_10d"] = dados["Retorno_1d"].rolling(10).std()
dados["Amplitude"] = (dados["High"] - dados["Low"]) / dados["Close"]

# Cálculo do RSI (14 dias)
delta = dados["Close"].diff()
ganhos = delta.clip(lower=0).rolling(14).mean()
perdas = (-delta.clip(upper=0)).rolling(14).mean()
rs = ganhos / perdas.replace(0, np.nan)
dados["RSI_14"] = 100 - (100 / (1 + rs))

# Criação do Alvo corrigida
dados["Fechamento_Amanha"] = dados["Close"].shift(-1)
dados = dados.dropna()  # Remove a última linha 
dados["Alvo"] = (dados["Fechamento_Amanha"] > dados["Close"]).astype(int)

features = [
    "Retorno_1d", "Retorno_5d", "Retorno_21d",
    "Dist_MM7", "Dist_MM21", "Volatilidade_10d",
    "Amplitude", "RSI_14"
]

# Resumo estatístico e Teste de Mann-Whitney (Alta vs Queda)
print(f"Base limpa pronta: {len(dados)} pregões e {len(features)} indicadores.\n")
print(f"{'Indicador':<18} {'Média (Alta)':>14} {'Média (Queda)':>14} {'p-valor':>10}")
print("-" * 60)

for col in features:
    alta = dados.loc[dados["Alvo"] == 1, col]
    queda = dados.loc[dados["Alvo"] == 0, col]
    _, p_valor = mannwhitneyu(alta, queda, alternative="two-sided")
    print(f"{col:<18} {alta.mean():>14.5f} {queda.mean():>14.5f} {p_valor:>10.4f}")