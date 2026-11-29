import yfinance as yf
import pandas as pd

ticker = "^BVSP"

dados = yf.download(ticker, period="5y", interval="1d")

if isinstance(dados.columns, pd.MultiIndex):
    dados.columns = dados.columns.get_level_values(0)

dados["Retorno_Diario"] = dados["Close"].pct_change()

dados["Alvo"] = (dados["Close"].shift(-1) > dados["Close"]).astype(int)

dados = dados.dropna()

print(f"Total de pregões carregados: {len(dados)}")
print("\nProporção de dias de alta (1) vs queda (0):")
print(dados["Alvo"].value_counts(normalize=True).round(3))

print("\nÚltimas 5 linhas da tabela:")
print(dados[["Close", "Volume", "Retorno_Diario", "Alvo"]].tail())