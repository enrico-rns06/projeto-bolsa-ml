# 📈 Bolsa ML — Análise Probabilística da Bolsa com Machine Learning

Projeto de Ciência de Dados e Machine Learning que coleta dados reais da bolsa de valores, aplica análise estatística e validação temporal sem vazamento de dados, treina um classificador no `scikit-learn` para estimar a probabilidade de alta no próximo pregão e disponibiliza os resultados em um painel interativo.

> **Aviso:** projeto estritamente educacional e de portfólio. Não constitui recomendação financeira ou de investimento.

## 🎯 Objetivo

Demonstrar rigor em **estatística e modelagem** em séries temporais financeiras:

- Estimar probabilidades de direção (em vez de prometer certezas em mercados ruidosos).
- Evitar vazamento de dados (_data leakage_) usando divisão cronológica e `TimeSeriesSplit`.
- Avaliar o modelo de forma transparente fora da amostra, documentando fenômenos reais como mudança de regime de mercado (_concept drift_).

## 🛠️ Tecnologias Utilizadas

- **Python 3.12**
- **Coleta de dados:** `yfinance` (B3 e bolsas globais, histórico diário e cotação intraday)
- **Estatística & Modelagem:** `pandas`, `numpy`, `scipy`, `scikit-learn`
- **Interface & Visualização:** `Streamlit`, `Plotly`

## 🧪 Metodologia e Principais Achados (`^BVSP` — 5 anos)

1. **Engenharia de atributos (8 indicadores calculados apenas com dados passados):**
   Retornos acumulados (`1d`, `5d`, `21d`), distância para médias móveis (`7d`, `21d`), volatilidade móvel (`10d`), amplitude diária e `RSI (14d)`.
2. **Teste estatístico (Mann-Whitney U — dias que antecederam alta vs. queda):**
   `Retorno_5d` (p = 0,0167), `Dist_MM7` (p = 0,0255) e `Dist_MM21` (p = 0,0411) apresentaram diferença estatisticamente significativa (p menor que 0,05), indicando sinal de _momentum_ de curto prazo.
3. **Validação temporal (`TimeSeriesSplit` em 5 janelas):**

| Modelo                       | Acurácia Média | ROC-AUC Médio |
| :--------------------------- | :------------: | :-----------: |
| Baseline (`DummyClassifier`) |     49,4%      |     0,500     |
| Regressão Logística          |     50,5%      |     0,499     |
| HistGradientBoosting         |     50,9%      |     0,522     |
| **Random Forest**            |   **51,3%**    |   **0,527**   |

4. **Observação sobre _Concept Drift_:**
   No recorte isolado dos 245 pregões mais recentes, o desempenho caiu (ROC-AUC = 0,460), evidenciando que padrões históricos de curto prazo perdem estabilidade quando o regime de mercado muda.

## ▶️ Como Rodar Localmente

```bash
git clone [https://github.com/SEU-USUARIO/projeto-bolsa-ml.git](https://github.com/SEU-USUARIO/projeto-bolsa-ml.git)
cd projeto-bolsa-ml
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```
## Criado por:

Enrico Reno
