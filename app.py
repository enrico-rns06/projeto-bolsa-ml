import streamlit as st
import yfinance as yf
import pandas as pd
import plotly.graph_objects as go
from modelo import treinar_e_avaliar

st.set_page_config(
    page_title="Bolsa ML — Painel Interativo",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Estilo visual sutil apenas nos cartões de métricas (mantendo o tema nativo do Streamlit)
st.markdown(
    """
    <style>
    [data-testid="stMetric"] {
        background-color: rgba(255, 255, 255, 0.04);
        border: 1px solid rgba(128, 128, 128, 0.25);
        padding: 16px 20px;
        border-radius: 12px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# --- Barra lateral ---
st.sidebar.title("🎛️ Controles")

ativos_populares = {
    "Ibovespa (^BVSP)": "^BVSP",
    "Petrobras (PETR4.SA)": "PETR4.SA",
    "Vale (VALE3.SA)": "VALE3.SA",
    "Itaú (ITUB4.SA)": "ITUB4.SA",
    "S&P 500 (^GSPC)": "^GSPC",
    "Apple (AAPL)": "AAPL",
    "Outro ticker...": "OUTRO",
}

escolha = st.sidebar.selectbox("Ativo analisado", list(ativos_populares.keys()))
if ativos_populares[escolha] == "OUTRO":
    ticker = st.sidebar.text_input("Ticker do Yahoo Finance", value="BBAS3.SA").strip().upper()
else:
    ticker = ativos_populares[escolha]

periodo = st.sidebar.select_slider(
    "Janela histórica de treino", options=["2y", "5y", "10y"], value="5y"
)

tipo_grafico = st.sidebar.radio(
    "Estilo do gráfico de preços", ["Candlestick (Velas)", "Linha"], horizontal=True
)

dias_grafico = st.sidebar.slider("Pregões exibidos no gráfico", 30, 250, 90, step=10)

if st.sidebar.button("🔄 Atualizar cotação agora"):
    st.cache_data.clear()

st.sidebar.caption(
    "Aviso: projeto educacional de Ciência de Dados e ML. Não é recomendação financeira."
)


@st.cache_data(ttl=60)
def buscar_cotacao_atual(codigo):
    try:
        intraday = yf.Ticker(codigo).history(period="1d", interval="1m")
        if not intraday.empty:
            preco = float(intraday["Close"].iloc[-1])
            horario = intraday.index[-1].strftime("%d/%m/%Y %H:%M")
            return preco, f"Intraday / tempo real ({horario})"
    except Exception:
        pass
    return None, None


@st.cache_data(ttl=300)
def executar_modelo(codigo, per):
    return treinar_e_avaliar(codigo, per)


# --- Cabeçalho ---
st.title("📈 Bolsa ML — Análise Probabilística")
st.caption(f"Ativo selecionado: **{ticker}** | Modelo: **Random Forest (scikit-learn)**")

try:
    with st.spinner(f"Buscando dados e treinando o modelo para {ticker}..."):
        res = executar_modelo(ticker, periodo)
        preco_live, status_live = buscar_cotacao_atual(ticker)

    preco_exibido = preco_live if preco_live is not None else res["ultimo_fechamento"]
    origem_preco = status_live if status_live is not None else f"Último fechamento ({res['data_hoje']})"

    prob = res["prob_alta"]
    if prob >= 0.55:
        sinal, cor_sinal = "Viés de ALTA", "#22c55e"
    elif prob <= 0.45:
        sinal, cor_sinal = "Viés de QUEDA", "#ef4444"
    else:
        sinal, cor_sinal = "NEUTRO (baixa convicção)", "#f59e0b"

    # Cartões principais no topo
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Cotação atual", f"{preco_exibido:,.2f}", f"{res['variacao_hoje']:+.2%}")
    c2.metric("Chance de ALTA", f"{prob:.1%}", sinal)
    c3.metric("Acurácia (teste recente)", f"{res['acc_teste']:.1%}")
    c4.metric("ROC-AUC (teste recente)", f"{res['auc_teste']:.3f}")
    st.caption(f"Fonte do preço: {origem_preco}")

    # --- Abas ---
    aba1, aba2, aba3 = st.tabs([
        "📊 Visão Geral & Previsão",
        "🧪 Estatística & Avaliação",
        "📘 Como Funciona",
    ])

    # === ABA 1: Visão Geral ===
    with aba1:
        col_gauge, col_resumo = st.columns([1, 1.3])

        with col_gauge:
            fig_gauge = go.Figure(go.Indicator(
                mode="gauge+number",
                value=prob * 100,
                number={"suffix": "%", "font": {"size": 42}},
                title={"text": "Probabilidade de ALTA (próximo pregão)"},
                gauge={
                    "axis": {"range": [0, 100]},
                    "bar": {"color": cor_sinal},
                    "steps": [
                        {"range": [0, 45], "color": "rgba(239, 68, 68, 0.25)"},
                        {"range": [45, 55], "color": "rgba(245, 158, 11, 0.25)"},
                        {"range": [55, 100], "color": "rgba(34, 197, 94, 0.25)"},
                    ],
                    "threshold": {
                        "line": {"color": "gray", "width": 3},
                        "thickness": 0.75,
                        "value": 50,
                    },
                },
            ))
            fig_gauge.update_layout(
                height=300, margin=dict(l=20, r=20, t=50, b=10),
                paper_bgcolor="rgba(0,0,0,0)",
            )
            st.plotly_chart(fig_gauge, config={"displayModeBar": False})

        with col_resumo:
            ultimo = res["dados"].iloc[-1]
            st.subheader("Leitura dos indicadores hoje")
            st.markdown(
                f"Com base no fechamento de **{res['data_hoje']}**, o modelo estima "
                f"**{prob:.1%}** de chance de alta (**{sinal}**). "
                "Estes são os principais sinais que entraram no cálculo:"
            )
            m1, m2, m3 = st.columns(3)
            m1.metric("Retorno (5 dias)", f"{ultimo['Retorno_5d']:+.2%}")
            m2.metric("RSI (14 dias)", f"{ultimo['RSI_14']:.1f}")
            m3.metric("Volatilidade (10d)", f"{ultimo['Volatilidade_10d']:.2%}")

            if ultimo["RSI_14"] > 70:
                st.warning("RSI acima de 70: o ativo subiu forte recentemente (região de sobrecompra).")
            elif ultimo["RSI_14"] < 30:
                st.info("RSI abaixo de 30: o ativo caiu forte recentemente (região de sobrevenda).")
            else:
                st.success("RSI em faixa equilibrada (entre 30 e 70).")

        # Gráfico interativo de preços + médias móveis
        st.subheader(f"Evolução interativa — últimos {dias_grafico} pregões")
        df_plot = res["dados"].copy()
        df_plot["MM7"] = df_plot["Close"].rolling(7).mean()
        df_plot["MM21"] = df_plot["Close"].rolling(21).mean()
        df_plot = df_plot.tail(dias_grafico)

        fig_preco = go.Figure()
        if tipo_grafico == "Candlestick (Velas)":
            fig_preco.add_trace(go.Candlestick(
                x=df_plot.index,
                open=df_plot["Open"], high=df_plot["High"],
                low=df_plot["Low"], close=df_plot["Close"],
                name="Pregão",
            ))
        else:
            fig_preco.add_trace(go.Scatter(
                x=df_plot.index, y=df_plot["Close"],
                mode="lines", name="Fechamento", line=dict(color="#38bdf8", width=2.5),
            ))

        fig_preco.add_trace(go.Scatter(
            x=df_plot.index, y=df_plot["MM7"],
            mode="lines", name="Média Móvel 7d", line=dict(color="#f59e0b", width=1.5, dash="dot"),
        ))
        fig_preco.add_trace(go.Scatter(
            x=df_plot.index, y=df_plot["MM21"],
            mode="lines", name="Média Móvel 21d", line=dict(color="#a855f7", width=1.8),
        ))

        fig_preco.update_layout(
            height=430,
            xaxis_rangeslider_visible=False,
            hovermode="x unified",
            margin=dict(l=10, r=10, t=20, b=10),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        )
        st.plotly_chart(fig_preco, config={"displayModeBar": False})

    # === ABA 2: Estatística & Avaliação ===
    with aba2:
        col_imp, col_mat = st.columns(2)

        with col_imp:
            st.subheader("O que mais pesa na decisão do modelo")
            imp = res["importancias"].sort_values(ascending=True)
            fig_imp = go.Figure(go.Bar(
                x=imp.values * 100,
                y=imp.index,
                orientation="h",
                text=[f"{v:.1%}" for v in imp.values],
                textposition="outside",
                marker_color="#38bdf8",
            ))
            fig_imp.update_layout(
                height=360,
                xaxis_title="Importância (%)",
                margin=dict(l=10, r=65, t=10, b=10),
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
            )
            st.plotly_chart(fig_imp, config={"displayModeBar": False})

        with col_mat:
            st.subheader(f"Matriz de Confusão ({res['total_teste']} pregões recentes)")
            mat = res["matriz"]
            fig_mat = go.Figure(go.Heatmap(
                z=mat,
                x=["Previsto: Queda (0)", "Previsto: Alta (1)"],
                y=["Real: Queda (0)", "Real: Alta (1)"],
                text=mat,
                texttemplate="%{text}",
                textfont={"size": 20},
                colorscale="Blues",
                showscale=False,
            ))
            fig_mat.update_layout(
                height=360,
                margin=dict(l=10, r=10, t=10, b=10),
                paper_bgcolor="rgba(0,0,0,0)",
            )
            st.plotly_chart(fig_mat, config={"displayModeBar": False})

        if res["acc_conf"] is not None:
            st.info(
                f"**Filtro de confiança:** nos **{res['qtd_conf']} pregões** em que o modelo "
                f"teve maior convicção (≥ 55% ou ≤ 45%), a acurácia foi de **{res['acc_conf']:.1%}** "
                f"(contra {res['acc_teste']:.1%} no geral)."
            )

    # === ABA 3: Como Funciona ===
    with aba3:
        st.subheader("Metodologia do Projeto")
        st.markdown(
            """
            1. **Coleta de dados:** histórico diário e cotação intraday obtidos via `yfinance`.
            2. **Engenharia de atributos:** 8 indicadores estatísticos calculados apenas com dados passados (retornos de 1, 5 e 21 dias, distância para médias móveis de 7 e 21 dias, volatilidade de 10 dias, amplitude do dia e RSI de 14 dias).
            3. **Validação temporal:** os 80% de pregões mais antigos treinam o modelo (`RandomForestClassifier`) e os 20% mais recentes testam o desempenho sem vazamento de dados do futuro.
            4. **Interpretação honesta:** mercados financeiros têm alto ruído e mudam de comportamento ao longo do tempo (*concept drift*). Por isso, o painel exibe probabilidades e métricas fora da amostra em vez de prometer certezas.
            """
        )

except Exception as erro:
    st.error(f"Não foi possível carregar o ativo '{ticker}': {erro}")