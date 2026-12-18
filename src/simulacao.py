"""Simulação rotulada para estudar o que SHAP mostra — e o que não prova.

DGP conhecido: churn depende de uso, suporte, preço e tempo de casa.
`cliques_email` é proxy correlacionado ao engajamento latente, mas NÃO causa
churn: intervir nele não muda o desfecho. SHAP pode dar crédito a ele mesmo
assim, porque explica o modelo, não o mundo.
"""
import numpy as np
import pandas as pd

FEATURES = ["uso_semanal", "chamados_suporte", "preco_mensal", "tempo_casa_meses",
            "cliques_email", "ruido_aleatorio"]


def gerar_dados(n=4000, seed=42):
    rng = np.random.default_rng(seed)
    engajamento = rng.normal(0, 1, n)                       # latente
    uso = np.clip(5 + 2.2 * engajamento + rng.normal(0, 1.2, n), 0, None)
    suporte = rng.poisson(1.2, n)
    preco = np.clip(rng.normal(90, 25, n), 30, None)
    tempo = rng.integers(1, 60, n)
    cliques = np.clip(3 + 2.5 * engajamento + rng.normal(0, 1.0, n), 0, None)  # proxy, sem efeito causal
    ruido = rng.normal(0, 1, n)
    logit = (-0.6 - 0.45 * engajamento + 0.55 * suporte + 0.012 * (preco - 90)
             - 0.03 * tempo)
    p = 1 / (1 + np.exp(-logit))
    churn = (rng.random(n) < p).astype(int)
    return pd.DataFrame({
        "uso_semanal": uso, "chamados_suporte": suporte, "preco_mensal": preco,
        "tempo_casa_meses": tempo, "cliques_email": cliques,
        "ruido_aleatorio": ruido, "churn": churn,
    })
