import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from modelo import importancia_global, treinar_e_avaliar, valores_shap  # noqa: E402
from simulacao import FEATURES, gerar_dados  # noqa: E402


def test_simulacao_reproduzivel():
    assert gerar_dados(seed=3).equals(gerar_dados(seed=3))


def test_modelo_supera_baseline_e_shap_tem_forma():
    df = gerar_dados()
    modelo, teste, p, metricas = treinar_e_avaliar(df)
    assert metricas["auc"] > 0.65
    assert metricas["brier"] < metricas["brier_baseline"]
    valores = valores_shap(modelo, teste[FEATURES])
    assert valores.shape == (len(teste), len(FEATURES))
    assert np.isfinite(valores).all()


def test_proxy_recebe_credito_sem_causar():
    df = gerar_dados()
    modelo, teste, p, _ = treinar_e_avaliar(df)
    imp = importancia_global(valores_shap(modelo, teste[FEATURES]))
    proxy = imp.loc[imp["variavel"] == "cliques_email", "shap_medio_abs"].iloc[0]
    ruido = imp.loc[imp["variavel"] == "ruido_aleatorio", "shap_medio_abs"].iloc[0]
    assert proxy > ruido  # SHAP credita o proxy, embora ele não cause churn
