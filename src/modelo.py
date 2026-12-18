"""Treino, avaliação honesta e explicações SHAP."""
import numpy as np
import pandas as pd
import shap
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import train_test_split

from simulacao import FEATURES


def treinar_e_avaliar(df, seed=42):
    treino, teste = train_test_split(df, test_size=0.30, random_state=seed, stratify=df["churn"])
    modelo = HistGradientBoostingClassifier(max_depth=3, learning_rate=0.06,
                                            max_iter=300, random_state=seed)
    modelo.fit(treino[FEATURES], treino["churn"])
    p = modelo.predict_proba(teste[FEATURES])[:, 1]
    baseline = np.full(len(teste), treino["churn"].mean())
    metricas = {
        "n_treino": int(len(treino)), "n_teste": int(len(teste)),
        "prevalencia_teste": float(teste["churn"].mean()),
        "auc": float(roc_auc_score(teste["churn"], p)),
        "pr_auc": float(average_precision_score(teste["churn"], p)),
        "brier": float(brier_score_loss(teste["churn"], p)),
        "brier_baseline": float(brier_score_loss(teste["churn"], baseline)),
    }
    return modelo, teste.reset_index(drop=True), p, metricas


def valores_shap(modelo, X):
    explicador = shap.TreeExplainer(modelo)
    valores = explicador.shap_values(X)
    if isinstance(valores, list):
        valores = valores[1]
    return np.asarray(valores)


def importancia_global(valores, features=FEATURES):
    return (pd.DataFrame({"variavel": features,
                          "shap_medio_abs": np.abs(valores).mean(axis=0)})
            .sort_values("shap_medio_abs", ascending=False).reset_index(drop=True))
