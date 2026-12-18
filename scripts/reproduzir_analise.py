"""Um comando reproduz treino, SHAP global/local e a figura.

Uso:  python scripts/reproduzir_analise.py
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from modelo import importancia_global, treinar_e_avaliar, valores_shap  # noqa: E402
from simulacao import FEATURES, gerar_dados  # noqa: E402


def main():
    df = gerar_dados()
    (ROOT / "data").mkdir(exist_ok=True)
    df.to_csv(ROOT / "data/simulado.csv", index=False)
    reports = ROOT / "reports"; reports.mkdir(exist_ok=True)

    modelo, teste, p, metricas = treinar_e_avaliar(df)
    valores = valores_shap(modelo, teste[FEATURES])
    importancia = importancia_global(valores)
    importancia.to_csv(reports / "importancia_global_shap.csv", index=False)

    # Caso local: cliente de maior risco previsto no teste.
    idx = int(np.argmax(p))
    local = pd.DataFrame({"variavel": FEATURES,
                          "valor": teste.loc[idx, FEATURES].values,
                          "shap": valores[idx]}).sort_values("shap", key=abs, ascending=False)
    local.to_csv(reports / "explicacao_local_maior_risco.csv", index=False)

    # Intervenção no proxy: zerar cliques muda a previsão, não o churn real.
    alterado = teste.copy(); alterado["cliques_email"] = 0
    p_alterado = modelo.predict_proba(alterado[FEATURES])[:, 1]
    intervencao = {
        "prob_media_original": float(p.mean()),
        "prob_media_cliques_zerados": float(p_alterado.mean()),
        "leitura": "a previsão muda porque o modelo usa o proxy; o churn verdadeiro não mudaria, pois cliques não causam churn no DGP",
    }

    resumo = {"simulado": True, "metricas": metricas,
              "importancia_global": importancia.to_dict("records"),
              "caso_local": {"probabilidade_prevista": float(p[idx]),
                             "churn_observado": int(teste.loc[idx, "churn"]),
                             "contribuicoes": local.to_dict("records")},
              "intervencao_proxy": intervencao}
    (reports / "resumo.json").write_text(json.dumps(resumo, ensure_ascii=False, indent=2), encoding="utf-8")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    imp = importancia.iloc[::-1]
    cores = ["crimson" if v == "cliques_email" else "#2c7fb8" for v in imp["variavel"]]
    axes[0].barh(imp["variavel"], imp["shap_medio_abs"], color=cores)
    axes[0].set_xlabel("|SHAP| médio"); axes[0].set_title("Importância global (proxy em vermelho)")
    loc = local.iloc[::-1]
    axes[1].barh(loc["variavel"], loc["shap"],
                 color=["crimson" if v < 0 else "#2c7fb8" for v in loc["shap"]])
    axes[1].axvline(0, color="black", linewidth=0.8)
    axes[1].set_xlabel("Contribuição SHAP"); axes[1].set_title("Caso local de maior risco")
    fig.tight_layout(); fig.savefig(reports / "figura_resumo.png", dpi=150); plt.close(fig)

    print(json.dumps(metricas, indent=2))
    print(importancia.to_string(index=False))
    print(intervencao)


if __name__ == "__main__":
    main()
