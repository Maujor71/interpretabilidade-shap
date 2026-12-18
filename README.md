# O que SHAP explica — e o que ele não prova

[![CI](https://github.com/Maujor71/interpretabilidade-shap/actions/workflows/ci.yml/badge.svg)](https://github.com/Maujor71/interpretabilidade-shap/actions/workflows/ci.yml)

**Estudo metodológico com dado simulado e rotulado como simulado.** O processo gerador é conhecido: churn depende de engajamento latente, chamados de suporte, preço e tempo de casa. `cliques_email` é apenas proxy do engajamento — **não causa churn**. A pergunta do trabalho: SHAP percebe isso?

![Importância global e caso local](reports/figura_resumo.png)

## Resultado

Modelo de gradient boosting com AUC de teste 0,721, PR-AUC 0,606 e Brier 0,192 contra 0,226 da linha de base de prevalência. Na importância global SHAP, o proxy sem efeito causal recebe crédito relevante (|SHAP| médio 0,224, acima de `uso_semanal`, 0,141) — e até a variável de ruído puro recebe algum (0,112). Zerar os cliques de todo mundo eleva a probabilidade média prevista de 0,346 para 0,413, sem mudar churn real nenhum: **a previsão muda porque o modelo usa o proxy; o mundo, não.**

É essa a lição: SHAP decompõe a previsão do modelo entre as variáveis que ele usa. Associação local não é causalidade, importância não é alavanca de intervenção e explicação plausível não valida modelo nenhum.

## Por que simulação, e não o material original

A pasta de Interpretabilidade de ML com SHAP do curso contém 71 itens, todos material de aula de terceiros, sem notebook autoral nem dado com licença comprovada. Republicar aula como trabalho próprio não é opção; reconstruir o método com verdade conhecida, sim.

## Como reproduzir

```bash
pip install -r requirements.txt
python scripts/reproduzir_analise.py
```

Gera `data/simulado.csv` (4.000 clientes simulados, semente fixa), importância global, explicação local do caso de maior risco, figura e `reports/resumo.json`. Testes:

```bash
pip install -r requirements-dev.txt
python -m pytest tests/ -q
```

## Estrutura

```text
notebooks/01-shap-interpretabilidade.ipynb   narrativa
src/simulacao.py                             processo gerador conhecido
src/modelo.py                                treino, métricas e SHAP
scripts/reproduzir_analise.py                um comando regenera tudo
modelo/README.md                             ficha do modelo (model card)
data/simulado.csv                            gerado pelo script, rotulado
reports/                                     importância, caso local, figura
tests/                                       baseline, forma do SHAP, proxy
```

## Limites

Simulação prova método, não cliente real. Em produção, SHAP deve vir acompanhado de ficha de modelo, leitura por subgrupo, monitoramento de deriva e revisão humana antes de qualquer ação sobre pessoas — especialmente porque variáveis proxy podem carregar discriminação indireta que a explicação, sozinha, não denuncia nem absolve.

## Licença

Código e texto: MIT (ver `LICENSE`). O dado é simulado neste repositório.
