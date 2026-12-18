# Ficha do modelo — risco de churn (simulado)

## Finalidade

Priorizar revisão humana de retenção. Não é sistema de decisão automática sobre cliente, preço ou benefício. **Dado simulado**: esta ficha descreve um estudo metodológico, não um modelo em produção.

## Modelo e dados

- HistGradientBoosting (`max_depth=3`, `learning_rate=0.06`, 300 iterações), treino/teste 70/30 estratificado, semente 42.
- 4.000 clientes simulados; prevalência de churn no teste 34,5%.
- Variáveis: uso semanal, chamados de suporte, preço mensal, tempo de casa, cliques em e-mail (proxy sem efeito causal, por construção) e ruído puro (controle negativo).

## Desempenho no teste

AUC 0,721; PR-AUC 0,606; Brier 0,192 contra 0,226 da prevalência. Sem limiar operacional definido: qualquer corte exige custo de contato, capacidade da equipe e custo de falso positivo declarados.

## Explicação e seus limites

SHAP (TreeExplainer) decompõe previsões; não estima efeito de intervenção. O proxy `cliques_email` recebe crédito relevante sem causar churn, e o ruído recebe crédito pequeno — explicação não é validação. Antes de uso real: leitura por subgrupo, teste de proxy discriminatório, calibração por segmento, monitoramento de deriva, critério de aposentadoria e registro de decisões humanas sobrepostas ao modelo.

## Riscos

Agir sobre a variável errada (incentivar clique em vez de resolver suporte), tratar escore como verdade sobre a pessoa e automatizar contato sem revisão. Em dado real, base legal LGPD, finalidade e retenção precisam estar registradas antes do treino.
