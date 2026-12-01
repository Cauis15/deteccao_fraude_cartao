# Detecção de Fraudes em Cartão de Crédito

## 1. O Problema e o Desbalanceamento
A base de dados contém transações reais de cartão de crédito onde apenas **0,17%** representam fraudes (`Class = 1`) e **99,83%** são transações legítimas (`Class = 0`). 
Por conta disso, a **acurácia é uma métrica enganosa** (um modelo que prevê sempre "normal" atinge 99,83% de acurácia sem detectar nenhuma fraude). O foco da avaliação foi direcionado para:
* **Recall:** proporção de fraudes reais que o modelo conseguiu capturar (prioridade para evitar prejuízo financeiro).
* **Precisão:** proporção de alertas de fraude que realmente eram fraudes (evita bloquear cartões de clientes legítimos).
* **F1-Score e Curva Precision-Recall (PR-AUC):** equilíbrio entre captura e assertividade.

## 2. Preparação dos Dados
* Leitura direta via URL oficial para manter o repositório leve (abaixo do limite de 100 MB do GitHub).
* Aplicação de transformação logarítmica (`np.log1p`) na coluna `Amount` para reduzir a assimetria dos valores.
* Divisão estratificada (`stratify=y`) em treino (80%) e teste (20%) para preservar a proporção original de fraudes.
* Padronização das features numéricas com `StandardScaler` encapsulado em um `Pipeline` (evitando *data leakage*).

## 3. Comparação entre Modelos
Foram comparados três algoritmos com tratamento de peso para a classe minoritária (`class_weight='balanced'` / `scale_pos_weight`):

| Modelo | Precisão (Fraude) | Recall (Fraude) | F1-Score (Fraude) | PR-AUC |
| :--- | :---: | :---: | :---: | :---: |
| Regressão Logística (Baseline) | *preencher* | *preencher* | *preencher* | *preencher* |
| Random Forest | *preencher* | *preencher* | *preencher* | *preencher* |
| XGBoost | *preencher* | *preencher* | *preencher* | *preencher* |

## 4. Limiar de Decisão e Explicabilidade (SHAP)
* **Ajuste de Limiar:** O ponto de corte padrão de `0.5` foi reduzido para **`0.3`**, elevando o *Recall* na detecção de fraudes ao custo de uma leve redução na precisão.
* **SHAP:** A análise de valores SHAP demonstrou que componentes específicos derivados do PCA (como `V14`, `V10`, `V17` e `V12`) exercem o maior impacto positivo ou negativo na probabilidade de uma transação ser classificada como fraudulenta.

## 5. Evoluções Aplicadas
Em relação ao baseline inicial, este projeto incorporou o **Random Forest** diretamente dentro do `Pipeline` junto com o `GridSearchCV` otimizado pela métrica `recall`, além do ajuste fino do limiar de probabilidade (`0.3`).
