# Checkpoint 5 – Algoritmos de Classificação

> **Dupla:** _Preencha com os nomes dos integrantes_
>
> **Data de entrega:** 03/10/2025

## 1. Introdução

Este relatório apresenta a aplicação de algoritmos supervisionados de classificação para diagnosticar diabetes a partir de indicadores clínicos e sociodemográficos. Foram investigados quatro modelos amplamente utilizados em cenários de saúde: K-Nearest Neighbors (KNN), Regressão Logística, Árvore de Decisão e Random Forest. Além de comparar o desempenho entre eles, discutimos o processo de preparação dos dados e os principais aprendizados obtidos.

## 2. Base de Dados

- **Fonte:** Kaggle – [Diabetes Health Indicators Dataset](https://www.kaggle.com/datasets/mohankrishnathalla/diabetes-health-indicators-dataset)
- **Arquivo utilizado:** `diabetes_dataset.csv`
- **Tamanho:** 100.000 registros e 31 colunas
- **Variável alvo:** `diagnosed_diabetes` (0 = ausência de diagnóstico; 1 = diagnóstico confirmado)
- **Variáveis preditoras:** indicadores demográficos (idade, gênero, etnia, escolaridade, renda), hábitos de saúde (atividade física, tabagismo, ingestão de álcool, sono, alimentação), sinais vitais (pressão arterial, batimentos cardíacos) e exames laboratoriais (colesterol, glicose, HbA1c, etc.).

O dataset simula um cenário clínico abrangente, permitindo avaliar a capacidade de generalização de diferentes algoritmos para apoiar decisões médicas.

## 3. Pré-processamento

1. **Limpeza inicial:**
   - Remoção de 0 linhas duplicadas (100.000 linhas únicas).
   - Verificação de valores ausentes: nenhuma coluna apresentou dados faltantes.
   - Geração de gráficos exploratórios na pasta `outputs/`:
     - `target_distribution.png`: distribuição da variável alvo.
     - `age_distribution_by_target.png`: densidade de idades por diagnóstico.
     - `numeric_correlation_heatmap.png`: correlações absolutas das principais variáveis numéricas.

   ![Distribuição da variável alvo](./outputs/target_distribution.png)

   ![Distribuição da idade por diagnóstico](./outputs/age_distribution_by_target.png)

   ![Mapa de calor de correlação numérica](./outputs/numeric_correlation_heatmap.png)
2. **Tratamento de tipos:**
   - Colunas numéricas padronizadas (`StandardScaler`).
   - Colunas categóricas (gênero, etnia, estágio da doença, etc.) codificadas via `OneHotEncoder` com `handle_unknown="ignore"` para evitar erros com categorias raras.
3. **Imputação:**
   - Numéricas: média.
   - Categóricas: moda.
4. **Divisão treino/teste:**
   - `train_test_split` estratificado (80% treino, 20% teste) com `random_state=42`.

Todo o fluxo foi encapsulado em pipelines (`sklearn.pipeline.Pipeline`), garantindo que o mesmo pré-processamento seja aplicado em treino e inferência.

## 4. Algoritmos e Resultados

Cada modelo foi ajustado via `GridSearchCV` (validação cruzada 3-fold) dentro de um pipeline completo de pré-processamento + estimador. As matrizes de confusão e relatórios de classificação estão salvos na pasta `outputs/`.

| Modelo                | Accuracy | Precision | Recall | F1-score |
|-----------------------|---------:|----------:|-------:|---------:|
| KNN                   | 0.9631   | 0.9638    | 0.9631 | 0.9633   |
| Regressão Logística   | 0.9994   | 0.9995    | 0.9994 | 0.9995   |
| Árvore de Decisão     | 0.9994   | 0.9994    | 0.9994 | 0.9994   |
| Random Forest         | **0.9997** | **0.9997**  | **0.9997** | **0.9997** |

> **Arquivos gerados:**
> - `outputs/diabetes_results.csv`
> - `outputs/comparacao_metricas_modelos.png`
> - `outputs/confusion_matrix_<modelo>.png`
> - `outputs/classification_report_<modelo>.txt`
> - `outputs/feature_importance_<modelo>`.png (para os modelos baseados em árvore)

![Comparação das métricas por modelo](./outputs/comparacao_metricas_modelos.png)

![Importância das variáveis - Árvore de Decisão](./outputs/feature_importance_decision_tree.png)

![Importância das variáveis - Random Forest](./outputs/feature_importance_random_forest.png)

## 5. Comparação e Discussão

- **KNN** apresentou desempenho inferior (≈96%) por depender de distâncias em espaço de alta dimensionalidade após a codificação one-hot, o que tende a reduzir sua eficácia.
- **Modelos lineares e baseados em árvore** alcançaram métricas próximas de 100%. Isso pode indicar:
  - Forte separabilidade entre classes no conjunto de dados (possivelmente sintético ou altamente balanceado).
  - Risco de sobreajuste, sobretudo para modelos complexos (Random Forest).
- As matrizes de confusão reforçam o excelente recall, crucial para minimizar falsos negativos em diagnósticos de saúde.
- Como limitações, destacam-se:
  - Ausência de validação externa (ex.: outro dataset hospitalar).
  - Possível viés gerado por variáveis sintéticas ou altamente correlacionadas.

Como próximos passos sugerimos testar validação cruzada estratificada com mais folds, avaliar métricas sensíveis a desbalanceamentos (ex.: ROC-AUC) e investigar importância de variáveis para explicar as decisões dos modelos.

## 6. Conclusão

Os quatro algoritmos investigados foram capazes de discriminar pacientes com diabetes com alto nível de acurácia. Pipelines com pré-processamento consistente e busca em grade simplificaram a comparação entre modelos. Mesmo com desempenho quase perfeito, é fundamental validar os resultados em dados reais e monitorar possíveis vieses antes de adoção clínica. O trabalho reforça a importância de combinar rigor estatístico com interpretação crítica dos resultados.

## 7. Referências

1. Kaggle – Diabetes Health Indicators Dataset. Disponível em: <https://www.kaggle.com/datasets/mohankrishnathalla/diabetes-health-indicators-dataset>
2. Pedregosa, F. et al. (2011). Scikit-learn: Machine Learning in Python.
3. Documentation: `scikit-learn`, `pandas`, `seaborn`, `matplotlib`.

## 8. Anexos

- Código-fonte principal: [`script.py`](./script.py)
- Dependências do ambiente: [`requirements.txt`](./requirements.txt)
- Saídas geradas (métricas, matrizes, relatórios): pasta [`outputs/`](./outputs)
   - Gráficos exploratórios: distribuição do alvo, densidade de idades, mapa de calor de correlação.
   - Comparação de métricas e importância de variáveis dos modelos baseados em árvore.
- PDF do enunciado: [`CP5_Algoritmos_Classificação.pdf`](./CP5_Algoritmos_Classificação.pdf)

> **Observação:** incluir na submissão o nome do colega na aba de comentários do portal, conforme exigido. Ajustar este relatório com reflexões adicionais ou capturas de tela conforme necessário para a banca avaliadora.
