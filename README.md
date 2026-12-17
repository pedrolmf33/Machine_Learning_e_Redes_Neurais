# Previsão de Inadimplência de Crédito — Capacitação Ciência de Dados (Semana 4)

Resumo executivo do projeto desenvolvido em [`Projeto.ipynb`](Projeto.ipynb), aplicando técnicas de **Machine Learning supervisionado**, **aprendizado não supervisionado**, **Redes Neurais (Keras)** e **IA Generativa (API do Gemini)** para prever inadimplência grave de crédito.

---

## 1. Base de Dados e Pré-processamento

- **Origem e alvo:** Base pública *Give Me Some Credit* (`cs-training.csv`, Kaggle), com **150.000 registros** e **12 colunas**. A variável alvo é `SeriousDlqin2yrs` (renomeada para `inadimplente`), indicando atraso de 90 dias ou mais nos próximos 2 anos (`6,68%` inadimplentes na base bruta). A fonte original não especifica país ou moeda oficial, porém foi atribuído o dolar americado (U$) como padrão.
- **Limpeza registrada:**
  - Remoção do identificador `id_cliente` (`Unnamed: 0`), revelando **609 duplicatas** que foram removidas (`149.391` registros).
  - Filtro de valores inválidos: `idade > 0` e remoção dos códigos de erro `96/98` (`< 90`) nas colunas de atraso, resultando em **149.165 clientes** e **10 atributos numéricos** (`6,62%` de inadimplência). Por serem todos numéricos, não foi necessário *one-hot encoding*.
- **Divisão e prevenção de vazamento:** Separação estratificada `70/30` (`stratify=y, random_state=42`), reservando **44.750 clientes** (`2.962` inadimplentes) exclusivamente para o teste final. Valores ausentes em `renda_mensal` e `dependentes` e padronização de escala (`StandardScaler`) foram ajustados **apenas no treino** dentro de `Pipeline`s (`SimpleImputer(strategy="median")`).

---

## 2. Comparação dos Modelos no Conjunto de Teste

Em uma base com `93,4%` de bons pagadores, a acurácia isolada engana: a linha de base que aprova todo mundo acerta `93,4%` e deixa passar `100%` dos calotes. Por isso, todos os modelos foram comparados na mesma divisão de teste por **AUC**, **Precisão**, **Recall** e **F1**:

| Modelo | Acurácia | Precisão | Recall | F1 | AUC | VP (pegos) | FP (recusados) | FN (prejuízo) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Random Forest padrão (limiar 0.22)** | **0.914** | **0.385** | **0.494** | **0.433** | **0.861** | **1.463** | **2.336** | **1.499** |
| Random Forest padrão (limiar 0.50) | 0.937 | 0.606 | 0.153 | 0.244 | 0.861 | 452 | 294 | 2.510 |
| Random Forest com pesos (limiar 0.50) | 0.866 | 0.281 | 0.653 | 0.393 | 0.859 | 1.933 | 4.951 | 1.029 |
| Árvore de Decisão podada (`max_depth=10`, `leaf=200`) | 0.937 | 0.564 | 0.186 | 0.279 | 0.854 | 550 | 426 | 2.412 |
| Rede Neural Keras (`10→32→16→1`, 38 épocas, pesos) | 0.833 | 0.234 | 0.675 | 0.348 | 0.830 | 1.998 | 6.531 | 964 |
| KNN padronizado (`k=101` via validação cruzada) | 0.937 | 0.589 | 0.140 | 0.226 | 0.816 | 415 | 289 | 2.547 |
| Naive Bayes padronizado (`GaussianNB`) | 0.899 | 0.328 | 0.506 | 0.398 | 0.808 | 1.499 | 3.068 | 1.463 |
| SVM padronizado + pesos (amostra 15k treino) | 0.828 | 0.226 | 0.655 | 0.335 | 0.795 | 1.939 | 6.659 | 1.023 |
| Linha de base (`DummyClassifier`) | 0.934 | 0.000 | 0.000 | 0.000 | 0.500 | 0 | 0 | 2.962 |

- **Impacto das correções do curso:** Sem poda, a Árvore decorou `99,99%` do treino e caiu para `0.609` de AUC no teste; podada, saltou para `0.854`. Sem padronização, o SVM previu `0` para todos os clientes (`AUC 0.502`); padronizado e com pesos, subiu para `0.795`.

---

## 3. Modelo Escolhido, Custo do Erro e Explicabilidade

- **Modelo escolhido:** **Random Forest padrão (`modelo_rf.joblib`) com limiar ajustado para `0.22`** (escolhido por validação cruzada no treino para maximizar F1). Além de liderar em **AUC (`0.861`)**, suas probabilidades não são distorcidas por pesos de classe, tornando-o ideal para relatórios de risco.
- **Justificativa pelo custo (`Custo = 5 × FN + FP`):** Considerando que aprovar um inadimplente (`FN`) custa 5 vezes mais que recusar um bom pagador (`FP`), manter o limiar padrão `0.50` gera custo total de **12.844** (`2.510` calotes não barrados). Reduzir o limiar para a faixa **`0.15`–`0.22`** derruba o custo para **9.700–9.831**, capturando entre **1.463 e 1.767** inadimplentes.
- **O que mais explica a inadimplência (Importância por Permutação):**
  1. `uso_limite` (queda de `0.0667` na AUC ao embaralhar)
  2. `atraso_90_mais` (`0.0372`)
  3. `atraso_30_59` (`0.0309`)
  4. `atraso_60_89` (`0.0183`)
  5. `idade` (`0.0077`)

---

## 4. Descobertas Não Supervisionadas e Relatório com IA Generativa

- **Agrupamento:** O **K-Means (`k=3`)** identificou um grupo crítico de `6.905` clientes com média elevada de atrasos de 90+ dias e **`45,5%` de inadimplência** (quase 7x a taxa geral). O **Fuzzy C-Means (`m=1.5`)** mostrou fronteiras suaves (`FPC = 0.656`), concentrando `9,8%` vs `4,3%` de inadimplência entre grupos. O **K-Medoids** (`n=3.000`) evidenciou o impacto de outliers extremos ao isolar um cliente com `uso_limite = 50.708` (`Silhueta = 0.982`).
- **Regras de Associação (Apriori):** Encontrou 6 regras fortes para `inadimplente_sim`, destacando a combinação de atraso curto e grave (`atraso_30_59_sim + atraso_90_mais_sim` com **49,0% de confiança** e **lift 7.41**) e atraso grave com uso alto do limite (**47,9% de confiança**, **lift 7.23**).
- **Relatório com Gemini (`google-genai`):** Carregando `modelo_rf.joblib`, os atributos de um cliente do teste foram traduzidos em texto claro e enviados ao `gemini-3.5-flash` (com chave protegida via `getpass` e instruções anti-alucinação). Para o cliente avaliado (`82,1%` de probabilidade, gabarito real `1`), o modelo gerou um parecer coerente citando apenas os dados fornecidos e ressaltando a decisão final humana.

---

## 5. Estrutura dos Arquivos

- [`Projeto.ipynb`](Projeto.ipynb): Notebook completo com toda a exploração, modelagem, avaliação e geração de relatório.
- `cs-training.csv`: Base de dados original utilizada no projeto.
- `modelo_rf.joblib`: Pipeline do Random Forest padrão salvo com o limiar (`0.22`) e a lista de colunas.
- `rede_inadimplencia.keras` e `prep_rede.joblib`: Rede neural treinada no Keras e sua esteira de pré-processamento (`SimpleImputer` + `StandardScaler`).
