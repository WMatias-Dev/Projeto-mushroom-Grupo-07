import pandas as pd
import matplotlib.pyplot as plt

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.svm import SVC

# 1. CARREGAMENTO DO DATASET
# O dataset Mushroom é formado por variáveis categóricas e a classe alvo indica
# se o cogumelo é comestível (e) ou venenoso (p).
colunas = [
    "class",
    "cap-shape",
    "cap-surface",
    "cap-color",
    "bruises",
    "odor",
    "gill-attachment",
    "gill-spacing",
    "gill-size",
    "gill-color",
    "stalk-shape",
    "stalk-root",
    "stalk-surface-above-ring",
    "stalk-surface-below-ring",
    "stalk-color-above-ring",
    "stalk-color-below-ring",
    "veil-type",
    "veil-color",
    "ring-number",
    "ring-type",
    "spore-print-color",
    "population",
    "habitat",
]

df = pd.read_csv("agaricus-lepiota.data", header=None, names=colunas)

print("=" * 50)
print("PRIMEIRAS LINHAS")
print("=" * 50)
print(df.head())

# 2. ANÁLISE EXPLORATÓRIA
# Nesta etapa, inspecionamos a estrutura do dataset, a distribuição das classes
# e uma característica importante do problema: o odor.
print("\n" + "=" * 50)
print("INFORMAÇÕES DO DATASET")
print("=" * 50)
df.info()
print("\nQuantidade de registros:", len(df))

print("\n" + "=" * 50)
print("DISTRIBUIÇÃO DAS CLASSES")
print("=" * 50)
print(df["class"].value_counts())

df["class"].value_counts().plot(kind="bar")
plt.title("Distribuição das Classes")
plt.xlabel("Classe")
plt.ylabel("Quantidade")
plt.tight_layout()
plt.show()

print("\n" + "=" * 50)
print("VALORES '?' POR COLUNA")
print("=" * 50)
print((df == "?").sum())

print("\n" + "=" * 50)
print("DISTRIBUIÇÃO DE ODOR")
print("=" * 50)
print(df["odor"].value_counts())

df["odor"].value_counts().plot(kind="bar")
plt.title("Distribuição dos Odores")
plt.xlabel("Código do Odor")
plt.ylabel("Quantidade")
plt.tight_layout()
plt.show()

# 3. SEPARAÇÃO ENTRE ATRIBUTOS E ALVO
# A classe é convertida para valores numéricos para permitir o treinamento do SVM.
X = df.drop("class", axis=1)
y = df["class"].map({"p": 1, "e": 0})

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y,
)

print("\nTreino:", X_train.shape)
print("Teste :", X_test.shape)

# 4. PRÉ-PROCESSAMENTO
# O pipeline abaixo trata valores ausentes e converte variáveis categóricas em
# variáveis numéricas por one-hot encoding, sem vazar informação do teste.
categorical_features = X.columns.tolist()

preprocessor = ColumnTransformer(
    transformers=[
        (
            "cat",
            Pipeline(
                steps=[
                    ("imputer", SimpleImputer(strategy="most_frequent")),
                    ("encoder", OneHotEncoder(handle_unknown="ignore")),
                ]
            ),
            categorical_features,
        )
    ]
)

# 5. CRIAÇÃO DO PIPELINE DO SVM
# O SVM é mantido como único modelo do trabalho, integrado ao pré-processamento.
model = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("svm", SVC(random_state=42)),
    ]
)

# 6. AJUSTE DE HIPERPARÂMETROS
# O Grid Search foi separado por kernel para evitar testar gamma quando o kernel
# é linear. Isso reduz combinações desnecessárias e deixa a busca mais coerente.
param_grid = [
    {
        "svm__kernel": ["linear"],
        "svm__C": [0.1, 1, 10],
    },
    {
        "svm__kernel": ["rbf"],
        "svm__C": [0.1, 1, 10],
        "svm__gamma": ["scale", "auto", 0.01, 0.1],
    },
]

print("\n" + "=" * 50)
print("OTIMIZAÇÃO E TUNING DO SVM")
print("=" * 50)

numero_combinacoes = sum(
    len(grupo["svm__kernel"]) * len(grupo["svm__C"]) * len(grupo.get("svm__gamma", [None]))
    for grupo in param_grid
)
numero_folds = 5
total_treinamentos = numero_combinacoes * numero_folds

print("Número de combinações avaliadas:", numero_combinacoes)
print("Número total de treinamentos:", total_treinamentos)

grid_search = GridSearchCV(
    estimator=model,
    param_grid=param_grid,
    cv=numero_folds,
    scoring="accuracy",
    n_jobs=-1,
    verbose=1,
)

grid_search.fit(X_train, y_train)

print(f"\nMelhores parâmetros encontrados: {grid_search.best_params_}")
print(f"Melhor acurácia na validação cruzada: {grid_search.best_score_:.4f}")

# 7. RESULTADOS DO GRID SEARCH
# Os resultados são organizados em um DataFrame com as colunas pedidas para
# facilitar a análise do desempenho de cada combinação testada.
print("\n" + "=" * 50)
print("RESULTADOS COMPLETOS DO GRID SEARCH")
print("=" * 50)

resultados_df = pd.DataFrame(grid_search.cv_results_)
colunas_resultados = [
    "param_svm__kernel",
    "param_svm__C",
    "param_svm__gamma",
    "mean_test_score",
    "std_test_score",
    "rank_test_score",
]
resultados_resumo = resultados_df.filter(items=colunas_resultados).copy()

resultados_ordenados = resultados_resumo.sort_values("rank_test_score", ascending=True)

print("\nRanking completo de todos os modelos testados:")
print(resultados_ordenados)

print("\nCinco melhores modelos:")
print(resultados_ordenados.head(5))

print("\nMelhor modelo:")
print(resultados_ordenados.head(1))

print("\nPior modelo:")
print(resultados_ordenados.tail(1))

# 8. AVALIAÇÃO DO MELHOR MODELO
# A avaliação final é feita apenas no conjunto de teste, preservando a lógica de generalização.
print("\n" + "=" * 50)
print("AVALIAÇÃO DO MELHOR MODELO NO TESTE")
print("=" * 50)

melhor_svm = grid_search.best_estimator_
predicoes = melhor_svm.predict(X_test)

acc_final = accuracy_score(y_test, predicoes)
print("Acurácia final no conjunto de teste:", acc_final)

print("\nMatriz de Confusão:")
matriz_confusao = confusion_matrix(y_test, predicoes)
matriz_confusao_df = pd.DataFrame(
    matriz_confusao,
    index=["Real: Comestível", "Real: Venenoso"],
    columns=["Previsto: Comestível", "Previsto: Venenoso"],
)
print(matriz_confusao_df)

print("\nRelatório de Classificação Completo:")
print(classification_report(y_test, predicoes, target_names=["Edible (0)", "Poisonous (1)"]))