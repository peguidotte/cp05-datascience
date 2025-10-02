import kagglehub
import os
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
)

from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

# Configuração global de estilo dos gráficos
sns.set_theme(style="whitegrid", palette="deep")  # Visual padrão para todos os gráficos


# -------------------------------
# 1) Baixar e carregar dataset
# -------------------------------
path = kagglehub.dataset_download("mohankrishnathalla/diabetes-health-indicators-dataset")  # Download automático
file = os.path.join(path, "diabetes_dataset.csv")

df = pd.read_csv(file)  # Carrega a base completa
print("Shape original:", df.shape)
duplicate_rows = df.duplicated().sum()  # Verifica duplicatas explícitas
if duplicate_rows:
    print(f"Linhas duplicadas removidas: {duplicate_rows}")
    df = df.drop_duplicates()
print("Shape após limpeza:", df.shape)
print(df.head())
print("Colunas do dataset:", df.columns.tolist())

missing_summary = df.isnull().sum().sort_values(ascending=False)
print("\nValores ausentes por coluna:\n", missing_summary[missing_summary > 0])

# -------------------------------
# 2) Definir features e alvo
# -------------------------------
TARGET = "diagnosed_diabetes"  # Coluna alvo da competição
X = df.drop(columns=[TARGET])  # Features principais
y = df[TARGET].astype(int)  # Classe binária como inteiro

# -------------------------------
# 3) Pré-processamento
# -------------------------------
numeric_features = X.select_dtypes(include=["number"]).columns.tolist()  # Colunas contínuas
categorical_features = X.select_dtypes(include=["object", "category", "bool"]).columns.tolist()  # Colunas categóricas

numeric_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="mean")),
    ("scaler", StandardScaler()),
])

categorical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
])

preprocessor = ColumnTransformer(
    transformers=[
        ("num", numeric_transformer, numeric_features),
        ("cat", categorical_transformer, categorical_features),
    ]
)


def generate_exploratory_plots(dataframe: pd.DataFrame, numeric_cols: list[str]) -> None:
    """Gera gráficos básicos para entender a distribuição das variáveis."""
    OUTPUT_DIR.mkdir(exist_ok=True)

    # Distribuição da variável alvo
    target_counts = dataframe[TARGET].value_counts().sort_index()
    plt.figure(figsize=(6, 4))
    sns.barplot(x=target_counts.index.astype(str), y=target_counts.values)
    plt.title("Distribuição da Variável Alvo")
    plt.xlabel("Diagnóstico de Diabetes")
    plt.ylabel("Número de Pacientes")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "target_distribution.png")
    plt.close()

    # Distribuição da idade por diagnóstico
    plt.figure(figsize=(8, 5))
    sns.kdeplot(
        data=dataframe,
        x="age",
        hue=TARGET,
        fill=True,
        common_norm=False,
        alpha=0.5,
    )
    plt.title("Distribuição da Idade por Diagnóstico")
    plt.xlabel("Idade")
    plt.ylabel("Densidade")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "age_distribution_by_target.png")
    plt.close()

    # Heatmap de correlação das principais variáveis numéricas
    if numeric_cols:
        corr_matrix = dataframe[numeric_cols].corr().abs()
        mean_corr = corr_matrix.mean().sort_values(ascending=False)
        top_features = mean_corr.head(min(15, len(mean_corr))).index
        plt.figure(figsize=(10, 8))
        sns.heatmap(
            corr_matrix.loc[top_features, top_features],
            cmap="coolwarm",
            square=True,
            cbar_kws={"shrink": 0.8},
            annot=False,
        )
        plt.title("Correlação Absoluta entre Variáveis Numéricas")
        plt.tight_layout()
        plt.savefig(OUTPUT_DIR / "numeric_correlation_heatmap.png")
        plt.close()

# -------------------------------
# 4) Split train/test
# -------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)


# -------------------------------
# 4.1) Visualizações exploratórias
# -------------------------------
OUTPUT_DIR = Path("outputs")
OUTPUT_DIR.mkdir(exist_ok=True)
generate_exploratory_plots(df, numeric_features)

# -------------------------------
# 5) Função auxiliar
# -------------------------------
def evaluate_pipeline(pipeline, name: str):
    """Calcula métricas, salva matriz de confusão e relatório em disco."""
    y_pred = pipeline.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, average="weighted", zero_division=0)
    rec = recall_score(y_test, y_pred, average="weighted", zero_division=0)
    f1 = f1_score(y_test, y_pred, average="weighted", zero_division=0)

    print(f"\n{name}")
    print(f"Accuracy: {acc:.4f} | Precision: {prec:.4f} | Recall: {rec:.4f} | F1: {f1:.4f}")
    report_text = classification_report(y_test, y_pred, zero_division=0)
    print("\nClassification Report:\n", report_text)

    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
    plt.title(f"Matriz de Confusão - {name}")
    plt.xlabel("Predicted")
    plt.ylabel("True")
    fig_path = OUTPUT_DIR / f"confusion_matrix_{name.lower().replace(' ', '_')}.png"
    plt.tight_layout()
    plt.savefig(fig_path)
    plt.close()

    report_path = OUTPUT_DIR / f"classification_report_{name.lower().replace(' ', '_')}.txt"
    report_path.write_text(report_text, encoding="utf-8")

    return {"Modelo": name, "Accuracy": acc, "Precision": prec, "Recall": rec, "F1": f1}


def build_and_search(model, param_grid, name: str):
    """Configura o pipeline completo e realiza GridSearch para achar o melhor modelo."""
    pipeline = Pipeline(steps=[("pre", preprocessor), ("model", model)])
    search = GridSearchCV(
        pipeline,
        param_grid=param_grid,
        cv=3,
        scoring="f1_weighted",
        n_jobs=-1,
        refit=True,
    )
    search.fit(X_train, y_train)
    print(f"Melhores parâmetros {name}: {search.best_params_}")
    return search.best_estimator_


def plot_feature_importances(pipeline: Pipeline, name: str, top_n: int = 15) -> None:
    """Plota as variáveis mais relevantes para modelos baseados em árvore."""
    model = pipeline.named_steps.get("model")
    preprocessor_step = pipeline.named_steps.get("pre")

    if model is None or preprocessor_step is None:
        return

    if not hasattr(model, "feature_importances_"):
        return

    feature_names = preprocessor_step.get_feature_names_out()
    importances = model.feature_importances_
    feature_df = (
        pd.DataFrame({"feature": feature_names, "importance": importances})
        .sort_values("importance", ascending=False)
        .head(top_n)
    )

    plt.figure(figsize=(10, 6))
    sns.barplot(
        data=feature_df,
        x="importance",
        y="feature",
        color=sns.color_palette("Blues")[3],
    )
    plt.title(f"Importância das Variáveis - {name}")
    plt.xlabel("Importância (Ganho de Impureza)")
    plt.ylabel("Variável")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / f"feature_importance_{name.lower().replace(' ', '_')}.png")
    plt.close()


def plot_model_performance(results_df: pd.DataFrame) -> None:
    """Compara visualmente as métricas dos modelos treinados."""
    metric_cols = ["Accuracy", "Precision", "Recall", "F1"]
    melted = results_df.melt(
        id_vars="Modelo", value_vars=metric_cols, var_name="Métrica", value_name="Valor"
    )

    plt.figure(figsize=(10, 6))
    sns.barplot(data=melted, x="Métrica", y="Valor", hue="Modelo")
    plt.ylim(0.9, 1.01)
    plt.title("Comparação de Métricas por Modelo")
    plt.ylabel("Pontuação")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "comparacao_metricas_modelos.png")
    plt.close()

# -------------------------------
# 6) Treino dos modelos
# -------------------------------
results = []

# KNN com GridSearch
knn = build_and_search(
    KNeighborsClassifier(),
    {"model__n_neighbors": [3, 5, 7], "model__weights": ["uniform", "distance"]},
    "KNN"
)
results.append(evaluate_pipeline(knn, "KNN"))

# Regressão Logística
logistic = build_and_search(
    LogisticRegression(max_iter=1000, solver="lbfgs"),
    {"model__C": [0.1, 1, 10], "model__class_weight": [None, "balanced"]},
    "Logistic Regression",
)
results.append(evaluate_pipeline(logistic, "Logistic Regression"))

# Árvore de Decisão
decision_tree = build_and_search(
    DecisionTreeClassifier(random_state=42),
    {
        "model__max_depth": [None, 5, 10],
        "model__min_samples_split": [2, 5, 10],
        "model__criterion": ["gini", "entropy"],
    },
    "Decision Tree",
)
results.append(evaluate_pipeline(decision_tree, "Decision Tree"))
plot_feature_importances(decision_tree, "Decision Tree")

# Random Forest
random_forest = build_and_search(
    RandomForestClassifier(random_state=42),
    {
        "model__n_estimators": [100, 200],
        "model__max_depth": [None, 10, 20],
        "model__min_samples_split": [2, 5],
    },
    "Random Forest",
)
results.append(evaluate_pipeline(random_forest, "Random Forest"))
plot_feature_importances(random_forest, "Random Forest")

# -------------------------------
# 7) Comparação final
# -------------------------------
results_df = pd.DataFrame(results)
print("\n=== Resultados Finais ===")
print(results_df)

plot_model_performance(results_df)

# Salvar resultados
results_path = OUTPUT_DIR / "diabetes_results.csv"
results_df.to_csv(results_path, index=False)
print(f"\nResumo salvo em '{results_path}'")
