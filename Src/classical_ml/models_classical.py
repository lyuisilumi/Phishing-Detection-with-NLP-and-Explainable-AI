from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression


def build_logistic_regression() -> LogisticRegression:
    """Cria um classificador baseline com TF-IDF textual puro."""
    return LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)


def build_random_forest() -> RandomForestClassifier:
    """Cria um Random Forest baseline com TF-IDF textual puro."""
    return RandomForestClassifier(
        n_estimators=100,
        random_state=42,
        n_jobs=-1,
        class_weight="balanced",
    )
