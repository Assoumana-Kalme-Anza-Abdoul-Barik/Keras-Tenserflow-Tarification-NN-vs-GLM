import numpy as np
import pandas as pd

from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# ============================================================
# Calcul des métriques
# ============================================================

def compute_regression_metrics(y_true, y_pred) -> dict:
    """
    Calcule MAE, RMSE, R² et MAPE entre valeurs réelles et prédites.

    Parameters
    ----------
    y_true : array-like — valeurs observées (échelle originale)
    y_pred : array-like — valeurs prédites (échelle originale)

    Returns
    -------
    dict avec les clés : mae, rmse, r2, mape
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2 = r2_score(y_true, y_pred)
    mape = np.mean(np.abs((y_true - y_pred) / np.maximum(y_true, 1e-6))) * 100

    return {"mae": mae, "rmse": rmse, "r2": r2, "mape": mape}


# ============================================================
# Affichage
# ============================================================

def print_metrics(metrics: dict, model_name: str = "Modèle") -> None:
    """Affiche les métriques de régression de façon lisible."""
    print(f"\n{'='*50}")
    print(f"  Résultats — {model_name}")
    print(f"{'='*50}")
    print(f"  MAE  : {metrics['mae']:.2f}")
    print(f"  RMSE : {metrics['rmse']:.2f}")
    print(f"  R²   : {metrics['r2']:.4f}")
    if "mape" in metrics:
        print(f"  MAPE : {metrics['mape']:.2f}%")
    print(f"{'='*50}\n")


# ============================================================
# Sauvegarde des prédictions
# ============================================================

def save_predictions(y_true, y_pred, path: str) -> None:
    """
    Sauvegarde un DataFrame avec prime réelle, prédite et erreurs dans un CSV.

    Parameters
    ----------
    y_true : array-like — valeurs observées
    y_pred : array-like — valeurs prédites
    path   : str        — chemin du fichier CSV de sortie
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    results_df = pd.DataFrame({
        "Prime_reelle": y_true,
        "Prime_predite": y_pred,
        "Erreur_absolue": np.abs(y_true - y_pred),
        "Erreur_pourcentage": np.abs(
            (y_true - y_pred) / np.maximum(y_true, 1e-6)
        ) * 100,
    })

    results_df.to_csv(path, index=False)
    print(f"Résultats sauvegardés dans '{path}'")
