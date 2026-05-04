# MLflow — Suivi d'expériences NN

MLflow est intégré dans le pipeline d'entraînement du réseau de neurones (`src/main_nn.py`).  
Il n'est **pas** utilisé pour le GLM (statsmodels n'a pas de callbacks epoch).

---

## Démarrage rapide

```bash
# 1. Entraîner le modèle — crée backend/mlflow.db et y enregistre le run
cd backend/
python src/main_nn.py train

# 2. Lancer l'interface web (même répertoire backend/)
mlflow ui --backend-store-uri sqlite:///./mlflow.db --port 5000
# → http://localhost:5000
```

> **Important** : toujours lancer `mlflow ui` depuis `backend/` avec `--backend-store-uri sqlite:///./mlflow.db`.  
> Sans ce flag, MLflow cherche `./mlruns/` et ne trouve rien.

---

## Configuration (`.env`)

```ini
# SQLite recommandé par MLflow 3.x — chemin résolu en absolu automatiquement
MLFLOW_TRACKING_URI=sqlite:///./mlflow.db
MLFLOW_EXPERIMENT_NAME=dma-2026-insurance-pricing
MLFLOW_RUN_NAME=nn_premium_direct
```

Le `.env` est chargé automatiquement par `main_nn.py` via `python-dotenv`.  
Le script résout `sqlite:///./mlflow.db` en chemin absolu pour fonctionner quel que soit le répertoire courant.

Pour un serveur MLflow distant :
```ini
MLFLOW_TRACKING_URI=http://mon-serveur:5000
```

---

## Ce qui est tracké

### Hyperparamètres (`mlflow.log_params`)

| Paramètre | Valeur | Description |
|-----------|--------|-------------|
| `model_type` | `NeuralNetwork` | Type de modèle |
| `target` | `Premium_EUR` | Variable cible |
| `input_dim` | `28` | Nombre de features |
| `layers` | `128-64-32` | Architecture des couches cachées |
| `activation` | `relu` | Activation cachées |
| `output_activation` | `softplus` | Activation sortie (garantit > 0) |
| `dropout` | `0.25` | Taux de dropout par couche |
| `l2` | `1e-4` | Régularisation L2 |
| `batch_norm` | `True` | Batch normalization |
| `optimizer` | `Adam` | Optimiseur |
| `learning_rate` | `5e-4` | Taux d'apprentissage initial |
| `amsgrad` | `True` | Variante AMSGrad d'Adam |
| `loss_function` | `MSE` | Fonction de perte |
| `epochs_max` | `100` | Nombre max d'epochs |
| `batch_size` | `512` | Taille de batch |
| `n_train` | `84444` | Taille du jeu d'entraînement |
| `n_test` | `21111` | Taille du jeu de test |

---

### Métriques epoch par epoch (`MLflowCallback`)

Loggées automatiquement à chaque epoch via `mlflow.keras.MLflowCallback` :

| Métrique | Description |
|----------|-------------|
| `loss` | MSE sur le train |
| `mae` | MAE sur le train |
| `val_loss` | MSE sur la validation |
| `val_mae` | MAE sur la validation |
| `learning_rate` | LR courant (avec ReduceLROnPlateau) |

Ces courbes sont visibles dans l'onglet **Charts** de chaque run dans l'UI.

---

### Métriques finales test (`mlflow.log_metrics`)

| Métrique | Valeur actuelle | Description |
|----------|-----------------|-------------|
| `test_mae` | 63.47 | Erreur absolue moyenne (€) |
| `test_rmse` | 98.45 | Racine erreur quadratique (€) |
| `test_r2` | 0.4928 | Coefficient de détermination |
| `test_mape` | 21.16 | Erreur absolue moyenne en % |
| `test_gini` | 0.1609 | Coefficient de Gini |
| `best_epoch` | 93 | Epoch du meilleur checkpoint |
| `val_mae_best` | 64.45 | MAE validation au meilleur epoch |
| `val_loss_best` | 10388.9 | MSE validation au meilleur epoch |
| `total_params` | 14977 | Nombre de paramètres du modèle |

---

### Tags

| Tag | Valeur |
|-----|--------|
| `model_family` | `neural_network` |
| `framework` | `keras` |
| `target` | `premium_brut` |
| `dataset` | `insurance.csv` |

---

### Artefacts enregistrés

| Chemin dans le run | Contenu |
|--------------------|---------|
| `plots/training_curves.png` | Courbes loss/MAE train vs validation |
| `model/` | Modèle Keras complet (format MLflow) |
| `preprocessor/preprocesseur.joblib` | Pipeline sklearn de prétraitement |

---

## Interface web

```
http://localhost:5000
```

### Onglets principaux

**Experiments** — liste des runs avec tableau comparatif  
→ Colonnes : `test_mae`, `test_r2`, `test_gini`, `best_epoch`, `learning_rate`, `layers`

**Run detail** — cliquer sur un run pour voir :
- `Overview` : hyperparamètres + métriques finales
- `Charts` : courbes `loss` / `val_loss` / `mae` / `val_mae` / `learning_rate` par epoch
- `Artifacts` : télécharger le modèle, le préprocesseur, le plot

### Comparer plusieurs runs

1. Sélectionner plusieurs runs dans le tableau
2. Cliquer **Compare**
3. Visualiser les courbes superposées et le tableau diff des hyperparamètres

---

## Relancer un entraînement

Chaque appel à `python src/main_nn.py train` crée un **nouveau run** dans le même experiment.  
Les runs précédents sont conservés — idéal pour comparer l'effet d'un changement d'hyperparamètre.

```bash
# Exemple : voir l'effet du learning rate
# Modifier learning_rate dans src/models/model_nn.py, puis :
python src/main_nn.py train
# → nouveau run visible dans l'UI, comparer avec le précédent
```

---

## Structure des fichiers générés

```
backend/
└── mlruns/
    └── <experiment_id>/
        └── <run_id>/
            ├── meta.yaml
            ├── params/          ← hyperparamètres
            ├── metrics/         ← séries temporelles epoch par epoch
            ├── tags/
            └── artifacts/
                ├── model/       ← modèle Keras (MLflow format)
                ├── plots/       ← training_curves.png
                └── preprocessor/← preprocesseur.joblib
```

> `mlruns/` est ignoré par `.gitignore` — les runs ne sont pas versionnés.  
> Pour partager des runs, utiliser un serveur MLflow distant (`MLFLOW_TRACKING_URI=http://...`).
