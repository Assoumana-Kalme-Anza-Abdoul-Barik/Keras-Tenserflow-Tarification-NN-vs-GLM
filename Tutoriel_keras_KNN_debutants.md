# 🧠 Guide Keras pour Débutants
### Dans le cadre d'un projet de tarification en assurance

---

## 📌 Sommaire

1. [Qu'est-ce que Keras ?](#1-quest-ce-que-keras)
2. [À quoi ça sert ?](#2-à-quoi-ça-sert)
3. [Installation de Keras](#3-installation-de-keras)
4. [Vérifier que Keras est bien installé](#4-vérifier-que-keras-est-bien-installé)
5. [Qu'est-ce qu'un réseau de neurones ?](#5-quest-ce-quun-réseau-de-neurones)
6. [Comment construire un réseau de neurones avec Keras ?](#6-comment-construire-un-réseau-de-neurones-avec-keras)
7. [Comment évaluer un réseau de neurones ?](#7-comment-évaluer-un-réseau-de-neurones)

---

## 1. Qu'est-ce que Keras ?

**Keras** est une bibliothèque Python open-source dédiée à la construction et à l'entraînement de réseaux de neurones (Deep Learning).

Elle a été conçue pour être **simple, rapide et accessible**, même pour les débutants. Depuis 2019, Keras est intégré directement dans **TensorFlow** (la bibliothèque de Google), ce qui en fait aujourd'hui l'une des interfaces les plus utilisées au monde pour le Deep Learning.

> 💡 **En résumé** : Keras, c'est comme une boîte à outils qui te permet de construire des modèles d'intelligence artificielle sans avoir à coder tout from scratch.

---

## 2. À quoi ça sert ?

Keras permet de créer des modèles d'apprentissage automatique pour résoudre des problèmes comme :

| Cas d'usage | Exemple concret |
|---|---|
| 🔢 Régression | Prédire un montant (ex : **tarification en assurance**) |
| 🏷️ Classification | Détecter une fraude (oui / non) |
| 🖼️ Vision par ordinateur | Reconnaître des images |
| 📝 Traitement du langage | Analyser des avis clients |
| 📈 Séries temporelles | Prévision de sinistres |

### Dans notre projet de tarification assurance :
Keras est utilisé pour construire un modèle qui **prédit la prime à appliquer** à un assuré en fonction de ses caractéristiques (âge, véhicule, historique de sinistres, etc.).

---

## 3. Installation de Keras

Keras est inclus dans **TensorFlow**, donc il suffit d'installer TensorFlow.

### Prérequis
- Python **3.8 ou supérieur** installé
- pip (gestionnaire de paquets Python)

### Installation via pip

```bash
pip install tensorflow
```

### Installation dans un environnement virtuel (recommandé)

```bash
# Créer un environnement virtuel
python -m venv mon_env

# Activer l'environnement (Windows)
mon_env\Scripts\activate

# Activer l'environnement (Mac / Linux)
source mon_env/bin/activate

# Installer TensorFlow + Keras
pip install tensorflow
```

### Installation avec les dépendances du projet

```bash
pip install tensorflow mlflow scikit-learn pandas numpy matplotlib
```

> ⚠️ **Note** : Si tu travailles sur GPU (carte graphique NVIDIA), installe `tensorflow-gpu` à la place pour des entraînements beaucoup plus rapides.

---

## 4. Vérifier que Keras est bien installé

Ouvre un terminal Python ou un notebook Jupyter et exécute le code suivant :

```python
import tensorflow as tf
from tensorflow import keras

# Afficher les versions
print("Version TensorFlow :", tf.__version__)
print("Version Keras      :", keras.__version__)
```

### ✅ Résultat attendu (exemple) :
```
Version TensorFlow : 2.13.0
Version Keras      : 2.13.0
```

### Vérification supplémentaire — construire un mini modèle test

```python
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense

# Créer un modèle minimal
model = Sequential([
    Dense(4, activation='relu', input_shape=(3,)),
    Dense(1)
])

print("✅ Keras fonctionne correctement !")
model.summary()
```

Si aucune erreur n'apparaît et que le résumé du modèle s'affiche, **Keras est prêt à l'emploi**.

---

## 5. Qu'est-ce qu'un réseau de neurones ?

### L'inspiration biologique

Un réseau de neurones artificiel s'inspire du **cerveau humain**. Le cerveau est composé de milliards de **neurones** connectés entre eux. Chaque neurone reçoit des signaux, les traite, et transmet un signal en sortie.

### Structure d'un réseau de neurones

Un réseau de neurones est organisé en **couches (layers)** :

```
      ENTRÉES           COUCHES CACHÉES         SORTIE
  ┌───────────┐      ┌───────────────────┐   ┌─────────┐
  │  Age      │ ───► │                   │   │         │
  │  Véhicule │ ───► │  Neurones cachés  │──►│  Prime  │
  │  Km/an    │ ───► │                   │   │         │
  └───────────┘      └───────────────────┘   └─────────┘
   Couche d'entrée     Couches cachées       Couche de sortie
```

| Couche | Rôle |
|---|---|
| **Couche d'entrée** | Reçoit les données brutes (les variables du client) |
| **Couches cachées** | Apprend les relations complexes entre les variables |
| **Couche de sortie** | Produit la prédiction finale (la prime estimée) |

### Comment un neurone apprend-il ?

Chaque connexion entre neurones a un **poids (weight)**. Pendant l'entraînement, le modèle ajuste ces poids pour **minimiser l'erreur** entre la prédiction et la vraie valeur. Ce processus s'appelle la **rétropropagation (backpropagation)**.

> 💡 **Analogie** : Imagine que tu apprends à estimer le prix d'une voiture. Au début tu te trompes beaucoup. Après chaque erreur, tu ajustes ton jugement. C'est exactement ce que fait un réseau de neurones !

---

## 6. Comment construire un réseau de neurones avec Keras ?

### Étape 1 — Préparer les données

```python
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# Charger les données (exemple fictif assurance)
df = pd.read_csv("data_assurance.csv")

# Séparer les features (X) et la cible (y)
X = df[['age', 'km_annuel', 'puissance_vehicule', 'anciennete_permis']]
y = df['prime']

# Diviser en train / test
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Normaliser les données (important pour les réseaux de neurones)
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test  = scaler.transform(X_test)
```

### Étape 2 — Construire le modèle

```python
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout

model = Sequential([
    # Couche d'entrée + première couche cachée
    Dense(64, activation='relu', input_shape=(X_train.shape[1],)),

    # Dropout : désactive aléatoirement des neurones pour éviter le surapprentissage
    Dropout(0.2),

    # Deuxième couche cachée
    Dense(32, activation='relu'),

    Dropout(0.2),

    # Couche de sortie (1 neurone = 1 valeur de prime prédite)
    Dense(1, activation='linear')
])
```

> 📌 **activation='relu'** : Fonction d'activation qui introduit de la non-linéarité (le modèle peut apprendre des relations complexes).
> 
> 📌 **Dropout(0.2)** : Désactive 20% des neurones aléatoirement à chaque étape pour éviter le **surapprentissage (overfitting)**.

### Étape 3 — Compiler le modèle

```python
model.compile(
    optimizer='adam',       # Algorithme d'optimisation
    loss='mse',             # Fonction de perte (Mean Squared Error pour la régression)
    metrics=['mae']         # Métrique de suivi (Mean Absolute Error)
)

# Afficher le résumé du modèle
model.summary()
```

### Étape 4 — Entraîner le modèle

```python
history = model.fit(
    X_train, y_train,
    epochs=100,             # Nombre de passages sur les données
    batch_size=32,          # Nombre d'exemples traités à chaque étape
    validation_split=0.1,   # 10% du train utilisé pour la validation
    verbose=1
)
```

---

## 7. Comment évaluer un réseau de neurones ?

### Évaluation sur les données de test

```python
loss, mae = model.evaluate(X_test, y_test, verbose=0)
print(f"MAE sur le test : {mae:.2f} €")
print(f"MSE sur le test : {loss:.2f}")
```

### Métriques clés en régression (tarification assurance)

| Métrique | Formule (simplifiée) | Interprétation |
|---|---|---|
| **MAE** | Moyenne des \|erreurs\| | Erreur moyenne en euros |
| **MSE** | Moyenne des erreurs² | Pénalise les grandes erreurs |
| **RMSE** | √MSE | Erreur en même unité que la cible |
| **R²** | Variance expliquée | 1 = parfait, 0 = nul |

```python
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

y_pred = model.predict(X_test).flatten()

print(f"MAE  : {mean_absolute_error(y_test, y_pred):.2f} €")
print(f"RMSE : {np.sqrt(mean_squared_error(y_test, y_pred)):.2f} €")
print(f"R²   : {r2_score(y_test, y_pred):.4f}")
```

### Visualiser les courbes d'apprentissage

```python
import matplotlib.pyplot as plt

plt.figure(figsize=(12, 4))

# Courbe de perte
plt.subplot(1, 2, 1)
plt.plot(history.history['loss'],     label='Train Loss')
plt.plot(history.history['val_loss'], label='Val Loss')
plt.title('Évolution de la perte (MSE)')
plt.xlabel('Époque')
plt.ylabel('MSE')
plt.legend()

# Courbe MAE
plt.subplot(1, 2, 2)
plt.plot(history.history['mae'],     label='Train MAE')
plt.plot(history.history['val_mae'], label='Val MAE')
plt.title('Évolution du MAE')
plt.xlabel('Époque')
plt.ylabel('MAE (€)')
plt.legend()

plt.tight_layout()
plt.show()
```

> ✅ **Bon signe** : Les courbes Train et Val descendent ensemble.  
> ⚠️ **Surapprentissage (Overfitting)** : La courbe Train descend mais Val remonte → le modèle mémorise au lieu d'apprendre.

### Intégration avec MLflow (suivi des expériences)

```python
import mlflow
import mlflow.keras

with mlflow.start_run():
    # Logger les hyperparamètres
    mlflow.log_param("epochs", 100)
    mlflow.log_param("batch_size", 32)
    mlflow.log_param("optimizer", "adam")

    # Logger les métriques
    mlflow.log_metric("mae",  mean_absolute_error(y_test, y_pred))
    mlflow.log_metric("rmse", np.sqrt(mean_squared_error(y_test, y_pred)))
    mlflow.log_metric("r2",   r2_score(y_test, y_pred))

    # Sauvegarder le modèle
    mlflow.keras.log_model(model, "model_tarification")

print("✅ Expérience enregistrée dans MLflow !")
```

---

## 🎯 Récapitulatif

```
1. Installer Keras      →  pip install tensorflow
2. Charger les données  →  pandas + sklearn
3. Construire le modèle →  Sequential([Dense(...), ...])
4. Compiler             →  model.compile(optimizer, loss, metrics)
5. Entraîner            →  model.fit(X_train, y_train, epochs=...)
6. Évaluer              →  model.evaluate() + MAE / RMSE / R²
7. Suivre avec MLflow   →  mlflow.log_metric() + mlflow.keras.log_model()
```

---

*Guide rédigé dans le cadre du projet de tarification en assurance — Keras + MLflow*
