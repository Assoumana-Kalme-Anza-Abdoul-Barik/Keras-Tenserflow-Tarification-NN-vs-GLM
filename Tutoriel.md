# Tutoriel : Prediction de la Prime de risque en Assurance avec GLM et RNN

## Objectif : 

Dans ce tutoriel, nous allons comparer deux approches pour predire la prime de risque en assurance :
- GLM (Generalized Linear Model) : modèle statistique classique
- RNN (Recurrent Neural Network) : modèle de deep learning pour données séquentielles

## 1. Description des données
Le dataset contient les variables :
- **Premium** :
- **Seniority** :
- **Policies_in_force** :
- **Max_policies**:
- **Max_products**:
- **Lapse**:
- **Payment**: 
- **N_claims_year**:
- **N_claims_history**:
- **R_Claims_history**:
- **Area**:
- **Second_driver**:
- **Year_matriculation**: 
- **Power**:
- **Cylinder_capacity**:
- **Value_vehicle**:
- **N_doors**:
- **Length**:
- **Weight**:
- **Age_conducteur**:
- **Anciennete_permis**:
- **Age_vehicule**:
- **Type_fuel_enc**:
- **Distribution_channel**:
- **Type_risk_1**:
- **Type_risk_2**:
- **Type_risk_3**:
- **Type_risk_4**:

```python
import pandas as pd

df = pd.read_csv('insurance.csv', sep=';', low_memory=False)
print(df.head())

```
## 2. Modèle GLM
Le GLM est utilisé en assurance notamment avec une distribution de type Poisson ou Gamma.

### Entrainement

#### GLM Poisson (pour le calcul de la fréquence)

```python
import pandas as pd

df = pd.read_csv('insurance.csv', sep=';', low_memory=False)
print(df.head())

```
#### GLM Gamma (pour le calcul de la séverité)

```python
import pandas as pd

df = pd.read_csv('insurance.csv', sep=';', low_memory=False)
print(df.head())

```

#### GLM Binomial négatif (pour la comparaison)

```python
import pandas as pd

df = pd.read_csv('insurance.csv', sep=';', low_memory=False)
print(df.head())

```

### Avantages
- Interprétable
- Rapide à entrainer 
- Standard en actuariat

## 3. Modèle RNN

Les RNN utiles si les données incluent une dimension temporelle .

### Préparation des données

### Modeles

### Avantage
- Capture des dépendances temporelles
- Plus flexible
- Potentiellement plus performant

## 4. Comparaison des modèles

| **Critère** | **GLM** | **RNN** |
|----------|----------|----------|
| Interprétabilité  | Valeur   | Valeur   |
| Performance  | Valeur   | Valeur   |
| Complexité | Faible   | élevé   |
| Données temporelles  | Valeur   | Valeur   |

## 5. Evaluation (GLM predictions, RNN predictions, GLM RMSE, RNN RMSE)
```python
import pandas as pd

df = pd.read_csv('insurance.csv', sep=';', low_memory=False)
print(df.head())

```
# Suivi des expériences avec MLflow

## 6. tracking des expériences
code pour logger ton modèle GLM ou RNN :
```python
import pandas as pd

df = pd.read_csv('insurance.csv', sep=';', low_memory=False)
print(df.head())

```
## 7. Comparaison GLM vs RNN avec MLflow

| **Critère** | **GLM** | **RNN** |
|----------|----------|----------|
| Interprétabilité  | Valeur   | Valeur   |
| Performance  | Valeur   | Valeur   |
| Complexité | Faible   | élevé   |
| Données temporelles  | Valeur   | Valeur   |

## Conclusion
- Le GLM reste une référence en assurance pour sa robustesse et son interprétabilité
- Le RNN peut améliorer la performance si les données sont riches et temporelles
- Le choix dépend du compromis entre explicabilité et performance