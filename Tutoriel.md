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

### Avantages
- Interprétable
- Rapide à entrainer 
- Standard en actuariat

