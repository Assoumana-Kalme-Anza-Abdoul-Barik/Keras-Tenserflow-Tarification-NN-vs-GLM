# 📊 DMA 2026 – Projet Data Mining (Groupe A2 - Keras)

![Python](https://img.shields.io/badge/Python-3.12-blue)
![TensorFlow](https://img.shields.io/badge/TensorFlow-Keras-orange)

---

## 👥 Équipe

* Cheick Bakayoko
* Maty Gueye
* Abdoul Barik
* M’mahawa Diallo
* Diabou Ka
* Koami Zante
* Massile Badaro
* Brech Nganga
* Siderlin Moupolo

---

## 🎯 Objectif

Ce projet s’inscrit dans le cadre du module **Data Mining (DMA 2026)**.

L’objectif est de :

* Explorer des données
* Construire un modèle
* Évaluer ses performances
* Produire une démonstration et un tutoriel

> ⚠️ Le sujet précis est en cours de définition.

---

## 🧱 Structure du projet

```bash id="z6k9pr"
Projet/
│
├── README.md              # Documentation principale
├── requirements.txt       # Dépendances Python
├── .gitignore             # Fichiers ignorés par Git
│
├── data/                  # Données (brutes et transformées)
│
├── notebooks/             # Analyses exploratoires (EDA)
│   └── exploration.ipynb
│
├── src/                   # Code source (modèles, preprocessing…)
│
├── frontend/              # Interface (si besoin)
│
├── tests/                 # Tests unitaires
│
├── evaluation/            # Résultats, métriques, benchmarks
│
└── docs/                  # Documentation (architecture, tuto…)
```

---

## ⚙️ Installation

```bash id="q2x1zn"
python -m venv .venv
source .venv/bin/activate   # Mac/Linux
# ou
.venv\Scripts\activate      # Windows

pip install -r requirements.txt
```

---

## 🚀 Getting Started (GitLab)

### Cloner le projet

```bash id="y3j9ds"
git clone https://gitlab.com/cs-bakayoko/isfa/dma-study-2026.git
cd dma-study-2026
```

### Push un projet existant

```bash id="4h8kzm"
git remote add origin https://gitlab.com/cs-bakayoko/isfa/dma-study-2026.git
git branch -M main
git push -uf origin main
```

---

## 🤝 Collaboration

* Inviter des membres : GitLab → **Project → Members**
* Créer une branche :

```bash id="d7k1pl"
git checkout -b feature/nom-feature
```

* Push :

```bash id="n3v8qs"
git push origin feature/nom-feature
```

* Créer une **Merge Request** sur GitLab

---

## 📊 Workflow (provisoire)

1. Exploration des données (`notebooks/`)
2. Feature engineering (`src/`)
3. Modélisation (Keras / TensorFlow)
4. Évaluation (`evaluation/`)
5. Démo + restitution

---

## 🧪 Technologies

* Python
* TensorFlow / Keras
* Pandas / NumPy
* Scikit-learn (benchmark)

---

## 📌 Organisation (DMA)

* WP1 : Présentation de Keras
* WP2 : Installation
* WP3 : Démo
* WP4 : Tutoriel
* WP5 : Restitution finale

---

## 🛠️ CI/CD (optionnel)

* GitLab CI/CD disponible
* Possibilité d’ajouter :

  * tests automatiques
  * lint
  * validation du code

---

## 📖 Roadmap

* [ ] Définition du sujet
* [ ] Choix du dataset
* [ ] EDA
* [ ] Modélisation
* [ ] Évaluation
* [ ] Démo finale

---

## 📬 Contact

Projet réalisé dans le cadre du DMA 2026.
