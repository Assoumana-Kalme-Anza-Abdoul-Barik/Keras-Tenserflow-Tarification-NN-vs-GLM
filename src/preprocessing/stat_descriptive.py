import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from reportlab.lib.pagesizes import A4
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import cm
from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer, Table,
                                 TableStyle, PageBreak, Image)
from reportlab.lib.enums import TA_CENTER
import warnings, os

warnings.filterwarnings('ignore')

# ─────────────────────────────────────────────
# 1. CHARGEMENT
# ─────────────────────────────────────────────
df = pd.read_csv('insurance.csv', sep=';', low_memory=False)
print(f"Dataset charge : {df.shape[0]} lignes, {df.shape[1]} colonnes")

# ─────────────────────────────────────────────
# 2. STAT DESCRIPTIVE — DONNEES BRUTES
# ─────────────────────────────────────────────

# Valeurs manquantes avant nettoyage
missing_avant     = df.isnull().sum()
missing_pct_avant = (missing_avant / len(df) * 100).round(2)
missing_df = pd.DataFrame({
    'Variable'       : missing_avant.index,
    'Nb manquants'   : missing_avant.values,
    'Pourcentage (%)': missing_pct_avant.values
}).query('`Nb manquants` > 0').reset_index(drop=True)

# Stats numériques brutes
num_cols = df.select_dtypes(include='number').columns.tolist()
num_cols = [c for c in num_cols if c != 'ID']
stats_brutes = df[num_cols].describe().T.round(2)
stats_brutes['skewness'] = df[num_cols].skew().round(3)

# Anomalies détectées
n_power_zero  = (df['Power'] == 0).sum()
n_doors_zero  = (df['N_doors'] == 0).sum()
n_bad_channel = (df['Distribution_channel'] == '00/01/1900').sum()

# Prime par groupes (données brutes)
type_map   = {1:'Moto', 2:'Van', 3:'Voiture', 4:'Agricole'}
area_map   = {0:'Rural', 1:'Urbain'}
driver_map = {0:'Seul', 1:'Second conducteur'}
pay_map    = {0:'Annuel', 1:'Semestriel'}

prime_type   = df.groupby(df['Type_risk'].map(type_map))['Premium'].agg(['mean','median','std','count']).round(2)
prime_area   = df.groupby(df['Area'].map(area_map))['Premium'].agg(['mean','median','std','count']).round(2)
prime_driver = df.groupby(df['Second_driver'].map(driver_map))['Premium'].agg(['mean','median','std','count']).round(2)
prime_pay    = df.groupby(df['Payment'].map(pay_map))['Premium'].agg(['mean','median','std','count']).round(2)
prime_fuel   = df.groupby('Type_fuel')['Premium'].agg(['mean','median','std','count']).round(2)

# ─────────────────────────────────────────────
# 3. NETTOYAGE
# ─────────────────────────────────────────────
df_clean = df.copy()

# --- Distribution_channel : valeur "00/01/1900" → mode
df_clean['Distribution_channel'] = df_clean['Distribution_channel'].replace('00/01/1900', np.nan)
df_clean['Distribution_channel'] = pd.to_numeric(df_clean['Distribution_channel'], errors='coerce')
df_clean['Distribution_channel'] = df_clean['Distribution_channel'].fillna(
    df_clean['Distribution_channel'].mode()[0]).astype(int)

# --- Power = 0 → médiane
df_clean.loc[df_clean['Power'] == 0, 'Power'] = np.nan
df_clean['Power'] = df_clean['Power'].fillna(df_clean['Power'].median())

# --- N_doors = 0 → mode
df_clean.loc[df_clean['N_doors'] == 0, 'N_doors'] = np.nan
df_clean['N_doors'] = df_clean['N_doors'].fillna(df_clean['N_doors'].mode()[0])

# --- Length : imputation par médiane selon Type_risk
df_clean['Length'] = df_clean.groupby('Type_risk')['Length'].transform(
    lambda x: x.fillna(x.median()))

# --- Type_fuel : imputation par mode
df_clean['Type_fuel'] = df_clean['Type_fuel'].fillna(df_clean['Type_fuel'].mode()[0])

# --- Features à partir des dates
ref_year = 2020
df_clean['Date_birth']           = pd.to_datetime(df_clean['Date_birth'], format='%d/%m/%Y', errors='coerce')
df_clean['Date_driving_licence'] = pd.to_datetime(df_clean['Date_driving_licence'], format='%d/%m/%Y', errors='coerce')
df_clean['Age_conducteur']       = ref_year - df_clean['Date_birth'].dt.year
df_clean['Anciennete_permis']    = ref_year - df_clean['Date_driving_licence'].dt.year
df_clean['Age_vehicule']         = ref_year - df_clean['Year_matriculation']

# --- Encoding Type_fuel : P=0, D=1
df_clean['Type_fuel_enc'] = (df_clean['Type_fuel'] == 'D').astype(int)

# --- One-hot encoding Type_risk
dummies  = pd.get_dummies(df_clean['Type_risk'], prefix='Type_risk').astype(int)
df_clean = pd.concat([df_clean, dummies], axis=1)

# Valeurs manquantes après nettoyage
missing_apres = df_clean.isnull().sum()
missing_apres = missing_apres[missing_apres > 0]

# Résumé nettoyage
n_missing_avant = int(df.isnull().sum().sum())
n_missing_apres = int(df_clean.isnull().sum().sum())

print(f"Valeurs manquantes avant : {n_missing_avant}")
print(f"Valeurs manquantes apres : {n_missing_apres}")

# ─────────────────────────────────────────────
# 4. MATRICE DE CORRÉLATION — toutes variables
#    numériques après nettoyage + encoding
#    triée par corrélation avec Premium
# ─────────────────────────────────────────────
corr_cols = [
    'Premium', 'Seniority', 'Policies_in_force', 'Max_policies', 'Max_products',
    'Lapse', 'Payment', 'N_claims_year', 'N_claims_history', 'R_Claims_history',
    'Area', 'Second_driver', 'Year_matriculation', 'Power', 'Cylinder_capacity',
    'Value_vehicle', 'N_doors', 'Length', 'Weight',
    'Age_conducteur', 'Anciennete_permis', 'Age_vehicule',
    'Type_fuel_enc', 'Distribution_channel',
    'Type_risk_1', 'Type_risk_2', 'Type_risk_3', 'Type_risk_4'
]
df_corr     = df_clean[corr_cols].dropna()
corr_matrix = df_corr.corr().round(3)

# Trier les variables par corrélation absolue avec Premium (décroissant)
corr_with_premium = corr_matrix['Premium'].drop('Premium')
order = corr_with_premium.abs().sort_values(ascending=False).index.tolist()
order_full = ['Premium'] + order

# Réordonner la matrice
corr_matrix_sorted = corr_matrix.loc[order_full, order_full]
corr_with_premium_sorted = corr_with_premium[order]

# Labels lisibles
labels = {
    'Premium':'Premium', 'Seniority':'Seniorite', 'Policies_in_force':'Nb polices',
    'Max_policies':'Max polices', 'Max_products':'Max produits', 'Lapse':'Resiliation',
    'Payment':'Paiement', 'N_claims_year':'Nb sin. annee', 'N_claims_history':'Nb sin. hist.',
    'R_Claims_history':'Ratio sin.', 'Area':'Zone', 'Second_driver':'2nd conducteur',
    'Year_matriculation':'Annee immat.', 'Power':'Puissance', 'Cylinder_capacity':'Cylindree',
    'Value_vehicle':'Valeur vehicule', 'N_doors':'Nb portes', 'Length':'Longueur',
    'Weight':'Poids', 'Age_conducteur':'Age conducteur', 'Anciennete_permis':'Anc. permis',
    'Age_vehicule':'Age vehicule', 'Type_fuel_enc':'Carburant (D=1)',
    'Distribution_channel':'Canal distrib.',
    'Type_risk_1':'Moto', 'Type_risk_2':'Van', 'Type_risk_3':'Voiture', 'Type_risk_4':'Agricole'
}

print("Matrice de correlation calculee.")

# ─────────────────────────────────────────────
# 5. GRAPHIQUES
# ─────────────────────────────────────────────
IMG_DIR = 'imgs'
os.makedirs(IMG_DIR, exist_ok=True)
BLUE   = '#2C5F8A'
ORANGE = '#E8843A'

def save_fig(name):
    path = f'{IMG_DIR}/{name}.png'
    plt.savefig(path, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close()
    return path

# Fig 1 — Distribution Premium brute + log
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
axes[0].hist(df['Premium'], bins=60, color=BLUE, edgecolor='white', linewidth=0.4)
axes[0].axvline(df['Premium'].mean(),   color=ORANGE, linestyle='--', label=f"Moyenne = {df['Premium'].mean():.0f} EUR")
axes[0].axvline(df['Premium'].median(), color='green', linestyle='--', label=f"Mediane = {df['Premium'].median():.0f} EUR")
axes[0].set_title('Distribution de la Prime (brute)', fontsize=12, fontweight='bold')
axes[0].set_xlabel('Prime (EUR)'); axes[0].set_ylabel('Frequence'); axes[0].legend(fontsize=8)
axes[1].hist(np.log(df['Premium']), bins=60, color=ORANGE, edgecolor='white', linewidth=0.4)
axes[1].set_title('Distribution log(Prime)', fontsize=12, fontweight='bold')
axes[1].set_xlabel('log(Prime)'); axes[1].set_ylabel('Frequence')
plt.tight_layout()
fig1 = save_fig('distribution_prime')

# Fig 2 — Prime par type de véhicule
fig, ax = plt.subplots(figsize=(8, 4))
bars = ax.bar(prime_type.index, prime_type['mean'], color=BLUE, edgecolor='white')
ax.set_title('Prime moyenne par type de vehicule', fontsize=12, fontweight='bold')
ax.set_ylabel('Prime moyenne (EUR)')
for bar, val in zip(bars, prime_type['mean']):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 3, f'{val:.0f}', ha='center', fontsize=10)
plt.tight_layout()
fig2 = save_fig('prime_type_risque')

# Fig 3 — Prime par puissance
bins_pw   = [0, 50, 75, 100, 125, 150, 200, 600]
labels_pw = ['<50','50-75','75-100','100-125','125-150','150-200','>200']
df['Power_tr'] = pd.cut(df['Power'], bins=bins_pw, labels=labels_pw)
prime_power    = df.groupby('Power_tr', observed=True)['Premium'].mean().round(2)
fig, ax = plt.subplots(figsize=(9, 4))
ax.plot(range(len(prime_power)), prime_power.values, marker='o', color=BLUE, linewidth=2.5, markersize=8)
ax.fill_between(range(len(prime_power)), prime_power.values, alpha=0.15, color=BLUE)
ax.set_xticks(range(len(prime_power))); ax.set_xticklabels(prime_power.index)
ax.set_title('Prime moyenne par tranche de puissance', fontsize=12, fontweight='bold')
ax.set_ylabel('Prime moyenne (EUR)'); ax.set_xlabel('Puissance (ch)')
plt.tight_layout()
fig3 = save_fig('prime_puissance')

# Fig 4 — Corrélations avec Premium triées (barh)
fig, ax = plt.subplots(figsize=(9, 8))
vals   = corr_with_premium_sorted.values
xlabs  = [labels.get(c, c) for c in corr_with_premium_sorted.index]
cols   = [BLUE if v > 0 else ORANGE for v in vals]
ax.barh(xlabs, vals, color=cols)
ax.axvline(0, color='black', linewidth=0.8)
ax.set_title('Correlations avec Premium — apres nettoyage (triees)', fontsize=12, fontweight='bold')
ax.set_xlabel('Correlation de Pearson')
for i, v in enumerate(vals):
    ax.text(v + 0.005 if v >= 0 else v - 0.005, i, f'{v:.3f}',
            va='center', ha='left' if v >= 0 else 'right', fontsize=7)
plt.tight_layout()
fig4 = save_fig('correlations_triees')

# Fig 5 — Matrice de corrélation complète triée
corr_renamed = corr_matrix_sorted.copy()
corr_renamed.index   = [labels.get(c, c) for c in corr_matrix_sorted.index]
corr_renamed.columns = [labels.get(c, c) for c in corr_matrix_sorted.columns]
mask = np.zeros_like(corr_renamed, dtype=bool)
mask[np.triu_indices_from(mask, k=1)] = True
fig, ax = plt.subplots(figsize=(18, 16))
sns.heatmap(corr_renamed, mask=mask, annot=True, fmt='.2f',
            cmap='RdYlBu_r', center=0, vmin=-1, vmax=1,
            linewidths=0.4, linecolor='white',
            annot_kws={'size': 6.5}, ax=ax,
            cbar_kws={'shrink': 0.7})
ax.set_title('Matrice de correlation complete — apres nettoyage et encoding\n(variables triees par correlation avec Premium)',
             fontsize=13, fontweight='bold', pad=15)
ax.tick_params(axis='x', rotation=45, labelsize=7.5)
ax.tick_params(axis='y', rotation=0,  labelsize=7.5)
plt.tight_layout()
fig5 = save_fig('matrice_correlation')

print("Graphiques generes.")

# ─────────────────────────────────────────────
# 6. GÉNÉRATION PDF
# ─────────────────────────────────────────────
OUTPUT = 'stat_descriptive_insurance.pdf'
doc = SimpleDocTemplate(OUTPUT, pagesize=A4,
                        leftMargin=2*cm, rightMargin=2*cm,
                        topMargin=2*cm, bottomMargin=2*cm)

styles  = getSampleStyleSheet()
title_s = ParagraphStyle('title', parent=styles['Title'], fontSize=20,
                          textColor=colors.HexColor('#2C5F8A'), spaceAfter=6, alignment=TA_CENTER)
h1_s    = ParagraphStyle('h1', parent=styles['Heading1'], fontSize=14,
                          textColor=colors.HexColor('#2C5F8A'), spaceBefore=14, spaceAfter=6)
h2_s    = ParagraphStyle('h2', parent=styles['Heading2'], fontSize=11,
                          textColor=colors.HexColor('#E8843A'), spaceBefore=10, spaceAfter=4)
body_s  = ParagraphStyle('body', parent=styles['Normal'], fontSize=9, leading=14, spaceAfter=4)
note_s  = ParagraphStyle('note', parent=styles['Normal'], fontSize=8,
                          textColor=colors.HexColor('#555555'), leading=12, spaceAfter=4)

def make_table(headers, rows, col_widths=None):
    t = Table([headers] + rows, colWidths=col_widths)
    t.setStyle(TableStyle([
        ('BACKGROUND',     (0,0), (-1,0),  colors.HexColor('#2C5F8A')),
        ('TEXTCOLOR',      (0,0), (-1,0),  colors.white),
        ('FONTNAME',       (0,0), (-1,0),  'Helvetica-Bold'),
        ('FONTSIZE',       (0,0), (-1,0),  9),
        ('FONTSIZE',       (0,1), (-1,-1), 8),
        ('ROWBACKGROUNDS', (0,1), (-1,-1), [colors.HexColor('#F4F6F9'), colors.white]),
        ('GRID',           (0,0), (-1,-1), 0.4, colors.HexColor('#CCCCCC')),
        ('ALIGN',          (1,0), (-1,-1), 'CENTER'),
        ('VALIGN',         (0,0), (-1,-1), 'MIDDLE'),
        ('TOPPADDING',     (0,0), (-1,-1), 4),
        ('BOTTOMPADDING',  (0,0), (-1,-1), 4),
    ]))
    return t

story = []

# ── PAGE DE TITRE
story.append(Spacer(1, 2*cm))
story.append(Paragraph("Statistiques Descriptives et Nettoyage", title_s))
story.append(Paragraph("Projet Tarification Auto — GLM &amp; Reseaux de Neurones",
    ParagraphStyle('sub', parent=styles['Normal'], fontSize=12,
                   textColor=colors.HexColor('#666666'), alignment=TA_CENTER, spaceAfter=4)))
story.append(Paragraph("Dataset : insurance.csv | ISFA — M2 Data Analytics &amp; IA",
    ParagraphStyle('sub2', parent=styles['Normal'], fontSize=9,
                   textColor=colors.HexColor('#999999'), alignment=TA_CENTER)))
story.append(Spacer(1, 1*cm))
story.append(make_table(
    ['Nb observations', 'Nb variables', 'Variable cible', 'Modele vise'],
    [['105 555', '30', 'Premium (EUR)', 'GLM Gamma + Reseau de neurones']],
    col_widths=[4*cm, 4*cm, 4*cm, 6*cm]))
story.append(PageBreak())

# ── SECTION 1 : STRUCTURE
story.append(Paragraph("1. Structure du Dataset", h1_s))
story.append(Paragraph(
    "Le dataset contient 105 555 contrats d'assurance automobile avec 30 variables. "
    "Chaque ligne represente une annee de contrat — un meme assure peut apparaitre "
    "plusieurs fois avec des annees differentes.", body_s))
story.append(make_table(
    ['Type de variable', 'Nb', 'Exemples'],
    [['Numeriques continues',   '8',  'Premium, Power, Value_vehicle, Weight, Length, R_Claims_history...'],
     ['Numeriques entieres',    '14', 'N_claims_year, Seniority, N_doors, Year_matriculation...'],
     ['Categorielles binaires', '4',  'Area, Second_driver, Payment, Lapse'],
     ['Categorielles nominales','2',  'Type_risk (4 modalites), Type_fuel (P/D)'],
     ['Dates',                  '6',  'Date_birth, Date_driving_licence, Date_start_contract...']],
    col_widths=[5*cm, 1.5*cm, 10.5*cm]))

# ── SECTION 2 : VARIABLE CIBLE
story.append(Paragraph("2. Variable Cible : Premium", h1_s))
story.append(Paragraph(
    "La prime nette annuelle est la variable a predire. "
    "Sa distribution est asymetrique a droite (skewness = 2,22), ce qui est "
    "typique des primes d'assurance. Cela justifie l'utilisation d'un GLM Gamma "
    "avec lien log, et une transformation log pour le reseau de neurones.", body_s))
story.append(make_table(
    ['Statistique', 'Valeur'],
    [['Moyenne',    f"{df['Premium'].mean():.2f} EUR"],
     ['Mediane',    f"{df['Premium'].median():.2f} EUR"],
     ['Ecart-type', f"{df['Premium'].std():.2f} EUR"],
     ['Minimum',    f"{df['Premium'].min():.2f} EUR"],
     ['Maximum',    f"{df['Premium'].max():.2f} EUR"],
     ['Q1 (25%)',   f"{df['Premium'].quantile(0.25):.2f} EUR"],
     ['Q3 (75%)',   f"{df['Premium'].quantile(0.75):.2f} EUR"],
     ['Skewness',   f"{df['Premium'].skew():.3f}  (> 0 : asymetrie droite)"],
     ['Kurtosis',   f"{df['Premium'].kurt():.3f}  (queue epaisse)"]],
    col_widths=[5*cm, 11*cm]))
story.append(Spacer(1, 0.4*cm))
story.append(Image(fig1, width=16*cm, height=6*cm))
story.append(Paragraph(
    "Le graphique de droite montre que log(Prime) est beaucoup plus symetrique — "
    "une transformation logarithmique sera appliquee pour la modelisation.", note_s))

# Tranches
bins_p   = [0, 200, 300, 400, 500, 1000, 3000]
labels_p = ['< 200 EUR','200-300 EUR','300-400 EUR','400-500 EUR','500-1000 EUR','> 1000 EUR']
df['tranche'] = pd.cut(df['Premium'], bins=bins_p, labels=labels_p)
vc  = df['tranche'].value_counts().sort_index()
pct = (vc / len(df) * 100).round(1)
story.append(Paragraph("Repartition par tranches", h2_s))
story.append(make_table(
    ['Tranche', 'Nb contrats', 'Pourcentage'],
    [[str(l), f"{n:,}", f"{p}%"] for l, n, p in zip(vc.index, vc.values, pct.values)],
    col_widths=[5*cm, 5*cm, 5*cm]))
story.append(PageBreak())

# ── SECTION 3 : STAT PAR FACTEURS DE RISQUE
story.append(Paragraph("3. Prime selon les Facteurs de Risque", h1_s))

story.append(Paragraph("3.1 Par type de vehicule", h2_s))
story.append(Image(fig2, width=14*cm, height=5*cm))
story.append(make_table(
    ['Type vehicule', 'Prime moyenne', 'Prime mediane', 'Ecart-type', 'Nb contrats'],
    [[idx, f"{r['mean']:.2f}", f"{r['median']:.2f}", f"{r['std']:.2f}", f"{int(r['count']):,}"]
     for idx, r in prime_type.iterrows()],
    col_widths=[4*cm, 3*cm, 3*cm, 3*cm, 3*cm]))
story.append(Paragraph(
    "Forte heterogeneite selon le type : agricole (79 EUR) vs voiture (334 EUR). "
    "Type_risk sera un predicteur cle du modele.", note_s))

story.append(Paragraph("3.2 Autres facteurs", h2_s))
story.append(make_table(
    ['Facteur', 'Modalite', 'Prime moyenne', 'Prime mediane', 'Nb contrats'],
    [['Zone',              'Urbain',           f"{prime_area.loc['Urbain','mean']:.2f}",  f"{prime_area.loc['Urbain','median']:.2f}",  f"{int(prime_area.loc['Urbain','count']):,}"],
     ['Zone',              'Rural',            f"{prime_area.loc['Rural','mean']:.2f}",   f"{prime_area.loc['Rural','median']:.2f}",   f"{int(prime_area.loc['Rural','count']):,}"],
     ['Carburant',         'Diesel',           f"{prime_fuel.loc['D','mean']:.2f}",       f"{prime_fuel.loc['D','median']:.2f}",       f"{int(prime_fuel.loc['D','count']):,}"],
     ['Carburant',         'Essence',          f"{prime_fuel.loc['P','mean']:.2f}",       f"{prime_fuel.loc['P','median']:.2f}",       f"{int(prime_fuel.loc['P','count']):,}"],
     ['Second conducteur', 'Oui',              f"{prime_driver.loc['Second conducteur','mean']:.2f}", f"{prime_driver.loc['Second conducteur','median']:.2f}", f"{int(prime_driver.loc['Second conducteur','count']):,}"],
     ['Second conducteur', 'Non',              f"{prime_driver.loc['Seul','mean']:.2f}", f"{prime_driver.loc['Seul','median']:.2f}", f"{int(prime_driver.loc['Seul','count']):,}"],
     ['Mode paiement',     'Semestriel',       f"{prime_pay.loc['Semestriel','mean']:.2f}", f"{prime_pay.loc['Semestriel','median']:.2f}", f"{int(prime_pay.loc['Semestriel','count']):,}"],
     ['Mode paiement',     'Annuel',           f"{prime_pay.loc['Annuel','mean']:.2f}",  f"{prime_pay.loc['Annuel','median']:.2f}",  f"{int(prime_pay.loc['Annuel','count']):,}"]],
    col_widths=[3.5*cm, 3.5*cm, 3*cm, 3*cm, 3*cm]))

story.append(Paragraph("3.3 Prime par tranche de puissance", h2_s))
story.append(Image(fig3, width=15*cm, height=5*cm))
story.append(make_table(
    ['Tranche puissance (ch)', 'Prime moyenne (EUR)'],
    [[str(idx), f"{val:.2f}"] for idx, val in prime_power.items()],
    col_widths=[8*cm, 8*cm]))
story.append(Paragraph(
    "Relation monotone croissante tres claire — plus le vehicule est puissant, "
    "plus la prime est elevee. C'est le meilleur predicteur continu.", note_s))
story.append(PageBreak())

# ── SECTION 4 : VALEURS MANQUANTES AVANT NETTOYAGE
story.append(Paragraph("4. Valeurs Manquantes — Avant Nettoyage", h1_s))
story.append(make_table(
    ['Variable', 'Nb manquants', 'Pourcentage (%)', 'Nature'],
    [['Date_lapse',           '70 408', '66,7%', 'Contrat encore actif — normal, pas une erreur'],
     ['Length',               '10 329',  '9,8%', 'Longueur du vehicule manquante'],
     ['Type_fuel',             '1 764',  '1,7%', 'Type de carburant manquant']],
    col_widths=[4*cm, 3*cm, 3*cm, 7*cm]))
story.append(Paragraph(
    "Note : Distribution_channel contient aussi 1 416 valeurs parasites '00/01/1900' "
    "(date mal encodee) et Power contient des zeros impossibles. "
    "Ces anomalies ne sont pas detectees par isnull() mais sont bien des erreurs.", note_s))
story.append(PageBreak())

# ── SECTION 5 : NETTOYAGE
story.append(Paragraph("5. Etapes de Nettoyage", h1_s))
story.append(Paragraph(
    "Voici toutes les operations de nettoyage effectuees, dans l'ordre, "
    "avec la justification de chaque choix.", body_s))

story.append(Paragraph("5.1 Correction des anomalies", h2_s))
story.append(make_table(
    ['Variable', 'Probleme', 'Action', 'Justification'],
    [['Distribution_channel', f'{n_bad_channel} valeurs "00/01/1900"',
      'Remplacees par le mode (0 ou 1)',
      'Date mal encodee a la place de 0 ou 1'],
     ['Power', f'{n_power_zero} valeurs a 0',
      'Remplacees par la mediane',
      'Un vehicule ne peut pas avoir 0 ch'],
     ['N_doors', f'{n_doors_zero} valeurs a 0',
      'Remplacees par le mode',
      'Un vehicule ne peut pas avoir 0 portes']],
    col_widths=[3.5*cm, 4*cm, 4*cm, 5.5*cm]))

story.append(Paragraph("5.2 Imputation des valeurs manquantes", h2_s))
story.append(make_table(
    ['Variable', 'Nb manquants', 'Methode', 'Justification'],
    [['Length', '10 329',
      'Mediane par groupe Type_risk',
      'Une moto n\'a pas la meme longueur qu\'une voiture — imputer globalement serait biaise'],
     ['Type_fuel', '1 764',
      'Mode global (Diesel)',
      'Variable categorielle — on prend la valeur la plus frequente']],
    col_widths=[3*cm, 3*cm, 5*cm, 6*cm]))

story.append(Paragraph("5.3 Creation de nouvelles variables (Feature Engineering)", h2_s))
story.append(Paragraph(
    "Les dates brutes ne peuvent pas entrer dans un modele. "
    "On les transforme en variables numeriques interpretables.", body_s))
story.append(make_table(
    ['Nouvelle variable', 'Calcul', 'Interet pour la tarification'],
    [['Age_conducteur',    '2020 - annee(Date_birth)',           'Les jeunes conducteurs sont plus risques'],
     ['Anciennete_permis', '2020 - annee(Date_driving_licence)', 'L\'experience de conduite reduit le risque'],
     ['Age_vehicule',      '2020 - Year_matriculation',          'L\'age du vehicule influence sa valeur et son risque']],
    col_widths=[4.5*cm, 5*cm, 7.5*cm]))

story.append(Paragraph("5.4 Encoding des variables categorielles", h2_s))
story.append(Paragraph(
    "Les modeles (GLM, reseau de neurones) ne comprennent que des nombres. "
    "Il faut convertir les variables categorielles.", body_s))
story.append(make_table(
    ['Variable', 'Methode', 'Resultat'],
    [['Type_fuel',  'Encodage binaire',    'P=0, D=1 → colonne Type_fuel_enc'],
     ['Type_risk',  'One-hot encoding',    '4 colonnes : Type_risk_1, Type_risk_2, Type_risk_3, Type_risk_4'],
     ['Distribution_channel', 'Deja binaire apres correction', '0 ou 1']],
    col_widths=[4*cm, 5*cm, 8*cm]))

story.append(Paragraph("5.5 Bilan du nettoyage", h2_s))
story.append(make_table(
    ['Indicateur', 'Avant nettoyage', 'Apres nettoyage'],
    [['Valeurs manquantes (hors Date_lapse)', f"{n_missing_avant - 70408:,}", f"{max(0, n_missing_apres):,}"],
     ['Anomalies Distribution_channel',       f'{n_bad_channel}',   '0'],
     ['Power = 0',                            f'{n_power_zero}',    '0'],
     ['N_doors = 0',                          f'{n_doors_zero}',    '0'],
     ['Nouvelles variables creees',           '0',                  '3 (Age, Anciennete permis, Age vehicule)'],
     ['Variables encodees',                   '0',                  '5 (Type_fuel_enc + 4 one-hot Type_risk)']],
    col_widths=[7*cm, 4*cm, 5*cm]))
story.append(PageBreak())

# ── SECTION 6 : CORRÉLATIONS
story.append(Paragraph("6. Correlations avec la Prime — apres nettoyage", h1_s))
story.append(Paragraph(
    "Les correlations sont calculees sur le dataset nettoye et encode, "
    "et triees par valeur absolue decroissante — les variables les plus liees "
    "a la prime apparaissent en premier.", body_s))
story.append(Image(fig4, width=16*cm, height=9*cm))
story.append(make_table(
    ['Variable', 'Correlation', 'Sens', 'Interpretation'],
    [[labels.get(v, v), f"{corr_with_premium_sorted[v]:.3f}",
      'Positive' if corr_with_premium_sorted[v] > 0 else 'Negative',
      '']
     for v in corr_with_premium_sorted.index],
    col_widths=[4.5*cm, 3*cm, 3*cm, 6.5*cm]))
story.append(PageBreak())

# ── SECTION 7 : MATRICE DE CORRÉLATION
story.append(Paragraph("7. Matrice de Correlation Complete", h1_s))
story.append(Paragraph(
    "Matrice de correlation de Pearson entre toutes les variables numeriques "
    "apres nettoyage et encoding. Les variables sont triees par correlation "
    "decroissante avec Premium. Triangle inferieur uniquement "
    "(la matrice etant symetrique). "
    "Rouge = correlation positive forte, Bleu = correlation negative forte.", body_s))
story.append(Spacer(1, 0.3*cm))
story.append(Image(fig5, width=17*cm, height=15.5*cm))

doc.build(story)
print(f"PDF genere : {OUTPUT}")
