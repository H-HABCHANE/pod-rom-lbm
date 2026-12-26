# Métamodèle de champ physique par POD et régression

Prédire en quelques millisecondes un champ physique 2D complet pour une valeur de paramètre jamais
simulée, à partir d'une dizaine de simulations : décomposition orthogonale aux valeurs propres
(**POD**, calculée par **SVD**) puis **régression** des coefficients réduits (interpolation,
polynôme, RBF, **processus gaussien**), validée sur des simulations de test indépendantes.

Les données viennent de mon solveur Lattice Boltzmann
([dépôt](https://github.com/H-HABCHANE/Simulation-de-fluide-par-la-m-thode-de-Boltzmann-sur-r-seau-LBM-du-CPU-au-multi-GPU)) :
écoulement autour d'un cylindre, de Re = 60 à Re = 150.

## Résultats principaux

- **Erreur relative L2 de 0,45 % en moyenne (0,64 % au pire)** sur le champ moyen de vorticité,
  pour 5 nombres de Reynolds de test jamais vus, avec **3 modes POD** et un processus gaussien.
  Champ des fluctuations (RMS) : 0,56 % en moyenne, 1,1 % au pire.
- **Environ 3 ms par champ prédit, contre 83 s pour une simulation** (plus de 25 000 fois plus rapide),
  pour un coût hors ligne de 10 simulations d'entraînement.
- **Le modèle est choisi sans regarder le test** : la validation croisée *leave-one-out* sur
  l'entraînement désigne le processus gaussien, qui est aussi le meilleur sur le test.
- **Contrôle de la qualité des données** : un premier jeu de simulations donnait jusqu'à 8 %
  d'erreur à Re = 65. Le diagnostic (erreur de *projection* déjà élevée, donc la base POD ne
  contenait pas ce champ) a révélé que l'instabilité n'était pas encore saturée près du seuil de
  détachement. Simulations allongées et contrôle automatique de saturation ajouté : 0,64 %.
- **Quelles simulations lancer pour décider (partie C)** : choisies par la **valeur de
  l'information** (baisse attendue du risque bayésien), 5 simulations en moyenne (6 au pire) suffisent pour que les 37
  décisions à seuil soient justes, alors que les simulations qui rendent le champ le plus précis
  laissent des erreurs même à 15. **Incertitude recalibrée** : le processus gaussien seul ne
  couvrait la vérité qu'à 28-48 % à ±2σ (erreur de troncature POD ignorée), 82-96 % après correction.
- **Multi-fidélité (partie D)** : en mêlant des simulations sur maillage grossier (10 fois moins
  chères, biaisées de 3 à 12 %) aux simulations fines par co-krigeage, le coût des décisions est
  divisé par 2 à 6 à budget égal (capteur en cloche) ; limite mesurée : incertitude trop optimiste avec peu de points fins.

- **Thermique 3D et problème inverse (partie E)** : retrouver le flux de chaleur reçu par une paroi à partir de
  12 thermocouples bruités. Éléments finis 3D réduits par POD-Galerkin : 0,08 s au lieu de plus de 70 s, 0,02 à 0,07 K
  d'écart aux capteurs. Sur 40 essais virtuels : **8 % d'erreur sur le flux**, et le vrai flux est dans l'intervalle à
  90 % dans 94 % des cas. Un modèle trop réduit (10 modes) n'y est que dans 8 % des cas si son erreur est ignorée.

![Champ moyen à Re = 125 : simulation, métamodèle et écart](figures/b_mean_comparaison.png)

## Démarche

### Données

Écoulement autour d'un cylindre de diamètre D = 24 mailles dans un canal 480 x 168
(solveur LBM D2Q9, version OpenMP), vitesse d'entrée 0,08, 120 000 pas de temps par simulation.
Les 20 000 derniers pas (environ 10 à 13 périodes de détachement) donnent 200 instantanés de vorticité.

| Rôle | Nombres de Reynolds |
|---|---|
| Entraînement | 60, 70, 80, 90, 100, 110, 120, 130, 140, 150 |
| Test (jamais vus) | 65, 85, 105, 125, 145 |

`prepare_data.py` calcule pour chaque simulation le champ moyen et le champ RMS sur un nombre
**entier** de périodes, et vérifie que le régime est établi (même amplitude d'oscillation sur les
deux moitiés de la fenêtre), sinon il s'arrête. Le nombre de Strouhal mesuré passe de 0,160 à
Re = 60 à 0,198 à Re = 150 (`results/strouhal.csv`) ; il est plus élevé que pour un cylindre
isolé à cause du confinement par les parois (D / H = 1/7).

### Partie A : POD d'un écoulement instationnaire (Re = 100)

`pod_re100.py` : 200 instantanés, 80 199 points fluides, SVD de la matrice des fluctuations.

| Modes k | Énergie captée | Erreur de reconstruction |
|---|---|---|
| 2 | 83,0 % | 25,3 % |
| 6 | 98,7 % | 6,9 % |
| 10 | 99,88 % | 2,1 % |
| 20 | 99,9996 % | 0,13 % |

Les modes 1 et 2 forment une paire de même énergie (42 % et 41 %) : ce sont les deux phases de
l'allée de von Kármán, et leurs coefficients décrivent un cercle. Les modes 3 et 4 sont l'harmonique
à fréquence double (portrait de phase en 8).

![Modes POD](figures/a2_modes.png)
![Coefficients temporels](figures/a3_coefficients.png)

### Partie B : métamodèle paramétrique Re vers champ

`metamodel.py` :

1. matrice des 10 champs d'entraînement, centrée, puis SVD : les modes POD ;
2. nombre de modes k choisi pour capter 99,9 % de l'énergie : **k = 3** ;
3. coefficients des champs d'entraînement sur ces modes, puis régression coefficient par Re ;
4. prédiction : coefficients au nouveau Re, puis reconstruction du champ ;
5. validation sur les 5 Re de test, comparée à l'erreur de **projection** (la meilleure possible
   avec ces modes), ce qui sépare l'erreur de troncature de l'erreur de régression.

Champ moyen de vorticité, k = 3 :

| Méthode | Validation croisée (entraînement) | Erreur test moyenne | Erreur test max | Prédiction |
|---|---|---|---|---|
| Interpolation linéaire | 0,95 % | 0,51 % | 0,83 % | 1,1 ms |
| Polynôme de degré 3 | 0,92 % | 0,60 % | 0,77 % | 1,2 ms |
| Interpolation RBF | 0,65 % | 0,48 % | 0,77 % | 1,1 ms |
| **Processus gaussien** | **0,61 %** | **0,45 %** | **0,64 %** | 3,1 ms |
| *Projection (limite)* | | *0,45 %* | | |

Champ RMS, k = 3 : processus gaussien 0,56 % en moyenne et 1,1 % au pire, interpolation
linéaire 0,65 % et 1,4 %.

Avec le processus gaussien, l'erreur de test est égale à l'erreur de projection : la régression
n'ajoute presque plus d'erreur, ce qui reste vient de la troncature. Avec plus de modes, l'erreur
descend à 0,33 % (k = 7) puis plafonne : les modes d'ordre élevé sont mal prédits à partir de
10 points seulement.

![Erreur en fonction du nombre de modes](figures/b_mean_erreur_vs_k.png)
![Coefficients POD en fonction de Re](figures/b_rms_coefficients.png)

Le processus gaussien a un modèle par coefficient : chaque coefficient a sa propre longueur de
corrélation. Une première version avec un noyau commun à tous les coefficients se dégradait quand
k augmentait (jusqu'à 9 % d'erreur), car les modes d'ordre élevé imposaient une longueur de
corrélation trop courte aux modes principaux.

## Partie C : quelles simulations lancer ? Précision contre décision

`active_learning.py`, `active.py`. Une simulation coûte cher : laquelle lancer ensuite ? Celles qui
rendent le métamodèle le plus **précis** ne sont pas forcément celles qui améliorent le plus une
**décision** prise à partir de lui.

**Décision étudiée.** Un capteur (ou une structure) est placé dans le sillage, 6 diamètres en aval :
q(Re) est la fluctuation moyenne de vorticité dans une fenêtre D x D. Pour chaque point de
fonctionnement Re, on autorise le fonctionnement si q reste sous un seuil s (franchi à Re ≈ 115,5).
Coûts asymétriques : **autoriser à tort coûte 10, interdire à tort coûte 1**. La décision est la
décision bayésienne : autoriser seulement si 10 P(q > s) < P(q ≤ s).

**Modèle probabiliste.** q est linéaire en le champ, donc en les coefficients POD : avec un processus
gaussien par coefficient, q est gaussien, de moyenne et de variance exactes. Là où l'on a déjà simulé,
q est connu exactement.

**Protocole.** 22 simulations de plus (37 au total, Re = 60 à 150 tous les 2,5), calculées
à l'avance pour connaître la vérité, mais qu'une stratégie ne voit qu'après les avoir choisies.
20 tirages de 3 simulations initiales, puis une simulation ajoutée à la fois jusqu'à 15.
Cinq stratégies :

| Stratégie | Choisit le Re qui… | Orientée |
|---|---|---|
| Hasard | au hasard | |
| Remplissage (maximin) | est le plus loin des simulations faites | précision |
| Incertitude sur le champ | maximise la variance prédite du champ entier | précision |
| Fonction U (Echard et al., 2011) | minimise \|μ − s\| / σ | seuil |
| **Valeur de l'information** | maximise la **baisse attendue du risque bayésien** des 37 décisions | décision |

La valeur de l'information est calculée sans relancer d'apprentissage : à hyperparamètres fixés,
une simulation en x déplace la moyenne de q en x' d'une gaussienne de variance connue
(formule de mise à jour du processus gaussien), et l'on intègre le risque sur ce déplacement
(quadrature de Gauss-Hermite). Deux tests la vérifient : contre un vrai réajustement du processus
gaussien (variance a posteriori identique à 1e-5 près) et contre une estimation Monte-Carlo.

### Résultat 1 : les meilleures simulations pour la précision ne sont pas les meilleures pour la décision

Moyennes sur 20 tirages (`results/active_summary.csv`) :

| Stratégie | Erreur du champ, 10 simulations | Décisions fausses, 6 simulations | 37 décisions justes à partir de |
|---|---|---|---|
| Hasard | 1,0 % | 0,95 | jamais pour certains tirages (0,6 erreur à 15) |
| Remplissage (maximin) | **0,55 %** | 1,00 | jamais pour certains tirages (0,4 à 15) |
| Incertitude sur le champ | **0,57 %** | 1,05 | jamais pour certains tirages (0,75 à 15) |
| Fonction U | 3,1 % | **0** | **4,4 simulations** (pire tirage : 5) |
| Valeur de l'information | 2,2 % | **0** | **5,0 simulations** (pire tirage : 6) |

![Précision du champ contre qualité de la décision](figures/c1_precision_vs_decision.png)

- Les stratégies orientées décision prennent **les 37 décisions justes en 4 à 6 simulations**,
  et le restent ; leur champ est **4 à 6 fois moins précis** (2,2 à 3,1 % contre 0,55 % à 10 simulations).
- Les stratégies orientées précision donnent le meilleur champ, mais ne simulent pas près du seuil :
  même avec 15 simulations, le modèle ne peut pas y trancher et **refuse par prudence** des points
  de fonctionnement acceptables (0,4 à 0,75 refus injustifié en moyenne).
- **Aucune autorisation dangereuse** (coût 10) dans aucun tirage après correction de l'incertitude :
  toutes les erreurs restantes sont des refus prudents (coût 1).

![Où chaque stratégie simule](figures/c2_choix_des_simulations.png)

### Résultat 2 : l'incertitude du processus gaussien était fausse, et c'est corrigé

Sur les Re non simulés, la vraie valeur de q devrait tomber dans l'intervalle à ±2σ dans 95 % des cas.

| Incertitude de q | ±1σ (68 % attendus) | ±2σ (95 % attendus) |
|---|---|---|
| Processus gaussien seul | 14 à 28 % | **28 à 48 %** |
| + erreur de troncature POD | 67 à 88 % | **82 à 96 %** |

Diagnostic : à partir d'environ 8 simulations, l'erreur sur q (≈ 5,7e-6) vient presque entièrement
de la **troncature POD** (3 modes), que le processus gaussien ignore ; son propre écart-type tombe
vers 1e-6. Correction : variance de troncature estimée **sans nouvelle simulation**, en projetant
chaque champ simulé sur la base POD des autres (leave-one-out), puis ajoutée à celle du processus
gaussien. Une simulation supplémentaire ne réduit que la seconde.

Limites honnêtes : avec 3 à 5 simulations, l'incertitude reste trop optimiste (75 à 85 % à ±2σ),
car les hyperparamètres sont mal estimés ; les stratégies orientées décision, qui simulent autour
du seuil, sont moins bien calibrées loin de lui (82 et 84 % à ±2σ), ce qui ne gêne pas la décision
mais interdit de réutiliser leur métamodèle pour autre chose.

### Résultat 3 : une règle pour décider si une simulation vaut son coût

Règle : lancer une simulation seulement si sa valeur de l'information dépasse son coût (ici 0,1 dans
l'unité des pertes, `results/active_stopping.csv`). Avec la stratégie valeur de l'information,
la règle **s'arrête après 5,2 simulations en moyenne** ; 17 tirages sur 20 ont alors les 37 décisions
justes, les 3 autres un seul refus prudent. Avec les stratégies orientées précision, elle s'arrête
plus tard (9 à 11 simulations) et avec plus d'erreurs (10 à 15 tirages sur 20), car leurs
simulations apportent peu à la décision.

## Partie D : simulation fine ou grossière ? Multi-fidélité

`multifidelity_learning.py`, `multifidelity.py`. Les 37 Re sont aussi simulés sur un maillage
**2 fois plus grossier** (D = 12, même durée physique) : **coût 0,096** d'une simulation fine
(8,0 s contre 83 s, mesurés seuls sur 4 cœurs). La basse fidélité est biaisée : Strouhal plus bas,
q surestimée de 3,5 % (capteur A) à 11,5 % (capteur B).

**Modèle.** Co-krigeage autorégressif de Kennedy et O'Hagan (2000) :
q_fine(Re) = ρ q_grossière(Re) + δ(Re), deux processus gaussiens indépendants (plus un terme
constant dans δ pour le décalage entre fidélités). Toutes les observations forment un seul
processus gaussien, donc la valeur de l'information d'une simulation **fine ou grossière** pas encore
lancée se calcule par la même formule qu'en partie C. Ici q est modélisée directement, sans POD.

**Acquisition.** À chaque étape : le Re **et la fidélité** qui maximisent la **valeur de
l'information par unité de coût**. Référence : la même stratégie avec des simulations fines seules.
20 tirages de 3 simulations fines initiales (identiques pour les deux méthodes), jusqu'à un coût de 8.

**Deux capteurs**, à 6 D en aval : A sur l'axe (celui de la partie C, q presque linéaire en Re),
B à 1,5 D de l'axe dans la couche cisaillée (q passe par un maximum vers Re = 92 : le seuil est
franchi deux fois, la zone interdite est un intervalle).

Coût réel des 37 décisions (C_FA = 10, C_FF = 1), moyenne sur 20 tirages (`results/mf_curves_*.csv`) :

| Budget (en simulations fines) | A : fine seule | A : multi-fidélité | B : fine seule | B : multi-fidélité |
|---|---|---|---|---|
| 4 | 1,40 | **0,05** | 18,6 | **3,2** |
| 5 | 0,65 | **0** (20/20 tirages justes) | 7,0 | **2,3** |
| 6 | 0,05 | **0** | 1,9 | **0,95** |
| 8 | 0 | 0 | 0,9 | **0,2** |
| *37 grossières seules (coût 3,5)* | *2* | | *17* | |

![Capteur B : coût des décisions selon le budget](figures/d1_decision_capteur_b.png)
![Capteur B : où et à quelle fidélité](figures/d2_choix_fidelite_capteur_b.png)

- **La basse fidélité seule décide mal** (17 erreurs sur 37 pour le capteur B, à cause du biais),
  mais **combinée à quelques simulations fines elle divise le coût des décisions par 2 à 6** à budget
  égal sur le capteur B, et l'annule dès un budget de 5 sur le capteur A. La stratégie apprend la **forme** de q avec des simulations grossières bon marché et place les
  simulations **fines près des franchissements du seuil** (figure ci-dessus).
- **Autorisations dangereuses** (coût 10), capteur B, budget 4 : 1,30 par tirage en fine seule
  contre 0,05 en multi-fidélité ; aucune au-delà d'un budget de 6 en multi-fidélité.
- ρ estimé : 0,961 ± 0,006 (A), 1,10 ± 0,05 (B), sur les écarts à la moyenne.
- Les simulations restent nécessaires : à budget 6, la multi-fidélité laisse encore 0,95 refus
  injustifié en moyenne sur B (13 tirages sur 20 avec au moins une erreur).

**Limite principale : incertitude trop optimiste.** Avec 3 à 8 simulations fines, les processus
gaussiens scalaires ajustés par maximum de vraisemblance ne couvrent la vérité à ±2σ que dans 35 à
60 % des cas (`results/mf_calibration_*.csv`). La règle d'arrêt « valeur de l'information > coût »
s'arrête donc trop tôt : sur B, la multi-fidélité s'arrête après un coût de 3,9 avec encore 2,3
décisions fausses en moyenne (17 tirages sur 20). En partie C, l'incertitude a pu être corrigée
(troncature POD) ; ici, la piste est de ne plus fixer les hyperparamètres à leur maximum de
vraisemblance (loi a priori, marginalisation ou loi de Student). Un problème a été corrigé en
route : un décalage constant entre fidélités, mal modélisé, faisait trouver ρ = 1,2 au lieu de 2 sur
un cas test ; terme constant et départs d'optimisation informés l'ont réglé (`test_mf.py`).

### Partie E : thermique 3D réduite et problème inverse

**Question.** Une protection isolante reçoit un flux inconnu q(x, y, t). On ne mesure que la température côté froid, avec
12 thermocouples (bruit 0,5 K). Quel était le flux, et avec quelle incertitude ?

**Modèle complet** (`thermique.py`). Plaque de 10 x 10 cm : 4 mm de protection, 4 mm de métal, un raidisseur, échange
avec l'air. Éléments finis P1 sur tétraèdres (23 083 noeuds), BDF2 en temps, 120 pas. Vérifications : mur à deux couches
exact à 1e-10 près, ordre 2 sur un mode 3D, bilan d'énergie.

**Modèle réduit.** Projection de Galerkin sur des modes POD, appris avec 9 couples (kp, h) : conductivité de la protection
et coefficient d'échange. Les matrices sont affines en kp et h : aucun retour au maillage n'est nécessaire.

| Modes | Écart aux capteurs, 3 points de validation | Hors domaine (kp = 0,6, h = 120) |
|---|---|---|
| 10 | 32 K | 33 K |
| 50 | 1,8 K | 2,7 K |
| 100 | 0,43 K | 2,3 K |
| 200 | **0,04 K** | 0,19 K |

Pour les 50 réponses utiles à l'inversion, sur un coeur : 72 à 106 s pour le modèle complet, 0,08 s avec 200 modes.

**Inversion** (`inverse.py`). Pour (kp, h) fixés, le flux a une loi a posteriori gaussienne exacte ; (kp, h) est intégré
sur une grille. Les mesures virtuelles viennent d'un maillage plus fin (74 542 noeuds), d'un pas de temps plus court et
d'une tache chaude gaussienne que l'espace cherché ne contient pas.

**L'ambiguïté trouvée au réglage.** Avec kp inconnu, l'erreur sur kp atteignait 34 %, alors que le flux était juste dès
que kp et h étaient donnés : une protection moins conductrice et un chauffage plus précoce donnent presque les mêmes
températures. D'où deux étapes : un essai à flux connu identifie kp, puis on cherche le flux, h restant inconnu.

Résultats sur 40 essais virtuels, méthode figée avant (commit `4a3358f`), réglage sur 6 autres essais :

| Méthode | Modes | Erreur sur le flux | Flux réel dans l'intervalle à 90 % | Erreur sur kp |
|---|---|---|---|---|
| kp et h supposés au milieu | 200 | 10,7 % | 65 % | 16,4 % |
| kp et h libres, sans caractérisation | 200 | 15,0 % | 68 % | 18,7 % |
| caractérisation puis flux | 10 | 64,8 % | **8 %** | 82,7 % |
| idem, erreur du modèle réduit prise en compte | 10 | 24,8 % | 97 % | 2,6 % |
| caractérisation puis flux | 50 | 9,2 % | 85 % | 3,4 % |
| idem, erreur du modèle réduit prise en compte | 50 | **8,2 %** | 95 % | 0,5 % |
| caractérisation puis flux | 200 | **8,1 %** | 94 % | 0,3 % |

![Erreur du modèle réduit et fiabilité des intervalles](figures/e1_modes.png)

L'erreur du petit modèle réduit est estimée contre le plus grand, sans calcul complet de plus, puis ajoutée au bruit.
50 modes suffisent alors ; sans elle, le résultat est faux et se dit précis.

![Flux réel et flux retrouvé, essai d'erreur médiane](figures/e2_flux_retrouve.png)

**Limites de la partie E**

- Tout est simulé : pas de mesure réelle, propriétés de matériaux supposées.
- La couverture est une moyenne. Quatre essais sur 40 sont sous 80 %, le pire à 60 %.
- L'intervalle sur kp est trop étroit : à 200 modes il contient la vraie valeur 55 fois sur 100, pas 90. L'écart de
  maillage (jusqu'à 0,8 K) n'est pas compté dans l'incertitude.
- Les dernières secondes sont mal connues : la chaleur n'a pas encore traversé la protection.
- Problème linéaire. Des propriétés dépendant de la température, le rayonnement ou l'ablation demanderaient une
  hyper-réduction.

## Limites et suites

- Un seul paramètre (Re). Le cas réel compte plusieurs paramètres physiques et géométriques :
  la même démarche s'applique (régression multivariée), mais demande un plan d'expériences
  (hypercube latin) et plus de simulations.
- Les champs moyen et RMS sont stationnaires. Prédire l'écoulement instationnaire lui-même
  demanderait de modéliser aussi la phase des oscillations.
- Parties C et D : un seul paramètre, deux fidélités, une valeur de l'information myope (une
  simulation à l'avance). Suites : plusieurs paramètres, incertitude des hyperparamètres (partie D),
  acquisition non myope, et apprentissage orienté décision du modèle lui-même (decision-focused learning).
- Comparaison possible avec des outils dédiés (pSeven, Ansys) ou un réseau de neurones.

## Reproduire

```bash
pip install -r requirements.txt
python -m unittest -v                 # 29 tests, sur des cas à réponse connue

# Données : 37 simulations LBM (15 pour les parties A et B, 22 de plus pour la partie C),
# environ 2 min par simulation sur 4 cœurs
LBM_BIN=/chemin/vers/lbm_v1 ./scripts/run_sweep.sh > data/sweep.log
python prepare_data.py                # champs moyens et RMS, contrôle de saturation
python pod_re100.py                   # partie A
python metamodel.py                   # partie B
python active_learning.py             # partie C, environ 15 min sur 8 cœurs
./scripts/run_sweep_lf.sh > data/sweep_lf.log   # 37 simulations grossières, environ 5 min
python prepare_data.py                # ajoute data/fields_lf.npz
python multifidelity_learning.py      # partie D, environ 4 min sur 8 cœurs

# Partie E, indépendante des simulations LBM : environ 1 h sur 3 cœurs
export OMP_NUM_THREADS=1
for etape in complet mesures reduit inverse "inverse --final"; do python thermique_inverse.py $etape; done
python figures_thermique.py
```

| Fichier | Rôle |
|---|---|
| `pod.py` | POD par SVD, régressions (linéaire, polynôme, RBF, processus gaussien), métamodèle |
| `test_pod.py` | Orthonormalité, onde progressive (2 modes), erreur de projection = énergie écartée, prédictions |
| `prepare_data.py` | Champs moyens et RMS, nombre de Strouhal, contrôle de saturation |
| `pod_re100.py`, `metamodel.py` | Parties A et B : tableaux dans `results/`, figures dans `figures/` |
| `active.py` | Partie C : grandeur de décision, risque bayésien, variance de troncature, valeur de l'information, 5 stratégies |
| `test_active.py` | Mise à jour a posteriori contre réajustement, valeur de l'information contre Monte-Carlo, troncature |
| `active_learning.py` | Partie C : expérience, `results/active_*.csv`, figures `c*` |
| `multifidelity.py` | Partie D : co-krigeage de Kennedy-O'Hagan, valeur de l'information par fidélité |
| `test_mf.py` | ρ retrouvé, interpolation des points fins, mise à jour a posteriori contre réajustement (deux fidélités) |
| `multifidelity_learning.py`, `scripts/run_sweep_lf.sh` | Partie D : simulations grossières, expérience, `results/mf_*.csv`, figures `d*` |
| `thermique.py`, `test_thermique.py` | Partie E : éléments finis 3D, BDF2, modèle réduit POD-Galerkin ; solutions exactes et bilans |
| `inverse.py`, `test_inverse.py` | Partie E : flux et paramètres à partir des capteurs, avec incertitude ; formules directes |
| `thermique_inverse.py`, `figures_thermique.py` | Partie E : expérience, `results/thermique_*.csv`, figures `e*` |
