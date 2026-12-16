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
python -m unittest -v                 # 18 tests (pod.py, active.py, multifidelity.py) sur des cas synthétiques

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
