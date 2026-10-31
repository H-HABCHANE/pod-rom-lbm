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

## Limites et suites

- Un seul paramètre (Re). Le cas réel compte plusieurs paramètres physiques et géométriques :
  la même démarche s'applique (régression multivariée), mais demande un plan d'expériences
  (hypercube latin) et plus de simulations.
- Les champs moyen et RMS sont stationnaires. Prédire l'écoulement instationnaire lui-même
  demanderait de modéliser aussi la phase des oscillations.
- L'incertitude donnée par le processus gaussien pourrait guider le choix des prochaines
  simulations à lancer (échantillonnage adaptatif).
- Comparaison possible avec des outils dédiés (pSeven, Ansys) ou un réseau de neurones.

## Reproduire

```bash
pip install -r requirements.txt
python -m unittest -v                 # 6 tests de pod.py sur des champs synthétiques

# Données : 15 simulations LBM, environ 20 min sur 4 cœurs
LBM_BIN=/chemin/vers/lbm_v1 ./scripts/run_sweep.sh > data/sweep.log
python prepare_data.py                # champs moyens et RMS, contrôle de saturation
python pod_re100.py                   # partie A
python metamodel.py                   # partie B
```

| Fichier | Rôle |
|---|---|
| `pod.py` | POD par SVD, régressions (linéaire, polynôme, RBF, processus gaussien), métamodèle |
| `test_pod.py` | Orthonormalité, onde progressive (2 modes), erreur de projection = énergie écartée, prédictions |
| `prepare_data.py` | Champs moyens et RMS, nombre de Strouhal, contrôle de saturation |
| `pod_re100.py`, `metamodel.py` | Parties A et B : tableaux dans `results/`, figures dans `figures/` |
