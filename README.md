# Fusion images + vibrations pour cartographier les défauts de la chaussée

Un véhicule de relevé enregistre deux sources de données :
- **un boîtier embarqué** : accéléromètre vertical à 100 Hz et GPS à 1 Hz ;
- **une caméra** : un modèle de détection d'images (type YOLO) y repère et classe des défauts.

Chaque source voit des choses que l'autre rate :
- La caméra voit les fissures, mais ne mesure pas la profondeur d'un nid-de-poule. Elle ne voit presque pas les affaissements et se dégrade sous la pluie ou à contre-jour.
- Les vibrations mesurent la violence d'un choc, mais seulement pour les défauts *franchis* par les roues. Et une fissure fine se perd dans la rugosité de la route.

Ce projet **relie** les défauts vus par les deux sources sur la carte, puis **les fusionne** pour mieux détecter, classer et évaluer la gravité des défauts.

![Signatures vibratoires](docs/signatures.png)

## Résultats

Le jeu complet compte 30 km de route et 650 défauts de 6 types (nid-de-poule, fissure, affaissement, plaque d'égout, ralentisseur, joint), sur 3 niveaux de gravité. L'apprentissage se fait sur les 60 premiers % du trajet, le test sur les 40 % suivants.

| Approche | F1 macro (type) | Défauts trouvés et bien classés | Précision des alertes |
|---|---|---|---|
| Image seule | 0,64 | 49 % | 86 % |
| Vibrations seules | 0,60 | 51 % | 97 % |
| **Fusion (LightGBM)** | **0,79** | **70 %** | **96 %** |

**Gravité** des nids-de-poule, fissures et affaissements vus par les deux sources : elle est juste dans **74 %** des cas avec l'image seule, et dans **97 %** des cas avec la fusion. La caméra estime mal la profondeur, alors que l'amplitude du choc rapportée à la vitesse la mesure directement.

**Classification des vibrations** (mêmes événements, même découpage) :

| Modèle | F1 macro | Exactitude |
|---|---|---|
| Descripteurs (énergie par bande, pic/vitesse, écart entre les deux impacts…) + LightGBM | 0,82 | 86 % |
| CNN 1D (PyTorch) sur le signal brut | 0,69 | 75 % |

Avec environ 250 événements d'apprentissage, des descripteurs physiques battent le réseau de neurones. Le CNN deviendrait intéressant avec beaucoup plus de relevés, ou avec de l'augmentation de données (vitesses et bruits variés).

![Carte](docs/carte.png)

**Par type de défaut**, part des défauts de la zone de test trouvés et bien classés :

| Type | Défauts | Image seule | Vibrations seules | Fusion |
|---|---|---|---|---|
| Nid-de-poule | 75 | 56 % | 64 % | 80 % |
| Fissure | 69 | 42 % | 32 % | 58 % |
| Affaissement | 21 | 29 % | 95 % | 100 % |
| Plaque d'égout | 44 | 59 % | 41 % | 68 % |
| Ralentisseur | 19 | 84 % | 100 % | 100 % |
| Joint | 30 | 27 % | 17 % | 37 % |

La fusion gagne surtout là où les deux sources se complètent (nids-de-poule, fissures). Les joints restent difficiles pour toutes les méthodes.

**Choix du seuil d'appariement** (`fusion.gate_sensitivity`), sur tout le trajet :

| Seuil | Paires | Paires justes | Défauts vus des deux côtés et bien reliés |
|---|---|---|---|
| 2 m | 91 | 97 % | 37 % |
| 5 m | 207 | 93 % | 80 % |
| **10 m (retenu)** | 261 | 91 % | 98 % |
| 20 m | 297 | 80 % | 99 % |
| 40 m | 358 | 65 % | 97 % |

En dessous de 10 m, l'erreur du GPS sépare un même défaut en deux candidats. Au-dessus, on relie des défauts voisins sans en retrouver davantage.

## Fonctionnement

1. **Recalage cartographique (map-matching)** : chaque fix GPS bruité (±4 m) est projeté sur la route (KD-tree), puis lissé. On obtient l'abscisse curviligne *s* du véhicule à chaque instant. Les détections image sont recalées de la même façon, en cherchant autour de la position attendue, car une route peut repasser près d'elle-même.
2. **Événements vibratoires** : seuils adaptatifs (médiane + k·MAD) sur deux enveloppes d'énergie. La haute fréquence capte les chocs (nids-de-poule, fissures, joints), la basse fréquence les mouvements de caisse (ralentisseurs, affaissements).
3. **Descripteurs** : pic, RMS, facteur de crête, kurtosis, répartition de l'énergie par bande (méthode de Welch), pic rapporté à la vitesse. On utilise aussi la cohérence entre l'écart des deux impacts (essieu avant, puis arrière) et le délai attendu, égal à l'empattement divisé par la vitesse.
4. **Objets image** : les détections d'un même défaut vu sur plusieurs images sont regroupées, avec un vote de classe pondéré par la confiance.
5. **Appariement** : affectation optimale image ↔ vibration (algorithme hongrois) sur l'écart d'abscisse, avec un seuil de 10 m. Les objets non appariés restent des candidats : défaut hors trajectoire des roues, ou défaut invisible à la caméra.
6. **Fusion** : un LightGBM reçoit, pour chaque candidat, les probabilités de classe de l'image et des vibrations, ainsi que des indicateurs de présence de chaque source. Les probabilités vibratoires sont calculées hors échantillon (validation croisée), pour éviter toute fuite. Un second modèle estime la gravité.

## Données

Les données sont **simulées**, car je n'ai pas accès à de vrais relevés. La simulation reproduit les phénomènes qui rendent le problème difficile :
- deux impacts par défaut, séparés de l'empattement ;
- une amplitude qui dépend de la vitesse ;
- un ralentissement avant les ralentisseurs ;
- des tronçons très rugueux, qui génèrent des fausses alarmes ;
- des défauts hors de la trajectoire des roues (aucune vibration) ;
- une caméra qui manque des défauts, en confond, se dégrade sous la pluie, et produit des faux positifs (ombres, rapiéçages).

Les chiffres valident donc la *méthode*, pas des performances réelles. Sur de vraies données, l'étape la plus délicate sera le recalage temporel entre la caméra (smartphone) et le boîtier.

## Lancer le projet

```bash
python -m venv .venv
.venv\Scripts\activate            # Linux/macOS : source .venv/bin/activate
pip install -e ".[dev]"
pip install torch --index-url https://download.pytorch.org/whl/cpu

python -m fusion                  # résultats + outputs/carte_defauts.html + outputs/defauts_predits_test.csv + outputs/defauts.geojson (QGIS)
pytest
```

## Architecture

```
src/fusion/
  simulate.py   Route, défauts, accéléromètre 100 Hz, GPS 1 Hz, détections image
  geo.py        Map-matching (KD-tree), position du véhicule dans le temps, contrôles GPS (coupures, sauts, arrêts) et retrait des vibrations mesurées à l'arrêt
  vibration.py  Détection d'événements, descripteurs, CNN 1D (PyTorch)
  fusion.py     Objets image, appariement hongrois, modèle de fusion, évaluation
  study.py      Étude complète et comparaison des classifieurs vibratoires
  outputs.py    Carte Folium, export GeoJSON, figures, regroupement des détections répétées d'un même défaut, comparaison à un relevé terrain (précision, rappel, erreur de position par type), suivi entre deux relevés (défauts nouveaux, disparus, aggravés), rappel par tranche de vitesse du véhicule, biais de position signé (défauts placés trop loin ou trop tôt) et retard capteur–GPS estimé
tests/          Map-matching, détection, appariement, gain de la fusion
```

## Ce que j'ai appris

- **Traitement du signal** : filtres de Butterworth (passe-haut, passe-bande, en avant-arrière avec `sosfiltfilt`), enveloppe d'énergie, densité spectrale de Welch, seuils robustes (MAD).
- **Physique du capteur** : un défaut ponctuel produit deux impacts séparés de l'empattement divisé par la vitesse. C'est une signature très discriminante, gratuite à calculer.
- **Géomatique** : projection GPS → route, abscisse curviligne, KD-tree, et pourquoi lisser la position.
- **Fusion de capteurs** : appariement par affectation optimale, fusion au niveau des décisions (probabilités de chaque source) plutôt qu'au niveau du signal brut, et gestion explicite d'une source absente.
- **PyTorch** : un CNN 1D de bout en bout (convolutions, BatchNorm, pooling global, perte pondérée pour les classes rares), et pourquoi il perd face aux descripteurs avec peu de données.
- **Évaluation sans fuite** : découpage spatial du trajet, et prédictions hors échantillon pour les entrées d'un modèle empilé.

## Pistes d'amélioration

- Remplacer les détections simulées par un vrai détecteur (YOLO entraîné sur un jeu public de défauts routiers, comme RDD2022).
- Fusionner plusieurs passages sur la même route pour suivre l'évolution d'un défaut dans le temps.
- Augmentation de données sur les vibrations (vitesses, véhicules, bruits) pour rendre le CNN compétitif.
- Estimer l'erreur de synchronisation caméra/boîtier en même temps que l'appariement.
