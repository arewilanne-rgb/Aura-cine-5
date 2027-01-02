# Protocole de comparaison A/B — rendu sur haut-parleurs de tablette

Deux volets complémentaires : **l'écoute A/B** (le jugement final, humain) et les
**mesures objectives** (`./run_bench.sh`, non biaisé, rejouable par une autre IA).
Règle d'or : les mesures décident si on continue, l'écoute décide si on garde.

## Volet A — Écoute A/B (S8 Ultra)

### Conditions
- Tablette S8 Ultra, **paysage**, ~55 cm, pas de casque, pièce calme.
- **Volume gelé** pendant toute la comparaison (biais n°1).
- Config identique A et B : `calMode=NEXT`, cal S8 Ultra ON, voix 0.66, immersion 0.54,
  look NONE, abMatch ON, loud ON, heightSound ON.

### Extraits (Sintel, réel, licence CC-BY)
| Extrait | Timecode | Ce qu'il teste |
|---|---|---|
| Dialogue | 2:30 → 3:00 | projection voix, ancrage central, naturel |
| Action | 5:15 → 5:45 | dialogues dans la mixture, crêtes, sub |
| Climax | 12:50 → 13:20 | largeur hors-enceintes, air, fort niveau |

### Méthode anti-biais
- En aveugle si possible (rôle A/B tiré au sort, révélé à la fin).
- Mêmes extraits, même ordre, 3 passages complets par version.
- Basculer A↔B le plus vite possible sur le même extrait (mémoire auditive < 2 s).

### Grille /20 (par extrait, puis moyenne)
| Critère | Points |
|---|---|
| Largeur / hors-enceintes | 5 |
| Ancrage voix (jamais floue ni dédoublée) | 4 |
| Lisibilité dialogue dans l'action | 4 |
| Naturel / transparence (phasage, comb, fatigue) | 4 |
| Profondeur / immersion | 3 |

Décision : si B perd sur « naturel », B est rejeté même s'il gagne en largeur.
Objectif d'une amélioration réussie : **+1 à +2 pts (largeur, profondeur), 0 perte
(ancrage, naturel)**.

### Artefacts à chasser (écoute ciblée)
- Voix qui « jungle » ou se dédouble → ITD XTC trop fort.
- Image qui pompe en début/fin de phrases → gating mal lissé.
- Timbre du dialogue mono qui change quand la musique rentre → coloration mono.
- Creux/sifflement tonal en tournant la tête → XTC trop étroitement régularisé.

## Volet B — Mesures objectives

```bash
cd tools/dsp-bench && ./run_bench.sh
```

Comparer le JSON produit au tableau baseline du `README.md` et vérifier les cibles
d'acceptation. Toujours relancer le bench sur les deux commits comparés (jamais
comparer un JSON neuf à une baseline d'une autre machine).

### Interprétation rapide
- `side_300_3k` out−in : le levier n°1 de largeur perçue (baseline ≈ 0 dB = marge de progression).
- `corr_out − corr_in` : la hausse de corrélation trahit un recentrage ; ≤ +0.03 visé.
- `low_40_105` sur la scène action : doit rester ≤ +0.5 dB (protection sub-immune).
- `lag_samples` : doit être stable (56/60) — tout saut = latence non déclarée.
