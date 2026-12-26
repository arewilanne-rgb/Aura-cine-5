# NOTE DE VERSION — Aura-cine-5 (main `7a1a2db`)

Test sur mixte cinématographique réel : 18 fenêtres de 12 s réparties sur les 6
enregistrements utilisateur (`Personnalis__1..6`), profil défaut **Next + Héritage HP**
(moteur WebView, 48 kHz, A/B actif, Dolby 2.0), moteur neuronal ON vs OFF.
Outil : `scripts/banc-scenes.mjs` — mesure brute dans `docs/scenes-baseline.json`.

## Verdict : **8/10**

Le défaut central de la génération précédente (coupe systématique du centre,
« mix étrange, voix trop basses ») est **résorbé** sur contenu réel. Le relief
spatial voulu est conservé. Deux suites CI rouges nouvelles (variante +Emo) et le
détecteur de dialogue acoustique toujours inactif empêchent le 9-10.

## Mesures réelles (moyenne 18 fenêtres, delta neuronal ON−OFF)

| Bande | dMid (centre) | dSide (latéral) |
|---|---|---|
| sub 40-120 | −0,16 dB | −0,17 dB |
| mud 120-320 | −0,19 dB | −0,18 dB |
| lmid 320-900 (corps voix) | **−0,10 dB** | +0,10 dB |
| pres 900-2800 (intelligence voix) | **−0,11 dB** | +0,45 dB |
| edge 2800-5200 | −0,16 dB | **+0,57 dB** |
| air 5200-12000 | −0,19 dB | **+0,61 dB** |

Références : baseline cine-4 avant correction = dMid lmid **−0,99 dB** (108/108
négatif) ; cine-4 corrigée (PR #4/#5) = −0,60 dB. Aura-cine-5 atteint −0,10 dB :
le centre n'est plus entamé, et la latéralisation visée (pres/edge/air ≥ +0,4)
est au niveau voulu.

**Équité A/B** : descente moyenne −0,75 dB [−1,11 ; −0,50] contre −1,88 dB
[−3,17 ; −0,28] sur cine-4 — l'égalisation d'écoute tire beaucoup moins sur le
niveau. Crête : crestDrop moyen ≈ 0 dB, aucun soft-clipping.

## Suites de vérification (état au moment du test)

| Suite | Résultat |
|---|---|
| bench-neural-4stem (standard **et** heritage) | 26/26 |
| bench-7points | OK |
| dsp-impact-report | 16/16, isolation v66/current 0.00e+0 |
| check-dsp-parity | 81 constantes OK |
| test-heritage / check-immersion / test-web-dsp | OK |
| bench-voice-audit | bit-identité 0.00e+0 |
| bench-stream-adapt | **2 échecs** (voir P2) |
| check-long-term-stability | **1 échec nouveau** (voir P3) ; l'ancien cas « AuraNext None » est corrigé (span 0,87 dB) |

## Points d'amélioration (par priorité)

- **P1 — Détecteur de dialogue acoustique mort sur contenu réel.** `dlgPct`
  moyen 0,1 %, `maxDlg` ≤ 0,355 sur les 18 fenêtres : toutes les chaînes vocales
  conditionnées par la détection restent éteintes sur de vrais films alors que
  `stemVoice` culmine à 0,83. Recalibrer les seuils L1/L2 sur les distributions
  réelles (garde anti-faux-positif musique pure à conserver). Gain attendu :
  démasquage vocal et protections dialogue effectifs en écoute.
- **P2 — stream-adapt test 9 (`RealWav3HighDynCrest`, variantes +Emo).**
  crestDrop 3,42 dB (Héritage) / 3,24 dB (Sur-Mesure) > seuil 3,0. La variante
  émotionnelle compresse trop la haute dynamique. Chercher du côté du couplage
  Emo ↔ limiteur anticipé / `attScaleTdB`.
- **P3 — LTS « AuraNext Emo » : span A/B 3,28 dB > 2.** Même famille que P2 :
  la dérive de loudness long-terme vient de la variante émotionnelle. Le cas
  historique « AuraNext None » est réglé (0,87 dB) — ne pas régresser.
- **P4 — Résidu dMid lmid ≤ 0 sur 13/18 fenêtres (min −0,30).** Marginal mais
  c'est le même chemin (`herSideSep` .24/.14 + `herSideBleed`) qui a causé le
  problème cine-4 : toute retouche future de ces coefficients doit repasser par
  le banc avant/après.
- **P5 — Mono-isation du grave neuronal :** dSide sub/mud ≈ −0,17 dB. Voulu si
  c'est le bass management (stabilité grave tablette), à confirmer perceptuellement.
- **P6 — `maxStepDb` 24 dB observé sur une fenêtre réelle.** Transitoire isolé
  (attaque d'impact) probable, mais à localiser avant de l'écarter.
- **P7 — Reproductibilité du banc maître.** `bench-12epreuves-cinema.mjs` exige
  un corpus studio (EARS/ESC-50/MUSDB18) hors git : ajouter un script de
  téléchargement documenté (ou LFS) pour l'exécuter en CI.
- **P8 — `docs/scenes-baseline.json` mis à jour** dans ce PR : l'ancien fichier
  datait de cine-4 pré-correction (dMid lmid −0,99) et ne reflétait plus le moteur.

## Rappel de méthode

Une modification = une mesure avant/après sur le corpus réel + batterie
complète. Ne jamais empiler deux changements sans mesure. Aucune garantie
perceptive n'est promise ; garantie tenue ici : non-régression détectable.
