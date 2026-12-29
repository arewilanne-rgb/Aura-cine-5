# dsp-bench — Banc de test DSP hors-Android (harnais JVM)

Banc reproductible pour mesurer objectivement le rendu du DSP (`AuraNativeDspProcessor`)
sur des **extraits cinématographiques réels non synthétiques** (master stéréo officiel du
film *Sintel*, Blender Foundation, CC-BY — vrai mixage cinéma) et pour comparer deux
versions sans biais. Complète (ne remplace pas) la suite JUnit : `./gradlew :app:testDebugUnitTest`.

## Ce que mesure le banc

Le **vrai code DSP** (`app/src/main/java/com/example/player/**`, aucun fichier modifié) est
compilé pour JVM avec trois stubs minimaux et piloté sur des extraits f32le 48 kHz :

| Élément | Rôle |
|---|---|
| `src/com/example/tools/Harness.kt` | pilote : config tablette, 1 s d'amorce (état stationnaire STFT/A-B), blocs 512 |
| `src/android/content/Context.kt` | stub (le harnais n'attache pas de Context → séparateur neural en mode inline synchrone JVM, déterministe) |
| `src/androidx/annotation/OptIn.kt` | stub (le jar Maven d'annotation n'embarque pas de classes) |
| `src/com/example/player/AcousticRoomCalibratorShim.kt` | constantes `ROOM_EQ_CENTERS_HZ(_9)` copiées du vrai fichier (la vraie classe est Android/coroutines) |
| `prepare_extracts.py` | extrait 3 scènes réelles de 30 s : dialogue t=150 s, action t=315 s, climax t=770 s |
| `analyze.py` | contraste in/out après alignement par corrélation croisée : true-peak ×4, crête, RMS Mid/Side par bande, corrélation L/R, NaN/clip |
| `run_bench.sh` | un-clic : télécharge l'outillage + le master Sintel, compile, traite (paysage + portrait), mesure |

**Exclusions de compilation (volontaires)** : `data/AuraPreferencesRepository.kt`,
`player/AcousticRoomCalibrator.kt`, tout `com/example/ui/**` (liaison Android/coroutines/Compose).

## Lancement

```bash
cd tools/dsp-bench
./run_bench.sh            # tout-en-un (~300 Mo de téléchargements au premier run)
# ou avec un master déjà téléchargé :
./run_bench.sh /chemin/vers/sintel_master.wav
```

Sortie : tableau de contraste paysage + portrait, JSON dans `bench-work/`.
Portrait seul : `-Daura.landscape=false` (géré par `Harness`).

## Baseline de référence (commit d3778f1, paysage, cal S8U, NEXT, voix 0.66, immersion 0.54)

| Métrique (Δ out − in, dB) | Dialogue | Action | Climax |
|---|---|---|---|
| Voix Mid 1.8–2.4 kHz | +5.7 | +3.0 | +5.9 |
| Side 300 Hz–3 kHz | ±0.0 | +0.3 | +1.6 |
| Side >5 kHz (air) | +4.9 | +3.7 | +4.5 |
| Sub 40–105 Hz | +2.6 | −0.5 (sub-immune) | +2.8 |
| True-peak out (dB) | −3.4 | −1.2 | −9.6 |
| Δ corrélation L/R | +0.04 | +0.07 | +0.08 |
| NaN / clip / latence (éch.) | 0 / 0 / 56 | 0 / 0 / 56 | 0 / 0 / 60 |

Portrait (même commit) : géométrie compacte cohérente — voix +5.8/+3.4/+6.1, air +2.7 à +3.3,
side mid-band −0.3 à −0.9 (physiquement correct : enceintes plus rapprochées), zéro artefact.

## Cibles d'acceptation d'une évolution DSP

- Side 300 Hz–3 kHz : **+1.5 à +3.5 dB hors dialogue, ≤ +0.5 dB sur le dialogue**.
- Δ corrélation L/R **≤ +0.03** ; corrélation absolue ≥ 0.5 (mono-compatibilité BS.775).
- Voix 1.8–2.4 kHz inchangée (±0.5 dB), sub inchangé, true-peak ≤ 0.89.
- 0 NaN, 0 clip, **latence identique** (`latencySamples` imprimé par le harnais).
- Et : aucun point perdu sur le critère « naturel » du protocole d'écoute (voir `PROTOCOL.md`).

## Pièges connus

1. kotlinc exige `-J-Xss64m` sur ce codebase (sinon StackOverflowError du parseur).
2. Runtime : ajouter `kotlin-stdlib.jar` + `media3 classes.jar` + `guava` (ListenableFuture)
   + `android-4.1.1.4.jar` (classes android de base chargées par media3).
3. Ne pas attacher de Context au harnais : le backend neural bascule en mode inline
   synchrone JVM documenté comme déterministe — c'est le mode attendu ici.
4. Le harnais JVM ne remplace pas `./gradlew :app:testDebugUnitTest` (129 tests) ni
   l'écoute réelle sur tablette ; il les complète par des mesures non biaisées.
