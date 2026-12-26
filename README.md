# Josianne Studio

Un seul endpoint Runpod de type QUEUE, sur Linux x86-64. Le code cible un A100 ou H100 de 80 Go. Le client parle au worker via la file Runpod. Les fichiers d’un personnage et les rendus sont enregistrés dans `studio_data` sur le PC.

## Ouvrir le studio

1. Sous Windows, ouvrez [start_studio.bat](start_studio.bat). Sur Mac ou Linux, lancez [start_studio.sh](start_studio.sh). Le lanceur installe au besoin Python 3.12, crée un environnement isolé et prépare [MiniLM multilingue](https://huggingface.co/Xenova/paraphrase-multilingual-MiniLM-L12-v2) dans `studio_data/runtime`. Les deux fichiers du modèle CPU sont vérifiés en SHA-256. Cette première installation requiert Internet et aucun GPU Runpod.
2. Le navigateur ouvre [le tableau de bord local](http://127.0.0.1:8765). La bibliothèque est utilisable hors connexion. Pour produire, indiquez uniquement l’URL GitHub du dépôt et la clé API Runpod. Utilisez un dépôt de confiance contenant le projet à sa racine. Le démarrage depuis les sources exige un dépôt public, avec `worker-runpod/build/boot.sh` sur la branche par défaut. Ne publiez jamais `studio_data`, des secrets ou des fichiers personnels sur GitHub.
3. Sélectionnez **Démarrer & Préparer le Studio**. La clé doit permettre la lecture du compte, des templates et des relevés, la gestion Serverless et les opérations sur les tâches. Le droit `catalog:read` est facultatif. Si le catalogue refuse la lecture, le studio utilise les [groupes GPU publiés par Runpod](https://docs.runpod.io/sdk/configuration/gpu-types) `AMPERE_80` et `ADA_80_PRO`, en excluant le H100 NVL. Sans tarif catalogue, le bilan utilise les relevés et le solde disponibles ou indique un montant en attente. Le studio conserve l’URL et le choix du personnage localement. Il garde la clé en mémoire jusqu’à l’arrêt. Les calculs et la préparation du worker utilisent le crédit du compte.
4. Une fois le GPU prêt, créez un personnage avec un portrait et une description de voix ou un WAV. Les profils peuvent être écoutés, sélectionnés, renommés ou supprimés localement. Une suppression conserve les rendus déjà produits. Sélectionnez **Sans personnage** pour travailler librement.
5. Écrivez un texte en français ou en anglais. **Améliorer mon idée** et **Générer un scénario complet** invoquent Qwen sur la même file via `generate_prompt`. Relisez le texte modifiable et conservez les titres des plans pour réutiliser le découpage. Les scénarios générés peuvent être repris depuis leur historique. Choisissez photo ou vidéo, le format et, pour une vidéo, la durée et le son. La galerie affiche les fichiers vérifiés et permet de reprendre leur texte.
6. Utilisez **Déconnecter & Arrêter le GPU** avant de quitter. Laissez le serveur local ouvert jusqu’à confirmation. Fermer l’onglet laisse le serveur et les travaux en cours actifs. Après une coupure, relancez le studio avec le même compte pour terminer l’arrêt. Si le réseau ou les permissions empêchent la vérification, contrôlez également les workers dans la console Runpod.

## Chat sur le PC

Le bouton **Chat local** et [la page de discussion](http://127.0.0.1:8765/chat) fonctionnent tant que le serveur local est ouvert, y compris pendant une génération ou avec RunPod déconnecté. Au premier échange sous Windows x64, le studio télécharge [llama.cpp Vulkan](https://github.com/ggml-org/llama.cpp/releases/tag/b13722) et [Dolphin 2.9.4 Llama 3.1 8B au format Q4_K_M](https://huggingface.co/bartowski/dolphin-2.9.4-llama3.1-8b-GGUF) dans `studio_data/runtime/chat`. Prévoir environ 5,2 Go libres. Le studio vérifie les empreintes SHA-256. Sur les autres plateformes, installez `llama-server` dans le PATH. Une fois les fichiers présents, la conversation fonctionne hors ligne. Le modèle est déchargé après cinq minutes sans échange.

Les [auteurs de Dolphin](https://huggingface.co/dphn/dolphin-2.9.4-llama3.1-8b) présentent ce modèle à poids ouverts comme « uncensored ». La réponse peut toutefois être inexacte ou comporter un refus. Le studio conserve les 30 derniers échanges dans la session de l’onglet. Le contexte de 4 096 jetons ne reprend que les derniers échanges qui tiennent en mémoire. **Effacer** supprime cette conversation. **Utiliser comme idée** copie la réponse dans le champ du studio. Seule une action de production ou de scénarisation enverra ce texte à RunPod.

## Préparation locale et stocks

Sélectionnez le personnage, la destination et le support avant le démarrage. **Préparer** vérifie les doublons en local. La confirmation **Démarrer & Préparer le Studio** lance ensuite la tâche choisie. Le scénariste conserve le texte saisi et produit une seule composition pour une photo ou des plans de cinq secondes pour une vidéo. Le texte original accompagne les indications de mouvement destinées à Wan. Les règles de liens de publication ne s’appliquent jamais au prompt.

Chaque création vérifiée rejoint `studio_data/outputs/public_sfw/<personnage>/` ou `studio_data/outputs/exclusive_nsfw/<personnage>/`. Sans profil, le dossier est `sans_personnage`. La fiche adjacente porte le suffixe `.meta.json` après l’extension du média. Elle contient titre, description, ambiance, prompt, empreinte et décision de diffusion. La branche exclusive est irréversible pour ce média. Une note ambiguë, une fiche incomplète ou un contrôle qualité non concluant interdisent la diffusion. Qwen évalue les prises pendant la création, sur un échantillon de quatre images par plan vidéo. Cette classification peut se tromper. Vérifiez le rendu avant toute publication.

Le registre `studio_data/dedup_registry.json` conserve les empreintes des fichiers et les vecteurs des scénarios, y compris après publication. Le seuil de similarité cosinus vaut 0,88. Il peut manquer une reformulation ou rapprocher deux idées distinctes. Les anciens rendus à la racine restent consultables hors stock. Le serveur suit les deux branches localement toutes les dix secondes. Les cartes de stock vide proposent une idée préparée sur CPU. Les alertes navigateur nécessitent l’onglet ouvert et l’autorisation des notifications.

La veille consulte le compagnon et les propriétés du fichier, sans ouvrir les images ni les vidéos. [biolink_manager.py](local-studio/biolink_manager.py) réserve uniquement un média public du personnage attendu et vérifie son SHA-256. Le pseudo Beacons doit correspondre à un compte existant. Les liens directs sont remplacés dans la légende de diffusion uniquement. Une réservation reste bloquée en cas d’envoi incertain. Cette étape ne connecte aucun compte social et ne publie rien.

## Suivi et garde-fous

Le tableau interroge le serveur local toutes les deux secondes. Un signal du worker indique son activité toutes les dix secondes pendant une opération longue. Les étapes du moteur, les octets et les compteurs d’échantillonnage mesurent les avancées. Le journal `studio_data/sessions/*.jsonl` garde les mesures. Le solde est relu toutes les trente secondes. La variation inclut les éventuelles autres tâches du compte et les délais de facturation. Une absence de mesure ne signifie pas une utilisation nulle.

Le LoRA conserve deux sauvegardes intermédiaires, espacées de 100 étapes. Un incident contrôlé permet de récupérer la plus récente dont les paires de matrices sont compatibles, finies et non nulles. Le profil signale une récupération partielle. L’arrêt manuel, la perte du worker ou un échec avant la première sauvegarde peuvent empêcher toute récupération. Le moteur interrompt l’entraînement après 300 secondes sans progrès mesurable. Le PC demande l’arrêt du GPU en cas de blocage déclaré sans sauvegarde ou après 390 secondes de stagnation observée pendant l’entraînement. Ces garde-fous supposent un serveur local actif et une connexion disponible. Les autres étapes ont leurs propres délais.

## Déploiement et progression

Le [client Runpod](local-studio/cloud.py) recherche un nom stable composé de `josianne-` et des 12 premiers caractères du SHA-256 du chemin GitHub `propriétaire/dépôt` en minuscules. Réservez ce nom au studio et utilisez une seule instance à la fois. Une collision de plusieurs endpoints interrompt le démarrage. La [création Serverless](https://docs.runpod.io/api-reference-v2/serverless/create-a-serverless-endpoint) configure un GPU de 80 Go, un disque éphémère de 100 Go, FlashBoot, 300 secondes d’inactivité, zéro worker minimum et un maximum. Le client réactive le même endpoint à la session suivante.

Le [build GitHub natif](https://docs.runpod.io/serverless/workers/github-integration) demande une autorisation GitHub préalable. L’[API publique](https://api.runpod.io/v2/openapi.json) documente la [consultation des builds](https://docs.runpod.io/api-reference-v2/serverless/list-serverless-endpoint-builds). Elle ne décrit pas de création de build Docker depuis une URL GitHub seule. Pour respecter les deux champs, le déploiement suit cet ordre.

1. Réutiliser l’endpoint existant. Si un build natif est en cours, suivre ses états jusqu’à sa réussite ou son échec.
2. À défaut, chercher un template Serverless du même nom ou une image publiée dans le Hub Runpod pour le dépôt.
3. En leur absence, résoudre le commit public, vérifier le lanceur puis créer l’endpoint avec une image CUDA épinglée. Le [script de démarrage](worker-runpod/build/boot.sh) installe le code du commit et les dépendances sur le worker. Le [script de dépendances](worker-runpod/build/dependencies.sh) est partagé avec le Dockerfile. Cette voie ne crée pas d’image Docker persistante et peut allonger chaque démarrage à froid facturable. Elle ne requiert ni Docker Hub, ni GitHub Actions, ni jeton Hugging Face.

Les étapes du build ou de l’installation sont des jalons, pas des mesures du temps restant. Le suivi de l’installation utilise les journaux du worker quand ils sont disponibles. La progression du téléchargement des modèles repose sur les octets reçus. Une fois le worker inactif, le studio ne maintient aucun calcul artificiel pour garder le GPU éveillé.

## Arrêt, coûts et récupération

Le [gestionnaire de session](local-studio/session.py) horodate le départ en UTC, relève le solde initial et mémorise le relevé de référence d’un endpoint existant. À l’arrêt, il demande l’annulation de la tâche en cours, tente la purge sur un worker disponible, fixe les deux limites à zéro puis vérifie la configuration et le nombre de workers. Le voyant reste en attente si Runpod ne confirme pas l’arrêt. La purge applicative cible les sessions temporaires. Le disque et le cache des modèles sont éphémères.

La durée de session comprend la préparation et l’arrêt. Le temps des tâches provient de `executionTime`. Le [relevé Serverless](https://docs.runpod.io/api-reference-v2/billing/get-serverless-billing-history) fournit le temps facturé et les montants agrégés par heure. Le studio soustrait le relevé de départ pour le même endpoint, compare le résultat à la baisse du solde global et affiche séparément les deux mesures. La facturation peut être différée ou inclure d’autres activités. Le bilan reste provisoire. En attendant le relevé, il privilégie la baisse du solde, puis une estimation au tarif catalogue sur la durée totale. La conversion en euros dépend de la disponibilité du [taux de la BCE](https://www.ecb.europa.eu/stats/eurofxref/eurofxref-daily.xml). Le dernier relevé est relu avant une nouvelle session du même endpoint. L’arrêt vérifié ne garantit pas que toutes les écritures comptables soient publiées.

Les sous-dossiers de `studio_data/` regroupent les profils et LoRA dans `characters/`, les PNG et MP4 dans `outputs/`, les scénarios et métadonnées dans `history/` et les bilans dans `sessions/`. Le fichier `active.json` sert à retrouver une session interrompue. Sauvegardez ce répertoire sur un support privé.

## État de validation

Les tests CPU couvrent le scénario, les seuils de qualité, la reprise des blocs, les fichiers temporaires, le rapatriement et les trois modes audio. Les intégrations de [test_worker.py](worker-runpod/test_worker.py) remplacent les moteurs GPU par des entrées contrôlées. FFmpeg traite réellement les pistes, encode le H.264 et l’AAC et vérifie les fichiers. Le script de recette GPU est séparé. La construction de l’image, ses dimensions, le temps de déploiement et le rendu complet sur Runpod restent à valider.

## Composants

| Fichier | Responsabilité |
| --- | --- |
| [Dockerfile](worker-runpod/Dockerfile) | Image Python 3.11, PyTorch CUDA 12.8, FFmpeg et moteurs à révisions fixées |
| [Manifeste](worker-runpod/models.lock.json) et [cache](worker-runpod/warmup.py) | 84 fichiers publics, 79 982 000 683 octets, empreintes et reprise des téléchargements |
| [Workflows](worker-runpod/workflows/) et [nœuds](worker-runpod/nodes/__init__.py) | Quatre graphes API ComfyUI. FLUX.1 Schnell, PuLID, LoRA, Wan 2.2 et LatentSync |
| [Entraînement](worker-runpod/train_lora.py) | Une référence, douze vues générées, légendes, ai-toolkit et validation des tenseurs |
| [Worker](worker-runpod/handler.py) et [production](worker-runpod/production.py) | Entrée Runpod, progression, création de personnage, photo, vidéo et purge |
| [Scénariste](worker-runpod/director.py) et [direction visuelle](worker-runpod/vision.py) | Qwen2.5-VL-7B-Instruct-abliterated en GGUF Q4_K_M avec projecteur F16 |
| [Audio](worker-runpod/audio_engine.py) et [montage](worker-runpod/editing.py) | F5-TTS, MMAudio, MusicGen et FFmpeg |
| [Transferts](worker-runpod/transfers.py) et [client](local-studio/production_client.py) | Envoi par blocs, vérification, publication locale, historique et accusé de réception |

## Cache et confidentialité

Le build ne télécharge pas les poids du manifeste. Au démarrage, seuls les 6,04 Go de Qwen sont requis. Depuis les sources GitHub, le téléchargement se déroule en parallèle avec l’installation des moteurs. Les tâches suivantes préparent leurs propres modèles dans `/tmp/models`, avec quatre téléchargements simultanés et jusqu’à quatre connexions aria2c par gros fichier. Les poids LFS sont vérifiés en SHA-256. Les petits objets Git sont vérifiés par leur empreinte de blob. Aucun jeton Hugging Face n’est demandé.

Le cache complet occupe environ 79,98 Go décimaux. Le disque doit aussi contenir les médias de travail. Le premier téléchargement sur le GPU est facturable et recommence si le worker est remplacé. Qwen est chargé en VRAM au démarrage. Les autres moteurs sont chargés par phase et libérés après utilisation. Les processus audio utilisent un dossier temporaire propre au rendu. Qwen est arrêté après une production pour libérer son contexte. Les fichiers de modèles restent en cache jusqu’à la destruction du worker.

Chaque transfert dispose d’un répertoire privé `/tmp/session_` suivi d’un identifiant aléatoire. La publication ne garde que les fichiers à récupérer et leur manifeste. Un accusé de réception vérifié entraîne la suppression du répertoire avec `shutil.rmtree`. Les productions en échec sont nettoyées sur exception. Les transferts abandonnés expirent après 15 minutes sans activité, avec vérification toutes les 30 secondes hors calcul. Un arrêt brutal peut empêcher le nettoyage Python. Le démarrage suivant nettoie les sessions résiduelles gérées par le worker.

La purge ne supprime pas les copies éventuelles de la file Runpod. La plateforme décrit sa [rétention des réponses](https://docs.runpod.io/serverless/endpoints/send-requests) et ses [limites de requêtes](https://docs.runpod.io/serverless/workers/handler-functions). Le client échange des blocs de 4 Mio avant encodage Base64. Les transferts dépendent du même worker jusqu’à la confirmation. Si celui-ci disparaît, le transfert doit recommencer. Une purge applicative ne garantit pas la fin de la facturation GPU.

## Production

Le modèle [Schnell FP8](https://huggingface.co/moritz-august/FLUX.1-schnell-float8-e4m3fn) partage les fichiers Diffusers avec ai-toolkit, avec [CLIP et VAE](https://huggingface.co/Niansuh/FLUX.1-schnell) et [l’adaptateur Schnell](https://huggingface.co/ostris/FLUX.1-schnell-training-adapter). Les conversions intermédiaires en BF16 servent aux opérations non prises en charge en FP8. En présence d’un personnage, son mot déclencheur et son LoRA sont injectés dans chaque image clé. Sans profil, le graphe omet le nœud LoRA.

Chaque photo ou plan est évalué sur l’identité, l’anatomie, la fidélité au scénario et la stabilité. Qwen compare la référence aux quatre images du plan prélevées à 0,08, 1,68, 3,28 et 4,88 secondes. Les coefficients sont 35 %, 30 %, 25 % et 10 %. Pour une photo seule, la stabilité vaut 100. Une prise est validée à partir de 83/100 si chaque critère atteint 75. Un échec entraîne un nouveau seed et une correction du prompt du seul plan concerné. Au maximum trois prises sont générées. Si aucune n’atteint le seuil, la mieux notée est conservée et signalée par `accepted: false`. Cette évaluation est une estimation visuelle.

Une vidéo de 10, 15, 20 ou 30 secondes comporte 2, 3, 4 ou 6 plans. Le scénario fourni dans `shots` prime. Le texte éditable issu de l’assistant est aussi reconnu. Sinon Qwen réalise le découpage. Wan 2.2 I2V utilise ses experts FP8 haut et bas bruit et conserve 80 images à 16 i/s par plan.

| Mode | Traitement |
| --- | --- |
| `full` | Dialogue éventuel, synchronisation des lèvres, bruitages et musique instrumentale |
| `real` | Dialogue éventuel, synchronisation des lèvres et bruitages |
| `mute` | MP4 sans piste audio. Les traitements vocaux et sonores sont ignorés |

Pour un style vocal, Qwen choisit un timbre parmi huit et adapte le débit. [Kokoro ONNX](https://huggingface.co/onnx-community/Kokoro-82M-v1.0-ONNX) produit une phrase de référence. Un extrait WAV fourni est converti en mono 24 kHz. De 2 à 10 secondes sont utilisées et [Whisper Base](https://huggingface.co/openai/whisper-base) transcrit les extraits sans texte. Les répliques sont générées avec [F5-TTS anglais](https://huggingface.co/SWivid/F5-TTS) ou [F5-TTS français](https://huggingface.co/RASPIAUDIO/F5-French-MixedSpeakers-reduced). Un énoncé de plus de 6,6 secondes déclenche une erreur afin d’éviter la coupure de la fin de la réplique. LatentSync intervient uniquement sur les plans parlés.

MMAudio traite chaque plan finalisé. MusicGen produit une piste d’ensemble en mode complet. FFmpeg assemble les plans à 25 i/s avec quatre images de fondu et des marges compensatrices. La voix atténue les autres pistes par compression latérale. La normalisation en deux passes vise −14 LUFS et −1,5 dBTP. FFprobe vérifie les dimensions, le nombre exact d’images et les codecs. La sonie mesurée après encodage AAC est inscrite dans les métadonnées. Le débit demandé à l’encodeur AAC est 320 kbit/s. Une vidéo horizontale mesure 1024 × 576 pixels et une photo 1792 × 1008. Le format vertical inverse les dimensions.

## Appels

Le point d’entrée Runpod reçoit un objet `input`.

```json
{"input":{"action":"warmup"}}
```

```json
{"input":{"action":"generate_prompt","mode":"improve","prompt":"Sur le quai, elle dit « Attends-moi » et remonte dans le train.","duration":15,"ratio":"16:9"}}
```

```json
{"input":{"action":"generate_prompt","mode":"full","prompt":"","duration":20,"ratio":"9:16"}}
```

```json
{"input":{"action":"photo","prompt":"Une restauratrice de tableaux sous une verrière, portrait en lumière diffuse.","ratio":"9:16"}}
```

```json
{"input":{"action":"video","prompt":"Le vent se lève sur une plage déserte, puis une vague recouvre les traces de pas.","duration":10,"ratio":"16:9","audio":"real"}}
```

```json
{"input":{"action":"purge"}}
```

La création `create_character` attend `name`, une photo sous la clé `reference.png` et, au choix, `voice_style` ou un fichier `voice.wav` accompagné éventuellement de `voice_text`. Le profil renvoyé contient `profile.json`, `reference.png`, `voice.wav` et `character.safetensors`. Les demandes de rendu avec profil fournissent les fichiers, `trigger` et `voice_text`. Le client local les retrouve par `character_id`.

1. Le client appelle `begin_upload` avec `files`, un dictionnaire indexé par nom dont chaque valeur contient `size` et `sha256`. Il reçoit `transfer` et `chunk_size`.
2. Les commandes `upload_chunk` contiennent `transfer`, `file`, `offset` en octets et `data` en Base64. Un bloc identique peut être renvoyé à la même position.
3. La commande de production utilise `transfer`. Pour les petits envois directs, le worker accepte aussi `files` avec le contenu Base64 par nom de fichier. Sans média, le worker crée la session.
4. La production retourne `transfer`, `files`, `metadata` et `chunk_size`. Le client appelle `download_chunk` avec `transfer`, `file`, `offset` et reprend à `next`.
5. Après contrôle SHA-256 et publication locale, `complete` renvoie `transfer` et le manifeste `files` confirmé. La commande `discard` abandonne un transfert particulier. La commande `purge` libère Qwen et toutes les sessions de ce worker.

## Tests

Depuis la racine du dépôt, les tests locaux demandent Python 3.11 ou 3.12, NumPy, Pillow, safetensors, FFmpeg et FFprobe. Le test d’intégration simulé ne nécessite pas de clé Runpod.

```sh
python -m unittest discover -s worker-runpod/tests -v
cd worker-runpod
python -m unittest test_worker -v
cd ..
python -m pip install -r local-studio/requirements-cpu.txt
python local-studio/semantic.py
python -m unittest discover -s local-studio -v
python worker-runpod/build/probe.py
docker build --platform linux/amd64 -t josianne:stage3 -f worker-runpod/Dockerfile .
```

Le contrôle réseau télécharge les fichiers de moins de 1 Mio et vérifie les réponses à des plages de 32 octets pour les autres. Le build contrôle les imports et les schémas de nœuds sur CPU. Dans l’image, [validate_gpu.py](worker-runpod/tests/validate_gpu.py) reçoit une photo et un WAV pour tester un entraînement de 100 étapes et un plan. [validate_production.py](worker-runpod/tests/validate_production.py) reçoit un répertoire de profil complet et une nouvelle destination MP4. Cette seconde recette teste le worker réel, sans la file distante. Les deux recettes requièrent un GPU et peuvent entraîner des frais.

Les tests [test_local.py](local-studio/test_local.py) utilisent un service Runpod simulé, le serveur HTTP local et les transferts réels du worker. Ils vérifient le provisionnement, la reprise, l’arrêt, le calcul du coût, les personnages et les plages de lecture des médias. Ils ne consomment aucun crédit GPU.

## Licences des modèles

Les fiches de [F5-TTS](https://huggingface.co/SWivid/F5-TTS) et [MusicGen Small](https://huggingface.co/facebook/musicgen-small) indiquent CC BY-NC 4.0. Les [poids préentraînés InsightFace](https://github.com/deepinsight/insightface#license) ont également des restrictions. Un accès public sans jeton ne suffit pas à autoriser tous les usages commerciaux.
