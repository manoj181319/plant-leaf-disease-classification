# PLANT LEAF DISEASE CLASSIFICATION USING PRETRAINED DEEP FEATURES

An offline Flutter app for classifying supported plant leaf conditions with compact, crop-specific image models trained using pretrained visual features. The user selects a plant, takes or chooses a leaf photo, and the app loads that plant's model for on-device inference. Tomato is the first crop to be implemented and evaluated; the same model interface and training pipeline will support additional PlantVillage crops.

The app includes a basic detail check and a crop eligibility gate so it can return no supported result for some unsuitable images. Reviewed, source-linked information for supported conditions is planned. A separate weather panel will display location-based observations, their source and update time, and an explained crop-condition check when a connection is available. Weather is not an input to the image classifier.

## Design

```text
Selected crop + photo
       |
       v
Photo checks -> crop-to-model registry -> load selected model only
                                      -> image preprocessing -> prediction
                                                               |
                                      uncertainty check -> result + disease card

Selected location -> weather service/cache -> timestamped weather panel
```

The crop selection is deterministic model routing, not a learned mixture-of-experts router. Loading one model at a time aims to limit active inference memory; storing multiple models may increase the app's total size. Both memory and package size will be measured.

Training uses the original [PlantVillage dataset](https://github.com/spMohanty/PlantVillage-Dataset), starting with its color tomato subset. Each supported crop has its own documented labels, evaluation, exported model, and information cards. Benchmark results and any independently collected phone-photo results will be reported separately.

## Dataset audit

From the repository root, use the project Python environment to download the pinned, complete PlantVillage archive and audit its color images:

```powershell
.\.venv\Scripts\python.exe ml/download_plantvillage.py
.\.venv\Scripts\python.exe ml/audit_plantvillage.py
```

The audit checks archive membership against the maintainer's color train/test lists, counts all color classes, and writes a tomato manifest with a leaf-group-aware validation split. Its report, manifest, and any excluded train/test overlaps are saved under `data/plantvillage/audit/`. Dataset files and generated audit outputs are kept out of Git.

## First tomato baseline

Extract the audited tomato images and run a small pipeline check before full training:

```powershell
.\.venv\Scripts\python.exe ml/prepare_tomato.py
.\.venv\Scripts\python.exe ml/train_tomato.py --epochs 1 --limit-per-split 64
.\.venv\Scripts\python.exe ml/train_tomato.py --epochs 5
```

The baseline freezes an ImageNet-pretrained MobileNetV2 feature extractor and trains a ten-class classification head. It uses the manifest's training and validation rows only; the test rows are reserved for final evaluation. Smoke-test and baseline artifacts are written under ignored `artifacts/`.

To continue the saved full baseline for three additional epochs, run `.\.venv\Scripts\python.exe ml/continue_tomato.py --epochs 3` from the repository root. This saves a separate checkpoint and history under `artifacts/tomato_continued/`; compare its validation loss with the original run before selecting a model.

Once a checkpoint has been selected using validation data, run `.\.venv\Scripts\python.exe ml/evaluate_tomato.py` for the held-out PlantVillage tomato test split. The script writes overall and per-class metrics, predictions, and a confusion matrix to ignored `artifacts/tomato_test_evaluation/`. Test results are for benchmark images and do not establish field-photo performance.

Run `.\.venv\Scripts\python.exe ml/export_tomato.py` to convert the selected checkpoint to float32 TensorFlow Lite and compare its outputs with Keras on validation images. The local `artifacts/tomato_mobile/` folder receives the original classifier export. The app uses a two-output export built by `ml/export_tomato_guarded.py` so its ten class scores and feature vector are available in one inference call.

Run `.\.venv\Scripts\python.exe ml/probe_rejection.py` to fit the crop eligibility gate using tomato training images and other PlantVillage crop training images, calibrating its threshold on tomato validation images. The current bundled gate also uses one locally supplied non-leaf flower photo as a hard negative, passed with `--hard-negative <local-image-path>`; that private photo is not in Git. The script writes its report and gate to ignored `artifacts/rejection_probe/`. `ml/export_tomato_guarded.py` writes the guarded model, labels, gate, and parity report under ignored `artifacts/tomato_guarded/`. The resulting model, labels, and gate are bundled into `app/assets/models/`.

## Flutter app

The Android app is in `app/`. It bundles the selected tomato LiteRT model, ordered labels, and eligibility gate; accepts a camera or gallery photo; and runs the selected crop module offline. `app/lib/crop_module.dart` defines the crop registry, so further supported crops can bring their own model, labels, and gate. Run `flutter pub get` and `flutter run` from `app/` with an Android phone connected; see `app/README.md` for the current app interface and model input contract.
