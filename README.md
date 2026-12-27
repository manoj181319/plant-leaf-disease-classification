# PLANT LEAF DISEASE CLASSIFICATION USING PRETRAINED DEEP FEATURES

An offline Flutter app for classifying supported plant leaf conditions with compact, crop-specific image models trained using pretrained visual features. The user selects a plant, takes or chooses a leaf photo, and the app loads that plant's model for on-device inference. Tomato is the first crop to be implemented and evaluated; the same model interface and training pipeline will support additional PlantVillage crops.

The app checks basic photo quality and can return an uncertain result instead of a firm label. It also provides reviewed, source-linked information for supported conditions. A separate weather panel displays location-based observations, their source and update time, and an explained crop-condition check when a connection is available. Weather is not an input to the image classifier.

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

See the [project overview](Project_Overview.md), [build plan](PROJECT_PLAN.md), [dataset analysis](docs/PLANTVILLAGE_ANALYSIS.md), and [setup guide](docs/SETUP.md) for the detailed design and development instructions.
