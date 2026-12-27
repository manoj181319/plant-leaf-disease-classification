# Offline tomato leaf disease support app

Student project to train and evaluate a compact PlantVillage tomato classifier and run it offline in an Android prototype. The app will show cautious results, reviewed condition information, and a separate timestamped weather panel.

This repository currently contains planning and research material. No trained model or app is claimed yet.

- [Project overview](Project_Overview.md)
- [Build plan](PROJECT_PLAN.md)
- [PlantVillage crop and tomato analysis](docs/PLANTVILLAGE_ANALYSIS.md)
- [PC and software setup](docs/SETUP.md)
- [Weekly work log](docs/WEEKLY_LOG.md)
- [Literature review](Literature_Review_and_Research_Gaps.md)

Dataset source: [original PlantVillage repository](https://github.com/spMohanty/PlantVillage-Dataset) and its [maintainer's Hugging Face distribution](https://huggingface.co/datasets/mohanty/PlantVillage). We intend to use the `color` configuration and record its revision and per-class counts before training. Raw images and generated model files are excluded from Git.

## Next milestone

Set up Python 3.12 and Android Studio, audit the tomato images and group-aware splits, then run a first baseline training experiment. See the build plan for acceptance criteria.
