# Trained models

| Folder | Predicts | Cross-validated accuracy |
| --- | --- | --- |
| `ae_classifier_v1/` | Multimorbidity cluster A–E | 88.1% |
| `gmfcs_classifier_v1/` | GMFCS level I–V | 57.7% exact, about 87% within one level |

Each folder has `coefficients.csv` (the model), `features.csv` (the 560 Phecodes) and `model_card.json` (data, performance, intended use, limitations). The weights are aggregate parameters; every feature was recorded in at least 50 training children.

How to use them: [docs/MODEL.md](../docs/MODEL.md).
