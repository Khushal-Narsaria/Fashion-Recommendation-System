# Lookalike · Fashion Recommendation System

[![CI](https://github.com/Khushal-Narsaria/Fashion-Recommendation-System/actions/workflows/ci.yml/badge.svg)](https://github.com/Khushal-Narsaria/Fashion-Recommendation-System/actions/workflows/ci.yml)
[![Demo](https://img.shields.io/badge/demo-live-c8f169)](https://khushal-narsaria.github.io/Fashion-Recommendation-System/)
![TensorFlow 2](https://img.shields.io/badge/TensorFlow-2.x-ff6f00?logo=tensorflow&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-k--NN-f7931e?logo=scikitlearn&logoColor=white)

Lookalike is content-based image retrieval for clothing. Train a ResNet to recognise and box garments, keep its 64-d pooled features as an embedding, and answer "what else looks like this?" with cosine nearest neighbours.

**Try it:** [khushal-narsaria.github.io/Fashion-Recommendation-System](https://khushal-narsaria.github.io/Fashion-Recommendation-System/). Click any catalogue item or drop in a photo; all matching happens client-side.

![Lookalike demo](docs/screenshots/desktop.png)

## What's inside

| Piece | Where | Notes |
|---|---|---|
| Data prep | `code/preprocessing.py` | DeepFashion labels and bounding boxes to CSV splits |
| Input pipeline | `code/fashion_input.py` | 64x64 resize, whitening, random batches |
| Network | `code/simple_resnet.py` | ResNet, 6-label classifier + bbox regressor |
| Training | `code/train_n_test.py` | Momentum SGD, step decay, checkpoints, feature export |
| Retrieval | `code/recommend.py` | Normalised features, cosine `NearestNeighbors` |
| Self-check | `code/smoke_test.py` | Trains on synthetic garments, asserts retrieval works |
| Demo data | `code/build_demo_catalog.py` | Writes `docs/catalog/` and `docs/catalog.json` |
| Web demo | `docs/index.html`, `docs/app.js`, `docs/descriptor.js` | Static, served by GitHub Pages |

```mermaid
flowchart TD
  subgraph Training
    P[preprocessing.py] --> I[fashion_input.py] --> N[simple_resnet.py] --> F[(64-d features)]
  end
  F --> K[recommend.py: cosine k-NN] --> O[ranked lookalikes]
  subgraph Browser demo
    C[catalog.json: 80-d handcrafted vectors] --> J[app.js + descriptor.js] --> O2[top-5 in the page]
  end
```

## How the demo differs from the model

This repo has no published weights, so the web demo can't run the ResNet. It ranks items with an 80-d handcrafted vector instead: a 4x4x4 RGB histogram plus a 16-bin gradient-orientation histogram. Python and JavaScript compute it identically, and a test checks that. Ranking uses the same cosine k-NN. On the 30 demo photos (cut from the upstream DeepFashion result grids) it gets category precision@5 = 0.41, where chance is 0.17.

## Run it

```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python code/smoke_test.py     # trains the real ResNet on synthetic data, ~3 min on CPU
```

Result of a local run on 2026-12-13:

```
feature matrix (192, 64), precision@5 of nearest-neighbour retrieval: 1.00 (chance 0.17)
SMOKE TEST PASSED
```

Serve the demo: `python -m http.server -d docs 8000`. The project needs no API keys or environment variables.

**Full DeepFashion training:** put the [Attribute Prediction subset](http://mmlab.ie.cuhk.edu.hk/projects/DeepFashion/AttributePrediction.html) in `data/`, run `python code/preprocessing.py`, then `python code/train_n_test.py --version exp1`. Export features with `Train().test()` and query them with `python code/recommend.py --features data/catalog_fc.npy --images data/catalog.csv --query 0 --k 5`.

## Tests

```bash
pip install -r requirements-dev.txt && pytest -v tests
```

Six tests cover the descriptor, catalogue integrity, nearest-neighbour behaviour and JS/Python parity. GitHub Actions also runs the TensorFlow smoke test.

## Known limits

- The DeepFashion result images (`Results/`) are from the upstream project; this repo has not retrained on DeepFashion.
- 6 labels, not DeepFashion's 50 categories.
- The browser demo shows the retrieval mechanics with a handcrafted vector, not the learned embedding.

## Sources

Adapted from [khanhnamle1994/fashion-recommendation](https://github.com/khanhnamle1994/fashion-recommendation) (code and result images). Data: Liu et al., *DeepFashion*, CVPR 2016.

## Author

**Khushal Narsaria** · [Portfolio](https://khushal-narsaria.github.io/) · [LinkedIn](https://www.linkedin.com/in/khushal-narsaria/) · [GitHub](https://github.com/Khushal-Narsaria)
