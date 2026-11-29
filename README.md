# Class imbalance on CIFAR-10 with small CNNs

Small convolutional networks in PyTorch, trained on an imbalanced 4-class version of
CIFAR-10, then improved one technique at a time. Built as coursework in neural
networks and machine learning.

**Result:** test accuracy went from **81.8% to 84.0%** over the 3-block baseline, and
recall on the weakest classes rose from **59% to 72%** (truck) and **64% to 80%**
(horse). Animal recall fell from 92% to 88%.

![Confusion matrices of the best model on the test split](assets/confusion_best_model.png)

## The problem

Ships are removed and the other nine classes are regrouped:

| Class | CIFAR-10 labels | Share of training split |
|---|---|---|
| airplane/automobile | airplane, automobile | 22.5% |
| truck | truck | 11.0% |
| animals | bird, cat, deer, dog, frog | 55.4% |
| horse | horse | 11.1% |

Always predicting "animals" would already score 54.9% on the test split, so per-class
recall matters as much as accuracy.

![One CIFAR-10 image per original class](assets/sample_images.png)

All three splits are drawn from the 50,000-image CIFAR-10 training set (seed 42):
13,507 training, 4,503 validation and 4,503 test images after removing ships.

## Models

| Model | Conv blocks | Parameters | Epochs | Val. accuracy | Test accuracy |
|---|---|---|---|---|---|
| m2 | 2 (16, 32 channels) | 136,484 | 15 | 82.7% | 82.4% |
| m3 | 3 (16, 32, 64 channels) | 89,444 | 10 | 82.5% | 81.8% |

Each block is a 3x3 convolution, ReLU and 2x2 max pooling, followed by two fully
connected layers. Both use Adam (learning rate 0.001) and batch size 64. The deeper
m3 has fewer parameters because its third pooling layer halves the input to the first
dense layer. An earlier SGD run (learning rate 0.01) converged slowly and unevenly.

## Improving m3

m3 had the lower test accuracy, so it was the one improved. Steps are cumulative,
except that the last row swaps max pooling for average pooling in the dropout model.
All figures are on the test split.

Baseline m3 on the test split, for comparison with the best model above:

![Confusion matrices of the m3 baseline on the test split](assets/confusion_m3_baseline.png)

| Step | Epochs | Accuracy | Mean recall | airplane/auto | truck | animals | horse |
|---|---|---|---|---|---|---|---|
| m3 baseline | 10 | 81.8% | 73.3% | 78.1% | 59.0% | 91.8% | 64.1% |
| + per-channel normalisation | 10 | 82.5% | 76.4% | 81.5% | 77.3% | 89.0% | 57.8% |
| + weighted random sampler | 10 | 81.2% | 75.2% | 87.6% | 62.4% | 85.8% | 65.1% |
| **+ dropout (p = 0.3)** | 18 | **84.0%** | **80.6%** | 82.9% | 71.8% | 88.0% | 79.7% |
| average instead of max pooling | 18 | 79.9% | 79.3% | 75.7% | 81.7% | 81.6% | 78.1% |

## What I took from it

- **Normalisation** sped up learning, but the model also started overfitting sooner.
- **Balanced sampling alone was not enough.** It helped horse recall, hurt truck and
  animal recall, lowered accuracy and increased overfitting.
- **Dropout with longer training** gave the best accuracy and mean recall.
- **Max pooling beat average pooling** on accuracy and learning speed here, although
  average pooling had the higher truck recall.

![Average images per class in a batch, before and after weighted sampling](assets/batch_balance.png)

![Loss and accuracy curves of the best model](assets/curves_best_model.png)

## Limitations

- Each configuration was run once with one seed, so differences of about 1 point may
  be random variation.
- The dropout model trained for 18 epochs and the earlier steps for 10, so its gain
  cannot be attributed to dropout alone.
- Test results were used to pick which model to improve and to compare the steps, so
  the 84.0% is likely a little optimistic. The official 10,000-image CIFAR-10 test set
  was not used and would make a clean final check.

Possible next steps: data augmentation, wider convolutional blocks, early stopping
with checkpoints, and repeated runs across several seeds.

## Run it

```bash
git clone https://github.com/<your-username>/cifar10-class-imbalance-cnn.git
cd cifar10-class-imbalance-cnn
pip install -r requirements.txt
jupyter notebook cifar10_class_imbalance.ipynb
```

CIFAR-10 downloads to `./data` on the first run. A GPU is used if available. Results
may differ slightly across hardware and library versions.

## Layout

```
cifar10_class_imbalance.ipynb   experiments, outputs and commentary
cnn_utils/
  data_utils.py                 class regrouping, batch counts, channel statistics
  model_builder.py              training loop, plots, checkpoints
  weighted_sampler.py           class-balanced sampling
  evaluation.py                 accuracy, recall and confusion matrices
assets/                         figures used in this README
```
        
