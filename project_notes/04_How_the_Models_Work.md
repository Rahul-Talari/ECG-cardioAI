# How the Models Work

| | |
|---|---|
| **Project** | Multimodal Deep Learning for Multi-Class Cardiovascular Abnormality Classification Using ECG Images and Patient Attributes |
| **Purpose** | Explain, in simple terms, how our 5 models look at an ECG image, how they use the patient details, and how we measure them |
| **Reader** | Anyone – technical words are explained the first time they appear |

---

## Index

- [1. The Big Picture](#1-the-big-picture)
- [2. How a CNN Looks at an Image](#2-how-a-cnn-looks-at-an-image)
  - [2.1 Filters – Small Pattern Detectors](#21-filters--small-pattern-detectors)
  - [2.2 Layers – From Simple to Complex Patterns](#22-layers--from-simple-to-complex-patterns)
  - [2.3 The Building Blocks](#23-the-building-blocks)
- [3. Pretrained Models (Transfer Learning)](#3-pretrained-models-transfer-learning)
- [4. Our 5 Image Models](#4-our-5-image-models)
  - [4.1 Baseline CNN](#41-baseline-cnn)
  - [4.2 SqueezeNet 1.1](#42-squeezenet-11)
  - [4.3 AlexNet](#43-alexnet)
  - [4.4 ResNet-18](#44-resnet-18)
  - [4.5 EfficientNet-B0](#45-efficientnet-b0)
  - [4.6 Side by Side](#46-side-by-side)
- [5. Adding the Patient Details (Fusion)](#5-adding-the-patient-details-fusion)
- [6. How a Model Learns (Training)](#6-how-a-model-learns-training)
- [7. How We Measure the Models](#7-how-we-measure-the-models)
- [8. Glossary](#8-glossary)
- [Summary](#summary)

---

## 1. The Big Picture

```
 ECG image ──► Image model ──► "what the waves look like" ──┐
                                                           ├──► Decision ──► AH 5% | MI 80% | HMI 10% | NP 5%
 Patient details ──► Small network ──► "who the patient is" ┘
```

- The **image model** studies the shape of the ECG waves – like a doctor reading the printout.
- The **small network** studies the patient details – age, sex, heart rate, intervals.
- The **decision part** combines both and gives a **probability for each class**. The highest one is the answer.

The model is not given rules. It **learns from examples**: we show it thousands of ECGs with the correct answer,
and it slowly adjusts itself until its answers match.

[↑ Back to index](#index)

---

## 2. How a CNN Looks at an Image

All 5 models are **CNNs** (Convolutional Neural Networks) – the standard type of model for images.

### 2.1 Filters – Small Pattern Detectors

A **filter** is a tiny window (for example 3 × 3 pixels) that slides across the whole image and checks:
*"does this small patch look like my pattern?"*

```
 ECG image                      Filter "sharp upward spike"        Result (map of matches)
 ┌──────────────────────┐       ┌───┐                              ┌──────────────────────┐
 │ ──╱╲──────╱╲──────╱╲ │  ──►  │ ╱╲│  slides over every patch ──►  │   ●       ●       ●  │
 └──────────────────────┘       └───┘                              └──────────────────────┘
                                                                     ● = spike found here
```

A model has **hundreds of filters**, each looking for a different pattern (spikes, dips, flat lines, slopes).
Nobody designs these filters by hand – the model **learns** them during training.

### 2.2 Layers – From Simple to Complex Patterns

Filters are stacked in **layers**. Each layer looks at the results of the layer before it:

| Layer | Finds | ECG example |
|---|---|---|
| Early layers | Simple shapes – lines, edges, curves | A sharp spike, a flat line |
| Middle layers | Combinations of shapes | A full QRS complex, a T wave |
| Deep layers | Meaningful patterns | "Deep Q wave in leads II, III, aVF", "irregular spacing between beats" |

At the end, the image becomes a list of numbers (a **feature vector**) – a summary of everything the model found.

### 2.3 The Building Blocks

| Block | What it does | Simple picture |
|---|---|---|
| **Convolution** | Slides filters over the image to find patterns | A magnifying glass moving across the page |
| **ReLU** | Keeps only the positive matches, sets the rest to 0 | "Only report what you found" |
| **Pooling** | Shrinks the map, keeping the strongest matches | Zooming out – fewer details, bigger view |
| **Batch normalisation** | Keeps the numbers in a stable range | Adjusting the volume so nothing is too loud or too quiet |
| **Fully connected layer** | Combines all findings into a decision | The final discussion before the verdict |
| **Dropout** | Randomly switches off some connections during training | Practising with some team members absent, so no one becomes indispensable – reduces memorising |

[↑ Back to index](#index)

---

## 3. Pretrained Models (Transfer Learning)

Training a large model from zero needs millions of images. We have ~8,400 training ECGs, and only ~200 MI.

**Solution – transfer learning:**
1. Start from a model already trained on **ImageNet** (1.2 million everyday photos: cats, cars, chairs ...).
2. It already knows general visual skills – edges, lines, curves, shapes.
3. We **replace the last part** (which chose between 1,000 photo categories) with our own part for 4 ECG classes.
4. We **fine-tune**: train on ECG images, changing the pretrained part only **slowly** (small learning rate),
   so it keeps its general skills while learning ECG-specific patterns.

> Like a trained photographer learning to read ECGs: they don't need to learn what a line is, only what the lines mean.

4 of our 5 models are pretrained. The **Baseline CNN** is trained from zero, to show the difference.

[↑ Back to index](#index)

---

## 4. Our 5 Image Models

### 4.1 Baseline CNN

**Idea:** the simplest reasonable CNN, built by us and trained from scratch.

```
 image ─► [Conv 3×3 → BatchNorm → ReLU → Pool] × 4 blocks ─► average ─► 256 numbers
           32 filters → 64 → 128 → 256
```

- 4 blocks; each block doubles the number of filters and halves the image size.
- ~0.4 million parameters (the numbers the model learns).
- **Why include it:** required by the slides; shows what a simple model achieves without pretrained knowledge.

### 4.2 SqueezeNet 1.1

**Idea:** get good accuracy with as few parameters as possible.

Its building block is the **fire module**:

```
 input ─► SQUEEZE: few 1×1 filters (shrink) ─► EXPAND: 1×1 filters + 3×3 filters (side by side) ─► output
```

- The "squeeze" step first reduces the number of channels, so the expensive 3×3 filters have less work to do.
- ~0.8 million parameters (about 3 MB) – roughly **50× smaller than AlexNet** with similar ImageNet accuracy.
- **Why include it:** required by the slides; supports the **low-cost hardware** point (could run on a phone or small device).

### 4.3 AlexNet

**Idea:** the model that started the deep-learning era (won the ImageNet competition in 2012).

```
 image ─► 5 convolution layers (large filters: 11×11, 5×5, then 3×3) ─► 3 big fully connected layers ─► 4,096 numbers
```

- First famous use of ReLU, dropout and GPU training.
- ~57 million parameters – most of them in the 3 fully connected layers.
- Large for our data, so it risks memorising; we use a very small learning rate for its pretrained part.
- **Why include it:** required by the slides; the classic reference that newer models are compared against.

### 4.4 ResNet-18

**Idea:** very deep networks are hard to train because the learning signal fades as it passes back through many layers.
ResNet adds **skip connections** (shortcuts):

```
          ┌──────────── shortcut (copy of the input) ────────────┐
 input ───┤                                                      ├──► add ──► output
          └──► Conv 3×3 ──► BatchNorm ──► ReLU ──► Conv 3×3 ─────┘
```

- Each block only has to learn the **change** to make, not everything from scratch; the shortcut keeps information flowing.
- 18 layers, ~11 million parameters.
- **Why include it:** modern standard, very reliable; usually much more accurate than AlexNet while 5× smaller.

### 4.5 EfficientNet-B0

**Idea:** carefully **balance** three things – how deep the network is, how wide (how many filters), and the image resolution –
instead of just making one of them bigger.

Its building block (**MBConv**) uses tricks to save computation:
- **Depthwise convolution** – each filter looks at one channel only (much cheaper).
- **Squeeze-and-excitation** – the block learns which channels matter most and turns them up.
- **Skip connections** – as in ResNet.

- ~4 million parameters.
- **Why include it:** best accuracy for its size; strengthens the **modest hardware** argument.

### 4.6 Side by Side

| Model | Year | Pretrained | Parameters (as used) | Key idea | Role in project |
|---|---|---|---|---|---|
| Baseline CNN | – | No | 0.4M | Simple stacked blocks | Required – simple reference |
| SqueezeNet 1.1 | 2016 | Yes | 0.8M | Fire modules (squeeze → expand) | Required – tiny, low-cost |
| AlexNet | 2012 | Yes | 57M | First deep CNN | Required – classic reference |
| ResNet-18 | 2015 | Yes | 11M | Skip connections | Recommended – modern standard |
| EfficientNet-B0 | 2019 | Yes | 4M | Balanced scaling, MBConv | Recommended – accurate and light |

> Parameter counts are without the original 1,000-class ImageNet output, which we replace.

[↑ Back to index](#index)

---

## 5. Adding the Patient Details (Fusion)

**Version B** of every model adds a small network for the patient details, joined to the image model (**fusion**):

```
 ECG image (512 × 256 px) ──► Image model ──────────────► 256–4,096 numbers ─┐
                                                                            ├─► join ─► 128 ─► 4 class scores
 Patient details (12 values ──► Small network: 64 ─► 32 ──► 32 numbers ─────┘
  + 4 "was missing" flags)
```

**Patient details used (12):** age, sex, height, weight, heart rate, PR, QRS, QT, QTc intervals, P / R / T axes.

**Preparing the details:**
- **Scaling:** all values are put on a similar scale (age ~60 and QT ~400 would otherwise not be comparable).
- **Missing values:** filled with the typical (median) value, plus a 0/1 **"was missing" flag**, so the model knows it was guessed.
  (A missing PR interval is itself a clue – it often means no normal P wave, as in atrial fibrillation.)

Both parts are trained **together**, so the model learns how to combine "what the ECG looks like" with "who the patient is".
**Version A** is the same model without the details part – comparing A and B shows whether the details help.

[↑ Back to index](#index)

---

## 6. How a Model Learns (Training)

```
 show a batch of ECGs ──► model guesses ──► compare with correct answers ──► adjust the model a little ──► repeat
```

| Term | Meaning |
|---|---|
| **Parameter** | One number inside the model that is adjusted during training (millions of them) |
| **Batch** | A small group of ECGs shown together (we use 32) |
| **Epoch** | One full pass over all training ECGs (we use up to 25–30) |
| **Loss** | A score of how wrong the guesses are – training tries to make it smaller |
| **Learning rate** | How big each adjustment is. Too big: unstable. Too small: very slow |
| **Class weights** | Mistakes on rare classes (MI) count more, so the model doesn't just answer "Normal" for everything |
| **Augmentation** | Small random changes to training images (slight shift, zoom, contrast) so the model doesn't rely on exact pixel positions. No flipping – ECG time runs left to right |
| **Overfitting** | The model memorises the training ECGs instead of learning general patterns – great on training data, poor on new data |
| **Validation set** | ECGs not used for training, checked after every epoch to see real progress |
| **Early stopping** | Keep the epoch with the best validation score, and stop when it no longer improves – protects against overfitting |

[↑ Back to index](#index)

---

## 7. How We Measure the Models

All scores are measured **once**, on the **test set** – ECGs from patients the model has never seen.

Example – out of 100 ECGs that are truly MI, the model says MI for 70; it also wrongly says MI for 30 others:

| Score | Question it answers | Example |
|---|---|---|
| **Accuracy** | Out of all ECGs, how many were right? | Can look good even if MI is always missed, because NP is so common |
| **Precision** | When the model says MI, how often is it right? | 70 / (70 + 30) = **70%** |
| **Recall** (sensitivity) | Out of all real MI cases, how many did it find? | 70 / 100 = **70%** – the most important for patient safety |
| **F1-score** | One number balancing precision and recall | 70% |
| **Macro F1** (our main score) | Average F1 of the 4 classes – each class counts equally | Rare MI matters as much as common NP |

**Confusion matrix** – a table of true class (rows) against predicted class (columns). The diagonal = correct answers;
everything else shows which classes get mixed up (we expect MI ↔ HMI the most).

**Model size and speed** – parameters, file size and time per image on a normal laptop CPU, to support the
**low-cost hardware** point.

[↑ Back to index](#index)

---

## 8. Glossary

| Term | Simple meaning |
|---|---|
| CNN | Convolutional Neural Network – a model that reads images with sliding filters |
| Filter | A small learned pattern detector |
| Feature vector | The list of numbers summarising what the model found in the image |
| Backbone | The image model part (CNN) of the full model |
| Pretrained / transfer learning | Starting from a model that already learned general image skills on ImageNet |
| Fine-tuning | Continuing the training of a pretrained model on our own data |
| Fusion | Joining the image part and the patient-details part into one model |
| Softmax | Turns the final scores into probabilities that add up to 100% |
| Parameters | The numbers a model learns; more parameters = bigger model |
| GPU | Graphics card – trains models many times faster than a normal processor (CPU) |

[↑ Back to index](#index)

---

## Summary
Each model slides learned filters over the ECG image to find wave patterns, from simple lines to full heart-attack signs;
version B also reads the patient details and joins both in one decision. Four models start from ImageNet knowledge,
the Baseline CNN starts from zero, and all are judged mainly by macro F1 on unseen patients.

[↑ Back to index](#index)
