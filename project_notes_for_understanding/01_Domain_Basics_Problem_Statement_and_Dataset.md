# Domain Basics, Problem Statement and Dataset

## Index

- [Part 1 – Domain Basics](#part-1--domain-basics)
  - [1.1 How the Heart Works](#11-how-the-heart-works)
  - [1.2 What Is an ECG](#12-what-is-an-ecg)
  - [1.3 One Heartbeat on an ECG](#13-one-heartbeat-on-an-ecg)
  - [1.4 Leads – 12 Views of the Heart](#14-leads--12-views-of-the-heart)
  - [1.5 ECG Report Layout](#15-ecg-report-layout)
  - [1.6 The 4 Classes](#16-the-4-classes)
    - [1.6.1 What Each Class Looks Like (Real ECGs)](#161-what-each-class-looks-like-real-ecgs)
  - [1.7 Why MI vs HMI Is the Hardest Pair](#17-why-mi-vs-hmi-is-the-hardest-pair)
  - [1.8 Why This Project Matters](#18-why-this-project-matters)
- [Part 2 – Project Definition](#part-2--project-definition)
  - [2.1 Project Title](#21-project-title)
  - [2.2 Problem Statement](#22-problem-statement)
  - [2.3 Ideal Inputs for Better Prediction](#23-ideal-inputs-for-better-prediction)
  - [2.4 Output – 4 Classes](#24-output--4-classes)
  - [2.5 Open-Source Dataset Research](#25-open-source-dataset-research)
  - [2.6 Final Dataset – PTB-XL + PTB-XL+](#26-final-dataset--ptb-xl--ptb-xl)
    - [2.6.1 Model Inputs](#261-model-inputs)
    - [2.6.2 Classes](#262-classes-derived-from-ptb-xl-labels)
    - [2.6.3 Links and Citations](#263-links-and-citations)
  - [2.7 Models](#27-models)

## Part 1 – Domain Basics

[↑ Back to index](#index)

### 1.1 How the Heart Works
The heart is a pump. Each beat is started by a small electrical signal that spreads through the heart muscle and makes it squeeze.

[↑ Back to index](#index)

### 1.2 What Is an ECG
A test that records this electrical signal using stickers (electrodes) placed on the chest, arms and legs. It is quick (about 10 seconds), painless and cheap, so it is the first test doctors do for heart problems. The result is printed as wavy lines on grid paper.

[↑ Back to index](#index)

### 1.3 One Heartbeat on an ECG
Every normal heartbeat produces a repeating electrical pattern:

**P → QRS → ST → T**

```
                  R
                 /\
       P        /  \              T
      /\       /    \            /\
_____/  \_____Q      \  ________/  \_______
                      \/
                      S
                       <------>
                      ST segment
```

| Part | What happens |
|---|---|
| **P wave** | Upper chambers (atria) get an electrical signal and squeeze blood into the lower chambers. |
| **QRS complex** | Lower chambers (ventricles) get an electrical signal and squeeze blood out to the body and lungs. |
| **ST segment** | Ventricles are still electrically activated after squeezing. |
| **T wave** | Ventricles electrically reset and prepare for the next heartbeat. |

Doctors examine 3 things:
1. **Timing (Rhythm)** – Are beats evenly spaced or irregular?
2. **Speed (Heart Rate)** – How many beats per minute? Normal resting adult heart rate is generally 60–100 BPM.
3. **Shape (Waveform)** – Do P, QRS and T waves look normal? Abnormal patterns may indicate electrical problems or heart damage.

[↑ Back to index](#index)

### 1.4 Leads – 12 Views of the Heart
- **ECG** = records the electrical activity of the heart.
- **Lead** = one electrical viewpoint of the heart.
- **12 leads** = 12 different viewpoints – not 12 physical cameras or 12 electrodes. (A standard ECG uses 10 electrodes; the machine combines their signals into 12 viewpoints.)

An ECG uses 12 leads to observe the electrical activity of the heart from 12 different angles:
- Each lead captures the heart's electrical activity from a different viewpoint.
- Some leads observe the front, others the sides or bottom of the heart.
- If a particular heart region is damaged, the leads looking at that region may show abnormal patterns.

The heart has different walls (front, bottom, side), and each group of leads watches one of them:

| Leads | Which part of the heart they watch |
|---|---|
| II, III, aVF | Bottom wall |
| V1, V2, V3, V4 | Front wall |
| I, aVL, V5, V6 | Left side wall |

*(aVR looks at the heart from an unusual angle and is rarely used for this.)*

![12-lead ECG: which leads watch which wall of the heart](images/ecg_leads_heart_walls.svg)

**Why it matters for us:** in a heart attack (MI), usually only one wall is damaged, so the warning sign appears only in the leads watching that wall. That is why doctors – and our models – look at all 12 leads together.

[↑ Back to index](#index)

### 1.5 ECG Report Layout
- 12 leads arranged in a **3 × 4 grid**, 2.5 seconds each
- 1 long **rhythm strip** at the bottom (lead II, 10 seconds) to check whether the beats come at a regular pace
- **Grid paper:** left to right = time, up and down = signal strength. Doctors count the small squares to measure the waves.

[↑ Back to index](#index)

### 1.6 The 4 Classes

| Code | Name | What it means | What it looks like on the ECG |
|---|---|---|---|
| **NP** | Normal Person | Healthy heart | Even spacing, normal speed, normal wave shapes, flat ST |
| **AH** | Abnormal Heartbeat (arrhythmia) | Electrical "timing" problem: beats too fast, too slow or irregular | Uneven spacing between beats, extra/early beats, or missing P waves |
| **MI** | Myocardial Infarction (heart attack) | Heart attack happening now: a blocked artery stops blood reaching part of the muscle | ST segment raised or lowered in the leads facing the damaged area |
| **HMI** | History of MI (old heart attack) | Heart attack in the past; the damaged muscle healed into a scar | ST back to normal, but deep downward Q waves remain as a lasting "scar mark" |

#### 1.6.1 What Each Class Looks Like (Real ECGs)
Real examples from our dataset (PTB-XL), each confirmed by a cardiologist's report. Leads II and III both watch the **bottom wall** of the heart, so the MI and HMI examples (both bottom-wall heart attacks) show their signs there.

<p align="center">
  <img src="images/class_NP_normal_person.png" alt="NP – normal ECG" width="100%">
</p>

<p align="center">
  <img src="images/class_AH_abnormal_heartbeat.png" alt="AH – irregular heartbeat (atrial fibrillation)" width="100%">
</p>

<p align="center">
  <img src="images/class_MI_myocardial_infarction.png" alt="MI – heart attack happening now (raised ST segment)" width="100%">
</p>

<p align="center">
  <img src="images/class_HMI_history_of_mi.png" alt="HMI – old heart attack (deep Q wave scar)" width="100%">
</p>

*Source: PTB-XL v1.0.3 records 00010, 14221, 02993, 10157 (PhysioNet, CC BY 4.0). 6 seconds of leads II and III shown for each.*

**Easy way to remember:**
- **AH** = a timing problem (the beat pattern is wrong)
- **MI** = fresh damage (the ST segment is wrong)
- **HMI** = old healed damage (a Q-wave scar is left behind)
- **NP** = everything normal

[↑ Back to index](#index)

### 1.7 Why MI vs HMI Is the Hardest Pair
Both are the same disease at different times. On an ECG an old scar and a fresh injury can look similar. Doctors use extra information (blood test, chest pain, time of symptoms) to be sure. This is why we tested whether patient details help the prediction.

**Result (after training):** recent MI was indeed the hardest class (F1 ≈ 0.4–0.5); the best model found 9 of 21 test MI cases and read 8 of the others as HMI. The patient details we could use (age, sex, size, intervals) gave no clear gain – the blood test and symptoms that really separate MI from HMI are not in any free dataset.

[↑ Back to index](#index)

### 1.8 Why This Project Matters
- Heart disease is the world's leading cause of death (about 17.9 million deaths a year, WHO).
- Doctors read ECGs by eye, which takes time and expertise that is not always available.
- Our models learn these visual patterns from ECG images (plus patient details) to help sort ECGs faster and support doctors' decisions.
- It is a support tool for research, **not a replacement for a doctor**.

---

[↑ Back to index](#index)

## Part 2 – Project Definition

[↑ Back to index](#index)

### 2.1 Project Title
> **Multimodal Deep Learning for Multi-Class Cardiovascular Abnormality Classification Using ECG Images and Patient Attributes**

*Updated from the Review-0 title ("Deep Learning Approach for Multi-Class Cardiovascular Abnormality Classification Using ECG Images") because the project now uses patient details together with the ECG image. "Multimodal" = the model learns from two kinds of data at once.*

[↑ Back to index](#index)

### 2.2 Problem Statement
- **Background:** Cardiovascular (heart) diseases are the world's leading cause of death. The ECG is the first, quickest and cheapest heart test, but reading it needs a trained doctor, takes time, and expert readers are not always available.
- **Problem:** Several heart conditions look similar on an ECG – especially a heart attack happening now (MI) and an old, healed heart attack (HMI). Judging from the ECG image alone, without basic patient information, can lead to mistakes.
- **Objective:** Build and compare deep learning models that take a **12-lead ECG image together with basic patient details** and classify the patient into one of **4 classes**: AH, MI, HMI or NP.
- **Scope:**
  - Models: Baseline CNN, ResNet-18, EfficientNet-B0, ConvNeXt-Tiny – see [02_Model_Research_and_Selection.md](02_Model_Research_and_Selection.md)
  - Each model trained **with and without** patient details, to measure how much the details help
  - Evaluation: accuracy, precision, recall, F1-score, confusion matrix, model size and speed
  - Delivered as training notebooks (Google Colab) + a Streamlit app
  - A research / decision-support tool – **not** a replacement for a doctor

[↑ Back to index](#index)

### 2.3 Ideal Inputs for Better Prediction
The **ideal** inputs, before checking what open datasets actually provide:

| # | Input | Type | Why it helps |
|---|---|---|---|
| 1 | **12-lead ECG image** | Image | Main input: shows rhythm (AH), ST changes (MI) and Q-wave scars (HMI) |
| 2 | Age and sex | Patient details | Heart disease risk rises with age and differs between men and women |
| 3 | Height, weight | Patient details | Body size affects ECG wave size and heart-disease risk |
| 4 | Machine measurements | ECG numbers | Heart rate, PR / QRS / QT intervals; especially useful for AH (irregular beats) |
| 5 | Troponin blood test | Lab test | Strongest sign of a heart attack happening now; best way to separate MI from HMI |
| 6 | Symptoms | Clinical | Chest pain, breathlessness. Fresh chest pain points to MI; none points to HMI or NP |
| 7 | Risk factors | Clinical | Blood pressure, diabetes, smoking, cholesterol |
| 8 | Previous ECG of the same patient | Image | Doctors compare old and new ECGs to spot new changes |

> ⚠️ **Not used as an input:** medical history "had a heart attack before". It *is* the answer for HMI, so the model would simply copy it instead of learning from the ECG (this is called *label leakage*).

[↑ Back to index](#index)

### 2.4 Output – 4 Classes
For every patient the model gives **exactly one** of 4 classes, with a confidence score for each:

| Code | Class | Meaning |
|---|---|---|
| **AH** | Abnormal Heartbeat | Irregular, too fast or too slow heartbeat (arrhythmia) |
| **MI** | Myocardial Infarction | Heart attack happening now |
| **HMI** | History of Myocardial Infarction | Old, healed heart attack (scar) |
| **NP** | Normal Person | Healthy heart |

[↑ Back to index](#index)

### 2.5 Open-Source Dataset Research
**Rule 1 – only completely free, open datasets.**
**Rule 2 – the ECG and the patient details must belong to the same patient** (details from one dataset cannot be attached to ECGs from another).

Sources checked: Mendeley Data, PhysioNet, Kaggle, UCI, Zenodo, Figshare, recent research papers.

| # | Dataset | Source | Size | Records | Patient details | Our 4 classes | Verdict |
|---|---|---|---|---|---|---|---|
| 1 | ECG Images of Cardiac Patients (cited in report) | Mendeley | 615 MB | 928 images (491 unique) | None | All 4 | ❌ Rejected: 47% duplicates, only 30 MI, no patient details |
| 2 | **PTB-XL** | PhysioNet | 3.0 GB | 21,799 ECGs, 18,869 patients | Age, sex, height, weight | All 4 (derived) | ✅ **Selected:** largest real, free, cardiologist-labelled dataset |
| 3 | **PTB-XL+** (add-on to #2) | PhysioNet | 2.0 GB | Same as #2 | Heart rate, PR/QRS/QT intervals | – | ✅ **Selected:** adds machine measurements |
| 4 | PTB Diagnostic | PhysioNet | 1.7 GB | 549 ECGs, 290 patients | Age, sex, smoking, diabetes, blood pressure | 3 of 4 (few AH) | 🟡 Optional side experiment: too small for main model |
| 5 | MIMIC-IV-ECG Demo + Clinical Demo | PhysioNet | 92 MB | 659 ECGs, 92 patients | Blood tests, blood pressure, diagnoses | Derivable | ❌ Rejected: too few patients |
| 6 | MIMIC-IV-ECG (full) | PhysioNet | Large | ~800,000 ECGs, ~160,000 patients | Full hospital records incl. lab tests | Derivable | ❌ Rejected: not fully free (credentialed access + ethics course) |
| 7 | UCI Heart Disease | UCI / Kaggle | Small | 303 patients | Chest pain, blood pressure, cholesterol, blood sugar | No (yes/no) | ❌ Rejected: no ECG signal or image |
| 8 | ECG + PPG Features for MI | Kaggle | – | 5,000 records | Smoking, diabetes | No | ❌ Rejected: synthetic data, no ECG images |
| 9 | CODE-II | Research (Brazil) | Large | 2.7M ECGs, 2.09M patients | Smoking, diabetes, hypertension | Unclear | ❌ Rejected: access by request only |

**Conclusion:** no free dataset combines 12-lead ECGs + blood tests / symptoms / risk factors + our 4 classes at a useful size. **PTB-XL (+ PTB-XL+)** gives the best balance of size, real patient data, label quality and free access.

[↑ Back to index](#index)

### 2.6 Final Dataset – PTB-XL + PTB-XL+
> **PTB-XL v1.0.3 + PTB-XL+ v1.0.1** (PhysioNet, free, CC BY 4.0)
> Every notebook, model and the Streamlit app use this dataset only.

- 21,799 real 12-lead ECGs (10 seconds each) from 18,869 patients, labelled by up to two cardiologists
- ECGs are stored as signals → we draw each one as a 12-lead ECG report image
- Comes with an **official patient-wise split** (folds 1–8 train, 9 validation, 10 test), so no patient appears in two groups

#### 2.6.1 Model Inputs

Final inputs (only values printed on a normal ECG report, so the app can ask for the same ones):

| Input | Coverage | Source | Most useful for |
|---|---|---|---|
| 12-lead ECG image | 100% | PTB-XL signals, drawn as an image | All classes |
| Age, sex | 100% | PTB-XL | General risk |
| Height, weight | 32% / 43% (missing values filled + flagged) | PTB-XL | General risk |
| Heart rate, QRS, QT, QTc, R axis, T axis | ~100% (T axis missing values flagged) | PTB-XL+ (GE 12SL) | AH, general |
| PR interval, P axis | ~89% (often missing in arrhythmias; filled + flagged) | PTB-XL+ (GE 12SL) | AH |

*Per-lead Q-wave and ST-segment values were considered but not used: they are not printed on a normal report, so a user of the app could not type them in.*

#### 2.6.2 Classes (derived from PTB-XL labels)

| Class | ECGs | Patients | Rule used |
|---|---|---|---|
| NP | 7,252 | 6,836 | Only "normal ECG" and "sinus rhythm" statements |
| AH | 1,897 | 1,663 | Arrhythmia statement (e.g. atrial fibrillation, extra beats) and no MI |
| HMI | 949 | 910 | MI with infarction stage III (old) |
| MI | 238 | 205 | MI with infarction stage I, I–II or II (recent) |

10,336 ECGs in total. MI ECGs with an unknown or in-between stage (II–III) are not used.

*Infarction stages: I = acute, II = recent, III = old – still to be confirmed against the PTB-XL paper.*

#### 2.6.3 Links and Citations
- PTB-XL: https://physionet.org/content/ptb-xl/1.0.3/ – Wagner et al., *PTB-XL, a large publicly available electrocardiography dataset*, Scientific Data, 2020
- PTB-XL+: https://physionet.org/content/ptb-xl-plus/1.0.1/ – Strodthoff et al., *PTB-XL+, a comprehensive electrocardiographic feature dataset*, Scientific Data, 2023

[↑ Back to index](#index)

### 2.7 Models
Baseline CNN, ResNet-18, EfficientNet-B0, and ConvNeXt-Tiny (added later); AlexNet and SqueezeNet were dropped – full research and selection in [02_Model_Research_and_Selection.md](02_Model_Research_and_Selection.md), training plan in [03_Model_Training_Plan.md](03_Model_Training_Plan.md).

[↑ Back to index](#index)
