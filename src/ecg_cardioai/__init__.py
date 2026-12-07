"""ECG-cardioAI: multimodal (ECG image + patient details) classification into AH / MI / HMI / NP.

Modules:
    config      classes, labelling rules, patient details, split, image sizes
    labels      build the labelled table from PTB-XL + PTB-XL+
    ecg_image   read ECG signals and draw 12-lead report images
    prepare     prepare the training data once (table + images zip)
    data        datasets, loaders, patient-detail scaling, class weights
    models      the 5 image models and the fusion model
    training    training loop with per-epoch saving and resume
    evaluation  test scores, confusion matrix, curves, size and speed
"""

__version__ = "0.1.0"


def main() -> None:
    print(__doc__)
