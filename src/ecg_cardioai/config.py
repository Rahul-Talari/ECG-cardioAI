"""Project-wide settings in one place: classes, labelling rules, data split, patient details,
image sizes and training settings. Other files read their settings from here."""

# ----------------------------------------------------------------------------- classes
# The 4 classes the model chooses from. Their order gives each class its number
# (AH = 0, MI = 1, HMI = 2, NP = 3), so never change the order.
CLASSES = ["AH", "MI", "HMI", "NP"]
CLASS_NAMES = {
    "AH": "Abnormal Heartbeat",
    "MI": "Myocardial Infarction",
    "HMI": "History of Myocardial Infarction",
    "NP": "Normal Person",
}

# ----------------------------------------------------------------------------- labelling rules
# PTB-XL "scp_codes" are statements written by cardiologists. Rules (checked in this order):
#   MI  : an MI statement + infarction stage I, I-II or II   (recent heart attack)
#   HMI : an MI statement + infarction stage III              (old, healed heart attack)
#   AH  : an arrhythmia statement and no MI statement
#   NP  : only "NORM" (normal ECG) and "SR" (normal sinus rhythm)
# Everything else (other diseases, stage II-III or unknown, ...) is not used.
# Infarction stage as written in PTB-XL ("Stadium" is German for stage).
MI_STAGES = {"Stadium I", "Stadium I-II", "Stadium II"}
HMI_STAGES = {"Stadium III"}

# Arrhythmia statements that make an ECG "AH".
AH_CODES = {
    "AFIB",   # atrial fibrillation
    "AFLT",   # atrial flutter
    "SVTAC",  # supraventricular tachycardia
    "PSVT",   # paroxysmal supraventricular tachycardia
    "SVARR",  # supraventricular arrhythmia
    "BIGU",   # bigeminal pattern
    "TRIGU",  # trigeminal pattern
    "PVC",    # ventricular premature complex (extra beat)
    "PAC",    # atrial premature complex (extra beat)
}
# Statements allowed for a normal ECG.
NP_CODES = {"NORM", "SR"}

# ----------------------------------------------------------------------------- split
# PTB-XL divides the ECGs into 10 groups ("folds"). We use the official choice:
#   train      – the model learns from these
#   validation – checked after every epoch, to pick the best version of the model
#   test       – used only once, at the very end, for the final scores
# All ECGs of one patient are in the same fold, so the model is always tested on new patients.
TRAIN_FOLDS = [1, 2, 3, 4, 5, 6, 7, 8]
VAL_FOLDS = [9]
TEST_FOLDS = [10]

# ----------------------------------------------------------------------------- patient details
# Only values printed on a standard ECG report or known about the patient, so the
# Streamlit app can ask the user for exactly the same inputs.
# Never used as input (they give away the answer): scp_codes, report, infarction_stadium,
# extra_beats, medical history; also device/site/nurse/date (shortcuts, not medicine).
PATIENT_FEATURES = {
    # name in our tables : (source, column, unit, description)
    # source "ptbxl" = PTB-XL patient table; "12sl" = PTB-XL+ measurements made by
    # the GE 12SL program (the numbers printed at the top of an ECG report)
    "age":        ("ptbxl", "age", "years", "Age"),
    "sex":        ("ptbxl", "sex", "0 = male, 1 = female", "Sex"),
    "height":     ("ptbxl", "height", "cm", "Height"),
    "weight":     ("ptbxl", "weight", "kg", "Weight"),
    "heart_rate": ("12sl", "HR_Ventr_Global", "bpm", "Heart rate"),
    "pr":         ("12sl", "PR_Int_Global", "ms", "PR interval"),
    "qrs":        ("12sl", "QRS_Dur_Global", "ms", "QRS duration"),
    "qt":         ("12sl", "QT_Int_Global", "ms", "QT interval"),
    "qtc":        ("12sl", "QT_IntCorr_Global", "ms", "QTc interval (corrected QT)"),
    "p_axis":     ("12sl", "P_AxisFront_Global", "degrees", "P axis"),
    "r_axis":     ("12sl", "R_AxisFrontal_Global", "degrees", "R (QRS) axis"),
    "t_axis":     ("12sl", "T_AxisFront_Global", "degrees", "T axis"),
}
FEATURE_NAMES = list(PATIENT_FEATURES)  # just the 12 names, in this order
AGE_MAX = 90  # PTB-XL stores ages above 89 as 300 (privacy); we cap them at 90

# ----------------------------------------------------------------------------- ECG signal and image
# The 12 leads = 12 views of the same heartbeat, from different angles on the body.
LEADS = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]  # PTB-XL order
SAMPLING_RATE = 100        # 100 measurements per second (PTB-XL "records100")
RENDER_SIZE = (500, 1000)  # stored image (height, width) in pixels
IMAGE_SIZE = (256, 512)    # model input (height, width); keeps the report's 1:2 shape

# Average colour and spread of the ImageNet photos the pretrained models learned from.
# Our images are adjusted with these numbers so they look "familiar" to those models.
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

# ----------------------------------------------------------------------------- training
# Recommended settings per model (used by the notebooks and train_local.py).
#   epochs      – most passes over all training images
#   batch_size  – images the model looks at before each small update
#   lr          – learning rate: how big each update is (for the new layers we add)
#   backbone_lr – learning rate for the pretrained part; smaller, so it keeps what it already knows
#   patience    – stop early if the validation score has not improved for this many epochs
# The Baseline CNN starts from zero (not pretrained), so both learning rates are the same.
MODEL_SETTINGS = {
    "baseline_cnn":    dict(epochs=30, batch_size=32, lr=1e-3, backbone_lr=1e-3, patience=8),
    "squeezenet":      dict(epochs=25, batch_size=32, lr=1e-3, backbone_lr=2e-4, patience=6),
    "alexnet":         dict(epochs=25, batch_size=32, lr=1e-3, backbone_lr=5e-5, patience=6),
    "resnet18":        dict(epochs=25, batch_size=32, lr=1e-3, backbone_lr=1e-4, patience=6),
    "efficientnet_b0": dict(epochs=25, batch_size=32, lr=1e-3, backbone_lr=3e-4, patience=6),
}
