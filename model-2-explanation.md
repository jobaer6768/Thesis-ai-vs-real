# Explanation of Model-2: Hybrid AI Detection Pipeline

This document explains exactly how `model-2.py` works, the architecture of the system, and what each output file represents. This is designed to be used in your thesis.

## 1. The "Hybrid" Concept
Amader model-ti "Hybrid" karon eti tinta alada technique combine kore:
1.  **Image Processing (IP):** ELA abong FFT babohar kore chhobir ghoroter/mathematical problem ber kora hoy.
2.  **Deep Learning (DL):** EfficientNet-B0 backbone babohar kore chhobi theke complexity shikha hoy.
3.  **Explainable AI (XAI):** Grad-CAM++ babohar kore model-er decision-ke visually justify kora hoy.

---

## 2. Code Breakdown (Step-by-Step)

### A. Dataset Loading (`AIvsRealDataset`)
- Ei class-ti `data-1` folder theke chhobi gulo load kore.
- `Real` folder theke chhobi nile seta-ke **0** (Real) label dey.
- `AI` folder theke chhobi nile seta-ke **1** (Fake/AI) label dey.

### B. Image Processing Modules
- **ELA (Error Level Analysis):** Chhobita-ke JPEG format-e low quality-te re-save kore difference ber kora hoy. AI images-e eita uniform pattern dekhay, kintu real images-e irregular artifacts thake.
- **FFT (Fast Fourier Transform):** Chhobita-ke frequency domain-e niye jaoyaa hoy. AI chhobite onek shomoy grid patterns ba unnatural spikes thake frequency-te ja FFT-te dhora pore.

### C. The Model (`EfficientNet-B0`)
- Amra **EfficientNet-B0** babohar korchi. Eti Google-er ekta khub advanced CNN architecture.
- Eti **Pretrained** (ImageNet data-e agei train kora), tai eti khub druto feature chinhte pare.
- Amra shudhu last layer-ti change korechi jeno eti 2-ti class (Real ba AI) bolte pare.

### D. Training Loop
- Model-ti 10 bar (Epochs) puro dataset-ti scan kore.
- **AdamW Optimizer** abong **CosineAnnealing Scheduler** babohar kora hoyeche jeno model-er learning process khub smooth hoy.
- Shobcheye bhalo (Best) model-ti weight file `model_2.pth` e save hoye thake.

---

## 3. Outputs Explained (What to put in your Thesis)

Shob output figures `./output` folder-e save hoy. 

### 1. `training_history.png`
- Ekhane duita graph thake: Loss abong Accuracy.
- **Trend:** Loss niche namle abong Accuracy upore uthle bujha jay model shikhche. 

### 2. `confusion_matrix.png`
- Eti ekti table ja dekhay model koyti chhobi correctly predict koreche abong koyti vul.
- **TP (True Positive):** AI chhobi-ke AI boleche.
- **TN (True Negative):** Real chhobi-ke Real boleche.
- **FP (False Positive):** Real chhobi-ke vul kore AI boleche.
- **FN (False Negative):** AI chhobi-ke vul kore Real boleche.

### 3. `roc_curve.png` (AUC Score)
- **AUC score** (e.g., 0.93) dekhay model-er distinction power koto bhalo. Eti 1.00 er joto kachakachi hobe, apnar thesis er result toto better.

### 4. `misclassified_FP.png` & `misclassified_FN.png`
- **Thesis-er shobcheye important visual:** Ekhane model jei chhobi gulo vul koreche segulo thake. 
- Ekti row-te tinta column thake: **Original Image | Grad-CAM++ Heatmap | ELA Image**.
- **Grad-CAM++ (XAI):** Red color er heatmap dekhay model chhobir thik kon jaygata dekhe vul prediction niyeche. Eti apnar explainability section-e dorkar hobe.

### 5. `gradcam_correct_examples.png`
- Model thikvabe ki dekhe AI chhob chinhte parlo, seta Grad-CAM++ heatmap Overlay-er maddhome dekhano hoy.

---

## 4. Key Metrics Final
- **Accuracy:** ~85.5% (Amra pray 85% thik results pachhi).
- **AUC-ROC:** ~0.93 (Excellent classification power).

Apne model-2.py file-er variable gulo change kore result aro improve korte paren!
