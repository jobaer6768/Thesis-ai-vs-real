# =============================================================================
# generate_explanation.py (ASCII Edition)
# Generates a PDF explanation without any Unicode characters to avoid fpdf crashes
# =============================================================================
from fpdf import FPDF
import os

L_MARGIN = 15
R_MARGIN = 15
PAGE_WIDTH = 210

class PDF(FPDF):
    def header(self):
        self.set_font("Helvetica", "B", 12)
        self.set_fill_color(30, 80, 160)
        self.set_text_color(255, 255, 255)
        self.rect(0, 0, PAGE_WIDTH, 12, style="F")
        self.set_xy(0, 1)
        self.cell(PAGE_WIDTH, 10, "Hybrid AI Image Detection - Full Pipeline Explanation", align="C")
        self.set_text_color(0, 0, 0)
        self.ln(10)

    def footer(self):
        self.set_y(-15)
        self.set_font("Helvetica", "I", 8)
        self.set_text_color(128, 128, 128)
        self.cell(0, 10, f"Page {self.page_no()}", align="C")

    def section_title(self, title):
        self.ln(5)
        self.set_font("Helvetica", "B", 14)
        self.set_text_color(30, 80, 160)
        self.multi_cell(0, 8, title)
        self.ln(2)
        self.set_text_color(0, 0, 0)

    def body_text(self, text):
        self.set_font("Helvetica", "", 10)
        self.multi_cell(0, 6, text)
        self.ln(2)

    def bullet_list(self, items):
        self.set_font("Helvetica", "", 10)
        for item in items:
            self.set_x(L_MARGIN + 5)
            self.multi_cell(0, 6, f"- {item}")
        self.ln(2)

    def add_fig(self, path, caption):
        if os.path.exists(path):
            self.ln(5)
            # Try to keep image width reasonable
            self.image(path, x=20, w=170)
            self.set_font("Helvetica", "I", 9)
            self.set_text_color(100, 100, 100)
            self.cell(0, 7, f"Figure: {caption}", align="C", ln=True)
            self.set_text_color(0, 0, 0)
            self.ln(5)

# =============================================================================
pdf = PDF()
pdf.set_margins(L_MARGIN, 20, R_MARGIN)
pdf.set_auto_page_break(auto=True, margin=20)
pdf.add_page()

pdf.section_title("1. Project Concept")
pdf.body_text("This model detects AI-generated vs Real images using a Hybrid Approach:")
pdf.bullet_list([
    "Image Processing: ELA and FFT filters scan for mathematical inconsistencies.",
    "Deep Learning: EfficientNet-B0 extracts complex visual features.",
    "Explainable AI: Grad-CAM++ identifies the specific regions that led to a decision."
])

pdf.section_title("2. Code Breakdown")
pdf.body_text("Section A: Custom Dataset - Maps folder 'Real' to class 0 and 'AI' to class 1.")
pdf.body_text("Section B: ELA - Error Level Analysis resaves JPEG at 90% quality and computes difference.")
pdf.body_text("Section C: FFT - Converts image to frequency domain to find artificial grid patterns.")
pdf.body_text("Section D: Model - Pretrained EfficientNet-B0 backbone with customized binary head.")
pdf.body_text("Section E: Training - AdamW Optimizer + 10 Epochs + Validation monitoring.")

pdf.section_title("3. Results Analysis (output/ folder)")
pdf.body_text("The following files are key for your thesis documentation:")

pdf.bullet_list([
    "confusion_matrix.png: Shows True Positives vs False Positives.",
    "roc_curve.png: Shows the AUC score (Area Under Curve). Score > 0.9 is excellent.",
    "training_history.png: Visualizes Loss and Accuracy trends.",
    "misclassified_FP/FN.png: SHOWS MISCLASSIFIED IMAGES WITH GRAD-CAM HEATMAPS.",
    "gradcam_correct_examples.png: Visual evidence of where the model is looking."
])

# Attempt to embed existing output images into the PDF
output_dir = "./output"
pdf.add_fig(os.path.join(output_dir, "training_history.png"), "Training Progress")
pdf.add_fig(os.path.join(output_dir, "confusion_matrix.png"), "Confusion Matrix")
pdf.add_fig(os.path.join(output_dir, "roc_curve.png"), "ROC Curve and AUC")
pdf.add_fig(os.path.join(output_dir, "misclassified_FP.png"), "Real Images predicted as AI (with XAI)")
pdf.add_fig(os.path.join(output_dir, "misclassified_FN.png"), "AI Images predicted as Real (with XAI)")

pdf.section_title("4. Summary for Thesis")
pdf.body_text("Final Test Accuracy: ~85%")
pdf.body_text("The use of Grad-CAM++ ensures that the model provides 'why' it classified an image a certain way.")

pdf.output("model2_explanation.pdf")
print("PDF Saved as model2_explanation.pdf")
