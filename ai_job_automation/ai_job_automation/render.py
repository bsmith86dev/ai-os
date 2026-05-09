from pathlib import Path
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.pagesizes import LETTER
from docx import Document

class ResumeRenderer:
    def __init__(self, output_dir: Path):
        self.output_dir = output_dir
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def render_pdf_from_text(self, text_path: Path) -> Path:
        out = self.output_dir / (text_path.stem + ".pdf")
        styles = getSampleStyleSheet()
        doc = SimpleDocTemplate(out, pagesize=LETTER, leftMargin=54, rightMargin=54, topMargin=54, bottomMargin=54)
        story = []
        for line in text_path.read_text().splitlines():
            if not line.strip():
                story.append(Spacer(1, 10))
                continue
            if line.strip().isupper() and len(line.strip()) <= 40:
                story.append(Paragraph(line.strip(), styles["Heading2"]))
            else:
                safe = line.replace("&","&amp;").replace("<","&lt;").replace(">","&gt;")
                story.append(Paragraph(safe, styles["Normal"]))
        doc.build(story)
        return out

    def render_docx_from_text(self, text_path: Path) -> Path:
        out = self.output_dir / (text_path.stem + ".docx")
        doc = Document()
        for line in text_path.read_text().splitlines():
            if not line.strip():
                doc.add_paragraph("")
                continue
            if line.strip().isupper() and len(line.strip()) <= 40:
                doc.add_heading(line.strip(), level=2)
            elif line.strip().startswith(("-", "*")):
                doc.add_paragraph(line.strip().lstrip("-* ").strip(), style="List Bullet")
            else:
                doc.add_paragraph(line.strip())
        doc.save(out)
        return out
