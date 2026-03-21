from fpdf import FPDF
import os

pdf = FPDF()
pdf.add_page()
pdf.set_font("Arial", size=12)

with open("rules.txt", "r") as f:
    for line in f:
        pdf.cell(200, 10, txt=line.strip(), ln=1)

pdf.output("rules.pdf")
print("rules.pdf generated successfully.")
