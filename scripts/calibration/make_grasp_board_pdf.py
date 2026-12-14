#!/usr/bin/env python3
"""Print-ready A4 calibration sheet; requires reportlab and generated board PNG."""
from pathlib import Path
from reportlab.pdfgen import canvas
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import mm

ROOT = Path(__file__).resolve().parents[2]


def main():
    image = ROOT / 'output/calibration/charuco_8x7_20mm.png'
    output = ROOT / 'output/pdf/grasp_charuco_A4_20mm.pdf'
    output.parent.mkdir(parents=True, exist_ok=True)
    c = canvas.Canvas(str(output), pagesize=A4)
    c.setTitle('Robot grasp calibration - A4 - 20 mm ChArUco')
    c.setFont('Helvetica-Bold', 15)
    c.drawString(25*mm, 274*mm, 'Camera calibration - PRINT AT 100%')
    c.setFont('Helvetica', 10)
    for y, text in [(263, 'A4 portrait / Actual size / Disable Fit to page'),
                    (255, 'ChArUco: 8 x 7 squares, 20 mm per square, DICT_4X4_50'),
                    (247, 'Marker size: 14 mm. Full pattern: 160 x 140 mm.')]:
        c.drawString(25*mm, y*mm, text)
    c.drawImage(str(image), 25*mm, 90*mm, width=160*mm, height=140*mm, mask='auto')
    c.setFont('Helvetica', 9)
    c.drawString(25*mm, 79*mm, 'Keep the surrounding white border. Mount flat on rigid matte card.')
    c.drawString(25*mm, 72*mm, 'Measure this ruler AND a square before calibration. Do not fold.')
    x0, y0 = 25*mm, 59*mm
    c.setLineWidth(.6)
    c.line(x0, y0, x0+100*mm, y0)
    for i in range(11):
        x=x0+10*i*mm
        c.line(x, y0-2*mm, x, y0+2*mm)
    c.drawString(x0, y0-8*mm, '0')
    c.drawString(x0+89*mm, y0-8*mm, '100 mm')
    c.setFont('Helvetica-Bold', 10)
    c.drawString(25*mm, 34*mm, 'Camera calibration only - no robot motion.')
    c.setFont('Helvetica', 9)
    c.drawString(25*mm, 27*mm, 'Place clear of the arm and cables. Avoid glare and motion blur.')
    c.save()
    print(output)


if __name__ == '__main__':
    main()
