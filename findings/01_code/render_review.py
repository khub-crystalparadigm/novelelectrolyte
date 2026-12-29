"""Export deliverables from Microsoft Word and make page contact sheets for inspection."""

from argparse import ArgumentParser
from pathlib import Path
from tempfile import gettempdir

import fitz
from PIL import Image, ImageDraw
import win32com.client

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--render-dir", type=Path,
                        default=Path(gettempdir()) / "electrolyte-word-review")
    parser.add_argument("files", type=Path, nargs="*")
    args = parser.parse_args()
    args.render_dir.mkdir(parents=True, exist_ok=True)
    files = args.files or sorted((ROOT / "findings/04_deliverables").glob("*.docx")) + [
        ROOT / "findings/03_supplementary/Supplementary_Information.docx"
    ]
    word = win32com.client.DispatchEx("Word.Application")
    word.Visible = False
    word.DisplayAlerts = 0
    word.AutomationSecurity = 3
    try:
        for file in files:
            pdf_path = (args.render_dir / file.with_suffix(".pdf").name).resolve()
            doc = word.Documents.Open(str(file.resolve()), ReadOnly=True, AddToRecentFiles=False)
            try:
                doc.Repaginate()
                doc.ExportAsFixedFormat(str(pdf_path), 17)
            finally:
                doc.Close(False)
            with fitz.open(pdf_path) as pdf:
                print(file.name, len(pdf), "pages", flush=True)
                for start in range(0, len(pdf), 6):
                    sheet = Image.new("RGB", (1240, 1190), "#dfe6ec")
                    draw = ImageDraw.Draw(sheet)
                    for tile, page in enumerate(pdf[start:start+6]):
                        pix = page.get_pixmap(matrix=fitz.Matrix(0.72, 0.72), alpha=False)
                        image = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
                        image.thumbnail((390, 555))
                        x, y = (tile % 3)*410 + 10, (tile // 3)*590 + 30
                        draw.text((x, y-20), str(start+tile+1), fill="#102639")
                        sheet.paste(image, (x, y))
                    sheet.save(args.render_dir / f"{file.stem}-{start//6+1}.jpg", quality=90)
    finally:
        word.Quit()


if __name__ == "__main__":
    main()
