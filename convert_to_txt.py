import posixpath
import re
import zipfile
import xml.etree.ElementTree as ET
from pathlib import Path
from urllib.parse import unquote
from bs4 import BeautifulSoup

INPUT_DIR = Path("books")
OUTPUT_DIR = Path("books_txt")
OUTPUT_DIR.mkdir(exist_ok=True)


def epub_to_text(epub_path: Path) -> str:
    with zipfile.ZipFile(epub_path, "r") as z:
        # Hitta innehållsförteckningen (.opf) så kapitlen läses i rätt ordning
        container = ET.fromstring(z.read("META-INF/container.xml"))
        opf_path = container.find(".//{*}rootfile").attrib["full-path"]
        opf_dir = posixpath.dirname(opf_path)

        opf = ET.fromstring(z.read(opf_path))
        manifest = {
            item.attrib["id"]: unquote(item.attrib["href"])
            for item in opf.findall(".//{*}manifest/{*}item")
        }
        spine_ids = [
            ref.attrib["idref"] for ref in opf.findall(".//{*}spine/{*}itemref")
        ]

        paragraphs = []
        skip_words = (
            "cover",
            "omslag",
            "title",
            "titel",
            "colophon",
            "kolofon",
            "toc",
            "innehall",
        )

        for item_id in spine_ids:
            href = manifest.get(item_id, "")
            if not href.endswith((".xhtml", ".html", ".htm")):
                continue
            if any(w in href.lower() for w in skip_words):
                continue

            full_path = posixpath.normpath(posixpath.join(opf_dir, href))
            if full_path not in z.namelist():
                continue

            soup = BeautifulSoup(z.read(full_path), "html.parser")

            # Rensa bort sidnummer, fotnoter och radbrytningar
            for tag in soup.select(".pagenum, .page, .pb, sup, note"):
                tag.decompose()
            for br in soup.find_all("br"):
                br.replace_with(" ")

            for p in soup.find_all("p"):
                # Ta bort osynliga avstavningsstreck (\u00ad) och extra mellanslag
                text = p.get_text().replace("\u00ad", "")
                text = re.sub(r"\s+", " ", text).strip()
                if text:
                    paragraphs.append(text)

    return "\n\n".join(paragraphs)


epub_files = sorted(INPUT_DIR.glob("*.epub"))
if not epub_files:
    print(f"Hittade inga .epub-filer i {INPUT_DIR.resolve()}")

for epub_file in epub_files:
    text = epub_to_text(epub_file)
    out_file = OUTPUT_DIR / f"{epub_file.stem}.txt"
    out_file.write_text(text, encoding="utf-8")
    print(f"Sparade {out_file} ({len(text):,} tecken)")
