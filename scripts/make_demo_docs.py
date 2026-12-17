"""Generate fake Finnish demo documents for development and tests.

Produces 5 text-based PDFs, 1 image-only ("scanned") PDF and a photos/ folder of
phone-style JPEG photos (one sub-folder per document), plus manifest.json listing every
planted personal value (henkilötunnus, IBAN, phone, email, ...) and the true text of every
photographed page, so masking, extraction and OCR quality can be tested against known
ground truth.

ALL DATA IS FICTIONAL. Henkilötunnus individual numbers are in the 900-999 range
(reserved for temporary / test identifiers). Company names are invented.

Usage:
    uv run python scripts/make_demo_docs.py [--out data/demo]
"""

from __future__ import annotations

import argparse
import json
import random
from dataclasses import asdict, dataclass, field
from datetime import date
from pathlib import Path

from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageFont
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

# ---------------------------------------------------------------------------
# Checksum helpers: planted values are *valid*, so validators can be tested too.
# ---------------------------------------------------------------------------

HETU_CHECK_CHARS = "0123456789ABCDEFHJKLMNPRSTUVWXY"


def make_hetu(birth: date, individual: int) -> str:
    """Finnish personal identity code with a valid check character."""
    if not 900 <= individual <= 999:
        raise ValueError("use 900-999 for fake/test identifiers")
    century = {1900: "-", 2000: "A"}[birth.year // 100 * 100]
    ddmmyy = birth.strftime("%d%m%y")
    check = HETU_CHECK_CHARS[int(f"{ddmmyy}{individual:03d}") % 31]
    return f"{ddmmyy}{century}{individual:03d}{check}"


def make_fi_iban(bban: str) -> str:
    """Finnish IBAN (FIkk + 14 digits) with valid mod-97 check digits, unspaced."""
    if len(bban) != 14 or not bban.isdigit():
        raise ValueError("Finnish BBAN must be 14 digits")
    # Move country code + "00" to the end, letters to numbers (F=15, I=18).
    numeric = int(bban + "151800")
    check = 98 - numeric % 97
    return f"FI{check:02d}{bban}"


def space_iban(iban: str) -> str:
    return " ".join(iban[i : i + 4] for i in range(0, len(iban), 4))


def make_reference(base: str) -> str:
    """Finnish domestic invoice reference number (viitenumero), 7-3-1 weights."""
    weights = [7, 3, 1]
    total = sum(int(d) * weights[i % 3] for i, d in enumerate(reversed(base)))
    ref = base + str((10 - total % 10) % 10)
    # Printed in groups of five from the right.
    groups = []
    while ref:
        groups.insert(0, ref[-5:])
        ref = ref[:-5]
    return " ".join(groups)


# ---------------------------------------------------------------------------
# Fake people and companies
# ---------------------------------------------------------------------------

PERSON = {
    "name": "Matti Meikäläinen",
    "hetu": make_hetu(date(1985, 3, 15), 912),
    "address": "Esimerkkikatu 12 B 7, 00100 Helsinki",
    "phone": "040 123 4567",
    "email": "matti.meikalainen@example.com",
    "iban": make_fi_iban("12345600000785"),
}
SPOUSE = {
    "name": "Maija Meikäläinen",
    "hetu": make_hetu(date(2001, 11, 2), 947),
}
ENERGY = {"name": "Revontuli Energia Oy", "iban": make_fi_iban("40060010042317")}
LANDLORD = {"name": "Kotikallio Asunnot Oy", "iban": make_fi_iban("50000120310457")}
INSURER = {"name": "Vakuutusosakeyhtiö Kuusikko"}
ISP = {"name": "Laajakaista Kipinä Oy", "iban": make_fi_iban("80001270004413")}
STORE = {"name": "Kodinkone Pyörre Oy", "iban": make_fi_iban("15723500082214")}


# ---------------------------------------------------------------------------
# Document model
# ---------------------------------------------------------------------------


@dataclass
class DemoDoc:
    filename: str
    doc_type: str
    title: str
    header: list[tuple[str, str]]
    body: list[str]
    planted_pii: dict[str, str] = field(default_factory=dict)
    expected_fields: dict[str, str] = field(default_factory=dict)
    scanned: bool = False


def build_docs() -> list[DemoDoc]:
    p = PERSON
    elec_ref = make_reference("2026110458")
    isp_ref = make_reference("98701234")
    store_ref = make_reference("55012")

    return [
        DemoDoc(
            filename="01_sahkosopimus.pdf",
            doc_type="electricity_contract",
            title="Sähkönmyyntisopimus",
            header=[
                ("Myyjä", ENERGY["name"]),
                ("Asiakas", p["name"]),
                ("Henkilötunnus", p["hetu"]),
                ("Käyttöpaikan osoite", p["address"]),
                ("Käyttöpaikkatunnus", "643007574000123456"),
                ("Sopimusnumero", "RE-2025-004581"),
                ("Puhelin", p["phone"]),
                ("Sähköposti", p["email"]),
            ],
            body=[
                "Sopimustyyppi: määräaikainen kiinteähintainen sähkösopimus.",
                "Sopimuskausi alkaa 1.4.2025 ja päättyy 31.3.2027. Määräaikainen "
                "sopimus ei ole irtisanottavissa kesken sopimuskauden. Sopimus jatkuu "
                "sopimuskauden päätyttyä toistaiseksi voimassa olevana, ellei asiakas "
                "ilmoita toisin viimeistään 14 vuorokautta ennen kauden päättymistä.",
                "Energian hinta: 8,49 snt/kWh (sis. alv 25,5 %). "
                "Perusmaksu: 4,90 €/kk (sis. alv 25,5 %).",
                "Laskutus kuukausittain todellisen kulutuksen mukaan. Maksuaika 14 "
                "vuorokautta. Viivästyskorko korkolain mukainen.",
                f"Suoraveloitus tililtä {space_iban(p['iban'])}.",
            ],
            planted_pii={
                "hetu": p["hetu"],
                "iban": space_iban(p["iban"]),
                "phone": p["phone"],
                "email": p["email"],
                "name": p["name"],
            },
            expected_fields={
                "counterparty": ENERGY["name"],
                "contract_number": "RE-2025-004581",
                "start_date": "2025-04-01",
                "end_date": "2027-03-31",
                "price_c_per_kwh": "8.49",
                "monthly_fee_eur": "4.90",
            },
        ),
        DemoDoc(
            filename="02_vuokrasopimus.pdf",
            doc_type="lease",
            title="Asuinhuoneiston vuokrasopimus",
            header=[
                ("Vuokranantaja", LANDLORD["name"]),
                ("Vuokralainen 1", f"{p['name']}, hetu {p['hetu']}"),
                ("Vuokralainen 2", f"{SPOUSE['name']}, hetu {SPOUSE['hetu']}"),
                ("Vuokrakohde", "Esimerkkikatu 12 B 7, 00100 Helsinki, 2h+k, 54,5 m²"),
                ("Sopimusnumero", "KK-77812"),
            ],
            body=[
                "Sopimuksen voimassaolo: toistaiseksi voimassa oleva sopimus, joka alkaa 1.9.2024.",
                "Vuokra: 1 045,00 € kuukaudessa. Vuokra maksetaan kuukauden 2. päivään "
                f"mennessä vuokranantajan tilille {space_iban(LANDLORD['iban'])}.",
                "Vuokrankorotus: vuokra tarkistetaan vuosittain 1.9. elinkustannusindeksin "
                "muutoksen mukaan, kuitenkin vähintään 2 %.",
                "Vakuus: kahden kuukauden vuokra, 2 090,00 €, on maksettu 25.8.2024.",
                "Vesimaksu: 22 €/henkilö/kk. Sähkö ei sisälly vuokraan.",
                # When the notice period starts: its own clause, away from the durations
                # (the near miss of the first real `ask`, 2026-12-17).
                "Irtisanomisilmoitus: irtisanominen on tehtävä kirjallisesti ja toimitettava "
                "toiselle osapuolelle todisteellisesti. Irtisanomisaika lasketaan "
                "irtisanomiskuukauden viimeisestä päivästä.",
                "Huoneiston hoito: vuokralaisen on hoidettava huoneistoa huolellisesti ja "
                "ilmoitettava havaitsemistaan vioista ja puutteista viipymättä vuokranantajalle. "
                "Huoneistossa ei saa tupakoida.",
                "Avaimet: vuokralaiselle on luovutettu kolme (3) avainta. Kadonneen avaimen "
                "vuoksi tehtävän lukon sarjoituksen kustannukset maksaa vuokralainen.",
                # The durations as a lead-in plus indented bullets that do not repeat the
                # word irtisanomisaika: the layout of the real lease (structure only).
                "Irtisanomisaika: vuokralaisen irtisanomisaika on yksi (1) kalenterikuukausi. "
                "Vuokranantajan irtisanomisaika riippuu siitä, kuinka kauan vuokrasuhde on "
                "kestänyt:",
                "• kolme (3) kuukautta, jos vuokrasuhde on kestänyt alle vuoden",
                "• kuusi (6) kuukautta, jos vuokrasuhde on kestänyt vähintään vuoden",
            ],
            planted_pii={
                "hetu": p["hetu"],
                "hetu_2": SPOUSE["hetu"],
                "iban": space_iban(LANDLORD["iban"]),
                "name": p["name"],
                "name_2": SPOUSE["name"],
            },
            expected_fields={
                "counterparty": LANDLORD["name"],
                "start_date": "2024-09-01",
                "end_date": "",
                "rent_eur": "1045.00",
                "deposit_eur": "2090.00",
                "tenant_notice_period_months": "1",
            },
        ),
        DemoDoc(
            filename="03_kotivakuutus.pdf",
            doc_type="insurance_policy",
            title="Vakuutuskirja – Kotivakuutus Laaja",
            header=[
                ("Vakuutuksenantaja", INSURER["name"]),
                ("Vakuutuksenottaja", p["name"]),
                ("Henkilötunnus", p["hetu"]),
                ("Vakuutusnumero", "KUU-4410-998213"),
                ("Vakuutuskausi", "1.2.2026 – 31.1.2027"),
                ("Sähköposti", p["email"]),
            ],
            body=[
                "Vakuutettu kohde: vuokra-asunto, Esimerkkikatu 12 B 7, 00100 Helsinki.",
                "Irtaimiston vakuutusmäärä: 40 000 €. Omavastuu: 300 € vahinkoa kohden.",
                "Vastuu- ja oikeusturvavakuutus sisältyy. Oikeusturvan omavastuu 15 %, "
                "kuitenkin vähintään 250 €.",
                "Vuosimaksu: 312,60 €, maksetaan kahdessa erässä (1.2. ja 1.8.).",
                "Vakuutus jatkuu automaattisesti uudelle vakuutuskaudelle, ellei sitä "
                "irtisanota ennen kauden päättymistä.",
            ],
            planted_pii={"hetu": p["hetu"], "email": p["email"], "name": p["name"]},
            expected_fields={
                "counterparty": INSURER["name"],
                "policy_number": "KUU-4410-998213",
                "start_date": "2026-02-01",
                "end_date": "2027-01-31",
                "annual_premium_eur": "312.60",
                "deductible_eur": "300",
            },
        ),
        DemoDoc(
            filename="04_lasku_sahko_2026-11.pdf",
            doc_type="invoice",
            title="Lasku – sähkö 11/2026",
            header=[
                ("Laskuttaja", ENERGY["name"]),
                ("Asiakas", f"{p['name']}, {p['address']}"),
                ("Laskun numero", "100458812"),
                ("Laskun päivä", "1.12.2026"),
                ("Eräpäivä", "28.12.2026"),
                ("Saajan tilinumero (IBAN)", space_iban(ENERGY["iban"])),
                ("Viitenumero", elec_ref),
                ("Maksettava yhteensä", "61,73 €"),
            ],
            body=[
                "Laskutusjakso 1.11.2026 – 30.11.2026, sopimus RE-2025-004581.",
                "Energia 669 kWh × 8,49 snt/kWh = 56,83 €",
                "Perusmaksu 1 kk = 4,90 €",
                "Yhteensä 61,73 € (sis. alv 25,5 % 12,54 €).",
                f"Kysyttävää laskusta? Asiakaspalvelu 09 555 1234. Viestit asiakkaalle "
                f"lähetetään osoitteeseen {p['email']}.",
            ],
            planted_pii={
                "iban": space_iban(ENERGY["iban"]),
                "email": p["email"],
                "name": p["name"],
            },
            expected_fields={
                "counterparty": ENERGY["name"],
                "invoice_number": "100458812",
                "invoice_date": "2026-12-01",
                "due_date": "2026-12-28",
                "amount_eur": "61.73",
                "reference": elec_ref,
                "iban": ENERGY["iban"],
            },
        ),
        DemoDoc(
            filename="05_lasku_laajakaista_2026-12.pdf",
            doc_type="invoice",
            title="Lasku – Laajakaista Kipinä 500M",
            header=[
                ("Laskuttaja", ISP["name"]),
                ("Asiakasnumero", "KIP-338210"),
                ("Asiakas", p["name"]),
                ("Laskun numero", "2026-120577"),
                ("Laskun päivä", "8.12.2026"),
                ("Eräpäivä", "5.1.2027"),
                # Unspaced on purpose: masking must handle both formats.
                ("IBAN", ISP["iban"]),
                ("Viite", isp_ref),
                ("Summa", "34,90 €"),
            ],
            body=[
                "Laajakaista Kipinä 500M, kuukausimaksu jaksolta 1.1.2027 – 31.1.2027: 34,90 €.",
                "Sopimuksen 12 kuukauden määräaika päättyy 28.2.2027, jonka jälkeen "
                "kuukausimaksu on 39,90 €.",
                f"Yhteyshenkilö: {p['name']}, puh. +358 40 123 4567.",
            ],
            planted_pii={
                "iban": ISP["iban"],
                "phone": "+358 40 123 4567",
                "name": p["name"],
            },
            expected_fields={
                "counterparty": ISP["name"],
                "invoice_number": "2026-120577",
                "invoice_date": "2026-12-08",
                "due_date": "2027-01-05",
                "amount_eur": "34.90",
                "reference": isp_ref,
                "iban": ISP["iban"],
            },
        ),
        DemoDoc(
            filename="06_kuitti_astianpesukone_skannattu.pdf",
            doc_type="receipt_warranty",
            title="KUITTI / TAKUUTODISTUS",
            header=[
                ("Myyjä", STORE["name"]),
                ("Ostopäivä", "12.6.2025"),
                ("Asiakas", p["name"]),
                ("Puhelin", p["phone"]),
            ],
            body=[
                "Tuote: Astianpesukone Pyörre AP-45 integroitava, sarjanro 7781-22A",
                "Hinta: 649,00 € (sis. alv 25,5 %)",
                "Asennus: 89,00 €",
                "Yhteensä: 738,00 €",
                f"Maksettu laskulla, tilille {space_iban(STORE['iban'])}, viite {store_ref}",
                "Takuu: 24 kuukautta ostopäivästä (päättyy 12.6.2027).",
                "Säilytä tämä kuitti takuuasioita varten.",
            ],
            planted_pii={
                "iban": space_iban(STORE["iban"]),
                "phone": p["phone"],
                "name": p["name"],
            },
            expected_fields={
                "counterparty": STORE["name"],
                "purchase_date": "2025-06-12",
                "amount_eur": "738.00",
                "warranty_end_date": "2027-06-12",
            },
            scanned=True,
        ),
    ]


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------

FOOTER = "DEMO – keksitty asiakirja, ei oikeaa henkilö- tai yritystietoa."
BULLET = "• "  # a body item starting with this is an indented list item


def render_text_pdf(doc: DemoDoc, path: Path) -> None:
    styles = getSampleStyleSheet()
    pdf = SimpleDocTemplate(
        str(path),
        pagesize=A4,
        leftMargin=20 * mm,
        rightMargin=20 * mm,
        topMargin=20 * mm,
        bottomMargin=20 * mm,
        title=doc.title,
        author="doc-assistant demo generator",
    )
    table = Table([[k, v] for k, v in doc.header], colWidths=[50 * mm, 120 * mm])
    table.setStyle(
        TableStyle(
            [
                ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ]
        )
    )
    story = [Paragraph(doc.title, styles["Title"]), Spacer(1, 6 * mm), table, Spacer(1, 8 * mm)]
    bullet_style = ParagraphStyle(
        "Bullet", parent=styles["BodyText"], leftIndent=12 * mm, bulletIndent=6 * mm
    )
    for para in doc.body:
        if para.startswith(BULLET):
            text = para.removeprefix(BULLET)
            story += [Paragraph(text, bullet_style, bulletText="•"), Spacer(1, 1 * mm)]
        else:
            story += [Paragraph(para, styles["BodyText"]), Spacer(1, 3 * mm)]
    story += [Spacer(1, 10 * mm), Paragraph(FOOTER, styles["Italic"])]
    pdf.build(story)


def _load_font(size: int) -> ImageFont.ImageFont | ImageFont.FreeTypeFont:
    for candidate in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationMono-Regular.ttf",
    ):
        if Path(candidate).exists():
            return ImageFont.truetype(candidate, size)
    return ImageFont.load_default(size=size)


def render_scanned_pdf(doc: DemoDoc, path: Path, rng: random.Random) -> None:
    """Render to a grayscale image with skew, blur and speckle noise; no text layer."""
    dpi = 200
    width, height = int(210 / 25.4 * dpi), int(297 / 25.4 * dpi)
    img = Image.new("L", (width, height), color=245)
    draw = ImageDraw.Draw(img)
    title_font, font = _load_font(44), _load_font(30)

    x, y = 150, 180
    draw.text((x, y), doc.title, font=title_font, fill=20)
    y += 110
    draw.text((x, y), "-" * 60, font=font, fill=40)
    y += 60
    for key, value in doc.header:
        draw.text((x, y), f"{key + ':':<14} {value}", font=font, fill=25)
        y += 50
    y += 30
    for line in doc.body:
        # Naive wrap for the receipt-style monospace layout.
        words, current = line.split(), ""
        for word in words:
            if len(current) + len(word) + 1 > 70:
                draw.text((x, y), current, font=font, fill=25)
                y += 46
                current = word
            else:
                current = f"{current} {word}".strip()
        draw.text((x, y), current, font=font, fill=25)
        y += 56
    y += 40
    draw.text((x, y), FOOTER, font=_load_font(24), fill=60)

    # Scanner artefacts: slight skew, blur, speckles, uneven contrast.
    img = img.rotate(rng.uniform(-1.5, 1.5), resample=Image.BICUBIC, fillcolor=245)
    img = img.filter(ImageFilter.GaussianBlur(radius=0.8))
    pixels = img.load()
    for _ in range(width * height // 400):
        px, py = rng.randrange(width), rng.randrange(height)
        pixels[px, py] = rng.choice((0, 90, 160))
    img.save(path, "PDF", resolution=dpi)


# ---------------------------------------------------------------------------
# Phone photos: what real documents will mostly look like (plan phase 1.5)
# ---------------------------------------------------------------------------

PHOTO_SIZE = (3024, 4032)  # typical 12 MP phone photo, portrait
EXIF_ORIENTATION = 0x0112
ROTATE_90_CW = 6  # EXIF value: "rotate 90 degrees clockwise to display upright"


@dataclass
class PhotoSpec:
    """One photographed document: a folder with one JPEG per page."""

    folder: str
    source: str  # filename of the DemoDoc it photographs
    pages: int = 1
    exif_rotated_pages: tuple[int, ...] = ()  # 1-based pages stored sideways + EXIF tag


PHOTO_SPECS = [
    # The real-life case: a multi-page lease, one page stored sideways by the phone.
    PhotoSpec("vuokrasopimus", "02_vuokrasopimus.pdf", pages=2, exif_rotated_pages=(2,)),
    PhotoSpec("lasku_sahko", "04_lasku_sahko_2026-11.pdf"),
]


def document_lines(doc: DemoDoc, width_chars: int = 48) -> list[str]:
    """The document as plain text lines, wrapped for a photographed paper page."""
    lines = [doc.title, ""]
    lines += [f"{key}: {value}" for key, value in doc.header]
    lines.append("")
    for number, para in enumerate(doc.body):
        # A list item is indented and hangs: "    • first line" / "      next line".
        first, rest = ("    • ", "      ") if para.startswith(BULLET) else ("", "")
        indent, current = first, ""
        for word in para.removeprefix(BULLET).split():
            if current and len(indent) + len(current) + len(word) + 1 > width_chars:
                lines.append(indent + current)
                indent, current = rest, word
            else:
                current = f"{current} {word}".strip()
        lines.append(indent + current)
        next_is_bullet = number + 1 < len(doc.body) and doc.body[number + 1].startswith(BULLET)
        if not next_is_bullet:
            lines.append("")  # a blank line between paragraphs, none inside a list
    lines.append(FOOTER)
    return lines


def split_pages(lines: list[str], pages: int) -> list[list[str]]:
    size = -(-len(lines) // pages)  # ceiling division
    return [lines[i : i + size] for i in range(0, len(lines), size)]


def render_paper(lines: list[str]) -> Image.Image:
    """A clean A4 sheet (about 200 dpi) with the lines in a proportional-looking font."""
    width, height = 1654, 2339
    paper = Image.new("L", (width, height), color=250)
    draw = ImageDraw.Draw(paper)
    font = _load_font(34)
    y = 160
    for line in lines:
        if line:
            draw.text((140, y), line, font=font, fill=30)
        y += 52
    return paper


def solve_linear(a: list[list[float]], b: list[float]) -> list[float]:
    """Gaussian elimination with partial pivoting (no numpy in this project)."""
    n = len(b)
    m = [row[:] + [rhs] for row, rhs in zip(a, b, strict=True)]
    for col in range(n):
        pivot = max(range(col, n), key=lambda r: abs(m[r][col]))
        m[col], m[pivot] = m[pivot], m[col]
        for r in range(n):
            if r != col:
                f = m[r][col] / m[col][col]
                m[r] = [x - f * y for x, y in zip(m[r], m[col], strict=True)]
    return [m[i][n] / m[i][i] for i in range(n)]


def perspective_coeffs(
    dst: list[tuple[float, float]], src: list[tuple[float, float]]
) -> list[float]:
    """Coefficients for Image.transform(PERSPECTIVE): maps output (dst) to input (src)."""
    a, b = [], []
    for (x, y), (u, v) in zip(dst, src, strict=True):
        a.append([x, y, 1, 0, 0, 0, -u * x, -u * y])
        a.append([0, 0, 0, x, y, 1, -v * x, -v * y])
        b += [u, v]
    return solve_linear(a, b)


def photograph(paper: Image.Image, rng: random.Random) -> Image.Image:
    """Paper on a table, shot at a slight angle, with a shadow and a bit of blur."""
    pw, ph = paper.size
    cw, ch = PHOTO_SIZE

    def jitter(x: float, y: float) -> tuple[float, float]:
        return x + rng.uniform(-90, 90), y + rng.uniform(-90, 90)

    # Where the paper's corners land in the photo: a slightly skewed quadrilateral.
    corners = [jitter(330, 420), jitter(cw - 300, 380), jitter(cw - 220, ch - 330),
               jitter(260, ch - 380)]  # fmt: skip
    coeffs = perspective_coeffs(corners, [(0, 0), (pw, 0), (pw, ph), (0, ph)])
    warped = paper.transform(PHOTO_SIZE, Image.PERSPECTIVE, coeffs, Image.BICUBIC)
    mask = Image.new("L", paper.size, 255).transform(PHOTO_SIZE, Image.PERSPECTIVE, coeffs)

    table = Image.new("L", PHOTO_SIZE, color=95)
    photo = Image.composite(warped, table, mask)

    # Uneven light: brightness falls from 100 % on one side to about 60 % on the other.
    # Rotate a large gradient and keep its centre, so no empty corners show up.
    angle = rng.choice((90, -90)) + rng.uniform(-20, 20)
    light = Image.linear_gradient("L").resize((512, 512)).rotate(angle, Image.BICUBIC)
    light = light.crop((128, 128, 384, 384)).resize(PHOTO_SIZE)
    light = light.point(lambda v: 150 + v * 105 // 255)
    photo = ImageChops.multiply(photo, light)

    photo = photo.filter(ImageFilter.GaussianBlur(radius=1.3))
    warm = Image.merge("RGB", (photo, photo.point(lambda v: v * 97 // 100),
                               photo.point(lambda v: v * 90 // 100)))  # fmt: skip
    return warm


def save_photo(photo: Image.Image, path: Path, exif_rotated: bool) -> None:
    """Save like a phone: JPEG, 72 dpi metadata, maybe sideways pixels + EXIF tag."""
    exif = Image.Exif()
    if exif_rotated:
        photo = photo.transpose(Image.Transpose.ROTATE_90)  # pixels stored sideways
        exif[EXIF_ORIENTATION] = ROTATE_90_CW  # viewers turn it back; naive code won't
    photo.save(path, "JPEG", quality=72, dpi=(72, 72), exif=exif)


def render_photos(docs: list[DemoDoc], out: Path, rng: random.Random) -> list[dict]:
    by_name = {d.filename: d for d in docs}
    sets = []
    for spec in PHOTO_SPECS:
        folder = out / "photos" / spec.folder
        folder.mkdir(parents=True, exist_ok=True)
        pages = []
        for number, lines in enumerate(
            split_pages(document_lines(by_name[spec.source]), spec.pages), start=1
        ):
            name = f"IMG_{4000 + len(sets) * 10 + number}.jpeg"
            rotated = number in spec.exif_rotated_pages
            save_photo(photograph(render_paper(lines), rng), folder / name, rotated)
            pages.append({"file": name, "exif_rotated": rotated, "text": "\n".join(lines).strip()})
            print(f"wrote {folder / name}")
        sets.append({"folder": f"photos/{spec.folder}", "source": spec.source, "pages": pages})
    return sets


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=Path("data/demo"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)
    docs = build_docs()
    for doc in docs:
        target = args.out / doc.filename
        if doc.scanned:
            render_scanned_pdf(doc, target, rng)
        else:
            render_text_pdf(doc, target)
        print(f"wrote {target}")

    photo_sets = render_photos(docs, args.out, rng)

    manifest = {
        "note": "All values are fictional. Generated by scripts/make_demo_docs.py.",
        "documents": [
            {k: v for k, v in asdict(d).items() if k not in ("header", "body")} for d in docs
        ],
        "photos": photo_sets,
    }
    manifest_path = args.out / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"wrote {manifest_path}")


if __name__ == "__main__":
    main()
