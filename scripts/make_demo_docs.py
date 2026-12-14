"""Generate fake Finnish demo documents for development and tests.

Produces 5 text-based PDFs and 1 image-only ("scanned") PDF, plus manifest.json
listing every planted personal value (henkilötunnus, IBAN, phone, email, ...) so
masking and extraction can be tested against known ground truth.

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

from PIL import Image, ImageDraw, ImageFilter, ImageFont
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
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
                "Irtisanomisaika: vuokralaisen irtisanomisaika on yksi (1) kalenterikuukausi "
                "ja vuokranantajan kolme (3) kuukautta, jos vuokrasuhde on kestänyt alle "
                "vuoden, ja kuusi (6) kuukautta, jos vuokrasuhde on kestänyt vähintään "
                "vuoden. Irtisanomisaika lasketaan irtisanomiskuukauden viimeisestä päivästä.",
                "Vuokra: 1 045,00 € kuukaudessa. Vuokra maksetaan kuukauden 2. päivään "
                f"mennessä vuokranantajan tilille {space_iban(LANDLORD['iban'])}.",
                "Vuokrankorotus: vuokra tarkistetaan vuosittain 1.9. elinkustannusindeksin "
                "muutoksen mukaan, kuitenkin vähintään 2 %.",
                "Vakuus: kahden kuukauden vuokra, 2 090,00 €, on maksettu 25.8.2024.",
                "Vesimaksu: 22 €/henkilö/kk. Sähkö ei sisälly vuokraan.",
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
    for para in doc.body:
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

    manifest = {
        "note": "All values are fictional. Generated by scripts/make_demo_docs.py.",
        "documents": [
            {k: v for k, v in asdict(d).items() if k not in ("header", "body")} for d in docs
        ],
    }
    manifest_path = args.out / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"wrote {manifest_path}")


if __name__ == "__main__":
    main()
