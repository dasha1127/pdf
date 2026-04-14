
import sys
import re
import json
import pdfplumber
import easyocr
import numpy as np
from PIL import Image

# EasyOCR reader — loaded once, supports English + German
_reader = None

def get_reader():
    global _reader
    if _reader is None:
        _reader = easyocr.Reader(["en", "de"], gpu=False)
    return _reader


# ─── Helpers ──────────────────────────────────────────────────────────────────

def extract_text(pdf_path: str) -> str:
    """Pull all text from every page of the PDF."""
    pages = []
    with pdfplumber.open(pdf_path) as pdf:
        for page in pdf.pages:
            text = page.extract_text()
            if text:
                pages.append(text)
    return "\n".join(pages)


def extract_text_from_image(image_path: str) -> str:
    """Use OCR to read text from a JPEG or PNG image."""
    img = np.array(Image.open(image_path).convert("RGB"))
    results = get_reader().readtext(img, detail=0, paragraph=True)
    return "\n".join(results)


def clean(value: str | None) -> str | None:
    """Strip extra whitespace from a value."""
    return value.strip() if value else None


def first_match(patterns: list[str], text: str, flags: int = re.IGNORECASE) -> str | None:
    """Return the first captured group from the first matching pattern."""
    for pat in patterns:
        m = re.search(pat, text, flags | re.DOTALL)
        if m:
            return clean(m.group(1))
    return None


def find_block(label: str, text: str, lines_ahead: int = 4) -> str | None:
    """
    Given a section header (e.g. 'Billing Address'), grab the next
    `lines_ahead` non-empty lines that follow it as the address block.
    """
    pattern = rf"(?i){re.escape(label)}\s*[:\-]?\s*\n((?:(?!(?:delivery|payment|invoice|vat|total|discount|reference|bill|ship))[^\n]+\n?){{1,{lines_ahead}}})"
    m = re.search(pattern, text, re.IGNORECASE | re.DOTALL)
    if m:
        return clean(m.group(1).replace("\n", ", ").strip(", "))
    return None


# ─── Field extractors ─────────────────────────────────────────────────────────

def get_invoice_date(text: str) -> str | None:
    return first_match([
        # English
        r"Invoice\s*Date\s*[:\-]?\s*([0-9]{1,2}[\/\-\.][0-9]{1,2}[\/\-\.][0-9]{2,4})",
        r"Invoice\s*Date\s*[:\-]?\s*([A-Za-z]+ \d{1,2},?\s*\d{4})",
        r"Date\s*[:\-]?\s*([0-9]{1,2}[\/\-\.][0-9]{1,2}[\/\-\.][0-9]{2,4})",
        r"Date\s*[:\-]?\s*([A-Za-z]+ \d{1,2},?\s*\d{4})",
        r"Dated\s*[:\-]?\s*([0-9]{1,2}[\/\-\.][0-9]{1,2}[\/\-\.][0-9]{2,4})",
        # German
        r"Rechnungsdatum\s*[:\-]?\s*([0-9]{1,2}[\/\-\.][0-9]{1,2}[\/\-\.][0-9]{2,4})",
        r"Datum\s*[:\-]?\s*([0-9]{1,2}[\/\-\.][0-9]{1,2}[\/\-\.][0-9]{2,4})",
        r"Belegdatum\s*[:\-]?\s*([0-9]{1,2}[\/\-\.][0-9]{1,2}[\/\-\.][0-9]{2,4})",
    ], text)


def get_reference_number(text: str) -> str | None:
    # Special case: "Number: K43070 A22505\n-01/5" — value wraps to next line
    m = re.search(r"Number\s*:\s*([A-Z0-9][\w\s\-\/]{1,50})\n([\-\/][\w\-\/]+)", text, re.IGNORECASE)
    if m:
        return clean(m.group(1).strip() + m.group(2).strip())

    return first_match([
        # "Number: K43070 A22505" single line
        r"Number\s*:\s*([A-Z0-9][\w\s\-\/]{1,50})",
        # English
        r"Invoice\s*(?:No|Number|#)\s*[:\-]?\s*([A-Z0-9\-\/]+)",
        r"Ref(?:erence)?\s*(?:No|Number|#)?\s*[:\-]?\s*([A-Z0-9\-\/]+)",
        r"Order\s*(?:Confirmation|No|Number|#)\s*[:\-]?\s*([A-Z0-9\-\/]+)",
        r"Order\s*Confirmation\s*\n\s*([A-Z0-9][\w\s\-\/]{1,50})",
        r"PO\s*(?:No|Number|#)?\s*[:\-]?\s*([A-Z0-9\-\/]+)",
        r"Document\s*(?:No|Number)?\s*[:\-]?\s*([A-Z0-9\-\/]+)",
        # German
        r"Rechnungsnummer\s*[:\-]?\s*([A-Z0-9][\w\s\-\/]{1,50})",
        r"Rechnungs-?Nr\.?\s*[:\-]?\s*([A-Z0-9][\w\s\-\/]{1,50})",
        r"Auftragsnummer\s*[:\-]?\s*([A-Z0-9][\w\s\-\/]{1,50})",
        r"Auftrags-?Nr\.?\s*[:\-]?\s*([A-Z0-9][\w\s\-\/]{1,50})",
        r"Bestellnummer\s*[:\-]?\s*([A-Z0-9][\w\s\-\/]{1,50})",
        r"Bestellbest[äa]tigung\s*\n\s*([A-Z0-9][\w\s\-\/]{1,50})",
        r"Belegnummer\s*[:\-]?\s*([A-Z0-9][\w\s\-\/]{1,50})",
    ], text)


def get_payment_terms(text: str) -> str | None:
    return first_match([
        # English
        r"Payment\s*Terms?\s*[:\-]?\s*([^\n]{3,60})",
        r"Terms?\s+of\s+Payment\s*[:\-]?\s*([^\n]{3,60})",
        r"Net\s+(\d+)\s+days?",
        r"Due\s*(?:Date|In)\s*[:\-]?\s*([^\n]{3,40})",
        # German
        r"Zahlungsbedingungen\s*[:\-]?\s*([^\n]{3,60})",
        r"Zahlungsziel\s*[:\-]?\s*([^\n]{3,60})",
        r"Zahlung\s*[:\-]?\s*([^\n]{3,60})",
        r"F[äa]lligkeit\s*[:\-]?\s*([^\n]{3,40})",
    ], text)


def get_delivery_terms(text: str) -> str | None:
    return first_match([
        # English
        r"Delivery\s*Terms?\s*[:\-]?\s*([^\n]{2,80})",
        r"Terms?\s+of\s+Delivery\s*[:\-]?\s*([^\n]{2,80})",
        r"Incoterms?\s*[:\-]?\s*([A-Z]{3}[\w\s,]{0,50})",
        r"Shipping\s*Terms?\s*[:\-]?\s*([^\n]{2,60})",
        # German
        r"Lieferbedingungen\s*[:\-]?\s*([^\n]{2,80})",
        r"Versandbedingungen\s*[:\-]?\s*([^\n]{2,80})",
        r"Lieferart\s*[:\-]?\s*([^\n]{2,60})",
    ], text)


def get_total_price(text: str) -> str | None:
    return first_match([
        # Your invoice label — currency symbol comes AFTER the number
        r"Total\s*sum\s*net\s*[:\-]?\s*([\d\.,]+\s*[€$£]?)",
        r"Totalsumnet\s*[:\-]?\s*([\d\.,]+\s*[€$£]?)",
        r"Totalsumme\s*netto\s*[:\-]?\s*([\d\.,]+\s*[€$£]?)",
        # English (currency before or after)
        r"(?:Grand\s+)?Total\s*(?:Amount)?\s*[:\-]?\s*([€$£¥₹]?\s*[\d,\.]+\s*[€$£¥₹]?)",
        r"Total\s*(?:Due|Payable|Invoice)\s*[:\-]?\s*([€$£¥₹]?\s*[\d,\.]+\s*[€$£¥₹]?)",
        r"Amount\s+Due\s*[:\-]?\s*([€$£¥₹]?\s*[\d,\.]+\s*[€$£¥₹]?)",
        r"Invoice\s+Total\s*[:\-]?\s*([€$£¥₹]?\s*[\d,\.]+\s*[€$£¥₹]?)",
        r"Total\s*[:\-]\s*([€$£¥₹]?\s*[\d,\.]+\s*[€$£¥₹]?)",
        # German (currency before or after)
        r"Gesamtbetrag\s*[:\-]?\s*([€$£]?\s*[\d\.,]+\s*[€$£]?)",
        r"Gesamtsumme\s*[:\-]?\s*([€$£]?\s*[\d\.,]+\s*[€$£]?)",
        r"Rechnungsbetrag\s*[:\-]?\s*([€$£]?\s*[\d\.,]+\s*[€$£]?)",
        r"Endbetrag\s*[:\-]?\s*([€$£]?\s*[\d\.,]+\s*[€$£]?)",
        r"Betrag\s*[:\-]?\s*([€$£]?\s*[\d\.,]+\s*[€$£]?)",
    ], text)


def get_vat_price(text: str) -> str | None:
    return first_match([
        # English
        r"VAT\s*(?:Amount|Total|@\s*\d+%?)?\s*[:\-]?\s*([€$£¥₹]?\s*[\d,\.]+)",
        r"Tax\s*(?:Amount|Total)?\s*[:\-]?\s*([€$£¥₹]?\s*[\d,\.]+)",
        r"GST\s*(?:Amount|Total)?\s*[:\-]?\s*([€$£¥₹]?\s*[\d,\.]+)",
        r"Sales\s+Tax\s*[:\-]?\s*([€$£¥₹]?\s*[\d,\.]+)",
        # German
        r"MwSt\.?\s*(?:\d+\s*%?)?\s*[:\-]?\s*([€$£]?\s*[\d\.,]+)",
        r"Mehrwertsteuer\s*(?:\d+\s*%?)?\s*[:\-]?\s*([€$£]?\s*[\d\.,]+)",
        r"USt\.?\s*(?:\d+\s*%?)?\s*[:\-]?\s*([€$£]?\s*[\d\.,]+)",
        r"Umsatzsteuer\s*(?:\d+\s*%?)?\s*[:\-]?\s*([€$£]?\s*[\d\.,]+)",
    ], text)


def get_discount(text: str) -> str | None:
    return first_match([
        # English
        r"Discount\s*(?:\d+%?)?\s*[:\-]?\s*([€$£¥₹\-]?\s*[\d,\.]+\s*%?)",
        r"Less\s+Discount\s*[:\-]?\s*([€$£¥₹\-]?\s*[\d,\.]+)",
        r"Rebate\s*[:\-]?\s*([€$£¥₹\-]?\s*[\d,\.]+)",
        # German
        r"Rabatt\s*(?:\d+%?)?\s*[:\-]?\s*([€$£\-]?\s*[\d\.,]+\s*%?)",
        r"Skonto\s*(?:\d+%?)?\s*[:\-]?\s*([€$£\-]?\s*[\d\.,]+\s*%?)",
        r"Nachlass\s*[:\-]?\s*([€$£\-]?\s*[\d\.,]+)",
    ], text)


def get_billing_address(text: str) -> str | None:
    block = (
        find_block("Billing Address", text)
        or find_block("Bill To", text)
        or find_block("Billed To", text)
        or find_block("Rechnungsadresse", text)
        or find_block("Rechnungsanschrift", text)
        or find_block("Auftraggeber", text)
    )
    if block:
        return block
    return first_match([
        r"(?:Billing\s+Address|Bill\s+To|Billed\s+To)\s*[:\-]?\s*([^\n]{5,120})",
        r"(?:Rechnungsadresse|Rechnungsanschrift|Auftraggeber)\s*[:\-]?\s*([^\n]{5,120})",
    ], text)


def get_delivery_address(text: str) -> str | None:
    block = (
        find_block("Delivery Address", text)
        or find_block("Ship To", text)
        or find_block("Shipped To", text)
        or find_block("Shipping Address", text)
        or find_block("Lieferadresse", text)
        or find_block("Lieferanschrift", text)
        or find_block("Warenempfänger", text)
        or find_block("Warenempfanger", text)
    )
    if block:
        return block
    return first_match([
        r"(?:Delivery\s+Address|Ship\s+To|Shipped\s+To|Shipping\s+Address)\s*[:\-]?\s*([^\n]{5,120})",
        r"(?:Lieferadresse|Lieferanschrift|Warenempf[äa]nger)\s*[:\-]?\s*([^\n]{5,120})",
    ], text)


# ─── Main ─────────────────────────────────────────────────────────────────────

def extract_invoice_fields(file_path: str) -> dict:
    ext = file_path.rsplit(".", 1)[-1].lower()
    if ext in ("jpg", "jpeg", "png"):
        text = extract_text_from_image(file_path)
    else:
        text = extract_text(file_path)

    result = {
        "BillingAddress":   get_billing_address(text),
        "DeliveryAddress":  get_delivery_address(text),
        "DeliveryTerms":    get_delivery_terms(text),
        "Discount":         get_discount(text),
        "InvoiceDate":      get_invoice_date(text),
        "PaymentTerms":     get_payment_terms(text),
        "ReferenceNumber":  get_reference_number(text),
        "TotalPrice":       get_total_price(text),
        "VatPrice":         get_vat_price(text),
    }

    return result


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python extract_invoice.py <path_to_invoice.pdf>")
        sys.exit(1)

    pdf_file = sys.argv[1]
    fields = extract_invoice_fields(pdf_file)

    print(json.dumps(fields, indent=2, ensure_ascii=False))
