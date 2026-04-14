import streamlit as st
import tempfile, os, json
from extract_invoice import extract_invoice_fields

st.set_page_config(page_title="Invoice Extractor", page_icon="🧾", layout="centered")

st.title(" Invoice Extractor")
st.caption("Upload a PDF invoice to extract key fields automatically.")

uploaded_file = st.file_uploader("Choose an invoice file", type=["pdf", "jpg", "jpeg", "png"])

if uploaded_file:
    # Show preview if it's an image
    if uploaded_file.type.startswith("image/"):
        st.image(uploaded_file, caption="Uploaded Image", use_container_width=True)

    if st.button("Extract Fields", type="primary"):
        ext = uploaded_file.name.rsplit(".", 1)[-1].lower()
        with st.spinner("Extracting... (first image run downloads OCR model, may take a minute)"):
            with tempfile.NamedTemporaryFile(delete=False, suffix=f".{ext}") as tmp:
                tmp.write(uploaded_file.read())
                tmp_path = tmp.name
            try:
                fields = extract_invoice_fields(tmp_path)
            finally:
                os.remove(tmp_path)

        st.success("Extraction complete!")
        st.divider()

        labels = {
            "ReferenceNumber": "Reference Number",
            "InvoiceDate":     "Invoice Date",
            "BillingAddress":  "Billing Address",
            "DeliveryAddress": "Delivery Address",
            "DeliveryTerms":   "Delivery Terms",
            "PaymentTerms":    "Payment Terms",
            "Discount":        "Discount",
            "VatPrice":        "VAT / Tax",
            "TotalPrice":      "Total Price",
        }

        # Individual copy-able text fields
        for key, label in labels.items():
            value = fields.get(key) or ""
            st.text_input(label, value=value)

        st.divider()

        # Full JSON block - easy to copy all at once
        st.subheader("All Fields (JSON)")
        st.code(json.dumps(fields, indent=2), language="json")

        # Download button
        st.download_button(
            label="⬇ Download as JSON",
            data=json.dumps(fields, indent=2),
            file_name="invoice_fields.json",
            mime="application/json",
        )
