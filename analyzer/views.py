
from django.shortcuts import render
from django.views.decorators.http import require_http_methods
from .nlp_engine import analyze_text
import pymupdf
import traceback

MAX_CHARS = 100_000
MAX_UPLOAD_BYTES = 8 * 1024 * 1024


@require_http_methods(["GET", "POST"])
def home(request):

    result = None
    error = None
    input_text = ""

    if request.method == "POST":

        input_text = request.POST.get("text", "").strip()
        uploaded = request.FILES.get("document")

        print("\n========== INTELLITEXT DEBUG ==========")
        print("POST DATA:", list(request.POST.keys()))
        print("FILES DATA:", list(request.FILES.keys()))
        print("UPLOADED FILE:", uploaded)

        # PDF Upload
        if uploaded:

            print("FILE NAME:", uploaded.name)
            print("FILE SIZE:", uploaded.size)

            if uploaded.size == 0:
                error = "Uploaded PDF is empty."

            elif uploaded.size > MAX_UPLOAD_BYTES:
                error = "PDF is too large. Maximum allowed size is 8 MB."

            elif not uploaded.name.lower().endswith(".pdf"):
                error = "Please upload a valid PDF file."

            else:
                try:
                    pdf_bytes = uploaded.read()

                    print("ACTUAL BYTE SIZE:", len(pdf_bytes))
                    print("PDF HEADER:", repr(pdf_bytes[:20]))

                    # Check PDF signature
                    if not pdf_bytes.startswith(b"%PDF-"):
                        raise ValueError(
                            "Invalid PDF file. PDF header not found."
                        )

                    # Extract text from PDF
                    with pymupdf.open(
                        stream=pdf_bytes,
                        filetype="pdf"
                    ) as pdf:

                        extracted_pages = []

                        for page in pdf:
                            extracted_pages.append(
                                page.get_text("text")
                            )

                        input_text = "\n".join(extracted_pages).strip()

                    print("EXTRACTED TEXT LENGTH:", len(input_text))

                    if not input_text:
                        error = (
                            "No selectable text found. "
                            "This may be a scanned PDF. "
                            "OCR is not included in this version."
                        )

                except Exception as exc:
                    traceback.print_exc()
                    error = (
                        f"PDF Error: {type(exc).__name__}: {exc}"
                    )

        # Text validation
        if not error:

            if not input_text:
                error = "Paste text or upload a PDF before analyzing."

            elif len(input_text) > MAX_CHARS:
                error = (
                    f"Text is too long. "
                    f"Limit: {MAX_CHARS:,} characters."
                )

            else:
                # NLP Analysis
                try:
                    result = analyze_text(input_text)

                except Exception as exc:
                    traceback.print_exc()
                    error = f"Analysis failed: {type(exc).__name__}: {exc}"

        print("FINAL ERROR:", error)
        print("========== END DEBUG ==========\n")

    return render(
        request,
        "analyzer/home.html",
        {
            "result": result,
            "error": error,
            "input_text": input_text,
        }
    )

