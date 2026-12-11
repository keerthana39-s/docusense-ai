from fpdf import FPDF
import os

os.makedirs("data", exist_ok=True)

policies = {
    "HR_Policy_2023.pdf": {
        "title": "ACME CORP - HR & LEAVE POLICY (2023)",
        "meta": "Version: 1.0 | Effective Date: 2023-01-01 | Status: SUPERSEDED",
        "body": (
            "1. Annual Leave Policy\n"
            "All full-time employees are entitled to 15 days of paid annual leave per calendar year.\n"
            "Unused leave up to 5 days may be carried forward to the next year.\n\n"
            "2. Remote Work Policy\n"
            "Employees may work remotely up to 2 days per week with manager approval.\n\n"
            "3. Resignation Notice Period\n"
            "Confirmed employees must serve a 30-day notice period upon resignation."
        ),
    },
    "HR_Policy_2024.pdf": {
        "title": "ACME CORP - HR & LEAVE POLICY (2024)",
        "meta": "Version: 2.0 | Effective Date: 2024-01-01 | Status: SUPERSEDED",
        "body": (
            "1. Annual Leave Policy\n"
            "All full-time employees are entitled to 18 days of paid annual leave per calendar year.\n"
            "Unused leave up to 8 days may be carried forward to the next year.\n\n"
            "2. Remote Work Policy\n"
            "Employees may work remotely up to 3 days per week under the hybrid work framework.\n\n"
            "3. Resignation Notice Period\n"
            "Confirmed employees must serve a 60-day notice period upon resignation."
        ),
    },
    "HR_Policy_2025.pdf": {
        "title": "ACME CORP - HR & LEAVE POLICY (2025)",
        "meta": "Version: 3.0 | Effective Date: 2025-01-01 | Status: APPROVED",
        "body": (
            "1. Annual Leave Policy\n"
            "All full-time employees are entitled to 20 days of paid annual leave per calendar year.\n"
            "Unused leave up to 10 days may be carried forward to the next year.\n\n"
            "2. Remote Work Policy\n"
            "Employees may work remotely up to 3 days per week. Core collaboration hours are 10 AM to 4 PM.\n\n"
            "3. Resignation Notice Period\n"
            "Confirmed employees must serve a 60-day notice period upon resignation."
        ),
    },
    "Employee_Handbook_Draft_2025.pdf": {
        "title": "ACME CORP - EMPLOYEE HANDBOOK (2025)",
        "meta": "Version: 3.1-DRAFT | Effective Date: 2025-02-01 | Status: DRAFT",
        "body": (
            "1. Leave Entitlement Summary\n"
            "Full-time staff receive 15 days of paid annual leave per year.\n"
            "Note: This handbook is awaiting final HR Director sign-off."
        ),
    },
}

for filename, content in policies.items():
    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Helvetica", "B", 14)
    pdf.cell(0, 10, content["title"], ln=True)
    pdf.set_font("Helvetica", "I", 10)
    pdf.cell(0, 8, content["meta"], ln=True)
    pdf.ln(5)
    pdf.set_font("Helvetica", "", 11)
    pdf.multi_cell(0, 7, content["body"])
    pdf.output(os.path.join("data", filename))
    print(f"Created data/{filename}")