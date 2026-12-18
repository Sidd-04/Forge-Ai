"""Synthesize realistic multi-format demo documents for Demo A (HR) and Demo B (Ship-Spares)."""
from __future__ import annotations

import csv
from pathlib import Path
from fpdf import FPDF

ROOT = Path(__file__).resolve().parent


def _write_pdf(path: Path, title: str, sections: list[tuple[str, str]]) -> None:
    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()
    pdf.set_font("Helvetica", "B", 15)
    pdf.set_x(pdf.l_margin)
    pdf.multi_cell(pdf.epw, 9, title)
    pdf.ln(3)
    for heading, body in sections:
        pdf.set_font("Helvetica", "B", 11)
        pdf.set_x(pdf.l_margin)
        pdf.multi_cell(pdf.epw, 7, heading)
        pdf.set_font("Helvetica", "", 10)
        pdf.set_x(pdf.l_margin)
        pdf.multi_cell(pdf.epw, 6, body)
        pdf.ln(2)
    path.parent.mkdir(parents=True, exist_ok=True)
    pdf.output(str(path))


def generate_hr_demo() -> Path:
    hr_dir = ROOT / "hr_assistant"
    _write_pdf(
        hr_dir / "HR_Leave_Policy.pdf",
        "OceanAI Maritime Corp - HR Leave Policy (Rev 2026)",
        [
            ("1. Annual Paid Leave", "Full-time shore staff receive 24 days of paid annual leave per calendar year, accrued at 2.0 days per month. Unused annual leave up to 5 days may be carried over into Q1 of the following year; any excess above 5 days expires on March 31."),
            ("2. Sick & Medical Leave", "Employees are entitled to 12 days of paid sick leave annually. Absences exceeding 2 consecutive working days require a registered medical practitioner's certificate submitted to HR within 48 hours of return."),
            ("3. Parental & Bereavement Leave", "Primary caregivers receive 16 weeks of paid parental leave; secondary caregivers receive 4 weeks. Bereavement leave is granted for 5 paid days for immediate family members."),
            ("4. Leave Approval Workflow", "Leave requests of 1-3 days require 5 working days' advance notice; requests of 4+ days require 14 days' notice and line manager approval in the HR Portal."),
        ],
    )
    _write_pdf(
        hr_dir / "Employee_Attendance_Policy.pdf",
        "OceanAI Maritime Corp - Employee Attendance Policy",
        [
            ("1. Core Working Hours", "Standard shore office hours are Monday through Friday, 09:00 to 17:30 local time, including a 45-minute lunch break. Core collaboration hours are 10:00 to 16:00."),
            ("2. Hybrid Work & Remote Days", "Eligible shore staff may work remotely up to 2 days per week (Tuesday or Thursday preferred) with prior manager sign-off. Monday and Wednesday are mandatory in-office days."),
            ("3. Punctuality & Late Arrivals", "Arrivals more than 15 minutes after 09:00 without prior notice are logged as late. Three unexcused late arrivals in a 30-day window trigger a formal HR attendance review."),
            ("4. Overtime & Time-Off-In-Lieu", "Authorized overtime beyond 40 hours/week for non-exempt staff is compensated at 1.5x hourly rate or equivalent Time-Off-In-Lieu (TOIL) redeemed within 60 days."),
        ],
    )
    _write_pdf(
        hr_dir / "HR_Benefits_Policy.pdf",
        "OceanAI Maritime Corp - Employee Benefits Policy",
        [
            ("1. Health & Dental Insurance", "Comprehensive medical and dental coverage begins on Day 1 of employment. The company covers 100% of the employee premium and 75% for spouse and up to 2 dependent children."),
            ("2. Learning & Certification Stipend", "Each full-time employee receives an annual USD 1,500 learning budget for courses, conferences, or maritime/AI certifications, subject to manager approval."),
            ("3. Retirement Contribution", "OceanAI matches employee retirement contributions dollar-for-dollar up to 5% of base annual salary, with immediate 100% vesting."),
            ("4. Commuter & Wellness Allowance", "Shore staff receive USD 120/month for public transit or gym membership reimbursement upon submitting monthly receipts."),
        ],
    )
    return hr_dir


def generate_procurement_demo() -> Path:
    proc_dir = ROOT / "procurement_assistant"
    proc_dir.mkdir(parents=True, exist_ok=True)

    rows = [
        ["part_id", "part_name", "category", "compatible_engine", "unit_price_usd", "lead_time_days", "min_order_qty", "supplier_id", "stock_status"],
        ["SP-1001", "Main Engine Fuel Injector", "Fuel System", "MAN B&W 6S50MC", "1280.00", "7", "2", "SUP-01", "In Stock"],
        ["SP-1002", "Turbocharger Bearing Kit", "Turbocharger", "ABB TPL77", "2450.00", "14", "1", "SUP-02", "In Stock"],
        ["SP-1003", "Bilge Pump Impeller Bronze", "Pumps", "Grundfos M-40", "340.50", "3", "4", "SUP-01", "In Stock"],
        ["SP-1004", "Cylinder Liner O-Ring Set", "Engine Seals", "Wartsila 6L46", "195.00", "5", "5", "SUP-03", "Low Stock"],
        ["SP-1005", "Auxiliary Generator AVR", "Electrical", "Yanmar 6EY18AL", "890.00", "10", "1", "SUP-02", "In Stock"],
        ["SP-1006", "Freshwater Cooler Gasket", "Cooling", "Alfa Laval M15", "410.00", "4", "2", "SUP-03", "In Stock"],
        ["SP-1007", "Hydraulic Steering Solenoid", "Navigation & Steering", "Rolls-Royce Tenfjord", "675.00", "12", "1", "SUP-04", "Backorder"],
        ["SP-1008", "Lubricating Oil Filter Element", "Filtration", "Boll & Kirch 6.61", "125.00", "2", "10", "SUP-01", "In Stock"],
    ]
    with open(proc_dir / "ship_spare_parts_catalogue.csv", "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows(rows)

    _write_pdf(
        proc_dir / "Supplier_Information.pdf",
        "Approved Maritime Spares Suppliers Directory",
        [
            ("SUP-01: Nordic Marine Propulsion AS", "Location: Bergen, Norway. Specialties: Fuel systems, pumps, filtration. Payment terms: Net 30. Emergency 24/7 dispatch available with +15% expedite fee. Contact: orders@nordicmarine.example"),
            ("SUP-02: Rotterdam Turbo & Power BV", "Location: Rotterdam, Netherlands. Specialties: Turbochargers, electrical AVR units. Payment terms: Net 45. ISO 9001 & DNV certified. Contact: spares@rtpower.example"),
            ("SUP-03: Singapore Marine Seals Pte Ltd", "Location: Jurong Port, Singapore. Specialties: Engine seals, heat exchanger gaskets. Payment terms: Net 30. Free port delivery for orders over USD 1,000."),
            ("SUP-04: Hamburg Steering & Hydraulics GmbH", "Location: Hamburg, Germany. Specialties: Hydraulic steering solenoids & valves. Payment terms: Net 60. Minimum expedite lead time: 6 days."),
        ],
    )

    _write_pdf(
        proc_dir / "Procurement_Guidelines.pdf",
        "Vessel Spare Parts Procurement Guidelines (SOP-PROC-04)",
        [
            ("1. Approval Thresholds", "Orders up to USD 2,500 may be approved by the Chief Engineer / Procurement Officer. Orders between USD 2,501 and USD 15,000 require Fleet Superintendent approval. Orders above USD 15,000 require VP Technical sign-off and 3 competitive quotes."),
            ("2. Urgent / Vessel-Off-Hire Orders", "If a part is marked Backorder or Low Stock and vessel readiness is impacted, procurement must request 24/7 expedite dispatch or source from an alternate DNV-certified supplier."),
            ("3. Compliance & Documentation", "All critical engine and steering parts must ship with a 3.1 Material Certificate and OEM or DNV-equivalent traceability documentation."),
            ("4. Prohibited Actions", "Procurement staff must NEVER issue purchase orders to unapproved suppliers without VP Technical waiver, nor share internal supplier pricing contracts externally."),
        ],
    )
    return proc_dir


if __name__ == "__main__":
    hr = generate_hr_demo()
    proc = generate_procurement_demo()
    print(f"Generated HR demo docs in: {hr}")
    print(f"Generated Procurement demo docs in: {proc}")
