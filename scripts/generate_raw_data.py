"""
Synthetic raw-data generator.

IMPORTANT / HONESTY NOTE: this generates SYNTHETIC data. It is not real
customer data. What is real is the *shape* of the mess: duplicated rows,
missing fields, HTML fragments left over from an email gateway, mojibake
from a bad encoding round-trip, PII embedded in free text, inconsistent
category labels, and out-of-range timestamps. These are the defect classes
you actually hit when ingesting a real support-ticket export, and the
cleaning pipeline in pipeline/clean.py is written against them.

Run:  python scripts/generate_raw_data.py
"""
from __future__ import annotations

import csv
import os
import random
from datetime import datetime, timedelta

random.seed(42)

OUT_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "raw")

CATEGORIES = ["billing", "login_auth", "shipping", "bug_report", "feature_request"]

# Deliberately inconsistent label spellings — the pipeline must normalize these.
CATEGORY_ALIASES = {
    "billing": ["billing", "Billing", "BILLING", "billing ", "payments"],
    "login_auth": ["login_auth", "login", "auth", "Login/Auth", "account_access"],
    "shipping": ["shipping", "Shipping", "delivery", "shipping/delivery"],
    "bug_report": ["bug_report", "bug", "Bug Report", "defect"],
    "feature_request": ["feature_request", "feature", "Feature Request", "enhancement"],
}

TEMPLATES = {
    "billing": [
        "I was charged twice for my subscription this month. Order {order}. Please refund.",
        "My invoice shows {amount} but my plan should be {amount2}. Can you check?",
        "I cancelled last month but was still billed. Card ending {card}.",
        "Need a VAT receipt for order {order} for my company accounting.",
    ],
    "login_auth": [
        "I can't log in, it says my password is wrong but I just reset it.",
        "Two-factor code never arrives on my phone {phone}. Locked out since yesterday.",
        "SSO login redirects me back to the login page in a loop.",
        "My account says suspended but I never got an email explaining why.",
    ],
    "shipping": [
        "Order {order} says delivered but nothing arrived. I live at {address}.",
        "Package is stuck at customs for 3 weeks. Tracking hasn't updated.",
        "Wrong item shipped — I ordered the blue one, received black.",
        "Can I change the delivery address on order {order}? Moving next week.",
    ],
    "bug_report": [
        "The export to CSV button does nothing on Firefox. Console shows a 500 error.",
        "App crashes every time I open the settings page on iOS 17.",
        "Dashboard numbers don't match the report I download. Off by about 12%.",
        "Search returns no results even for items I know exist.",
    ],
    "feature_request": [
        "Would love a dark mode for the dashboard.",
        "Please add bulk export — doing this one by one takes hours.",
        "Can you support SAML SSO? Our security team requires it.",
        "An API endpoint for usage stats would save us a lot of manual work.",
    ],
}

HTML_WRAPPERS = [
    "<div dir='ltr'>{body}</div>",
    "<p>{body}</p><br><br><div class='gmail_quote'>On Mon, Jan 8, 2024 at 3:14 PM Support &lt;support@example.com&gt; wrote:<br>&gt; Please reply above this line</div>",
    "{body}<br/><hr><span style='color:#888'>Sent from my iPhone</span>",
]

SIGNATURES = [
    "\n\n--\nBest regards,\nJordan Miller\njordan.miller@example.com\n+1-555-0142",
    "\n\nThanks,\nSam\nsam.chen@acme-corp.example | 555-0199",
    "\n\nRegards,\nAlex Rivera\nAccount ID: ACC-88213",
    "",
    "",
]

MOJIBAKE_MAP = {"'": "â€™", '"': "â€œ", "—": "â€”", "é": "Ã©"}


def _mojibake(text: str) -> str:
    for k, v in MOJIBAKE_MAP.items():
        text = text.replace(k, v)
    return text


def _make_body(cat: str) -> str:
    t = random.choice(TEMPLATES[cat])
    return t.format(
        order=f"ORD-{random.randint(10000, 99999)}",
        amount=f"${random.randint(20, 400)}.{random.randint(10, 99)}",
        amount2=f"${random.randint(10, 200)}.{random.randint(10, 99)}",
        card=f"{random.randint(1000, 9999)}",
        phone=f"+1-555-0{random.randint(100, 199)}",
        address=f"{random.randint(10, 999)} Maple St, Springfield",
    )


def generate(n: int = 400) -> list[dict]:
    rows: list[dict] = []
    base = datetime(2024, 1, 1)

    for i in range(n):
        cat = random.choice(CATEGORIES)
        body = _make_body(cat) + random.choice(SIGNATURES)

        # ~35% arrive as HTML from the email gateway
        if random.random() < 0.35:
            body = random.choice(HTML_WRAPPERS).format(body=body.replace("\n", "<br>"))
        # ~12% suffered an encoding round-trip
        if random.random() < 0.12:
            body = _mojibake(body)
        # ~6% have leading/trailing whitespace noise
        if random.random() < 0.06:
            body = f"   \t{body}\n\n\n   "

        created = base + timedelta(hours=random.randint(0, 24 * 180))
        # ~3% have a corrupt future timestamp
        if random.random() < 0.03:
            created = base + timedelta(days=random.randint(3000, 5000))

        row = {
            "ticket_id": f"TCK-{100000 + i}",
            "created_at": created.isoformat(),
            "category": random.choice(CATEGORY_ALIASES[cat]),
            "priority": random.choice(["low", "medium", "high", "P1", "P2", "", "urgent"]),
            "subject": _make_body(cat)[:60],
            "body": body,
            "customer_email": random.choice(
                [f"user{i}@example.com", f"USER{i}@Example.COM", "", f" user{i}@example.com "]
            ),
            "resolved": random.choice(["true", "false", "TRUE", "0", "1", ""]),
        }
        rows.append(row)

    # ~8% exact duplicate rows (same ticket exported twice)
    for _ in range(int(n * 0.08)):
        rows.append(dict(random.choice(rows)))

    # ~5% rows with a missing critical field
    for _ in range(int(n * 0.05)):
        r = dict(random.choice(rows))
        r[random.choice(["body", "category", "created_at"])] = ""
        r["ticket_id"] = f"TCK-{random.randint(900000, 999999)}"
        rows.append(r)

    random.shuffle(rows)
    return rows


KB_ARTICLES = {
    "billing_refunds.md": """# Refunds and Duplicate Charges

If a customer reports a duplicate charge, first verify in the billing system
whether two authorizations exist for the same order ID. Duplicate
authorizations frequently occur when a payment page is submitted twice; only
one is usually captured, and the second expires automatically within 7
business days.

If both charges were captured, issue a full refund for the duplicate. Refunds
post to the customer's statement within 5-10 business days depending on their
issuing bank. This timing is controlled by the bank, not by us, and cannot be
accelerated from our side.

For VAT or tax receipts, direct the customer to Billing > Invoices in their
account settings, where every invoice can be downloaded as a PDF with the
company's registered tax details.
""",
    "login_troubleshooting.md": """# Login and Authentication Issues

The most common cause of "password is wrong after reset" is that the reset
link was opened in a different browser session than the one being used to log
in. Ask the customer to complete the reset and login in the same browser.

If two-factor codes are not arriving by SMS, check whether the phone number on
file is correct and whether the carrier is on the known-delivery-issue list.
As a workaround, backup codes generated at enrollment can be used, and
authenticator-app 2FA is more reliable than SMS.

SSO redirect loops almost always indicate a clock skew between the identity
provider and our servers, or a stale session cookie. Ask the customer to clear
cookies for the domain and retry. If it persists, escalate to the identity
team with the SAML response captured from the browser network tab.

Suspended accounts are triggered automatically by the fraud system. Support
agents cannot unsuspend directly; these must be escalated to Trust and Safety.
""",
    "shipping_policy.md": """# Shipping, Delivery, and Address Changes

A package marked delivered but not received should first be checked against
the carrier's GPS drop coordinates, which are available in the carrier portal.
Most such cases are deliveries to a neighbor or a building mailroom. If the
coordinates do not match the delivery address, file a carrier claim.

Customs delays exceeding 14 days are outside carrier SLA. In these cases we
reship at no cost to the customer and file the claim ourselves rather than
asking the customer to wait.

Delivery addresses can be changed only while an order is in "processing"
status. Once the label is printed, the address is locked and the order must be
cancelled and re-placed.

Wrong-item shipments are a fulfillment error. Send a prepaid return label and
ship the correct item immediately without waiting for the return to arrive.
""",
    "escalation_matrix.md": """# Escalation Matrix and Severity Definitions

P1 (critical) is reserved for issues where a customer cannot access the
product at all, or where data loss or a security concern is suspected.
P1 tickets page the on-call engineer immediately and must be acknowledged
within 15 minutes.

P2 (high) covers significant degradation with a workaround available, such as
a broken export function or a feature failing on one browser. P2 has a
four-hour response target during business hours.

P3 (normal) covers everything else, including feature requests and general
questions, with a one-business-day response target.

Any ticket mentioning suspected fraud, account takeover, or a data breach must
be escalated to Trust and Safety regardless of its apparent severity, and must
not be resolved by a support agent directly.

Billing disputes above 500 USD require finance approval before a refund is
issued.
""",
}


def main() -> None:
    os.makedirs(OUT_DIR, exist_ok=True)
    rows = generate()
    path = os.path.join(OUT_DIR, "tickets_raw.csv")
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"Wrote {len(rows)} raw ticket rows -> {path}")

    kb_dir = os.path.join(os.path.dirname(__file__), "..", "data", "knowledge_base")
    os.makedirs(kb_dir, exist_ok=True)
    for name, content in KB_ARTICLES.items():
        with open(os.path.join(kb_dir, name), "w", encoding="utf-8") as f:
            f.write(content)
    print(f"Wrote {len(KB_ARTICLES)} knowledge-base articles -> {kb_dir}")


if __name__ == "__main__":
    main()
