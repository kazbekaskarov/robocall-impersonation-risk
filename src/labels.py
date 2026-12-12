"""Deterministic mapping from ITG campaign identifiers to task labels.

The dataset contains *no legitimate calls*: every recording was cited by the FTC as an
illegal robocall. A "fraud vs. legitimate" task therefore cannot be built without
inventing data. Instead we define a scam-risk task whose labels come only from the
campaign identifier the Industry Traceback Group assigned to each call (Attachment A
of the FTC letter, or, for a minority of files, the identifier embedded in the file name
the FTC published):

  label 1  impersonation_scam      the identifier says the caller poses as a government
                                    agency, law-enforcement / legal body, or a named
                                    company / brand (incl. fake order / account alerts)
  label 0  other_illegal_robocall  unsolicited telemarketing offers (warranties, credit-
                                    card rates, debt / student-loan relief, solar,
                                    discounts, travel, insurance) and informational / test
                                    calls; illegal, but not impersonation by identifier

Rules are applied in order; the first match wins. Explicit "Impers"/"Imposter" markers
take precedence. ``ambiguous=True`` marks identifiers whose class is our interpretation
rather than explicit in the identifier; results are reported with and without them.
The rules were fixed before any model was trained and never revised from model output.
"""
from __future__ import annotations

import re

# (pattern, fine_category, label, ambiguous)
RULES: list[tuple[str, str, int, bool]] = [
    # --- explicit impersonation markers --------------------------------------
    (r"impers|imposter|imperson|govtimper", "explicit_impersonation", 1, False),
    # --- government / legal authority ----------------------------------------
    (r"^s?sa-|socialsecurity|social_security", "government_impersonation", 1, False),
    (r"^irs-|internalrevenue", "government_impersonation", 1, False),
    (r"cbp|customsandborder", "government_impersonation", 1, False),
    (r"consulate|exit-entry", "government_impersonation", 1, False),
    (r"legal|lawenforcement", "legal_threat_impersonation", 1, False),
    # --- brand / account / order fraud ----------------------------------------
    (r"^amazon|apple|paypal|microsoft|cashapp|wells_fargo|fedex|atandt|at&t", "brand_impersonation", 1, False),
    (r"utility-?30min|utilitydisconnect|utility-disconnect", "utility_disconnection_threat", 1, False),
    (r"computer-hijack|techsupport|tech-support", "tech_support_scam", 1, False),
    (r"chinese-(packagedelivery|expressreturn)", "delivery_impersonation", 1, False),
    (r"grandparent", "relative_impersonation", 1, False),
    (r"phishing|accountbreached|compromised", "account_compromise_alert", 1, False),
    (r"authorized-order|recent-purchase|purchasenotification", "order_alert_fraud", 1, True),
    (r"medicare-ineligible", "government_impersonation", 1, True),
    (r"customer_service", "brand_impersonation", 1, True),
    # --- other illegal robocalls (telemarketing / offers / informational) -----
    (r"autowarranty", "auto_warranty_offer", 0, False),
    (r"utilityratereduction|electricrebate", "utility_offer", 0, True),
    (r"visaalert", "credit_card_rate_offer", 0, True),
    (r"ccirr|creditcard|interestrate|ratereduction", "credit_card_rate_offer", 0, False),
    (r"debt|taxreduction", "debt_relief_offer", 0, False),
    (r"t?udentloan", "student_loan_relief_offer", 0, False),
    (r"solar|cleanenergy|homeservices", "energy_home_offer", 0, False),
    (r"utility-(supplycharges|discount)|utilityrebate", "utility_offer", 0, True),
    (r"discount-dire|discount-avail", "discount_offer", 0, False),
    (r"hotel-complimentary|^travel", "travel_offer", 0, True),
    (r"insurance|medicare", "insurance_health_offer", 0, False),
    (r"covid-19relief", "relief_offer", 0, True),
    (r"staysafestayhome|testcall", "informational_test_call", 0, False),
    (r"^utility$", "utility_offer", 0, True),
]
_COMPILED = [(re.compile(p, re.I), c, l, a) for p, c, l, a in RULES]

LABEL_NAMES = {0: "other_illegal_robocall", 1: "impersonation_scam"}


def map_campaign(campaign: str | None) -> tuple[str | None, int | None, bool | None]:
    if not campaign:
        return None, None, None
    for rx, cat, lab, amb in _COMPILED:
        if rx.search(campaign):
            return cat, lab, amb
    return None, None, None


def campaign_family(campaign: str) -> str:
    """Strip phase suffixes / punctuation so that e.g. 'Amazon-AuthorizeOrder-P3' and
    'Amazon-AuthorizeOrder' share one family (used for leakage-safe grouping)."""
    c = re.sub(r"\(.*?\)?$", "", campaign)
    c = re.sub(r"-?p\d+$", "", c, flags=re.I)
    c = re.sub(r"[^a-z0-9]", "", c.lower())
    return c
