"""Department rules (T09).

Two uses:
  * suggest_department(text): keyword rules used to RELABEL the support-ticket departments by
    content (their original queue labels are close to random, see the T09 note). Returns the
    best department and how sure the rule is.
  * is_hr_request(text): the Human Resources rule used at routing time. The data has no real
    HR complaints or requests to train a model on, so HR is decided by these keywords.

Guideline (also in configs/routing.yaml):
  IT & Technical Support  software, systems, login/access, outages, security, integrations, data tools
  Finance                 invoices, billing, payments, charges, refunds, fees, subscriptions' cost
  Customer Service        orders, delivery, returns, product quality, product or service questions
                          from customers (pre-sales, features, pricing information), marketing advice
  General Administration  internal business matters: meetings, scheduling, documents, policies
  Human Resources         employees' leave, payroll, hiring, benefits
"""
import re

KEYWORDS = {
    "IT & Technical Support": [
        r"log ?in", r"password", r"sign[- ]?in", r"authenticat\w*", r"access (issue|problem|denied)",
        r"server", r"outage", r"downtime", r"crash\w*", r"bug", r"error", r"malfunction\w*",
        r"software", r"firmware", r"install\w*", r"update[sd]?", r"upgrade\w*", r"configur\w*",
        r"network", r"vpn", r"firewall", r"router", r"connectivity", r"wi-?fi",
        r"secur\w*", r"breach", r"encrypt\w*", r"malware", r"virus", r"cyber\w*", r"vulnerab\w*",
        r"integrat\w*", r"api", r"database", r"sql", r"cloud", r"saas", r"platform",
        r"sync\w*", r"compatib\w*", r"data analytics", r"backup", r"hardware", r"laptop", r"printer",
        r"technical", r"troubleshoot\w*", r"(system|systems) (issue|failure|problem)", r"performance issue",
    ],
    "Finance": [
        r"invoice\w*", r"billing", r"bill(ed|s)?", r"payment\w*", r"charge[sd]?", r"overcharg\w*",
        r"refund\w*", r"fee[s]?", r"subscription (fee|cost|charge|payment|renewal)", r"pric(e|ing) (discrepanc|error)\w*",
        r"credit card", r"transaction\w*", r"reimburs\w*", r"tax", r"receipt",
    ],
    "Customer Service": [
        r"order(ed|s)?", r"deliver\w*", r"shipping", r"shipment", r"return(s|ed)?", r"exchange",
        r"replac\w*", r"warranty", r"damaged", r"defective", r"product (quality|information|details)",
        r"purchase\w*", r"marketing", r"brand", r"advertis\w*", r"campaign", r"seo", r"social media",
        r"pre-?sales", r"quote", r"pric(e|es|ing)", r"costs?", r"demo", r"website traffic",
    ],
    "General Administration": [
        r"meeting", r"schedul\w*", r"appointment", r"document(s|ation)? (request|copy)", r"policy",
        r"office", r"administrat\w*", r"compliance", r"regulat\w*",
    ],
    "Human Resources": [
        r"(annual|sick|maternity|paternity|parental|unpaid) leave", r"leave (request|of absence|balance)",
        r"vacation", r"payroll", r"pay ?slips?", r"salary", r"wages?", r"(employee|staff|health) benefits",
        r"hiring", r"recruit\w*", r"onboarding", r"new hire", r"job offer", r"resign\w*",
        r"human resources", r"\bhr\b",
    ],
}
# Explicit money words count twice: "billing error ... database sync" is a Finance matter.
STRONG = {"Finance": re.compile(r"\b(invoic\w*|billing|refund\w*|overcharg\w*)\b", re.I)}
PATTERNS = {dep: [re.compile(r"\b" + k + r"\b", re.I) for k in ks] for dep, ks in KEYWORDS.items()}


def keyword_hits(text):
    """{department: [matched keywords]} for every department with at least one hit."""
    out = {}
    for dep, pats in PATTERNS.items():
        hits = sorted({m.group(0).lower() for p in pats for m in p.finditer(text or "")})
        if hits:
            out[dep] = hits
    return out


def suggest_department(text):
    """(department or None, margin, hits). margin = lead in distinct keywords over the runner-up
    (explicit money words count twice). None when no keyword matches or two departments tie."""
    hits = keyword_hits(text)
    if not hits:
        return None, 0, hits
    score = {d: len(h) + (1 if d in STRONG and STRONG[d].search(text) else 0) for d, h in hits.items()}
    ranked = sorted(score, key=score.get, reverse=True)
    lead = score[ranked[0]] - (score[ranked[1]] if len(ranked) > 1 else 0)
    return (ranked[0] if lead > 0 else None), lead, hits


def is_hr_request(text):
    """True when the text has an HR keyword (leave, payroll, hiring, ...)."""
    return any(p.search(text or "") for p in PATTERNS["Human Resources"])
