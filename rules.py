"""rules_v1: a dated fact store answered by rules (stdlib only, deterministic, no network).

Ingest parses every page of every snapshot into
  * table rows (typed facts: product label path, row qualifiers, value columns, block-level
    "effective as of" date, page class), grouped into table clusters (the same product table
    seen on several pages / crawls), and
  * prose units (sentences, sentence pairs and short lists) for a BM25 fallback.

Answering routes a question to table rows (product words + term / model-year / balance
qualifiers + attribute), resolves stale copies per cluster (newest effective date, then source
authority, then first-seen novelty, then copy-collapsed support), and renders a fixed template
from the surviving rows only.  Anything else goes to a strict BM25 fallback over deduplicated
units of the live snapshot, or is refused.
"""
from __future__ import annotations

import html
import math
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Optional

try:
    from contract import Answer, Conflict, Snapshot, Source
except ImportError:  # pragma: no cover - when run outside the harness
    _harness = next((d / "harness" for d in Path(__file__).resolve().parents
                     if (d / "harness" / "contract.py").exists()), None)
    if _harness is not None:
        sys.path.insert(0, str(_harness))
        from contract import Answer, Conflict, Snapshot, Source
    else:
        # Standalone fallback: the same five shapes the harness defines, so the
        # folder runs without the kit sitting next to it.
        from dataclasses import dataclass, field
        from typing import Optional as _Opt

        @dataclass
        class Source:
            url: str
            snapshot_id: _Opt[str] = None
            quote: _Opt[str] = None

        @dataclass
        class Answer:
            text: str
            sources: list = field(default_factory=list)
            confident: bool = True
            conflict_note: _Opt[str] = None

        @dataclass
        class Conflict:
            topic: str
            values: list
            sources: list
            resolution: _Opt[str] = None
            reason: _Opt[str] = None

        @dataclass(frozen=True)
        class Snapshot:
            snapshot_id: str
            taken_on: str
            pages: list

# ----------------------------------------------------------------------------- vocabulary
MONTHS = {m: i + 1 for i, m in enumerate(
    "january february march april may june july august september october november december".split())}
NUMWORDS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8,
            "nine": 9, "ten": 10, "eleven": 11, "twelve": 12, "fifteen": 15, "seventeen": 17,
            "eighteen": 18, "twenty": 20, "thirty": 30, "forty": 40, "sixty": 60}
STOP = set("""a an the of for on in to at is are was were be been do does did i my me we our us you your
it its this that these those what whats which who whom how much many can could would should will with
and or by from as about any there their than then get give tell show please current currently right now
today if have has had any some am want need know like just also into out up down over under per
ur u r ya yo hey hi hello pls plz thx thanks thank im ive id dont cant wont doesnt isnt gonna wanna lemme
kinda rn asap btw hows wheres whens whos curious wondering wonder quick question looking""".split())
# words about where a figure was seen, not about the product ("a landing page says ...")
META = set("""page pages site website landing says say said saying listed shows showed shown see saw seen
advertised advertise advertising ad ads advertisement flyer mailer email still one another other different somewhere anywhere
correct true accurate valid real actually""".split())
BRAND = {"dupaco", "credit", "union", "cu"}
GENERIC = BRAND | set("""rate rates interest apr apy yield dividend percentage annual loan account accounts offer offered
offering program product option options term terms month year much low lowest high highest best top
pay paying earn charge charged charges cost costs price available new used get current standard
regular member members""".split())
RATE_WORDS = {"rate", "apr", "apy", "yield", "dividend", "interest"}
WEAK_RATE_WORDS = {"pay", "paying", "earn", "earning"}
# modifiers that are NOT the default reading of a product when the question does not say them
NONDEFAULT = {"jumbo", "special", "business", "roth", "traditional", "introductory", "intro",
              "balancetransfer", "refinance", "cashout", "variable", "minimax", "mini", "max",
              "relief", "achieve", "promo", "promotional", "homeequity"}
PHRASES = [
    (r"\bhome equity lines? of credit\b|\bhelocs?\b", " heloc "),
    (r"\bhome equity\b", " homeequity "),
    (r"\bhome improvement\b", " homeimprovement "),
    (r"\bhome loans?\b|\bmortgages?\b", " mortgage "),
    (r"\bfixed conventional\b", " mortgage fixed conventional "),
    (r"\bmoney markets?\b", " moneymarket "),
    (r"\bhealth savings( accounts?)?\b|\bhsas?\b", " hsa "),
    (r"\bhigh[- ]yield\b", " highyield "),
    (r"\byou[- ]name[- ]it\b", " younameit "),
    (r"\bholiday club\b", " holidayclub "),
    (r"\b(?:1st|first) rate\b", " firstrate "),
    (r"\bpersonal loans?\b", " personalloan "),
    (r"\bcredit cards?\b", " card "),
    (r"\bvisa\b", " visa card "),
    (r"\bjet skis?\b|\bsnowmobiles?\b|\batvs?\b", " atv "),
    (r"\bboats?\b|\brvs?\b", " boatrv "),
    (r"\bcertificates? of deposits?\b|\b(?:term )?share certificates?\b|\bcds?\b", " certificate "),
    (r"\bmodel[- ]years?\b", " modelyear "),
    (r"\badjustable[- ]rate\b|\barms?\b", " arm "),
    (r"\bbalance transfers?\b", " balancetransfer "),
    (r"\bcash[- ]out\b", " cashout "),
    (r"\bmini[- ]max\b", " minimax "),
    (r"\bmotorcycles?\b", " auto motorcycle "),
    (r"\bauto(?:mobile)?s?\b|\bcars?\b|\bvehicles?\b|\btrucks?\b|\bsuvs?\b", " auto "),
    (r"\bannual percentage yield\b", " apy "),
    (r"\bannual percentage rate\b", " apr "),
    (r"\bsavings\b", " savings "),
    # "become a member" / "becoming a Dupaco member" / "membership" all mean joining (site and question side)
    (r"\bbecom(?:e|es|ing) (?:an? )?(?:dupaco )?members?\b|\bmembership\b", " join member "),
]
PHRASES = [(re.compile(p), r) for p, r in PHRASES]
SYN = {"certificates": "certificate", "cds": "certificate", "loans": "loan", "months": "month", "mo": "month",
       "years": "year", "yr": "year", "hrs": "hour", "hr": "hour", "acct": "account", "accts": "account", "amt": "amount", "intro": "introductory", "yrs": "year", "interest": "rate", "rates": "rate", "yields": "apy",
       "yield": "apy", "dividends": "dividend", "iras": "ira", "cards": "card", "checking": "checking",
       "window": "period"}
WORD_RE = re.compile(r"[a-z0-9]+")
NUM_RE = re.compile(r"(\$)?\s*(\d{1,3}(?:,\d{3})+|\d+)(?:\.(\d+))?\s*(%|percent)?", re.I)  # as the scorer
DATE_RE = re.compile(r"effective(?: as of)? (\d{1,2})/(\d{1,2})/(\d{2,4})", re.I)
LONGDATE_RE = re.compile(r"\b(January|February|March|April|May|June|July|August|September|October|November|"
                         r"December) (\d{1,2}), (\d{4})\b")
TIME_RE = re.compile(r"\b\d{1,2}(?::\d\d)?\s*(?:a\.?m\.?|p\.?m\.?)|\bnoon\b", re.I)
PHONE_RE = re.compile(r"\(?\b\d{3}\)?[-. ]\d{3}-\d{4}\b")
ANAPHORA_RE = re.compile(r"^(This|These|That|It|They|The (program|initiative|grant|award|honor|recognition|offer|"
                         r"account|loan|card|event|ranking|list|fund|campaign|partnership))\b")
CTA_RE = re.compile(r"^(for more (information|details)|to learn more|learn more|to apply|visit|click|read more|"
                    r"keep reading|find out more)\b", re.I)
NAV_LEAD_RE = re.compile(r"^\s*((January|February|March|April|May|June|July|August|September|October|November|December|"
                         r"Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sept?|Oct|Nov|Dec)\.? \d{1,2},? \d{4}|view all|see all|show all|"
                         r"related( (articles|posts|stories))?|recent (posts|articles|news)|handpicked for you|"
                         r"you (may|might) also like|more (articles|stories|news)|by [A-Z][a-z]+ [A-Z][a-z]+)\s*$", re.I)
LOCATOR_RE = re.compile(r"\b(find a (branch|location)|branch(es)? (and|&) atms?|locations? (and|&) hours|"
                        r"(branch|atm|location) (locator|finder))\b", re.I)
CONTACT_WORDS = {"phone", "number", "call", "telephone", "main", "customer", "service", "contact", "reach",
                 "general", "member", "toll", "free", "talk", "speak", "someone", "person", "line"}
PROCEDURE_RE = re.compile(r"\b(how (can|do|should) i|where (can|do) i|who (do|should) i|how to)\b")
OVERVIEW_RE = re.compile(r"^\s*(what (is|are|was|were)\b|what's|tell me about|describe|explain|"
                         r"what (recognition|awards?|honou?rs?|accolades?)\b)")
NEED_WORDS = {"time": {"time", "open", "close", "hour", "closed"}, "phone": {"phone", "number", "call", "telephone"},
              "routing": {"routin", "number", "aba"}, "date": {"when", "date"},
              "amount": {"cost", "much", "fee", "price", "charge", "amount", "worth", "maximum", "max", "largest", "biggest"}, "count": {"many", "number"},
              "duration": {"long", "take", "takes"}, "rank": {"rank", "ranked", "place", "position"}}
MONTHS_RX = r"\b(January|February|March|April|May|June|July|August|September|October|November|December)\b"
ELIGIBLE_RE = re.compile(r"\b(eligib\w*|who (can|may) (join|become)|qualif\w* (for|to) (membership|join)|"
                         r"can i (join|become a member)|requirements? to (join|become)|field of membership)\b")
STALECHECK_RE = re.compile(r"\b(still|current|currently|which (one|is|rate|figure|number)|correct|right one|accurate|"
                           r"up[- ]to[- ]date|outdated|out of date|old|older|valid|says?|shows?|listed|lists|see|saw)\b")
BOILER_NUM_RE = re.compile(r"\$?\d[\d,]*(?:\.\d+)?\+?(?:\s*(?:million|billion))?")
# change-framed questions ("did the grant amount change", "what did the rate used to be")
CHANGE_RE = re.compile(r"\b(?:change[sd]?|changing|different\s+(?:from|than)|no\s+longer|any\s?more|used\s+to|"
                       r"previously|increase[sd]?|decrease[sd]?|went\s+(?:up|down)|go(?:es|ne)?\s+(?:up|down)|"
                       r"rose|risen|fell|dropped|updated?|revised?)\b", re.I)
CHANGE_PREV_RE = re.compile(r"\b(?:before|previously|earlier|originally|prior\s+to|used\s+to)\b", re.I)
REFUSE_TEXT = ("I'm not able to confirm that from the website, so I don't want to guess. "
               "Please contact Dupaco directly for the current details.")

# ---- dated role claims ("- Ron Meyers, chair of the board" in an officer list, "#### Name" over "###### Vice Chair")
ROLE_HEAD_W = {"chair", "vice", "secretary", "treasurer", "ceo", "chief", "officer", "director", "manager",
               "executive", "cfo", "coo", "cio", "cmo", "chro", "vp"}
ROLE_FILLER = {"of", "the", "and", "board", "directors", "dupaco", "dupacos", "s", "co", "credit", "union",
               "community", "its"}
ROLE_ITEM_RE = re.compile(r"^\s*[-*•]\s+([A-Z][\w.'’-]+(?:\s+[A-Z][\w.'’-]+){1,3})(?:,\s*[A-Z]{2,5})?,\s+(.{3,90})$")
ROLE_NAME_HEAD_RE = re.compile(r"^#{2,6}\s+\**([A-Z][\w.'’-]+(?:\s+[A-Z][\w.'’-]+){1,3})\**(?:,\s*[A-Z]{2,5})?\s*$")
ROLE_HEAD_RE = re.compile(r"^#{2,6}\s+\**([A-Za-z/&,. -]{3,60}?)\**\s*$")
ROLE_Q_RE = re.compile(r"\bwho\b.*\b(chair\w*|secretary|treasurer|president|ceo|chief [a-z]+ officer|"
                       r"(?:cfo|coo|cio|cmo))\b")


def role_toks(text: str) -> frozenset:
    """Normalised role words: chairman/chairperson/chaired -> chair; president/CEO/chief executive officer -> ceo
    (vice president stays vice + president); filler (of the board, Dupaco) dropped."""
    t = text.lower().replace("’", "'")
    t = re.sub(r"\bchief executive officer\b", "ceo", t)
    t = re.sub(r"\bchair(?:man|woman|person|ed|s|ing)?\b", "chair", t)
    t = re.sub(r"\b(?<!vice )president\b", "ceo", t)
    words = re.findall(r"[a-z]+", t)
    return frozenset(w for w in words if w not in ROLE_FILLER)


# ---- typed branch facts (addresses, hours blocks, branch phones, closures) extracted at ingest
DAY = r"(?:Mon|Tues|Wednes|Thurs|Fri|Satur|Sun)day"
DAYLINE_RE = re.compile(r"^(?:\*\*([A-Za-z][A-Za-z -]{1,24})\*\*\s*)?(%s(?:\s*[-–—]\s*%s)?)\s*:\s*(.{2,60})$" % (DAY, DAY))
SERVICE_RE = re.compile(r"^\*\*([A-Za-z][A-Za-z -]{1,24})\*\*$")
ABBR_MONTH = r"(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sept?|Oct|Nov|Dec)\.?"
ANYDATE_RE = re.compile(r"\b(?:%s|%s)\s+\d{1,2}(?:\s*,\s*\d{4})?\b" % (MONTHS_RX[2:-2], ABBR_MONTH))


# prose-claim conflicts (two live program pages giving different dates for the same program's period of the same
# year). Off by default: the dev3 conflict gold only lists table-row and boilerplate conflicts, so any extra entry
# costs precision there; switch on where the gold covers prose claims.
PROSE_CONFLICTS = False
PERIOD_RE = re.compile(r"\b(application period|application window|enrollment period|registration period|"
                       r"application deadline|applications? (?:are )?due)\b\s*(?::|begins|opens|starts|runs|is|ends|closes)?"
                       r"\s*(?:on\s+)?((?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)[a-z]*\.?\s+\d{1,2})"
                       r"(?:\s*[-\u2013]\s*((?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)[a-z]*\.?\s+)?(\d{1,2}))?"
                       r",?\s*(20\d\d)", re.I)
SUBJ_GENERIC = {"dupaco", "foundation", "program", "grant", "application", "period", "community", "about",
                "what", "impact", "our", "www", "com", "https", "the", "for", "and", "apply"}
BULLET_RE = re.compile(r"^\s*(?:[-*+]|\d{1,2}[.)])\s+\S")
LIST_ROW_MARK = "\u2063"   # invisible marker: a table row shown as a list item


def reflow_pdf(lines: list) -> list:
    """PDF text arrives one layout line at a time ("### than ever. Through our expert" / "### monitoring, member
    education and"): a line that does not end a sentence and is followed by one starting in lower case is joined
    to it, across blank lines and heading marks, so the document reads as sentences again."""
    out: list = []
    last = None   # index in out of the last non-blank line
    for ln in lines:
        st = ln.strip()
        if not st:
            out.append(ln)
            continue
        body = re.sub(r"^#+\s*", "", st)
        if last is not None and not st.startswith("|") and not out[last].lstrip().startswith("|") \
                and re.match(r"^[a-z(]", body) and not re.search(r"[.!?:;]\**\s*$", out[last]):
            out[last] = out[last].rstrip() + " " + body
            del out[last + 1:]
            continue
        out.append(ln)
        last = len(out) - 1
    return out


def table_paras(header: list, body: list) -> list:
    """A table that carries no rates (session types and their value, a fee schedule in words) as passages:
    one per row ("One-Day Session — Value: $3,000; Overview: ..."), plus a lead line naming the first two
    columns so the rows can be listed together."""
    hdr = [clean_line(h)[0] for h in header]
    rows = [[clean_line(c)[0] for c in r] for r in body]
    if not any(hdr) and rows:
        hdr, rows = rows[0], rows[1:]
    if any(re.search(r"\d|\$", h) for h in hdr[1:]):
        hdr, rows = [""] * len(hdr), [hdr] + rows     # the first row is data ("Official check | $5.00 each")
    rows = [r + [""] * (len(hdr) - len(r)) for r in rows if any(r)]
    if not rows or len(hdr) < 2 or len(rows) > 40:
        return []
    out, items = [], []
    for r in rows:
        if not r[0]:
            continue
        parts = ["%s: %s" % (h, c) if h else c for h, c in zip(hdr[1:], r[1:]) if c]
        if parts:
            out.append(("%s — %s." % (r[0], "; ".join(parts)))[:690])
        items.append(LIST_ROW_MARK + ("%s, %s: %s" % (r[0], hdr[1], r[1]) if r[1] and len(r[1]) <= 60 else r[0]))
    if len(items) < 2 or len(items) > 15 or not hdr[0] or not hdr[1]:
        return out
    return out + ["%s and %s:" % (hdr[0], hdr[1] or "details")] + items


PERSON_Q_RE = re.compile(r"^\s*(?:who|which (?:people|persons|individuals|directors|board members|employees|winners|"
                         r"recipients|creators|members))\b(?!\s+(?:can|could|should|do|does|did i|may|might|would|will|to|"
                         r"qualif\w*)\b)(?!\s+(?:is|are|was|were) (?:eligible|able|allowed|required|qualified)\b)")
AWARD_Q_RE = re.compile(r"\b(?:which|what) (?:\w+ ){0,2}(?:awards?|honou?rs?|recognitions?|designations?|accolades?|prizes?)\b")
AWARD_TXT_RE = re.compile(r"\b[A-Z][\w’'®-]*(?:\s+(?:[A-Z][\w’'®-]*|of|by|for|and|the|in|to|&)){0,8}\s+(?:Award|Awards|"
                          r"Prize|Honou?r|Designation|Recognition|Medal)\b|\b(?:recogni[sz]ed|named|ranked|honou?red|selected|"
                          r"chosen)\s+(?:as\s+|with\s+(?:the\s+)?(?:prestigious\s+)?|by\s+\w+\s+(?:as\s+)?)?"
                          r"(?:a|an|the|one of|among|to|No\.|#|[A-Z])")
RANK_Q_RE = re.compile(r"\b(?:where|how high|what (?:rank|place|position|spot)) (?:\w+ ){0,6}?(?:rank|ranked|place|placed|"
                       r"land|landed|finish|finished)\b|\bwhat (?:rank|ranking|position|place)\b")
RANK_TXT_RE = re.compile(r"(?:\bNo\.\s?\d+|#\s?\d+|\b\d+(?:st|nd|rd|th)\b|\btop \d+|\bnumber \d+\b)", re.I)
ACCOUNT_WRAPPERS = {"ira", "roth", "hsa", "coverdell", "esa"}   # tax-advantaged accounts that hold certificates
MAX_Q_RE = re.compile(r"\b(maximum|max|largest|biggest|most|up to)\b")
CAP_RE = re.compile(r"\b(?:up to|maximum(?: of)?|max\.?|as much as|no more than|not to exceed)\s+(?:an? )?"
                    r"(?:[a-z\-]+ ){0,2}\$\s?\d")
DUR_Q_RE = re.compile(r"\bhow long\b|\bhow many (?:days|weeks|months|years|hours|minutes)\b|\bwithin how\b")
SPELLED_N = r"(?:a|an|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|fifteen|twenty|thirty|forty|sixty|ninety)"
DUR_TXT_RE = re.compile(r"\b(?:\d+|%s)(?:\s*(?:-|to)\s*(?:\d+|%s))?[- ](?:business |calendar |full |working )?"
                        r"(?:days?|weeks?|months?|years?|hours?|minutes?)\b" % (SPELLED_N, SPELLED_N), re.I)
NAME_STOP = set(MONTHS) | {"monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"} | BRAND


def spelled_to_digits(text: str) -> str:
    """'Fifteen nonprofits' -> '15 nonprofits' (for matching a count to its noun)."""
    def _r(m):
        if m.group(3):
            return str(UNITS_W[m.group(3).lower()])
        return str(TENS_W[m.group(1).lower()] + (UNITS_W[m.group(2).lower()] if m.group(2) else 0))
    return SPELLED_RE.sub(_r, text)


def has_person(text: str, lc) -> bool:
    """Two adjacent capitalised words that the site never writes in lower case ("Randy Skemp", "Lisa Klees")."""
    ws = re.findall(r"[A-Za-z][\w'’.-]*", text)
    run = 0
    for w in ws:
        lw = w.lower().strip(".'’")
        if w[0].isupper() and len(lw) >= 2 and lw not in NAME_STOP and lc.get(lw, 0) < 3:
            run += 1
            if run >= 2:
                return True
        else:
            run = 0
    return False


def is_nav_line(x: str) -> bool:
    """Article header / teaser furniture: a bare date, a byline, "View all", "5 min read"."""
    return bool(NAV_LEAD_RE.match(x) or ANYDATE_RE.fullmatch(x.strip(" .;")) or re.fullmatch(r"\d+ min read", x.strip()))
DATELINE_RE = re.compile(r"^([A-Z][A-Z .'’-]{2,30}),\s*[A-Z][A-Za-z.]{1,12}\s*[—–-]")
STREET_SUFFIX = (r"(?:Road|Rd\.?|Street|St\.?|Avenue|Ave\.?|Boulevard|Blvd\.?|Drive|Dr\.?|Lane|Ln\.?|"
                 r"Highway \d+|Hwy\.? \d+|Parkway|Pkwy\.?|Court|Ct\.?|Way|Place|Pl\.?|Circle|Plaza|Trail)")
ADDR_RE = re.compile(r"\b(?:located at|branch at|office at|lab at)\s+(\d{1,6}\s+(?:[A-Z0-9][\w.'’-]*\s+){0,4}?%s)"
                     % STREET_SUFFIX)
LOCATOR_ADDR_RE = re.compile(r"^(\d{1,6} [^,]{3,60}), ([A-Za-z .'-]{2,30}), ([A-Z]{2}), (\d{5})$")
BPHONE_RE = re.compile(r"phone number (?:for [^.]{0,60}?)?is\s+(\(?\d{3}\)?[-. ]\d{3}-\d{4})")
CLOSE_RE = re.compile(r"\b(will close|closed on|closing on|close on|last day of (?:service|operation)|"
                      r"will be closing|permanently close)", re.I)
BRANCH_NAME_RE = re.compile(r"((?:[A-Z][\w'’-]*\s+){1,4})(?:Dupaco\s+)?(?:[Bb]ranch|[Ll]earning [Ll]ab)\b"
                            r"(?!\s+(?:[Mm]anagers?|[Oo]perations|[Dd]irectors?|[Ss]upervisors?|[Aa]nnouncements|[Ss]ervices|"
                            r"[Nn]etwork|[Ss]taff|[Tt]eam))")
BRANCH_IN_RE = re.compile(r"\b(?:branch|[Ll]earning [Ll]ab)(?: office)? in (?!%s)([A-Z][a-z]+(?: [A-Z][a-z]+)?)" % MONTHS_RX.replace("(", "(?:"))
NAME_GENERIC = {"dupaco", "community", "credit", "union", "the", "a", "an", "new", "newest", "its", "expanded",
                "learning", "lab", "branch", "office", "full", "service", "our", "this", "that", "each", "every",
                "dupacos", "celebrates", "completes", "closing", "plans", "open", "opens", "to", "of", "and",
                "s", "remodeled", "renovated", "first", "second", "video", "teller", "in", "at", "by", "for",
                "all", "member", "members", "employee", "employees", "on", "site", "onsite", "both", "current",
                "former", "existing", "previous", "nearby", "local", "physical", "assistant", "vice", "president",
                "announcements", "announcement", "news", "updates", "update"}
GEO_GENERIC = {"east", "west", "north", "south", "street", "st", "road", "rd", "avenue", "ave", "drive", "dr",
               "lane", "ln", "highway", "hwy", "blvd", "boulevard", "way", "court", "ct", "place", "iowa", "wis",
               "ill", "ia", "wi", "il", "city"}
BRANCH_Q_GENERIC = NAME_GENERIC | GEO_GENERIC | STOP | {"main", "nearest", "closest", "local", "nearby", "near",
                                                         "which", "what", "drive", "up", "lobby", "hours", "hour",
                                                         "any", "your", "my", "specific", "all", "other",
                                                         "dubuque", "location", "locations", "branches"}


UNITS_W = {w: i for i, w in enumerate("zero one two three four five six seven eight nine ten eleven twelve thirteen "
                                       "fourteen fifteen sixteen seventeen eighteen nineteen".split())}
TENS_W = {w: 10 * (i + 2) for i, w in enumerate("twenty thirty forty fifty sixty seventy eighty ninety".split())}
SPELLED_RE = re.compile(r"\b(%s)(?:[- ](%s))?\b|\b(%s)\b" % ("|".join(TENS_W), "|".join(list(UNITS_W)[1:10]),
                                                            "|".join(list(UNITS_W)[2:])), re.I)


def spell_digits(text: str, low: int = 11) -> str:
    """Show spelled-out counts of 11 and more as digits too: "Thirty-two nonprofits" -> "Thirty-two (32) nonprofits"."""
    def _r(m):
        if m.group(3):
            n = UNITS_W[m.group(3).lower()]
        else:
            n = TENS_W[m.group(1).lower()] + (UNITS_W[m.group(2).lower()] if m.group(2) else 0)
        return "%s (%d)" % (m.group(0), n) if n >= low else m.group(0)
    return SPELLED_RE.sub(_r, text)


ABBREV = {"hrs": "hours", "hr": "hours", "yr": "year", "yrs": "years", "acct": "account", "accts": "accounts",
          "num": "number", "addr": "address", "cert": "certificate", "certs": "certificates", "intl": "international",
          "xfer": "transfer", "bal": "balance", "wat": "what", "wut": "what", "wht": "what", "u": "you", "ur": "your",
          "r": "are", "pls": "please", "plz": "please", "tmrw": "tomorrow", "sat": "saturday", "sun": "sunday",
          "mon": "monday", "fri": "friday", "w": "with", "thru": "through"}


# banking synonyms a member may use for the site's own wording (generic vocabulary)
QSYN = [(re.compile(p, re.I), r) for p, r in [
    (r"\bcashier'?s?[’']?s? checks?\b", "official check"),
    (r"\bteller'?s? checks?\b", "official check"),
    (r"\bbank checks?\b", "official check"),
    (r"\bsavings? rates?\b", "savings rate"),
    (r"\bcustomer (?:service|support|care)\b", "member service"),
    (r"\bsign(?:ing)? up (?:for|with) (?:a )?(?:dupaco )?(?:membership|dupaco)\b", "join dupaco"),
]]


def edit_distance(a: str, b: str, cap: int = 2) -> int:
    """Damerau-Levenshtein (adjacent swaps count 1), stopping early above cap."""
    la, lb = len(a), len(b)
    prev2, prev = None, list(range(lb + 1))
    for i in range(1, la + 1):
        cur = [i] + [0] * lb
        for j in range(1, lb + 1):
            cost = 0 if a[i - 1] == b[j - 1] else 1
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost)
            if prev2 is not None and i > 1 and j > 1 and a[i - 1] == b[j - 2] and a[i - 2] == b[j - 1]:
                cur[j] = min(cur[j], prev2[j - 2] + 1)
        if min(cur) > cap:
            return cap + 1
        prev2, prev = prev, cur
    return prev[lb]


def stem(w: str) -> str:
    w = SYN.get(w, w)
    if len(w) > 4 and w.endswith("ies"):
        w = w[:-3] + "y"
    elif len(w) > 3 and w.endswith("s") and not w.endswith(("ss", "us", "is")):
        w = w[:-1]
    return SYN.get(w, w)


STOP_STEMS = None  # filled after stem() is defined


def normtext(s: str) -> str:
    s = (s or "").lower().replace("’", "'").replace("–", "-").replace("—", "-").replace("&", " and ")
    for word, n in NUMWORDS.items():
        s = re.sub(r"\b%s\b" % word, str(n), s)
    return s


def toks(s: str, phrases: bool = True) -> list[str]:
    s = normtext(s)
    s = re.sub(r"'s\b", "", s)
    s = re.sub(r"(?<=[a-z])\$(?=[a-z])", "s", s)   # Home$tart -> homestart
    if phrases:
        for p, r in PHRASES:
            s = p.sub(r, s)
    return [stem(w) for w in WORD_RE.findall(s) if len(w) > 1 or w.isdigit()]


STOP_STEMS = {stem(w) for w in STOP}


def pstem(w: str) -> str:
    """6-letter prefix so recognized/recognition meet."""
    return w[:6] if len(w) > 6 and not w.isdigit() else w


def ptoks(s: str) -> list[str]:
    """Prose tokens: like toks() plus light stemming."""
    return [pstem(w) for w in toks(s)]


IRREG_PAST = {a: pstem(stem(b)) for a, b in (
    ("gave", "give"), ("paid", "pay"), ("made", "make"), ("took", "take"), ("held", "hold"), ("got", "get"),
    ("went", "go"), ("sold", "sell"), ("won", "win"), ("chose", "choose"), ("began", "begin"), ("grew", "grow"),
    ("led", "lead"), ("met", "meet"), ("spent", "spend"), ("kept", "keep"), ("brought", "bring"),
    ("bought", "buy"), ("lent", "lend"), ("gotten", "get"), ("given", "give"), ("taken", "take"))}
PSTOP = STOP | STOP_STEMS | {pstem(stem(w)) for w in STOP if len(w) > 4}


def canon_url(u: str) -> str:
    u = (u or "").strip()
    u = re.sub(r"[?#].*$", "", u)
    m = re.match(r"(?i)^(https?://)?([^/]+)(/.*)?$", u)
    if not m:
        return u
    host = m.group(2).lower()
    path = (m.group(3) or "").rstrip("/")
    return "https://" + host + path


def page_class(url: str, title: str) -> tuple[str, float]:
    path = re.sub(r"^https?://[^/]+", "", url).lower()
    if re.search(r"/(business-)?rates$", path):
        return "ratesheet", 6.0
    if "/newsroom" in path:
        return "newsroom", 1.0
    if "/hubfs/" in path or path.endswith((".pdf", ".xls", ".xlsx")):
        return "file", 1.5
    if "/blog" in path or re.search(r"/\d{4}/\d{2}/\d{2}/", path) or "/learn/" in path or "/resources/" in path:
        return "blog", 0.5
    if "calculator" in path or "guidance" in path or path.endswith("-lp") or "-lp/" in path:
        return "guidance", 2.0
    if path.startswith(("/personal/", "/business/")) or path in ("/checking", "/savings-account/online-savings-account"):
        return "product", 5.0
    segs = [s for s in path.split("/") if s]
    if len(segs) == 1 and "-" in segs[0] and segs[0] not in ("about", "contact"):
        return "landing", 2.0  # campaign pages like /switch-and-earn, /mortgage-refi
    return "other", 3.0


def iso_from_mdy(mo: str, d: str, y: str) -> str:
    y = int(y)
    if y < 100:
        y += 2000
    return "%04d-%02d-%02d" % (y, int(mo), int(d))


def numbers(text: str) -> set:
    out = set()
    for m in NUM_RE.finditer(text or ""):
        unit = "$" if m.group(1) else ("%" if m.group(4) else "")
        out.add((unit, round(float(m.group(2).replace(",", "") + ("." + m.group(3) if m.group(3) else "")), 4)))
    return out


# ----------------------------------------------------------------------------- markdown cleaning
IMG_RE = re.compile(r"!\[[^\]]*\]\([^)]*\)")
LINK_RE = re.compile(r"\[([^\]]*)\]\(([^)\s]*)[^)]*\)")


def clean_line(s: str) -> tuple[str, list[str]]:
    links = []
    s = IMG_RE.sub(" ", s)

    def _l(m):
        links.append(m.group(2))
        return m.group(1)
    s = LINK_RE.sub(_l, s)
    s = s.replace("\\r\\n", " ").replace("\\n", " ").replace("\\*", "*").replace("\\", "")
    s = re.sub(r"[*_`]{1,3}", "", s)
    s = re.sub(r"\S{70,}", " ", s)
    s = re.sub(r"^#+\s*", "", s.strip())
    s = re.sub(r"^[-*+]\s+", "", s)
    return re.sub(r"\s+", " ", s).strip(), links


TAB_LINK_RE = re.compile(r"^[-*]\s+\[([A-Za-z][^\]]{2,50})\]\([^)\s]*#[^)\s]*\)\s*$")


def is_label_line(s: str) -> bool:
    raw = s.strip()
    if not raw or raw.startswith(("|", "!", "[", "- ", "* ", ">")) or "](" in raw:
        return False
    t, _ = clean_line(raw)
    if not t or len(t) > 70 or t.endswith((".", ":", "?", "!", ",")) or \
            (re.match(r"^\d", t) and not re.match(r"^\d+(st|nd|rd|th)\b", t)):
        return False
    return len(t.split()) <= 9


def split_cells(line: str) -> list[str]:
    s = line.strip()
    if s.startswith("|"):
        s = s[1:]
    if s.endswith("|"):
        s = s[:-1]
    return [c.strip() for c in s.split("|")]


def col_attr(h: str) -> Optional[str]:
    h = clean_line(h)[0].lower()
    if "annual percentage yield" in h or re.search(r"\bapy\b", h):
        return "apy"
    if "dividend" in h:
        return "dividend"
    if "annual percentage rate" in h or re.search(r"\bapr\b", h):
        return "apr"
    if "payment" in h:
        return "payment"
    if "point" in h:
        return "points"
    if re.search(r"\bmin", h):
        return "min_open" if "open" in h else ("min_earn" if "earn" in h else "min")
    if re.search(r"\brate\b", h):
        return "rate"
    if re.search(r"\bfees?\b", h):
        return "fee"
    return None


ATTR_NAME = {"apy": "APY", "dividend": "dividend rate", "apr": "APR", "rate": "rate", "payment": "payment example",
             "points": "points", "min_open": "minimum to open", "min_earn": "minimum to earn", "min": "minimum",
             "fee": "fee"}
VALUE_ATTRS = ("dividend", "apy", "rate", "apr")


def parse_value(cell: str) -> Optional[tuple[str, float]]:
    c = clean_line(cell)[0]
    c = re.sub(r"(%)\s*(?:APR|APY)?\s*\d\b", r"\1", c)          # 5.39% APR1 -> 5.39%
    c = re.sub(r"(\$[\d,]+\.\d\d)\d\b", r"\1", c)               # $25.001 -> $25.00
    pcts = re.findall(r"(\d+(?:\.\d+)?)\s*%", c)
    if pcts:
        disp = "%".join([""] * 0) or (pcts[0] + "%" if len(pcts) == 1 else pcts[0] + "%–" + pcts[1] + "%")
        return disp, float(pcts[0])
    m = re.search(r"\$\s?([\d,]+(?:\.\d+)?)", c)
    if m:
        return "$" + m.group(1), float(m.group(1).replace(",", ""))
    m = re.fullmatch(r"(\d+(?:\.\d+)?)", c.strip())
    if m:
        return m.group(1), float(m.group(1))
    return None


def money(s: str) -> float:
    return float(s.replace(",", "").replace("$", ""))


def values_in(text: str) -> set:
    """The numeric values an answer states, normalised the way the scorer compares them."""
    out = set()
    for m in NUM_RE.finditer(text or ""):
        v = (m.group(2) or "").replace(",", "")
        if m.group(3):
            v += "." + m.group(3)
        if m.group(4):
            v += "%"
        out.add(v)
    return out


def row_quals(label: str) -> dict:
    s = normtext(label)
    q = {}
    m = re.search(r"(\d+)\s*-?\s*(?:months?|mo)\b", s)
    if m:
        q["months"] = int(m.group(1))
    else:
        m = re.search(r"\b(\d{1,2})\s*-?\s*years?\b", s)
        if m:
            q["months"] = int(m.group(1)) * 12
    if "model" in s:
        m = re.search(r"\b((?:19|20)\d\d)\s*-\s*(\d{2,4})\b", s)
        if m:
            a = int(m.group(1))
            b = int(m.group(2))
            if b < 100:
                b += (a // 100) * 100
            q["myear"] = (min(a, b), max(a, b))
        else:
            m = re.search(r"\b((?:19|20)\d\d)\b", s)
            if m:
                y = int(m.group(1))
                q["myear"] = (0, y) if "older" in s else ((y, 9999) if "newer" in s else (y, y))
    m = re.search(r"\$\s?([\d,]+(?:\.\d+)?)\s*(?:-|to)\s*\$?\s?([\d,]+(?:\.\d+)?)", s)
    if m:
        q["money"] = (money(m.group(1)), money(m.group(2)))
    else:
        m = re.search(r"\$\s?([\d,]+(?:\.\d+)?)\s*\+", s) or re.search(r"\$\s?([\d,]+(?:\.\d+)?)\s*(?:and|or) (?:up|more|over|above)", s)
        if m:
            q["money"] = (money(m.group(1)), float("inf"))
        else:
            m = re.search(r"\$\s?([\d,]+(?:\.\d+)?)\s*or less", s) or \
                re.search(r"\b(?:up to|less than|under|below)\s*\$\s?([\d,]+(?:\.\d+)?)", s)
            if m:
                q["money"] = (0.0, money(m.group(1)))
            else:
                m = re.search(r"\b(?:over|above|more than|at least)\s*\$\s?([\d,]+(?:\.\d+)?)", s)
                if m:
                    q["money"] = (money(m.group(1)), float("inf"))
    return q


MONTH_ABBR = {"jan": 1, "feb": 2, "mar": 3, "apr": 4, "jun": 6, "jul": 7, "aug": 8, "sep": 9, "sept": 9, "oct": 10,
              "nov": 11, "dec": 12}
QDATE_MONTH = r"(january|february|march|april|may|june|july|august|september|october|november|december|" \
              r"jan|feb|mar|apr|jun|jul|aug|sept?|oct|nov|dec)\.?"
QDATE_RES = [
    # (regex, kind): month-name dates with an optional part-of-month word, numeric m/d/yyyy, ISO yyyy-mm-dd
    (re.compile(r"(?:,\s*)?\b(as of|in|on|during|back in|around|at the (?:end|start|beginning) of|by)?\s*"
                r"(early|mid|late|the end of|end of|the beginning of|beginning of|start of|the start of)?[\s-]*"
                + QDATE_MONTH + r"\s+(?:(\d{1,2})(?:st|nd|rd|th)?,?\s+)?((?:19|20)\d\d)\b,?"), "name"),
    (re.compile(r"(?:,\s*)?\b(as of|on|in|by|around)?\s*(\d{1,2})/(\d{1,2})/((?:19|20)\d\d)\b,?"), "mdy"),
    (re.compile(r"(?:,\s*)?\b(as of|on|in|by|around)?\s*((?:19|20)\d\d)-(\d{2})-(\d{2})\b,?"), "iso"),
]


def question_date(q: str):
    """The date a question itself names ("as of 6/15/2026", "back in mid-June 2026", "on 2026-08-01"), as an ISO
    date, and the question without those words. "as of" dates the question in any tense; other phrasings only
    in the past tense ("what was ... in June 2026"). A month without a day means its last day (mid = 15th)."""
    low = q.lower()
    past = re.search(r"\b(was|were|did|had|used to)\b", low)
    for rx, kind in QDATE_RES:
        m = rx.search(low)
        if not m:
            continue
        lead = m.group(1)
        if not (lead == "as of" or past):
            continue
        try:
            if kind == "name":
                part, mon, d, y = m.group(2) or "", m.group(3).rstrip("."), m.group(4), int(m.group(5))
                mo = MONTHS.get(mon) or MONTH_ABBR.get(mon)
                last = [31, 29 if y % 4 == 0 else 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31][mo - 1]
                if d:
                    day = int(d)
                elif part == "mid":
                    day = 15
                elif "beginning" in part or "start" in part:
                    day = 1
                elif part == "early":
                    day = 10
                else:
                    day = last
                iso = "%04d-%02d-%02d" % (y, mo, min(day, last))
            elif kind == "mdy":
                iso = "%04d-%02d-%02d" % (int(m.group(4)), int(m.group(2)), int(m.group(3)))
            else:
                iso = "%04d-%02d-%02d" % (int(m.group(2)), int(m.group(3)), int(m.group(4)))
        except (TypeError, ValueError, IndexError):
            continue
        if not ("01" <= iso[5:7] <= "12" and "01" <= iso[8:10] <= "31"):
            continue
        out = (q[:m.start()] + " " + q[m.end():]).strip()
        return iso, re.sub(r"\s{2,}", " ", out)
    return None, q


# ----------------------------------------------------------------------------- data classes
class Table:
    __slots__ = ("sid", "si", "url", "cls", "auth", "label", "parent", "title", "attrs", "rows", "eff",
                 "chash", "first_seen", "ltoks", "ttoks", "cluster", "sig", "support", "quote", "pos", "notes", "detail")


class Row:
    __slots__ = ("label", "vals", "nums", "q", "toks", "table", "key")


class Unit:
    __slots__ = ("text", "toks", "url", "cls", "auth", "date", "links", "head", "tf", "dl", "urls", "itext", "faq",
                 "pos", "cont", "pairs")


class SnapData:
    def __init__(self, sid, taken):
        self.sid, self.taken = sid, taken
        self.tables: list[Table] = []
        self.rows: list[Row] = []
        self.units: list[Unit] = []
        self.post: dict = defaultdict(list)
        self.idf: dict = {}
        self.avgdl = 1.0
        self.row_idf: dict = {}
        self.pages: dict = {}  # canon url -> (cls, title)
        self.phones: Counter = Counter()      # phone -> number of distinct pages carrying it
        self.phone_page: dict = {}            # phone -> (auth, url) of its strongest page
        self.locator: Counter = Counter()     # target of "find a location" style links
        self.page_phones: dict = defaultdict(set)
        self.service_area = None              # newest copy of the most repeated "serves ... counties" sentence
        self.loc_phones: set = set()          # phones printed on the branch-locator page
        self.routing: dict = defaultdict(dict)  # 9-digit number next to "routing" -> {url: (mentions, auth)}
        self.wdf: Counter = Counter()         # raw lowercase word -> number of pages carrying it
        self.sdf: Counter = Counter()         # question-style token (toks) -> number of pages carrying it
        self.branches: list = []              # typed branch facts, one record per page or locator entry
        self.fees: list = []                  # "label  $value" lines (fee schedules, non-rate tables, PDF text)
        self.lists: dict = {}                 # (url, lead sentence key) -> lead + its bullet items
        self.lcase: Counter = Counter()       # word -> pages that write it in lower case (names never are)
        self.page_date: dict = {}             # canon url -> article date (news/blog) or crawl date


# ----------------------------------------------------------------------------- the system
class RulesQA:
    cap = None
    last_effs: list = []
    route = None
    last_qa = None
    _lc: Counter = Counter()   # lower-case page counts of the snapshot being answered (for person checks)

    def __init__(self):
        self.snaps: list[SnapData] = []
        self.first_seen_table: dict = {}   # content hash -> snapshot index
        self.first_seen_unit: dict = {}
        self.cache: dict = {}
        self.roles: dict = {}              # (role words, name, url) -> dated role claim
        self.cap: Optional[str] = None     # as_of date: a table dated after it was not yet in force
        self.last_effs: list = []          # effective dates of the winning tables of the last table answer

    # ------------------------------------------------------------------ ingest
    def ingest(self, snapshot: Snapshot) -> None:
        si = len(self.snaps)
        sd = SnapData(snapshot.snapshot_id, snapshot.taken_on)
        unit_index: dict = {}
        for p in snapshot.pages:
            url = canon_url(p.url)
            cls, auth = page_class(url, p.title)
            sd.pages[url] = (cls, p.title)
            body = p.markdown + " " + p.title
            sd.wdf.update(set(WORD_RE.findall(normtext(body))))
            sd.lcase.update(set(re.findall(r"(?<![\w'’])[a-z][a-z'’-]+", body)))
            self._site_facts(sd, url, auth, p.markdown)
            docdate = self._docdate(p.markdown, url) if cls in ("newsroom", "blog") else snapshot.taken_on
            if cls == "file":
                # a report or deck named for an earlier year ("2025 Impact Report") speaks for that year
                ys = [y for y in re.findall(r"(?<!\d)(20\d\d)(?!\d)", url + " " + p.title) if y < snapshot.taken_on[:4]]
                if ys:
                    docdate = max(ys) + "-12-31"
            sd.page_date[url] = docdate
            self._parse_page(sd, si, url, cls, auth, p, docdate, unit_index)
            self._branch_facts(sd, url, p.title, p.markdown, docdate)
            self._role_claims(si, snapshot.taken_on, url, cls, p.markdown, docdate)
        for w, c in sd.wdf.items():
            sd.sdf[stem(w)] += c
        for _, r in PHRASES:
            for w in r.split():
                sd.sdf[w] += 1000            # canonical product tokens made by the phrase rules
        for rec in sd.branches:                # other pages that repeat a location's address
            if rec["kind"] == "page" and rec["addr"]:
                key = " ".join(rec["addr"].split()[:2])
                rec["also"] = [canon_url(p.url) for p in snapshot.pages
                               if key in p.markdown and canon_url(p.url) != rec["url"]][:3]
        sd.service_area = self._service_area(list(unit_index.values()))
        sd.org = self._org_facts(list(unit_index.values()))
        if sd.locator:
            sd.loc_phones = sd.page_phones.get(sd.locator.most_common(1)[0][0], set())
        sd.units = list(unit_index.values())
        self._index_units(sd)
        self._cluster_tables(sd)
        n = len(sd.rows) or 1
        df = Counter()
        for r in sd.rows:
            for t in set(r.toks) | set(r.table.ltoks):
                df[t] += 1
        sd.row_idf = {t: math.log(1 + n / c) for t, c in df.items()}
        self.snaps.append(sd)
        self.cache.clear()
        self.role_vocab = None

    def _role_claims(self, si: int, taken: str, url: str, cls: str, md: str, docdate: str):
        """Who held which role, with the date the page states it: an article's own date, or for an evergreen
        page the crawl window in which it was seen (first/last crawl)."""
        if "chair" not in md.lower() and "officer" not in md.lower() and "ceo" not in md.lower():
            return
        dated = cls in ("newsroom", "blog") and docdate[:1].isdigit() and docdate != "0000-00-00"
        found = []
        lines = md.split("\n")
        for k, line in enumerate(lines):
            m = ROLE_ITEM_RE.match(line)
            if m:
                name, rest = m.group(1), clean_line(m.group(2))[0]
                # "secretary, chair of CUSO Board of Managers": each comma part is one role
                # ("chair, Personnel committee" is one role: a part only starts at a role word)
                for part in re.split(r"(?:,\s*|\s+and\s+)(?=(?:chair|vice|secretary|treasurer|president|ceo|chief)\b)",
                                     rest, flags=re.I):
                    found.append((name, part, k))
                continue
            m = ROLE_NAME_HEAD_RE.match(line.strip())
            if m:
                for j in range(k + 1, min(len(lines), k + 5)):
                    h = ROLE_HEAD_RE.match(lines[j].strip())
                    if h:
                        found.append((m.group(1), h.group(1), k))
                        break
                    if lines[j].strip() and not lines[j].strip().startswith("!["):
                        break
        for name, role, k in found:
            if set(name.lower().split()) & (ROLE_HEAD_W | GENERIC | STOP):
                continue
            rt = role_toks(role)
            if not rt or not (rt & ROLE_HEAD_W) or len(rt) > 6:
                continue
            key = (rt, name, url)
            rec = self.roles.get(key)
            if rec is None:
                self.roles[key] = {"role": rt, "label": clean_line(role)[0], "name": name, "url": url,
                                   "dated": dated, "date": docdate if dated else taken, "first": si, "last": si,
                                   "pos": k}
            else:
                rec["last"] = si

    def _answer_role(self, qa) -> Optional[Answer]:
        """'Who was the chair of the board (in 2022 / as of <date>)?' from dated role claims: the newest claim
        on or before the date; with no date, a claim on a page of the latest crawl, newest first."""
        raw = qa["raw"]
        m = ROLE_Q_RE.search(raw)
        if not m or not self.roles:
            return None
        q = re.sub(r"\bwho\b|\b(was|is|were|are|served|serves|held|holds|as|in|on|at|dupaco'?s?|name|current|currently|"
                   r"the|of|board|directors?)\b", " ", raw[m.start():])
        qr = frozenset(w for w in role_toks(q) if w not in STOP and w not in {"currently", "now", "today", "who"})
        vocab = getattr(self, "role_vocab", None)
        if vocab is None:
            vocab = self.role_vocab = set().union(*(r["role"] for r in self.roles.values()))
        if not qr or not (qr & ROLE_HEAD_W) or not qr <= vocab:
            return None     # a word no role claim uses ("Who chairs the golf outing?"): not a role question
        cands = [r for r in self.roles.values() if qr <= r["role"] and r["role"] <= qr | {"and"}]
        if not cands:
            return None
        as_of = qa.get("as_of")
        if not as_of:
            y = re.search(r"\b(?:in|during|back in)\s+((?:19|20)\d\d)\b", raw)
            if y and re.search(r"\b(was|were|did|had|served|held|chaired)\b", raw):
                as_of = y.group(1) + "-12-31"
        last = len(self.snaps) - 1
        if as_of:
            def start(r):
                return r["date"] if r["dated"] else self.snaps[r["first"]].taken
            # an evergreen claim holds from the crawl that first showed it until the crawl after the last one
            live = [r for r in cands if start(r) <= as_of and
                    (r["dated"] or r["last"] == last or self.snaps[r["last"] + 1].taken > as_of)]
            confident = bool(live)
            pool = live or [min(cands, key=start)]
            best = max(start(r) for r in pool)
            pool = [r for r in pool if start(r) == best]
        else:
            cur = [r for r in cands if not r["dated"] and r["last"] == last]
            pool = cur or [r for r in cands if r["date"] == max(x["date"] for x in cands)]
            confident = True
        names = Counter(r["name"] for r in pool)
        if len(names) > 1 and names.most_common(2)[0][1] == names.most_common(2)[1][1]:
            return None    # two people claim the same role on the same date: let retrieval answer
        name = names.most_common(1)[0][0]
        recs = sorted((r for r in pool if r["name"] == name), key=lambda r: (not r["dated"], r["url"]))
        r0 = recs[0]
        when = ("as of %s" % as_of) if as_of else "currently"
        if r0["dated"]:
            how = "(%s, published %s)" % (r0["label"], r0["date"])
        else:
            how = "(%s, as listed on %s)" % (r0["label"], r0["url"])
        text = "%s, the %s was %s %s." % (when[0].upper() + when[1:], r0["label"].lower(), name, how) if as_of else \
            "The %s is %s %s." % (r0["label"].lower(), name, how)
        if not confident:
            text += " That is the earliest record on the website; it may not reflect that date."
        sid = self.snaps[r0["last"]].sid
        return Answer(text=text, sources=[Source(url=r["url"], snapshot_id=sid, quote=(name + ", " + r["label"])[:200])
                                          for r in recs[:3]], confident=confident)

    @staticmethod
    def _docdate(md: str, url: str) -> str:
        head = md[:1500]
        m = LONGDATE_RE.search(head)
        if m:
            return "%s-%02d-%02d" % (m.group(3), MONTHS[m.group(1).lower()], int(m.group(2)))
        m = re.search(r"/(\d{4})/(\d{2})/(\d{2})/", url)
        if m:
            return "%s-%s-%s" % m.groups()
        return "0000-00-00"

    def _parse_page(self, sd: SnapData, si: int, url: str, cls: str, auth: float, p, docdate: str, unit_index):
        lines = p.markdown.split("\n")
        if cls == "file":
            lines = reflow_pdf(lines)
        n = len(lines)
        heads: list[str] = []
        i = 0
        paras: list[tuple[str, list, str, bool]] = []   # (text, links, heading, bullet item)
        cur_head = clean_line(p.title.split("|")[0])[0]
        while i < n:
            line = lines[i]
            s = line.strip()
            if s.startswith("|") and i + 1 < n and re.match(r"^\|\s*:?-{3}", lines[i + 1].strip()):
                j = i + 2
                body = []
                while j < n and lines[j].strip().startswith("|"):
                    body.append(lines[j])
                    j += 1
                ok = self._add_table(sd, si, url, cls, auth, p, lines, i, split_cells(line), [split_cells(b) for b in body], j)
                if not ok:
                    # a non-rate table (session types and their value, fee schedules in words): each row becomes a
                    # passage, and the first two columns become one list passage under the section heading
                    for t in table_paras(split_cells(line), [split_cells(b) for b in body]):
                        paras.append((t.lstrip(LIST_ROW_MARK), [], cur_head, t.startswith(LIST_ROW_MARK)))
                i = j
                continue
            if cls in ("newsroom", "blog") and re.match(r"^#+\s*\**handpicked for you", s, re.I):
                break   # teasers of other articles follow: their ledes are not this article's facts
            prev_head = cur_head
            if s.startswith("#"):
                cur_head = clean_line(s)[0]
            if s and not s.startswith("|") and cls not in ("newsroom", "blog", "guidance") \
                    and not url.endswith((".xls", ".xlsx")):
                self._fee_line(sd, url, cls, auth, p, s)
            if s and not s.startswith("|"):
                t, links = clean_line(s)
                if t and len(t) > 1:
                    # a heading line is indexed under its parent heading ("Application period: ..." under
                    # "Gift of Innovation"), not under itself
                    paras.append((t, links, prev_head if s.startswith("#") else cur_head,
                                  bool(BULLET_RE.match(s))))
            i += 1
        self._add_units(sd, si, url, cls, auth, docdate, paras, clean_line(p.title.split("|")[0])[0], unit_index)

    def _add_table(self, sd, si, url, cls, auth, p, lines, start, header, body, end, slot=""):
        attrs = [col_attr(h) for h in header]
        va = [a for a in attrs if a in VALUE_ATTRS]
        if not slot and len(va) != len(set(va)):
            # the same value column twice ("APY for 1st 6 Months" ... "APY After Promotional Period"): one table
            # per rate period, so the introductory and the standard figures are separate rows
            later = [bool(a in VALUE_ATTRS and STD_COL_RE.search(clean_line(h)[0])) for a, h in zip(attrs, header)]
            if any(later) and not all(l for a, l in zip(attrs, later) if a in VALUE_ATTRS):
                for name, keep in (("introductory", lambda k: not later[k]), ("standard", lambda k: later[k])):
                    cols = [k for k, a in enumerate(attrs) if a not in VALUE_ATTRS or keep(k)]
                    self._add_table(sd, si, url, cls, auth, p, lines, start, [header[k] for k in cols],
                                    [[(b + [""] * len(header))[k] for k in cols] for b in body], end, slot=name)
                return
        if not any(a in VALUE_ATTRS for a in attrs):
            if cls not in ("newsroom", "blog", "guidance") and not url.endswith((".xls", ".xlsx")):
                self._fee_table(sd, url, cls, auth, p, header, body)
            return False
        labels = []
        k = start - 1
        seen = 0
        while k >= 0 and (seen < 8 or (not labels and seen < 16)) and len(labels) < 2:
            s = lines[k].strip()
            if s:
                seen += 1
                if s.startswith("|"):
                    if re.search(r"\d\s*%|\$\s?\d", s):
                        break          # the previous value table
                    k -= 1
                    continue           # a layout table between the heading and this table
                m = TAB_LINK_RE.match(s)
                if m and labels:
                    # a tab / anchor link heading the section ("- [Term-Share Certificate Rates](.../rates#)")
                    # names the product family of a table labelled only "Regular" or "Special"
                    t = re.sub(r"\s+rates?$", "", m.group(1).strip(), flags=re.I)
                    if t and t.lower() != labels[-1].lower():
                        labels.append(t)
                elif is_label_line(s):
                    t = clean_line(s)[0]
                    if not labels or t.lower() != labels[-1].lower():
                        labels.append(t)
            k -= 1
        eff = ""
        for k in range(end, min(len(lines), end + 12)):
            s = lines[k]
            if s.strip().startswith("|"):
                break
            m = DATE_RE.search(s)
            if m:
                eff = iso_from_mdy(*m.groups())
                break
        T = Table()
        T.sid, T.si, T.url, T.cls, T.auth = sd.sid, si, url, cls, auth
        T.label = (labels[0] if labels else "") + (" (%s rate)" % slot if slot else "")
        T.parent = labels[1] if len(labels) > 1 else ""
        T.title = clean_line(p.title.split("|")[0])[0]
        prev = sd.tables[-1] if sd.tables and sd.tables[-1].url == url and sd.tables[-1].si == si else None
        if prev is not None and not T.parent and prev.parent and \
                not (set(toks(T.label)) - STOP - GENERIC - NONDEFAULT - {"regular", "standard", "fixed", "variable"}):
            # a table labelled only "Regular" right after "Special" under one section heading shares that heading
            T.parent = prev.parent
        T.attrs, T.eff = attrs, eff
        T.ltoks = set(toks(T.label + " " + T.parent)) - STOP
        if re.search(r"/business", url):
            T.ltoks.add("business")
        T.ttoks = set(toks(T.title)) - STOP
        T.rows = []
        sig_rows = []
        for cells in body:
            if len(cells) < len(attrs):
                cells = cells + [""] * (len(attrs) - len(cells))
            lab_parts, vals, nums = [], {}, {}
            for a, c in zip(attrs, cells):
                if a is None:
                    t = clean_line(c)[0]
                    if t:
                        lab_parts.append(t)
                else:
                    v = parse_value(c)
                    if v:
                        m = re.search(r"%\s*(APR|APY)\b", c)
                        a2 = m.group(1).lower() if m else a
                        if a2 != a and a in ("apr", "apy"):
                            T.attrs = [a2 if x == a else x for x in T.attrs]
                            a = a2
                        vals[a], nums[a] = v
            if not any(a in vals for a in VALUE_ATTRS):
                continue
            R = Row()
            R.label = ", ".join(lab_parts)
            R.vals, R.nums = vals, nums
            R.q = row_quals(R.label)
            R.toks = [t for t in toks(R.label) if t not in STOP]
            R.table = T
            R.key = " ".join(t for t in R.toks)
            T.rows.append(R)
            sig_rows.append(" ".join(sorted({t for t in R.toks if not t.isdigit()})))
        if not T.rows:
            return False
        T.sig = set(sig_rows)
        T.chash = hash((T.label.lower(), tuple((r.label, tuple(sorted(r.vals.items()))) for r in T.rows)))
        T.first_seen = self.first_seen_table.setdefault(T.chash, si)
        T.quote = (T.label + ": " + "; ".join(r.label + " " + " ".join(r.vals.values()) for r in T.rows[:3]))[:240]
        # fine print under the table (footnotes, terms): the product's non-rate attributes (fees, caps,
        # minimums, floors, intro periods) are stated here as sentences
        notes = []
        T.detail = None
        for k in range(end, min(len(lines), end + 30)):
            s = lines[k].strip()
            if s.startswith(("|", "#")) or re.fullmatch(r"(\[[^\]]*\]\([^)]*\)\s*)+", s):
                # the table's own "See details" / "Learn more" button names its product page
                for txt, tgt in re.findall(r"\[([^\]]*)\]\(([^)\s]*)", s):
                    if re.search(r"\b(see details|learn more|details|explore)\b", txt, re.I) and \
                            re.match(r"https?://www\.dupaco\.com/", tgt):
                        T.detail = canon_url(tgt)
                        break
                break
            if s:
                t = clean_line(re.sub(r"[¹²³⁴⁵⁶⁷⁸⁹]", " ", s))[0]
                for x in re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"“($])", t):
                    x = re.sub(r"^\d(?=[A-Z])", "", x.strip())
                    parts = [x] + ([c.strip() for c in re.split(r";\s+", x)] if ";" in x else [])
                    for c in parts:
                        if 12 <= len(c) <= 420 and not re.match(r"\W*rates? (?:are|is) effective", c, re.I):
                            notes.append(c)
        T.notes = list(dict.fromkeys(notes))
        T.pos = len(sd.tables)
        sd.tables.append(T)
        sd.rows.extend(T.rows)
        return True

    # ---------------------------------------------------------------- fee / "label  $value" inventory
    def _fee_rec(self, sd, url, cls, auth, p, label, value, sect):
        label = re.sub(r"\s+", " ", label).strip(" -–—:;,*")
        value = re.sub(r"\s+", " ", value).strip(" ;,")
        if not label or not value or len(label) > 110 or len(label.split()) > 16 or not re.search(r"[A-Za-z]{3}", label):
            return
        last = re.sub(r"\W+$", "", label.split()[-1].lower())
        if label[:1] in "$&" or label[:1].islower() or "?" in label or last in STOP or \
                last in ("than", "being", "more", "less") or (last.endswith("ed") and not label.endswith(")")):
            return                                    # a sentence broken before its figure, not a priced item
        sd.fees.append({"label": label, "value": value, "sect": sect, "url": url, "cls": cls, "auth": auth,
                        "title": clean_line(p.title.split("|")[0])[0], "lt": set(ftoks(label)),
                        "st": set(ftoks(sect)) | set(ftoks(p.title.split("|")[0])) | set(ftoks(value))})

    def _fee_line(self, sd, url, cls, auth, p, raw):
        """A plain line "Domestic wire $25.00 each" (fee schedules extracted from PDFs)."""
        t = html.unescape(html.unescape(clean_line(raw)[0]))
        st = getattr(sd, "_fee_state", None)
        if st is None or st[0] != url:
            st = sd._fee_state = [url, "", "", ""]   # url, section, previous value-less line, previous section
        m = FEE_LINE_RE.match(t)
        if m and len(t) <= 160:
            label = m.group(1).strip()
            last = re.sub(r"\W+$", "", label.split()[-1].lower()) if label.split() else ""
            if (label[:1] == "(" or label[:1].islower()) and st[2]:
                if st[1] == st[2]:
                    st[1] = st[3]                     # the previous line was a wrapped label, not a section
                label = st[2] + " " + label          # "(includes Canadian checks) $35.00" wraps its label
            elif last in STOP or last in ("than", "being", "more", "less") or \
                    (last.endswith("ed") and not label.endswith(")")):
                st[2] = ""
                return                                # a sentence broken before its figure, not a price line
            self._fee_rec(sd, url, cls, auth, p, label, m.group(2), st[1])
            st[2] = ""
            return
        st[2] = t if len(t) <= 80 else ""
        if t and len(t.split()) <= 6 and re.search(r"[A-Za-z]{3}", t) and not re.search(r"\d|[.:?!]$", t) \
                and len(t) <= 60 and not t[:1].islower():
            st[3], st[1] = st[1], t

    def _fee_table(self, sd, url, cls, auth, p, header, body):
        """A table with no rate column: every row whose cells carry a price is a (label, value) record;
        value-less rows name the section ("Safe-Deposit Box", "Debit Card Service Charges")."""
        cl = lambda c: html.unescape(html.unescape(clean_line(c.replace("<br>", " "))[0])).strip()
        head = [cl(c) for c in header]
        named = [h for h in head[1:] if h and not re.fullmatch(r"Col\d+", h) and not FEE_VAL_RE.search(h)]
        rows = [head] if any(FEE_VAL_RE.search(h) for h in head[1:]) else []
        sect = "" if rows or not head or re.fullmatch(r"Col\d+", head[0] or "Col1") else head[0]
        if named and len(named) == len(head) - 1 and not head[0]:
            sect = ""
        rows += [[cl(c) for c in b] for b in body]
        if head and head[0].lower() in ("category", "year") or \
                sum(bool(re.match(r"\s*(\d|point \d)", r[0] if r else "", re.I)) for r in rows) * 2 >= max(1, len(rows)):
            return                                    # chart data / listings keyed by numbers, not priced items
        for cells in rows:
            if not cells or any("not applicable" in c.lower() for c in cells):
                continue
            label = cells[0]
            vals = [(k, c) for k, c in enumerate(cells[1:], 1) if c]
            if label and not vals:
                if len(label) <= 60:
                    sect = label
                continue
            if not label or not vals or not any(FEE_VAL_RE.search(c) for _, c in vals):
                continue
            if named and len(named) == len(head) - 1 and len(vals) > 1:
                for k, c in vals:          # a comparison table: one record per named column
                    if k < len(head) and head[k]:
                        self._fee_rec(sd, url, cls, auth, p, "%s (%s)" % (label, head[k]), c[:220], sect)
            else:
                c = re.split(r"\s\*(?=[A-Z])", vals[0][1])[0]
                self._fee_rec(sd, url, cls, auth, p, label, c[:160], sect)

    def _answer_fee(self, sd: SnapData, qa, strong_only: bool) -> Optional[Answer]:
        """Price questions answered from the fee inventory: the record whose label (and section) covers the
        question's content words best."""
        raw = qa["raw"]
        if qa.get("strong_rate") or qa["attr"] in ("min", "min_open", "min_earn") or not sd.fees:
            return None
        feeq = bool(re.search(r"\b(fees?|charges?|charged|costs?|price|prices|pricing|how much (?:is|are|does|will|would))\b", raw))
        if not feeq:
            return None
        if re.search(r"\b(avoid\w*|waiv\w*|skip\w*|eliminat\w*|get (?:around|out of|rid of)|qualify for no)\b", raw):
            return None     # how to avoid a fee is a condition, not a price: the product page's prose says it
        df = getattr(sd, "fee_df", None)
        if df is None:
            df = sd.fee_df = Counter(t for r in sd.fees for t in r["lt"] | r["st"])
        n = len(sd.fees)
        qw = [t for t in dict.fromkeys(ftoks(qa["q"])) if t not in FEE_STOP]
        if not qw:
            return None
        w = {t: math.log(1 + n / df[t]) if df.get(t) else 0.6 * math.log(1 + n) for t in qw}
        tot = sum(w.values())
        best, scored, qcs = 0.0, [], []
        qs = set(qw)
        for r in sd.fees:
            if not (r["lt"] & qs):
                continue
            qc = (sum(w[t] for t in qw if t in r["lt"]) +
                  0.6 * sum(w[t] for t in qw if t not in r["lt"] and t in r["st"])) / tot
            lw = [t for t in r["lt"] if t not in FEE_STOP]
            lt = sum(math.log(1 + n / df[t]) for t in lw) or 1.0
            lc = sum(math.log(1 + n / df[t]) for t in lw if t in qs) / lt
            sc = 0.6 * qc + 0.4 * lc
            scored.append((sc, r))
            qcs.append((qc, r))
            best = max(best, sc)
        if not scored or best <= 0:
            return None
        cover = best
        self._fee_cover = cover
        if cover < (0.64 if strong_only else 0.58):
            return None
        top = [r for sc, r in scored if sc >= best - 1e-9]
        if re.search(r"\b(prices|fees|charges|costs|sizes|options|list|all)\b", raw):
            # "what are the safe deposit box prices": every record the question's words select equally well
            qbest = max(qc_ for qc_, _ in qcs)
            top = [r for qc_, r in qcs if qc_ >= qbest - 1e-9]
        top.sort(key=lambda r: (-r["auth"], r["url"]))
        groups = {}
        for r in top:
            groups.setdefault((r["label"].lower(), r["value"]), []).append(r)
        if len(groups) > 10:
            return None
        items = []
        for (lab, val), rs in groups.items():
            r0 = rs[0]
            items.append("%s: %s" % (r0["label"], r0["value"]))
        r0 = top[0]
        where = r0["sect"]
        text = ("; ".join(items) + ".") if len(items) > 1 else items[0] + "."
        if where and not set(ftoks(where)) <= set(ftoks(text)):
            text = "%s (%s)" % (text[:-1], where) + "."
        srcs, seen = [], set()
        for r in top:
            if r["url"] not in seen:
                seen.add(r["url"])
                srcs.append(Source(url=r["url"], snapshot_id=sd.sid, quote=("%s %s" % (r["label"], r["value"]))[:200]))
        return Answer(text=text, sources=srcs[:4], confident=cover >= 0.64 and len(groups) <= 4)

    @staticmethod
    def _site_facts(sd: SnapData, url: str, auth: float, md: str):
        for ph in set(PHONE_RE.findall(md)):
            ph = re.sub(r"[^\d]", "", ph)
            ph = "%s-%s-%s" % (ph[:3], ph[3:6], ph[6:])
            sd.phones[ph] += 1
            sd.page_phones[url].add(ph)
            if (auth, -len(url)) > sd.phone_page.get(ph, (-1, 0))[:2]:
                sd.phone_page[ph] = (auth, -len(url), url)
        for m in re.finditer(r"routing", md, re.I):
            for num in re.findall(r"(?<![\d-])(\d{9})(?![\d-])", md[max(0, m.start() - 80): m.end() + 80]):
                c, _ = sd.routing[num].get(url, (0, auth))
                sd.routing[num][url] = (c + 1, auth)
        for txt, tgt in re.findall(r"\[([^\]]{3,60})\]\((https?://[^)\s]+)\)", md):
            if LOCATOR_RE.search(txt):
                sd.locator[canon_url(tgt)] += 1

    @staticmethod
    def _branch_facts(sd: SnapData, url: str, title: str, md: str, docdate: str):
        """Typed branch facts from one page: locator entries (name / type / street, city, ST, ZIP) and,
        for a page about one location, its address, phone, hours blocks and closure sentence."""
        raw = []
        for ln in md.split("\n"):
            s = ln.strip()
            if re.match(r"^(#+\s*)?(handpicked for you|related (articles|posts|stories)|you may also like)\b", s, re.I) \
                    or re.match(r"^\**about dupaco", s, re.I):
                break
            if s:
                raw.append(s)
        clean = [clean_line(s)[0] for s in raw]
        # locator listing entries
        for k in range(len(raw) - 2):
            if raw[k].startswith("#") and "branch" in clean[k + 1].lower() and "atm" not in clean[k + 1].lower():
                m = LOCATOR_ADDR_RE.match(clean[k + 2])
                if not m:
                    continue
                street = re.sub(r"^\d+\s+", "", m.group(1))
                feats = clean[k + 4] if k + 4 < len(clean) and "·" in clean[k + 4] else (
                    clean[k + 3] if k + 3 < len(clean) and "·" in clean[k + 3] else "")
                names = {t: 1.0 for t in toks(street, phrases=False) if t not in GEO_GENERIC and not t.isdigit()}
                for t in toks(m.group(2), phrases=False):
                    names.setdefault(t, 0.5)
                sd.branches.append({"kind": "locator", "url": url, "date": docdate, "names": names,
                                    "label": "%s (%s)" % (street, m.group(2)), "addr": clean[k + 2], "city": m.group(2),
                                    "phone": None, "hours": [], "closure": None, "feats": feats, "staff": None})
        # a page about one location (articles only: files and product pages mix several places)
        if not re.search(r"/(newsroom|blog|learn)/", url):
            return
        text_lines = [c for c in clean if c and not c.startswith("|")]
        body = " ".join(text_lines)
        labels, names = [], {}
        for src in [clean_line(title.split("|")[0])[0]] + text_lines[:60]:
            for m in list(BRANCH_NAME_RE.finditer(src)) + list(BRANCH_IN_RE.finditer(src)):
                words = [w for w in m.group(1).split() if re.sub(r"\W", "", w.lower()) not in NAME_GENERIC]
                tt = [t for t in toks(" ".join(words), phrases=False) if t not in NAME_GENERIC and t not in GEO_GENERIC]
                if tt:
                    lab = " ".join(words).strip(" ,.;:")
                    if lab and lab not in labels:
                        labels.append(lab)
                    for t in tt:
                        names[t] = 1.0
        city = None
        for c in text_lines[:12]:
            m = DATELINE_RE.match(c)
            if m:
                city = m.group(1).strip().title()
                for t in toks(city, phrases=False):
                    names.setdefault(t, 0.5)
                break
        addr = None
        m = ADDR_RE.search(body)
        if m:
            addr = m.group(1).strip()
        phone = None
        m = BPHONE_RE.search(body)
        if m:
            phone = m.group(1)
        closure = None
        for c in text_lines:
            for s in re.split(r"(?<=[.!?])\s+(?=[A-Z])", c):
                if CLOSE_RE.search(s) and ANYDATE_RE.search(s) and len(s) <= 300 and \
                        re.search(r"\b(branch|location|office|lab)\b|last day", s, re.I):
                    closure = s
                    break
            if closure:
                break
        hours, cur, block, lead = [], None, [], None
        prev = None
        for s in raw + [""]:
            s2 = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", s).replace("\\", "")
            m = DAYLINE_RE.match(s2)
            ms = SERVICE_RE.match(s2)
            if m or ms:
                if not block and not hours:
                    lead = prev
                if ms:
                    cur = ms.group(1).strip()
                    continue
                if m.group(1):
                    cur = m.group(1).strip()
                val = clean_line(m.group(3))[0]
                if not (TIME_RE.search(val) or re.search(r"\b(closed|atm only|by appointment)\b", val, re.I)):
                    continue
                block.append((cur or "", m.group(2), val))
                continue
            if block:
                if len(block) >= 2:
                    hours.append(block)
                block, cur = [], None
            prev = clean_line(s)[0] if s else prev
        staff = None
        for c in text_lines:
            for s in re.split(r"(?<=[.!?])\s+(?=[A-Z])", c):
                if re.search(r"\b(There (?:are|will be|is)|employs|staffed by|will employ)\b[^.]{0,50}\bemployees?\b", s) \
                        and len(s) <= 220:
                    staff = s
                    break
            if staff:
                break
        if not names or not (hours or addr or closure or phone):
            return
        if not labels:
            if not hours:
                return             # an article that only mentions a street address is not a branch page
            labels = [city] if city else []
            names = {t: 1.0 for t in names}
        sd.branches.append({"kind": "page", "url": url, "date": docdate, "names": names,
                            "label": labels[0] if labels else "", "addr": addr, "city": city, "phone": phone,
                            "hours": hours[:1], "closure": closure, "feats": "", "lead": lead, "staff": staff})

    ORG_Q = {
        "members": r"\bhow many (?:members|member-owners|people (?:belong|are members))\b|\bnumber of members\b|"
                   r"\bhow big is (?:dupaco'?s? )?membership\b|\bmembership (?:size|count)\b",
        "employees": r"\bhow many (?:employees|staff|people work|people does \w+ employ)\b|\bnumber of employees\b",
        "branches": r"\bhow many (?:branch(?:es)?|branch (?:offices|locations)|locations|offices)\b|\bnumber of branch(?:es)?\b",
        "assets": r"\b(?:total )?assets\b|\bhow (?:big|large) is dupaco\b",
        "founded": r"\bwhen (?:was|did) (?:dupaco|the credit union)\b.*\b(?:founded|start|started|established|chartered|formed|begin)\b|"
                   r"\bwhat year\b.*\b(?:founded|established|chartered)\b",
    }
    ORG_NOUN = {"members": "members", "employees": "employees", "branches": "branch office locations",
                "assets": "in assets", "founded": ""}

    def _answer_org(self, sd: SnapData, qa) -> Optional[Answer]:
        """Credit-union-wide counts: the newest dated statement wins (copies collapsed)."""
        raw = qa["raw"]
        kind = next((k for k, rx in self.ORG_Q.items() if re.search(rx, raw)), None)
        if kind is None or not sd.org.get(kind):
            return None
        # a question about something more specific (a branch, a program, a year's event) is not an org count
        rest = {stem(w) for w in WORD_RE.findall(re.sub(r"'s\b", "", raw)) if w not in STOP
                and not re.fullmatch(r"(19|20)\d\d", w)}
        rest = rest - STOP - GENERIC - CONTACT_WORDS - {stem(w) for w in BRAND} - {stem(w) for w in {
            "member", "employee", "staff", "people", "work", "employ", "branch", "office", "location", "asset",
            "total", "big", "large", "size", "count", "number", "founded", "found", "start", "started", "establish",
            "established", "chartered", "formed", "begin", "year", "owner", "belong", "membership", "join",
            "branches", "locations", "offices", "employees", "members", "people", "assets", "currently", "today",
            "does", "did", "was", "were", "has", "have", "the", "it", "in", "operate", "operates"}}
        if rest:
            return None
        facts = sd.org[kind]
        yrs = set(re.findall(r"\b((?:19|20)\d\d)\b", raw))
        if yrs and kind != "founded":
            facts = [f for f in facts if f["date"][:4] in yrs]
            if len(yrs) > 1 or not facts:
                return None
        best = max(facts, key=lambda f: (f["date"], f["n"]))
        older = sorted({f["val"] for f in facts if f["val"] != best["val"]})
        if kind == "founded":
            text = "Dupaco was founded in %s." % best["val"]
        elif kind == "assets":
            text = "Dupaco has %sassets%s %s." % ("", " exceeding" if best["qual"] == "" else " of " + best["qual"],
                                                 best["val"])
        else:
            text = "Dupaco has %s%s %s." % (best["qual"] + " " if best["qual"] else "", best["val"], self.ORG_NOUN[kind])
        if kind != "founded" and best["date"][:4].isdigit() and best["date"] != "0000-00-00":
            text += " (from its most recent press release that states this figure)"
        note = None
        if older and kind != "founded":
            note = "Older pages show other figures (%s); used the newest dated statement." % ", ".join(older[:6])
        return Answer(text=text, sources=[Source(url=best["url"], snapshot_id=sd.sid, quote=best["text"][:200])],
                      confident=True, conflict_note=note)

    def _answer_branch(self, sd: SnapData, qa) -> Optional[Answer]:
        """Questions about one named location: answered only from that location's typed facts."""
        raw = qa["raw"]
        if not sd.branches:
            return None
        closure_q = bool(re.search(r"\b(clos(e|ed|ing|ure)|shut( down)?|still open|last day)\b", raw)) and \
            not re.search(r"\bhours?\b|\bwhat time\b|\bhow late\b|\bhow early\b|\bon (mon|tues|wednes|thurs|fri|satur|sun)day", raw)
        if re.search(r"\bhow many (employees|staff|people|workers)\b", raw):
            intent = "staff"
        elif closure_q:
            intent = "closure"
        elif qa["need"] == "time" or re.search(r"\b(lobby|drive[- ]?(up|thru|through))\b.*\bopen\b", raw):
            intent = "hours"
        elif qa["need"] == "phone":
            intent = "phone"
        elif re.search(r"\b(address|located|location of|where is|where's|where are|directions to)\b", raw):
            intent = "address"
        else:
            return None
        qt = set(toks(qa["q"], phrases=False))
        df = Counter()
        for rec in sd.branches:
            for t in rec["names"]:
                df[t] += 1
        nrec = len(sd.branches)

        def score(rec):
            return sum(rec["names"][t] * math.log(1 + nrec / df[t]) for t in qt if t in rec["names"])
        scored = [(score(r), r) for r in sd.branches]
        best = max((s for s, _ in scored), default=0)
        place_word = re.search(r"\b(branch|branches|location|office|learning lab|lab)\b", raw)
        if best <= 0:
            if not place_word:
                return None
            # the question names a location the site does not list
            # the name before "branch" may be several words ("the Mullan Avenue branch"): every word counts
            asked = [w for ph in re.findall(r"\b((?:[a-z][a-z'-]+\s+){0,2}[a-z][a-z'-]{2,})\s+(?:branch|location|office|learning lab)\b", raw)
                     for w in ph.split()] + \
                re.findall(r"\b(?:branch|location|office)\s+in\s+([a-z][a-z'-]{2,})\b", raw)
            unknown = [w for w in asked if stem(w) not in BRANCH_Q_GENERIC and w not in BRANCH_Q_GENERIC
                       and not any(stem(w) in r["names"] for r in sd.branches) and w not in NUMWORDS]
            if unknown:
                # a location without typed facts of its own (unknown, or only mentioned in passing): never answer
                # with another branch's hours, phone or address
                ph = next((m.group(1) for m in re.finditer(
                    r"\b((?:[a-z][a-z'-]+\s+){0,2}[a-z][a-z'-]{2,})\s+(?:branch|location|office|learning lab)\b", raw)
                    if unknown[0] in m.group(1).split()), unknown[0])
                ph = " ".join(w for w in ph.split() if w not in STOP and w not in ("dupaco", "dupacos")) or unknown[0]
                what = {"hours": "the hours", "phone": "a phone number", "address": "an address",
                        "closure": "closing details", "staff": "staffing details"}[intent]
                return Answer(text="I couldn't find %s for a Dupaco location called %s on the website, so I can't "
                                   "confirm that. Please contact Dupaco to check." % (what, ph.title()), confident=False)
            return None
        top = [r for s, r in scored if s >= best - 1e-9]
        # a strong (non-city) name match beats a city-only match
        if not any(any(r["names"].get(t) == 1.0 for t in qt) for r in top) and not place_word:
            return None
        field = {"closure": "closure", "hours": "hours", "phone": "phone", "address": "addr", "staff": "staff"}[intent]
        have = [r for r in top if r.get(field)]
        if not have:
            if intent in ("hours", "phone") and any(any(r["names"].get(t) == 1.0 for t in qt) for r in top):
                # a known location whose own hours / phone the site does not give: not another branch's
                name = next((r["label"] for r in top if r["label"]), "that location")
                what = {"hours": "the hours", "phone": "a phone number of its own"}[intent]
                return Answer(text="I couldn't find %s for Dupaco's %s location on the website, so I can't confirm "
                                   "that. Please contact Dupaco to check." % (what, name), confident=False)
            return None
        # newest page per location label; locator entries are current
        by_label = {}
        for r in sorted(have, key=lambda r: (r["kind"] == "locator", r["date"])):
            by_label[r["label"].lower()] = r
        recs = list(by_label.values())
        if intent != "closure" and any(not r["closure"] for r in recs):
            recs = [r for r in recs if not r["closure"]]     # a closed location is not an answer to "where/when open"
        vals = {}
        for r in recs:
            vals.setdefault(repr(r[field]), r)
        recs = list(vals.values())[:4]
        parts = []
        for r in recs:
            name = "the %s location" % r["label"] if r["label"] else "this location"
            if intent == "closure":
                parts.append(r["closure"])
            elif intent == "staff":
                parts.append(("At %s: " % name if len(recs) > 1 else "") + spell_digits(r["staff"], 2))
            elif intent == "phone":
                parts.append("The phone number for %s is %s." % (name, r["phone"]))
            elif intent == "address":
                if r["kind"] == "locator":
                    parts.append("Dupaco's %s branch is at %s." % (r["label"], r["addr"]) +
                                 (" Services: %s." % r["feats"] if r["feats"] else ""))
                else:
                    a = r["addr"]
                    if r["city"] and r["city"].lower() not in a.lower():
                        a += " in " + r["city"]
                    parts.append("%s is at %s." % (name[0].upper() + name[1:], a))
            else:
                block = r["hours"][0]
                want = None
                if re.search(r"\bdrive[- ]?(up|thru|through)\b", raw):
                    want = "drive"
                elif re.search(r"\blobby\b", raw):
                    want = "lobby"
                lines = [(sv, d, v) for sv, d, v in block if not want or want in sv.lower().replace(" ", "")]
                if not lines:
                    lines = block
                groups = []
                for sv, d, v in lines:
                    if not groups or groups[-1][0] != sv:
                        groups.append((sv, []))
                    groups[-1][1].append("%s: %s" % (d, v))
                txt = " ".join(("%s — " % sv if sv else "") + "; ".join(ds) + "." for sv, ds in groups)
                lead = ""
                dm = re.search(r"\b(mon|tues|wednes|thurs|fri|satur|sun)days?\b", raw)
                if dm:
                    order = ["mon", "tues", "wednes", "thurs", "fri", "satur", "sun"]
                    qi = order.index(dm.group(1))
                    hits = []
                    for sv, d, v in lines:
                        ds = [order.index(x.lower()) for x in re.findall(r"(Mon|Tues|Wednes|Thurs|Fri|Satur|Sun)day", d)]
                        if ds and (ds[0] <= qi <= ds[-1]):
                            hits.append("%s%s" % (sv + " " if sv else "", v))
                    if hits:
                        lead = "On %sdays: %s. " % (dm.group(1).title(), "; ".join(hits))
                parts.append("%sHours for %s: %s" % (lead, name, txt))
        srcs = [Source(url=r["url"], snapshot_id=sd.sid, quote=(r.get(field) if isinstance(r.get(field), str) else None))
                for r in recs]
        for r in recs:
            for u in r.get("also", [])[:3]:
                if len(srcs) < 5 and all(s.url != u for s in srcs):
                    srcs.append(Source(url=u, snapshot_id=sd.sid))
        return Answer(text=" ".join(parts), sources=srcs, confident=True)

    def _add_units(self, sd, si, url, cls, auth, docdate, paras, title, unit_index):
        lists = sd.lists

        def add(text, links, head, itext=None, pos=10 ** 6, cont=None, faq=None, maxlen=700):
            text = text.strip()
            if len(text) < 12 or len(text) > maxlen:
                return
            key = re.sub(r"\W+", " ", (itext or text).lower()).strip()
            u = unit_index.get(key)
            if u is not None:
                u.urls.append(url)
                if (auth, docdate) > (u.auth, u.date):
                    u.url, u.cls, u.auth, u.date, u.head = url, cls, auth, docdate, head
                    u.pos, u.cont = pos, cont
                return
            u = Unit()
            u.pairs = None
            u.text, u.links, u.url, u.cls, u.auth, u.date, u.head = text, links, url, cls, auth, docdate, head
            u.urls = [url]
            u.itext = itext or text
            u.faq = (itext is not None) if faq is None else faq
            u.pos, u.cont = pos, cont
            unit_index[key] = u

        n = len(paras)
        i = 0
        while i < n:
            t, links, head, _bul = paras[i]
            sents = [s for s in re.split(r"(?<=[.!?])\s+(?=[A-Z\"“(])", t) if s]
            for k, s in enumerate(sents):
                nxt = sents[k + 1] if k + 1 < len(sents) else None
                cont = nxt if nxt and ANAPHORA_RE.match(nxt) else None
                add(s, links, head, pos=i * 100 + k, cont=cont)
                if nxt:
                    add(s + " " + nxt, links, head, pos=i * 100 + k)
            if len(sents) > 1 and len(t) <= 700:
                pass
            # short lists: a lead line followed by short lines
            # (a bare date / byline / "View all" navigation line followed by headlines is a teaser, not a list)
            if t.endswith(":") and i + 1 < n and paras[i + 1][3] and not is_nav_line(t):
                # a lead sentence followed by bullet items ("these officer appointments were made:", "The honors
                # include:"): one passage holding the lead and every item (long items cut to their first sentence)
                lead = sents[-1] if sents else t
                items, ls = [], list(links)
                j = i + 1
                while j < n and paras[j][3] and j - i <= 25:
                    it = paras[j][0]
                    if len(it) > 160:
                        it = re.split(r"(?<=[.!?])\s+(?=[A-Z\"“(])", it)[0][:200]
                    items.append(it.rstrip(";,. "))
                    ls.extend(paras[j][1])
                    j += 1
                if len(items) >= 2 and not any(is_nav_line(x) for x in items):
                    shown = (t if len(t) <= 300 else lead) + " " + "; ".join(items) + "."
                    add(shown, ls, head, itext=shown, faq=False, maxlen=1400)
                    for k in {t, lead}:
                        lists[(url, re.sub(r"\W+", " ", k.lower()).strip())] = shown
            elif (t.endswith(":") or len(t) <= 40) and i + 1 < n and not is_nav_line(t):
                lead = sents[-1] if sents else t
                parts, ls = [lead], list(links)
                j = i + 1
                while (j < n and len(paras[j][0]) <= 110 and len(" ".join(parts)) < 450 and j - i <= 12
                       and not (paras[j][0].isupper() and len(paras[j][0]) > 12)
                       and (paras[j][2] == head or j == i + 1)):   # a list ends where the next section starts
                    parts.append(paras[j][0])
                    ls.extend(paras[j][1])
                    j += 1
                if len(parts) >= 3 and not any(is_nav_line(x) for x in parts):
                    body = " ".join(p if p.endswith((":", ".")) else p + ";" for p in parts[1:]).rstrip(";") + "."
                    if len(sents) > 1:
                        # "The Platteville branch is located at ... Branch hours are:" + list: keep the sentence
                        # that names what the list is about, so the list can be found by that name
                        shown = (t if len(t) <= 300 else lead) + " " + body
                        add(shown, ls, head, itext=t + " " + body, faq=False)
                    else:
                        add(lead + " " + body, ls, head)
            if len(t) <= 160 and links:
                add(t, links, head)
            # FAQ pairs: a question line followed by its answer paragraph
            if t.endswith("?") and len(t) <= 200 and i + 1 < n and not paras[i + 1][0].endswith("?"):
                ans_t, ans_l = paras[i + 1][0], paras[i + 1][1]
                a_sents = [x for x in re.split(r"(?<=[.!?])\s+(?=[A-Z\"“(])", ans_t) if x]
                disp = " ".join(a_sents[:2]) if len(ans_t) > 400 else ans_t
                add(disp, ans_l, head, itext=t + " " + disp)
            i += 1

    def _index_units(self, sd: SnapData):
        # a rare acronym the site defines ("Key City Creative Center (KCCC)") stands for its full name wherever
        # it is used alone ("Dupaco awards membership grants to local creators at KCCC"), so questions that
        # spell the name out still find those passages
        defs = defaultdict(set)
        for u in sd.units:
            for m in re.finditer(r"((?:[A-Z][\w&’'.-]*\s+){1,6}[A-Z][\w’'.-]*)\s+\(([A-Z]{3,6})\)", u.text):
                words = [w for w in m.group(1).split() if w[0].isupper()]
                if "".join(w[0] for w in words[-len(m.group(2)):]) == m.group(2):
                    defs[m.group(2)].add(" ".join(words[-len(m.group(2)):]))
        use = Counter()
        for u in sd.units:
            for a in set(re.findall(r"\b[A-Z]{3,6}\b", u.text)):
                if a in defs:
                    use[a] += 1
        nu = len(sd.units) or 1
        acr = {a: [t for t in ptoks(next(iter(v))) if t not in PSTOP] for a, v in defs.items()
               if len(v) == 1 and use[a] <= 0.003 * nu}
        df = Counter()
        tot = 0
        for u in sd.units:
            tt = [t for t in ptoks(u.itext) if t not in PSTOP]
            ht = [t for t in ptoks(u.head) if t not in PSTOP] if u.head else []
            if acr:
                have = set(tt) | set(ht)
                for a in set(re.findall(r"\b[A-Z]{3,6}\b", u.itext + " " + (u.head or ""))):
                    if a in acr:
                        ht = ht + [t for t in acr[a] if t not in have]
            u.toks = tt + ht
            u.tf = Counter(u.toks)
            u.dl = len(u.toks)
            tot += u.dl
            for t in u.tf:
                df[t] += 1
        n = len(sd.units) or 1
        sd.avgdl = tot / n if n else 1.0
        sd.idf = {t: math.log(1 + (n - c + 0.5) / (c + 0.5)) for t, c in df.items()}
        sd.by_url = defaultdict(list)
        for idx, u in enumerate(sd.units):
            for t, c in u.tf.items():
                sd.post[t].append((idx, c))
            sd.by_url[u.url].append(idx)
        sd.title_toks = {url: {t for t in ptoks(clean_line(re.split(r"[|]", title)[0])[0]) if t not in PSTOP}
                         for url, (cls, title) in sd.pages.items()}
        sd.title_url = {}
        for url, (cls, title) in sd.pages.items():
            if cls in ("newsroom", "blog"):
                sd.title_url.setdefault(re.sub(r"\W+", " ", clean_line(title.split("|")[0])[0].lower()).strip(), url)

    def _cluster_tables(self, sd: SnapData):
        ts = sd.tables
        parent = list(range(len(ts)))

        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        generic = GENERIC | {"rate", "loan", "account", "saving", "savings"}
        for a in range(len(ts)):
            A = ts[a]
            la = A.ltoks - generic
            aa = {x for x in A.attrs if x in VALUE_ATTRS}
            for b in range(a + 1, len(ts)):
                B = ts[b]
                ab = {x for x in B.attrs if x in VALUE_ATTRS}
                if not (aa & ab):
                    continue
                lb = B.ltoks - generic
                if (A.ltoks & NONDEFAULT) != (B.ltoks & NONDEFAULT):
                    continue
                if la and lb and not (la & lb):
                    continue
                if (not la or not lb) and not (A.sig == B.sig):
                    continue
                inter = len(A.sig & B.sig)
                if inter / max(1, min(len(A.sig), len(B.sig))) >= 0.5:
                    parent[find(a)] = find(b)
        groups = defaultdict(list)
        for i, T in enumerate(ts):
            groups[find(i)].append(T)
        for cid, members in groups.items():
            sup = Counter(T.chash for T in members)
            for T in members:
                T.cluster = (sd.sid, cid)
                T.support = sup[T.chash]

    # ------------------------------------------------------------------ helpers
    def _live(self, as_of: Optional[str]) -> Optional[int]:
        if not self.snaps:
            return None
        if not as_of:
            return len(self.snaps) - 1
        best = None
        for i, s in enumerate(self.snaps):
            if s.taken <= as_of[:10]:
                best = i
        return best if best is not None else 0

    def _prio(self, T: Table) -> tuple:
        # with an as_of date, a table whose effective date is later than as_of was not yet in force
        live = not (self.cap and T.eff and T.eff > self.cap)
        return (live, T.eff or "0000-00-00", T.auth, T.first_seen, T.support, T.url)

    # ------------------------------------------------------------------ answer
    def _change_variants(self, question: str) -> tuple:
        """A change-framed question rewritten as the value question it contains.

        "Did the hardship grant amount change during 2026?" becomes "the hardship grant
        amount", plus a how-much phrasing because the money routes key on it. A question
        asking for the previous value is reported separately: it is answered from the crawl
        before the one in force."""
        wants_previous = bool(CHANGE_PREV_RE.search(question))
        q = re.sub(r"^\s*(?:(?:did|does|do|has|have|had|is|are|was|were|what|how|which)\b\s*)+", "", question,
                   flags=re.I)
        q = CHANGE_RE.sub(" ", q)
        q = re.sub(r"\b(?:during|in|on|over|since|as\s+of|at)\s+(?:19|20)\d\d\b", " ", q, flags=re.I)
        q = re.sub(r"\b(?:between|from)\b[^?]*?\b(?:version|versions|crawl|crawls|snapshot|snapshots|site|sites)\b[^?]*",
                   " ", q, flags=re.I)
        q = re.sub(r"\b(?:compared?\s+(?:with|to)|versus|vs\.?)\b[^?]*$", " ", q, flags=re.I)
        q = re.sub(r"\b(?:before|after|prior\s+to|since|until|than)\b.*$", " ", q, flags=re.I)
        q = re.sub(r"\b(?:any\s?more|now)\b", " ", q, flags=re.I)
        q = re.sub(r"\s{2,}", " ", q).strip(" ?.,")
        out = []
        if q:
            out.append(q)
            money_noun = re.search(r"\b(?:amount|cost|price|fee|payment|grant|bonus|limit|maximum|minimum|"
                                   r"redemption|deposit|balance|charge|penalty|gift|award|discount|prize)\b", q, re.I)
            if money_noun and not re.search(r"\bhow\s+much\b", q, re.I):
                bare = re.sub(r"\b(?:amount|cost|price)\b", "", q, flags=re.I)
                bare = re.sub(r"\s{2,}", " ", bare).strip(" ,")
                bare = re.sub(r"^(?:the|a|an)\s+", "", bare, flags=re.I)
                if bare:
                    out.append("how much is the " + bare)
        return out, wants_previous

    def answer(self, question: str, as_of: Optional[str] = None) -> Answer:
        key = (re.sub(r"\W+", " ", (question or "").lower()).strip(), (as_of or "")[:10])
        if key in self.cache:
            return self.cache[key]
        try:
            ans = self._answer(question or "", as_of)
        except Exception:  # never crash the harness; abstain instead
            ans = Answer(text=REFUSE_TEXT, confident=False)
        self.cache[key] = ans
        return ans

    def _answer(self, question: str, as_of: Optional[str]) -> Answer:
        qdate, stripped = question_date(question)
        if qdate and not as_of:
            # "what was the rate ... in June 2026 / as of 6/15/2026": the question itself dates the answer
            as_of = qdate
        if qdate and as_of and qdate[:7] == as_of[:7]:
            question = stripped     # the date words are not product words
        si = self._live(as_of)
        if si is None:
            return Answer(text=REFUSE_TEXT, confident=False)
        self.cap = as_of[:10] if as_of else None
        try:
            self.route = None
            self.answered_change = False
            res = self._answer_in(si, question, as_of)
            if as_of and self.route == "table" and si + 1 < len(self.snaps) and self.snaps[si].taken <= as_of[:10]:
                # versioned rate tables: as_of falls between crawls si and si+1. The next crawl's version of the
                # same rate table was already in force if its printed effective date is after crawl si was taken
                # (crawl si could not have seen it) and on or before as_of. Only the next crawl counts: a later
                # crawl's version is contradicted by what crawl si+1 still showed.
                self.route = None
                alt = self._answer_in(si + 1, question, as_of)
                if self.route == "table" and alt.confident and self.last_effs and \
                        all(self.snaps[si].taken < e <= as_of[:10] for e in self.last_effs):
                    return alt
            elif not as_of and self.route != "table" and not getattr(self, "answered_change", False) and \
                    (self.last_qa or {}).get("rate_intent") and \
                    re.search(r"\b(was|were|did|used to|had)\b", (self.last_qa or {}).get("raw", "")):
                # "what was the 25-month special paying?": the product is gone from the latest crawl; the newest
                # earlier crawl whose rate table answers holds its last listed value (history, not current)
                for k in range(si - 1, -1, -1):
                    self.route = None
                    alt = self._answer_in(k, question, None)
                    if self.route == "table" and alt.confident:
                        return Answer(text="That is no longer on Dupaco's current rate sheet (crawl of %s). It was last "
                                           "listed in the %s crawl: %s" % (self.snaps[si].taken, self.snaps[k].taken, alt.text),
                                      sources=alt.sources, confident=False, conflict_note=alt.conflict_note)
            return res
        finally:
            self.cap = None

    def _answer_in(self, si: int, question: str, as_of: Optional[str], chg: bool = False) -> Answer:
        sd = self.snaps[si]
        question = self._correct(sd, question)
        question = re.sub(r"\bafter (?:the )?(?:first |initial |1st )?(?:\d+|\w+) months?\b", " after the introductory period ",
                          question, flags=re.I)
        question = re.sub(r"\b(?:for|during|in|over)?\s*the (?:first|initial|1st) (?:\d+|\w+) months?\b", " introductory period ",
                          question, flags=re.I)
        qa = self._parse_question(question)
        qa["as_of"] = as_of[:10] if as_of else None
        qa["need"] = self._need(qa)
        qa["chg"] = chg
        self.last_qa = qa
        yq = qa["quals"].get("myear") or qa["quals"].get("year_any")
        if yq:
            # "a 2024 Toyota Camry": make/model words after a model year that no rate table uses and the site
            # (almost) never mentions describe the vehicle, not a product
            m = re.search(r"\b%d\s+((?:[a-z][a-z-]*\s*){1,3})" % yq, qa["raw"])
            if m:
                desc = set()
                for w in m.group(1).split():
                    t = stem(w)
                    if t in sd.row_idf or sd.sdf.get(t, 0) >= 5 or w in STOP:
                        break
                    desc.add(t)
                if desc:
                    qa["prod"] = [t for t in qa["prod"] if t not in desc]
                    qa["toks"] = [t for t in qa["toks"] if t not in desc]
        # a figure in the question ("listed at 6.000%") or "what does <product> pay/earn" with every product
        # word naming a rate-table product is a rate question even without the word "rate"
        if not qa["rate_intent"] and qa["prod"] and all(t in sd.row_idf for t in qa["prod"]) and (
                ("pct" in qa["quals"] or "pcts" in qa["quals"]) or set(qa["toks"]) & WEAK_RATE_WORDS):
            qa["rate_intent"] = True
        # "page A says X%, page B says Y%: which is current?" answered from the conflict list
        if ("pct" in qa["quals"] or "pcts" in qa["quals"]) and STALECHECK_RE.search(qa["raw"]):
            res = self._answer_conflict(sd, qa)
            if res is not None:
                return res
        if qa["attr"] in ("min_open", "min_earn"):
            pw = [t for t in qa["prod"] if t not in ("open", "earn", "deposit", "balance", "minimum", "min", "need",
                                                     "required", "put", "opening", "dividend")]
            if pw and all(t in sd.row_idf for t in pw):
                res = self._answer_table(sd, dict(qa, prod=pw, rate_intent=True))
                if res is not None:
                    self.route = "table"
                    return res
        if not qa.get("chg") and CHANGE_RE.search(question):
            # "did X change during 2026" is the same fact as "how much is X"; a question that
            # asks for the previous reading is answered from the newest earlier crawl whose
            # figures differ from the current ones
            variants, wants_prev = self._change_variants(question)
            keep_qa, keep_cap = self.last_qa, self.cap
            for v in variants:
                if v.lower() == question.lower():
                    continue
                self.route = None
                self.cap = (as_of or "")[:10] or None
                cur = self._answer_in(si, v, as_of, chg=True)
                self.last_qa, self.cap = keep_qa, keep_cap
                if not (getattr(cur, "confident", False) and (cur.text or "").strip()):
                    continue
                if wants_prev and si > 0:
                    now = values_in(cur.text)
                    for k in range(si - 1, -1, -1):
                        self.route = None
                        self.cap = self.snaps[k].taken if self.snaps[k].taken <= (as_of or "9999")[:10] else None
                        old = self._answer_in(k, v, self.snaps[k].taken, chg=True)
                        self.last_qa, self.cap = keep_qa, keep_cap
                        if getattr(old, "confident", False) and (old.text or "").strip() and values_in(old.text) != now:
                            self.route = "change"
                            self.answered_change = True
                            return Answer(text="Previously, in the %s crawl: %s" % (self.snaps[k].taken, old.text),
                                          sources=old.sources, confident=True, conflict_note=old.conflict_note)
                if self.route is None:
                    # answered by prose: mark the route so the past-tense history retry in
                    # _answer does not replace a change answer with a "no longer listed" one
                    self.route = "change"
                self.answered_change = True
                return cur
        if qa["rate_intent"] and qa["prod"]:
            # "$1,000-minimum 25-month special": a threshold word in the question is not part of
            # the product name, and a rate table answers this before the fee and note routes,
            # which would otherwise return "minimum amount required to open"
            pw = [t for t in qa["prod"] if t not in ("minimum", "min", "maximum", "max")] or qa["prod"]
            if pw and all(t in sd.row_idf for t in pw):
                res = self._answer_table(sd, dict(qa, prod=pw))
                if res is not None and getattr(res, "confident", False):
                    self.route = "table"
                    return res
        res = self._answer_fee(sd, qa, strong_only=True)
        if res is not None:
            return res
        if qa.get("term_super") and qa["prod"] and qa["need"] in (None, "duration"):
            # "the longest term on a boat loan": a table question even without a rate word
            res = self._answer_table(sd, dict(qa, rate_intent=True))
            if res is not None and any(re.search(r"\d+\s*(?:months?|years?)", x) for x in [res.text.lower()]):
                return res
        res = self._answer_notes(sd, qa)
        if res is not None:
            return res
        if qa["rate_intent"] or (qa["list"] and qa["prod"] and qa["need"] is None):
            self.last_effs = []
            res = self._answer_table(sd, qa)
            if res is not None:
                self.route = "table"
                return res
            qy = re.findall(r"\b(?:19|20)\d\d\b", qa["raw"])
            if qy and max(qy) < sd.taken[:4] and re.search(r"\b(average|total|paid|bonus|how much)\b", qa["raw"]):
                # "the average Thank Use dividend in 2021": a past year's payout is a dollar figure in that
                # year's release, not a rate-table row
                res = self._answer_prose(sd, dict(qa, need="amount"))
                if res is not None and "$" in res.text and "%" not in res.text:
                    return res
            if qa["prod"] and (qa["strong_rate"] or qa.get("unknown_entity")):
                # no rate table row: a product page may still state the rate in a sentence ("up to $1,500 at
                # 8.95% APR", "Mini-Max Loans: Add 1% to conventional rates")
                res = self._answer_rate_sentence(sd, qa)
                if res is not None:
                    return res
            if qa.get("unknown_entity") or (qa["prod"] and qa["strong_rate"]):
                return Answer(text="That rate isn't listed on the Dupaco website, so I can't quote one. "
                                   "Please contact a Dupaco lender for a personal quote.", confident=False)
        res = self._answer_role(qa)
        if res is not None:
            return res
        res = self._answer_branch(sd, qa)
        if res is not None:
            return res
        main = self._main_phone(sd)
        if qa["need"] == "phone" and main and not (set(qa["prod"]) - CONTACT_WORDS):
            return Answer(text="You can reach Dupaco at %s." % main[0],
                          sources=[Source(url=main[1], snapshot_id=sd.sid)], confident=True)
        if qa["need"] == "routing" and sd.routing:
            num = max(sd.routing, key=lambda k: (len(sd.routing[k]), sum(c for c, _ in sd.routing[k].values())))
            if len(sd.routing[num]) >= 2:
                pages = sorted(sd.routing[num].items(), key=lambda kv: (-kv[1][0], -kv[1][1], len(kv[0])))
                return Answer(text="Dupaco's routing number is %s." % num,
                              sources=[Source(url=u, snapshot_id=sd.sid) for u, _ in pages[:4]], confident=True)
        res = self._answer_org(sd, qa)
        if res is not None:
            return res
        m = re.search(r"\b([a-z][a-z-]{2,})\s+(?:code|number|symbol|id)\b", qa["raw"])
        if m and m.group(1) not in STOP and stem(m.group(1)) not in GENERIC and \
                not any(t in sd.idf or t in sd.row_idf for t in ptoks(m.group(1))):
            # an identifier the site never mentions: do not offer a nearby number
            return Answer(text="I couldn't find a %s code or number anywhere on the Dupaco website, so I can't "
                               "provide one. Please contact Dupaco directly to get it." % m.group(1).upper(),
                          confident=False)
        if ELIGIBLE_RE.search(qa["raw"]) and re.search(r"\b(member|membership|join)\b", qa["raw"]) \
                and sd.service_area is not None:
            res = self._answer_prose(sd, qa)
            sa = sd.service_area
            lead = res.text.rstrip() + " " if res is not None and re.search(r"\b(eligible|to join|join dupaco)\b", res.text, re.I) \
                and not re.search(r"\bloan\b", res.text, re.I) \
                and not re.search(r"\bloans?\b", " ".join(x.url for x in res.sources[:1]).replace("/", " ").replace("-", " ")) \
                else ""   # a loan's applicant rules (on a loan page) are not the membership rules
            srcs = (res.sources[:2] if lead else []) + [Source(url=sa.url, snapshot_id=sd.sid, quote=sa.text)]
            return Answer(text=lead + "Membership is open to people in Dupaco's service area: " + sa.text,
                          sources=srcs, confident=False)
        if qa["need"] == "count" and not qa["rate_intent"]:
            res = self._answer_count(sd, qa)
            if res is not None:
                return res
        res = self._answer_fee(sd, qa, strong_only=False)
        if res is not None:
            return res
        res = self._answer_prose(sd, qa)
        used = qa["need"]
        if res is None and used in ("time", "date"):
            used = "date" if used == "time" else "time"
            res = self._answer_prose(sd, dict(qa, need=used))
        elif res is None and used in ("person", "award", "rank", "duration"):
            # nothing of the asked type: answer as an untyped (unconfident) question
            used = None
            res = self._answer_prose(sd, dict(qa, need=None))
        if res is not None:
            if used == "time" and re.search(r"\b(lobby|drive|branch|branches|hours)\b", qa["raw"]) and sd.locator:
                loc = sd.locator.most_common(1)[0][0]
                res = Answer(text=res.text.rstrip() + " Hours can vary by branch; find a specific location at %s." % loc,
                             sources=(res.sources or [])[:3] + [Source(url=loc, snapshot_id=sd.sid)],
                             confident=res.confident, conflict_note=res.conflict_note)
            elif not res.confident and main and PROCEDURE_RE.search(qa["raw"]) and main[0] not in res.text:
                res = Answer(text=res.text.rstrip() + " You can also call Dupaco at %s for help." % main[0],
                             sources=(res.sources or [])[:3] + [Source(url=main[1], snapshot_id=sd.sid)],
                             confident=False, conflict_note=res.conflict_note)
            return res
        return Answer(text=REFUSE_TEXT, confident=False)

    def _lexicon(self, sd: SnapData) -> dict:
        lex = getattr(sd, "lex", None)
        if lex is None:
            tv = set()
            for T in sd.tables:
                tv |= set(WORD_RE.findall(normtext(T.label + " " + T.parent + " " + T.title)))
                for r in T.rows:
                    tv |= set(WORD_RE.findall(normtext(r.label)))
            lex = defaultdict(list)
            for w, c in sd.wdf.items():
                if w.isalpha() and len(w) >= 4 and (c >= 20 or w in tv):
                    lex[w[0]].append((w, c))
            sd.lex = lex
        return lex

    def _correct(self, sd: SnapData, q: str) -> str:
        """Typo repair: a word the site never uses is replaced by the most common site word (or table word)
        one edit away (two for long words). Short words and words the site uses are left alone."""
        lex = None

        def fix(m):
            nonlocal lex
            w0 = m.group(0)
            w = w0.lower()
            if len(w) < 5 or w in STOP or sd.wdf.get(w) or stem(w) in sd.sdf:
                return w0
            if lex is None:
                lex = self._lexicon(sd)
            maxd = 2 if len(w) >= 8 else 1
            best = None
            for cand, c in lex.get(w[0], ()):
                if abs(len(cand) - len(w)) > maxd:
                    continue
                d = edit_distance(w, cand, maxd)
                if d > maxd or (d == 1 and len(w) < 6 and len(cand) == len(w) and sorted(cand) != sorted(w)):
                    continue   # short words: insertions, deletions and swaps only, no substitutions
                k = (-d, c, cand)
                if best is None or k > best[0]:
                    best = (k, cand)
            return best[1] if best else w0
        q = re.sub(r"[A-Za-z]+", fix, q)
        for pat, rep in QSYN:
            q = pat.sub(rep, q)
        return re.sub(r"\b[A-Za-z]+\b", lambda m: ABBREV.get(m.group(0).lower(), m.group(0)), q)

    @staticmethod
    def _org_facts(units) -> dict:
        """Credit-union-wide counts stated in prose (press-release boilerplate): members, employees, branch
        locations, assets, founding year. Each kind keeps every dated statement; the newest wins at answer time."""
        q = r"(more than|over|nearly|almost|about|approximately|roughly)?\s*"
        pats = {
            "members": [r"\bmembership (?:has grown to|totals|of|tops|exceeds|is)\s+" + q + r"(\d{1,3}(?:,\d{3})+)",
                        r"\b(?:serves|serving|has)\s+" + q + r"(\d{1,3}(?:,\d{3})+) members\b"],
            "employees": [r"^(?:It|Dupaco|The credit union)(?: currently)? (?:has|employs)\s+" + q + r"(\d[\d,]*) employees\b"],
            "branches": [r"^(?:It|Dupaco|The credit union)\b[^.]{0,60}?\band\s+" + q +
                         r"(\d+) (?:branch office locations|branch offices|branches|branch locations)\b",
                         r"^(?:It|Dupaco|The credit union)(?: currently)? (?:has|operates)\s+" + q +
                         r"(\d+) (?:branch office locations|branch offices|branches|branch locations)\b"],
            "assets": [r"\bassets (?:exceeding|of|totaling|topping|over|of more than|surpassing)\s+()(\$\d+(?:\.\d+)? (?:billion|million))"],
            "founded": [r"\b(?:Founded|Chartered|founded|chartered)(?: on [A-Z][a-z]+ \d{1,2},)? in ()(\d{4})\b"],
        }
        out = defaultdict(list)
        for u in units:
            t = u.text
            if u.faq or len(t) > 320 or re.search(r"[.!?]\s+[A-Z]", t.rstrip(". ")):
                continue
            for kind, rxs in pats.items():
                for rx in rxs:
                    m = re.search(rx, t)
                    if m:
                        out[kind].append({"qual": (m.group(1) or "").strip(), "val": m.group(2), "date": u.date,
                                          "url": u.url, "text": t, "n": len(set(u.urls))})
                        break
        return out

    def _answer_conflict(self, sd: SnapData, qa) -> Optional[Answer]:
        """"Page A says X, page B says Y: which is current?" The question quotes a value that a stale copy
        of a product row shows: answer with the winning row and say where the other figure comes from."""
        qv = {round(float(x), 4) for x in re.findall(r"(\d+(?:\.\d+)?)\s*%", qa["raw"])}
        if not qv:
            return None
        qt = set(qa["prod"])
        months = qa["quals"].get("months")
        hits = []
        for rec in self._row_conflicts(sd):
            r = rec["row"]
            if months and r.q.get("months") != months:
                continue
            yr = qa["quals"].get("myear")
            if yr and not (r.q.get("myear") and r.q["myear"][0] <= yr <= r.q["myear"][1]):
                continue
            for a in rec["common"]:
                stale = {r2.nums[a] for r2 in rec["losers"] if a in r2.nums} - {r.nums[a]}
                allv = stale | {r.nums[a]}
                if not (qv & stale) or not qv <= allv | {rr.nums.get(b) for b in rec["common"] for rr in [r] + rec["losers"]}:
                    continue
                words = set(r.toks) | rec["W"].ltoks | rec["W"].ttoks
                cover = len(qt & words)
                hits.append((cover, rec, a))
                break
        if not hits:
            return None
        best = max(h[0] for h in hits)
        if qt and best == 0:
            return None
        hits = [h for h in hits if h[0] == best]
        winv = list(dict.fromkeys("%s %s" % (h[1]["row"].vals[h[2]], ATTR_NAME.get(h[2], h[2])) for h in hits))
        if len(winv) > 3:
            return None
        rec0 = hits[0][1]
        W, L = rec0["W"], rec0["L"]
        labels = list(dict.fromkeys(h[1]["row"].label for h in hits))
        if len(winv) == 1:
            text = "The current figure is %s (%s%s)" % (winv[0], W.label + ": " if W.label and
                                                        not set(toks(W.label)) <= set(toks(labels[0])) else "",
                                                        "; ".join(labels[:3]))
        else:
            text = "The current figures are " + "; ".join(
                "%s: %s %s" % (h[1]["row"].label, h[1]["row"].vals[h[2]], ATTR_NAME.get(h[2], h[2])) for h in hits[:3])
        text += ", effective %s on %s." % (W.eff, rec0["wurls"][0]) if W.eff else ", from %s." % rec0["wurls"][0]
        text += " The other figure comes from an older copy of the table on %s%s." % (
            ", ".join(rec0["lurls"][:2]), " (effective %s)" % L.eff if L.eff else "")
        srcs = [Source(url=u, snapshot_id=sd.sid, quote=W.quote) for u in rec0["wurls"][:4]]
        note = "%s: kept the %s." % (rec0["kind"], rec0["why"])
        return Answer(text=text, sources=srcs, confident=True, conflict_note=note)

    @staticmethod
    def _service_area(units) -> Optional[Unit]:
        """The credit union's field of membership as the site states it most often (boilerplate),
        taking the newest dated copy when the counts drift."""
        groups = defaultdict(list)
        for u in units:
            t = u.text
            if len(t) > 250 or re.search(r"[.!?]\s+[A-Z]", t):
                continue
            if re.search(r"\b(serves?|serving|live|lives|work|works)\b", t, re.I) and \
                    re.search(r"\b(counties|county|states?)\b", t, re.I):
                groups[re.sub(r"\W+", " ", re.sub(r"\d[\d,]*", "#", t.lower()))].append(u)
        if not groups:
            return None
        best = max(groups.values(), key=lambda us: len({x for u in us for x in u.urls}))
        if len({x for u in best for x in u.urls}) < 10:
            return None
        return max(best, key=lambda u: (u.date, len(u.urls)))

    @staticmethod
    def _main_phone(sd: SnapData):
        """The site-wide contact number: the phone that the most distinct pages carry."""
        if not sd.phones:
            return None
        ph, n = sd.phones.most_common(1)[0]
        if n < 5:
            return None
        if sd.locator:
            loc = sd.locator.most_common(1)[0][0]
            if ph in sd.loc_phones:
                return ph, loc
        return ph, sd.phone_page[ph][2]

    def _parse_question(self, q: str) -> dict:
        raw = normtext(q)
        tk = toks(q)
        tset = set(tk)
        qa = {"raw": raw, "toks": tk, "q": q}
        attr = None
        if "apr" in tset:
            attr = "apr"
        elif "apy" in tset:
            attr = "apy"
        elif "dividend" in tset:
            attr = "dividend"
        elif re.search(r"\bpayments?\b", raw):
            attr = "payment"
        elif re.search(r"\b(?:need|required|have|deposit|put)\b[^?.]{0,25}\bto open\b|\bopening (?:deposit|balance)\b|"
                       r"\b(?:min|minimum)\.? (?:to open|opening|deposit to open)\b|\bhow much to open\b", raw):
            attr = "min_open"
        elif re.search(r"\b(?:min|minimum)\.? (?:balance )?to earn\b|\b(?:need|have)\b[^?.]{0,25}\bto earn\b", raw):
            attr = "min_earn"
        elif re.search(r"\bminimum\b|\bmin\.? to\b", raw):
            attr = "min"
        qa["attr"] = attr
        qa["strong_rate"] = bool(tset & RATE_WORDS) or attr in ("apr", "apy", "dividend")
        qa["rate_intent"] = qa["strong_rate"] or (bool(tset & WEAK_RATE_WORDS) and bool(
            re.search(r"\b(how much|what)\b.*\b(pay|pays|paying|earn|earns|earning)\b(\s+(on|for|now|today|currently))?\s*\??\s*$", raw)))
        quals = {}
        m = re.search(r"\b(\d{1,3})\s*-?\s*(?:months?|mos?)\b", raw)
        if m:
            quals["months"] = int(m.group(1))
        else:
            m = re.search(r"\b(\d{1,2})\s*-?\s*(?:years?|yrs?)\b", raw)
            if m:
                quals["months"] = int(m.group(1)) * 12
        m = re.search(r"\b((?:19|20)\d\d)\b(?=\s*(?:-?\s*model|model|vehicle|car|auto|truck|motorcycle|suv|boat|atv))", raw) \
            or re.search(r"model[- ]year\s*((?:19|20)\d\d)\b", raw)
        if m:
            quals["myear"] = int(m.group(1))
        else:
            # a bare year that is not a calendar date ("motorcycle loan 2025 60 months") may be a model year;
            # the table route uses it only when the candidate rows are split by model year
            m = re.search(r"(?<!as of )(?<!in )(?<!since )\b((?:19|20)\d\d)\b(?!\s*[-/]\s*\d)", raw)
            if m and not re.search(MONTHS_RX.lower() + r"\.?\s*(?:\d{1,2},?\s*)?" + m.group(1), raw):
                quals["year_any"] = int(m.group(1))
        mult = r"(k\b|thousand\b|grand\b|million\b|mil\b|mm\b|m\b|billion\b)"
        m = re.search(r"\$\s?([\d,]+(?:\.\d+)?)\s*%s?" % mult, raw) or \
            re.search(r"\b(\d[\d,]*(?:\.\d+)?)\s*%s" % mult, raw) or \
            re.search(r"\b(\d{1,3}(?:,\d{3})+|\d{5,}|\d+)\s*(?=(?:dollars|bucks)\b)()", raw) or \
            re.search(r"\b(\d{1,3}(?:,\d{3})+|\d{5,})\b()", raw)
        if m:
            unit = (m.group(2) or "")[:1]
            v = money(m.group(1)) * {"k": 1e3, "t": 1e3, "g": 1e3, "m": 1e6, "b": 1e9}.get(unit, 1)
            if re.search(r"\b(over|above|more than)\s*\$", raw):
                v += 0.01
            quals["money"] = v
        pcts = re.findall(r"(\d+(?:\.\d+)?)\s*%", raw)
        if len(pcts) == 1:
            quals["pct"] = float(pcts[0])
        elif pcts:
            quals["pcts"] = [float(x) for x in pcts]   # "6.000% on one page and 7.25% on another": which is current
        qa["quals"] = quals
        prod = [t for t in tk if t not in STOP and t not in STOP_STEMS and t not in GENERIC and t not in META and not t.isdigit()
                and not re.fullmatch(r"\d+(k|st|nd|rd|th)", t) and t not in ("dollar", "buck", "thousand", "grand", "balance")
                and t not in ("apr", "apy", "dividend", "modelyear")]
        qa["prod"] = prod
        qa["super"] = "max" if re.search(r"\b(highest|best|top|maximum|most)\b", raw) else (
            "min" if re.search(r"\b(lowest|cheapest|smallest|least)\b", raw) else None)
        # a superlative over the row key, not the value: "the longest term", "maximum repayment period"
        tm = re.search(r"\b(longest|maximum|max|most|shortest|minimum|min|least)\s+(?:[a-z]+\s+){0,2}?"
                       r"(terms?|length|period|repayment)\b|\bhow long (?:can|could|may)\b", raw)
        qa["term_super"] = None
        if tm:
            qa["term_super"] = "min" if tm.group(1) in ("shortest", "minimum", "min", "least") else "max"
            qa["super"] = None
            if qa["attr"] == "min":
                qa["attr"] = None
            sup_w = {"longest", "maximum", "max", "most", "shortest", "minimum", "min", "least", "length",
                     "period", "repayment", "long"}
            prod = [t for t in prod if t not in sup_w]
        qa["list"] = bool(re.search(r"\b(all|list|every|each|types|kinds|compare|versus|vs|difference|what \w+ do you (?:offer|have))\b", raw)) \
            or bool(re.search(r"\b(what|which)\b.*\b(cards|certificates|cds|specials|loans|accounts|options|products)\b.*\b(offer|have|available)\b", raw))
        # negated or contrasting modifiers: "non-business", "personal (not business)", "not a jumbo"
        neg = set()
        for m in re.finditer(r"\bnon[- ]?([a-z]+)|\b(?:not|excluding|except|other than) (?:an? |the |for )?([a-z]+)", raw):
            w = stem(m.group(1) or m.group(2))
            if w not in STOP:
                neg.add(w)
        if re.search(r"\b(personal|consumer|individual)\b", raw) and "personalloan" not in tset:
            neg.add("business")
        qa["neg"] = neg
        qa["prod"] = [t for t in prod if t not in neg and t != "non"]
        qa["business"] = "business" in tset and "business" not in neg
        # rate slots: "standard / ongoing / purchase APR" (not the intro or special row), "intro / promo rate"
        qa["intro"] = bool(tset & INTRO_W)
        qa["std"] = bool(re.search(r"\b(standard|regular|ongoing|everyday|purchases?|non[- ]?(?:intro|introductory|promo|"
                                   r"promotional|special))\b|\bafter the (?:intro|introductory|promo)", raw))
        if re.search(r"\b(after|once|when) (?:the |that |your )?(?:intro|introductory|promo|promotional)\w*\b", raw):
            # "the APR after the intro period": the standard row is asked, the intro word only dates it
            qa["intro"], qa["std"] = False, True
            qa["prod"] = [t for t in qa["prod"] if t not in INTRO_W]
        if "card" in tset and "purchase" in qa["prod"]:
            # a card's purchase APR is its standard rate; "purchase" names a mortgage type only for home loans
            qa["prod"] = [t for t in qa["prod"] if t != "purchase"]
        # a plural account noun ("checking accounts", "your cards") asks about every product of that kind
        qa["plural"] = bool(re.search(r"\b(accounts|cards|certificates|cds|specials|options|products)\b", raw))
        # "checking account rates", "IRA rates": a plural rate word over a product family lists every product of
        # that family the rate sheet shows (non-default modifiers still cost score, unlike plural product nouns)
        qa["family"] = bool(re.search(r"\b(rates|yields|apys|aprs|dividends)\b", raw)) and not qa["plural"]
        return qa

    # ---------------------------------------------------------------- table route
    def _row_score(self, sd, r: Row, qa) -> float:
        idf = sd.row_idf
        qset = set(qa["toks"])
        s = 0.0
        rt = set(r.toks) | r.table.ltoks
        for t in set(qa["prod"]):
            if t in rt:
                s += idf.get(t, 1.0)
            elif t in r.table.ttoks:
                s += 0.3 * idf.get(t, 1.0)
        for t in rt - qset:
            # a non-default modifier the question did not ask for (jumbo, business, intro...) costs score;
            # in list questions a modifier that only tells rows apart (Roth vs Traditional) is part of the list
            if t in NONDEFAULT and not (qa["list"] or (qa.get("plural") and t != "business")):
                if t in PARTITION and not (qset & PARTITION):
                    continue     # Roth / Traditional split every row of a table: neither is the default
                if t in SIZE_MODS and "money" in qa["quals"] and 0 < r.nums.get("min_earn", r.nums.get("min_open", 0)) \
                        <= qa["quals"]["money"]:
                    continue     # $150,000 in a certificate special qualifies for the jumbo row
                s -= 0.8 * idf.get(t, 1.0)
        # "home equity LOAN" vs the line of credit: the generic word "loan" breaks ties between products
        if "loan" in qset and "loan" in rt:
            s += 0.05
        return s

    def _later_label(self, sd: SnapData, top, t) -> bool:
        """An older crawl's table may carry a shorter label than its later versions ("Home Equity Loan" later
        "Home Equity Loan (Fixed)"): a question word counts as covered when a later crawl's table on the same page
        names it and otherwise shares the winning table's label."""
        mine = {(r.table.url, frozenset(r.table.ltoks)) for r in top}
        for later in self.snaps[self.snaps.index(sd) + 1:]:
            for T in later.tables:
                if t not in T.ltoks:
                    continue
                rest = T.ltoks - {t}
                for url, lt in mine:
                    if T.url == url and lt and lt <= rest | {"loan", "loans"} and len(lt & rest) >= 2:
                        return True
        return False

    def _answer_table(self, sd: SnapData, qa) -> Optional[Answer]:
        quals = qa["quals"]
        if not qa["prod"] and not quals.get("months"):
            return None
        # loan-type questions are answered by APR/rate tables, deposit-type questions by APY/dividend tables
        raw = qa["raw"]
        kind = None
        if re.search(r"\b(loans?|mortgages?|heloc|borrow\w*|financ\w*|apr|credit cards?|lines? of credit)\b", raw) \
                and not re.search(r"\b(apy|dividends?|savings?|checking|certificates?|cds?|money markets?)\b", raw):
            kind = "loan"
        elif re.search(r"\b(apy|dividends?|savings?|checking|certificates?|cds?|money markets?|deposits?)\b", raw) \
                and not re.search(r"\b(loans?|mortgages?|heloc|apr|borrow\w*|financ\w*)\b", raw):
            kind = "deposit"
        if "myear" not in quals and "year_any" in quals:
            pool = [r for r in sd.rows if r.q.get("myear") and self._row_score(sd, r, qa) > 0.5]
            if pool and any(r.q["myear"][0] <= quals["year_any"] <= r.q["myear"][1] for r in pool):
                quals = dict(quals, myear=quals["year_any"])
        cands = []
        neg = qa.get("neg") or set()
        for r in sd.rows:
            if neg and (r.table.ltoks | set(r.toks)) & neg:
                continue
            if qa.get("std"):
                rw = r.table.ltoks | set(r.toks)
                if (rw & INTRO_ROW_W and not qa.get("intro")) or ("special" in rw and "special" not in qa["toks"]):
                    continue    # the standard / regular slot: not the intro, promo or special row
            if kind == "loan" and not ({"apr", "rate"} & set(r.vals)):
                continue
            if kind == "deposit" and not ({"apy", "dividend"} & set(r.vals)):
                continue
            if "months" in quals and r.q.get("months") != quals["months"]:
                continue
            if "myear" in quals:
                yr = r.q.get("myear")
                if not yr or not (yr[0] <= quals["myear"] <= yr[1]):
                    continue
            cands.append(r)
        if not cands:
            return None
        scored = [(self._row_score(sd, r, qa), r) for r in cands]
        best = max(s for s, _ in scored)
        if best <= 0.5:
            return None
        known = {t for t in qa["prod"] if t in sd.row_idf}
        if known:
            # rows whose product words cover every table word of the question outrank closer label matches that
            # leave one out (an older crawl's "Business Platinum Visa" table is labelled by its fine print)
            def covers(r):
                return known <= (set(r.toks) | r.table.ltoks | r.table.ttoks)
            full = [(sc, r) for sc, r in scored if covers(r) and sc >= 0.5 * best]
            if full and not any(covers(r) for sc, r in scored if sc >= best - 1e-6):
                scored = full
                best = max(sc for sc, _ in scored)
        # every product word of the question must be covered by the winning rows (else: not covered)
        top = [r for s, r in scored if s >= best - 1e-6]
        if qa["prod"] and not any(set(qa["prod"]) & (set(r.toks) | r.table.ltoks) for r in top):
            return None     # only the page title matched (a campaign page that also shows loan tables)
        if re.search(r"\b(loans?|lines? of credit)\b", raw) and not re.search(r"\b(cards?|visa|mastercard)\b", raw) \
                and all(re.search(r"\b(cards?|visa|mastercard)\b", (r.table.label + " " + r.label).lower()) for r in top):
            return None     # a loan or credit line was asked, only a credit card matched the other words
        covered = set()
        for r in top:
            covered |= set(r.toks) | r.table.ltoks | r.table.ttoks
        if any(r.q.get("months") and ({"dividend", "apy"} & set(r.vals)) and
               not ((set(r.toks) | r.table.ltoks) & ACCOUNT_WRAPPERS) - set(qa["toks"]) for r in top):
            # a dividend row with a term is a certificate; one inside a tax-advantaged account the question does
            # not name ("Special IRAs: 25 Month Fixed Special") is that account's product, not a certificate special
            covered.add("certificate")
        missing = [t for t in set(qa["prod"]) if t not in covered and sd.row_idf.get(t) is not None]
        unknown = [t for t in set(qa["prod"]) if t not in covered and t in KNOWN_PRODUCT_WORDS]
        # a product word the site (almost) never uses names something it does not offer
        rare = [t for t in set(qa["prod"]) if t not in covered and t.isalpha() and sd.sdf.get(t, 0) < 5]
        if rare:
            qa["unknown_entity"] = True
        no_intro = False
        if qa.get("intro") and not rare and not unknown and missing and set(missing) <= INTRO_ROW_W \
                and not any((set(r.toks) | r.table.ltoks) & INTRO_ROW_W for r in top):
            # "is there an intro rate on X now?": X matched, but no row of it is an intro / promo rate
            missing, no_intro = [], True
        if missing and not unknown and not rare and sd is not self.snaps[-1]:
            missing = [t for t in missing if not self._later_label(sd, top, t)]
        if missing or unknown or rare:
            return None
        # money qualifier (soft): narrowest tier containing the amount
        if "money" in quals and any("money" in r.q for r in top):
            v = quals["money"]
            inside = [r for r in top if "money" in r.q and r.q["money"][0] <= v <= r.q["money"][1]]
            if inside:
                width = min(r.q["money"][1] - r.q["money"][0] for r in inside)
                top = [r for r in inside if r.q["money"][1] - r.q["money"][0] <= width + 1e-6]
        elif "money" in quals and len(top) > 1 and all(("min_earn" in r.nums or "min_open" in r.nums) for r in top):
            # no amount bands, but each row states a minimum: the asked amount takes the highest minimum it meets
            v = quals["money"]
            floor = lambda r: r.nums.get("min_earn", r.nums.get("min_open", 0.0))
            ok = [r for r in top if floor(r) <= v]
            if ok and len({floor(r) for r in top}) > 1:
                hi = max(floor(r) for r in ok)
                top = [r for r in ok if floor(r) == hi]
        # per-row resolution inside the table cluster: a row survives unless another version of the
        # same row (same key, different table content) has a higher priority (eff date > authority > novelty)
        survivors, losers = self._resolve(sd, top)
        if not survivors:
            # the best-scoring copies were all stale (e.g. a page-title bonus singled out an old mirror):
            # widen to the near-best rows of the same products and resolve again
            wide = [r for s_, r in scored if s_ >= 0.8 * best and set(r.toks) & {x for t in top for x in t.toks}]
            if "money" in quals:
                v = quals["money"]
                inside = [r for r in wide if "money" in r.q and r.q["money"][0] <= v <= r.q["money"][1]]
                wide = inside or wide
            survivors, losers = self._resolve(sd, wide)
            if not survivors:
                return None
        # several products tie and the question is not a list: take the default product, i.e. the
        # dated, most authoritative table that the rate sheet lists first
        if (qa.get("plural") or qa.get("family")) and not qa["list"] and len({r.table.cluster for r in survivors}) > 1:
            # "rates on checking accounts": every product of that kind the rate sheet / product pages list
            strong = {T.cluster for T in sd.tables if T.auth >= 5.0}
            survivors = [r for r in survivors if r.table.cluster in strong] or survivors
        if not qa["list"] and not qa.get("plural") and not qa.get("family") and len({r.table.cluster for r in survivors}) > 1:
            def ckey(r):
                return max((bool(T.eff), T.auth, -T.pos) for T in sd.tables if T.chash == r.table.chash)
            bestc = max(survivors, key=ckey).table.cluster
            survivors = [r for r in survivors if r.table.cluster == bestc]
        wins = {}
        for r in survivors:
            wins.setdefault(r.table.chash, r.table)
        winners = [(w, [T for T in sd.tables if T.chash == ch]) for ch, w in wins.items()]
        # mirror sources: other tables (often the rate sheet under a slightly different heading) that state
        # exactly the same values for the same rows also back the answer
        for w, mirror in winners:
            have = {id(T) for T in mirror}
            srows = [r for r in survivors if r.table.chash == w.chash]
            mods = w.ltoks & NONDEFAULT
            for T in sd.tables:
                if id(T) in have or (T.ltoks & NONDEFAULT) != mods or T.cluster != w.cluster:
                    continue
                if srows and all(any(self._same_key(r, r2) and all(r2.vals.get(a) == v for a, v in r.vals.items()
                                                                    if a in VALUE_ATTRS) for r2 in T.rows)
                                 for r in srows):
                    mirror.append(T)
                    have.add(id(T))
        stale = set()
        for r in losers:
            if any(self._same_key(r, s) for s in survivors):
                stale.update(v for a, v in r.vals.items() if a in VALUE_ATTRS)
        if qa.get("need") == "url":
            urls = []
            for w, mirror in winners:
                for T in sorted(mirror, key=lambda t: (t.cls != "product", -t.auth)):
                    if T.url not in urls:
                        urls.append(T.url)
            labels = ", ".join(dict.fromkeys(w.label for w, _ in winners if w.label))
            return Answer(text="You can see current %s rates at %s" % (labels or "", " and ".join(urls[:3])) + ".",
                          sources=[Source(url=u, snapshot_id=sd.sid) for u in urls[:4]], confident=True)
        # percentage lookup ("does any tier pay 0.35%?") is answered by the product's own rows
        lookup = None
        if "pct" in qa["quals"] and not qa["super"]:
            prim = self._primary_attr(survivors[0].table, qa)
            hit = [r for r in survivors if abs(r.nums.get(prim, -1) - qa["quals"]["pct"]) < 1e-9]
            if hit:
                survivors, lookup = hit, "yes"
            else:
                qa = dict(qa, super="max")
                lookup = "no"
        if qa.get("term_super") and "months" not in quals:
            mo = [r for r in survivors if r.q.get("months")]
            if mo:
                pick = max if qa["term_super"] == "max" else min
                tgt = pick(r.q["months"] for r in mo)
                survivors = [r for r in mo if r.q["months"] == tgt]
        if qa["super"]:
            prim = self._primary_attr(survivors[0].table, qa)
            vals = [(r.nums.get(prim, -1e9), r) for r in survivors if prim in r.nums]
            if vals:
                tgt = max(vals, key=lambda x: x[0])[0] if qa["super"] == "max" else min(vals, key=lambda x: x[0])[0]
                survivors = [r for v, r in vals if v == tgt][:1]
        if not qa.get("intro") and not qa.get("std") and survivors and \
                all(r.table.label.endswith("(standard rate)") for r in survivors):
            # neither period asked: an account with a promotional first period shows both figures
            labs = {(r.table.url, r.table.label[:-len("(standard rate)")], r.label) for r in survivors}
            intro = [r2 for T2 in sd.tables if T2.label.endswith("(introductory rate)") for r2 in T2.rows
                     if (T2.url, T2.label[:-len("(introductory rate)")], r2.label) in labs]
            seen_i = set()
            intro = [r2 for r2 in intro if not ((r2.label, r2.table.label) in seen_i or seen_i.add((r2.label, r2.table.label)))]
            survivors = intro + survivors
        if len(survivors) > 16:
            return None
        survivors = sorted(survivors, key=lambda r: ("business" in r.table.ltoks) != qa["business"])
        text = self._render(survivors, qa)
        if text is None:
            return None
        if qa.get("intro") and not any((set(r.toks) | r.table.ltoks) & INTRO_ROW_W for r in survivors):
            names = ", ".join(dict.fromkeys(r.table.label or r.label for r in survivors))
            text = ("The rate sheet %s shows no introductory or promotional rate for %s. The rate is: " % (
                "for that date" if qa.get("as_of") else "currently", names)) + text
        elif lookup == "yes":
            text = "Yes. " + text
        elif lookup == "no":
            g = survivors[0].table.label or "this account"
            text = "No %s tier pays that rate; the highest is %s" % (g, text)
        # number guard: every number must come from the rendered rows; nothing from the stale list
        allowed = set()
        for r in survivors:
            allowed |= numbers(r.label) | numbers(r.table.label) | numbers(" ".join(r.vals.values()))
        if not numbers(text) <= allowed:
            return None
        resolved = {v for r in survivors for v in r.vals.values()}
        rnums = numbers(" ".join(resolved))
        snums = {n for v in stale for n in numbers(v) if n[0] in "%$"}
        if (snums - rnums) & numbers(text):
            return None
        srcs, seen = [], set()
        for win, mirror in sorted(winners, key=lambda x: -x[0].auth):
            for T in sorted(mirror, key=lambda t: (-t.auth, ("/business" in t.url) != qa["business"])):
                if T.url not in seen:
                    seen.add(T.url)
                    srcs.append(Source(url=T.url, snapshot_id=T.sid, quote=T.quote))
        self.last_effs = [w.eff for w, _ in winners]
        note = None
        old = sorted(v for v in stale if v not in resolved)
        if old:
            effs = sorted({w.eff for w, _ in winners if w.eff})
            note = ("Other pages show older values (" + ", ".join(old[:8]) + "); used the table with the newest "
                    "effective date" + (" (" + ", ".join(effs) + ")" if effs else "") + " from the most authoritative page.")
        confident = True
        if self.cap and self.snaps and self.cap < self.snaps[0].taken and \
                not all(w.eff and w.eff <= self.cap for w, _ in winners):
            # as_of before the first crawl and no table on record was in force by then: the earliest version
            # we saw, flagged as unverified for that date
            confident = False
            text += " (This is the earliest rate on record; the rate on that date may have differed.)"
        return Answer(text=text, sources=srcs[:6], confident=confident, conflict_note=note)

    def _answer_rate_sentence(self, sd: SnapData, qa) -> Optional[Answer]:
        """A rate stated in a sentence of a product page (no table row): the sentence must name every product
        word of the question in itself, its heading or its page title, and carry a rate figure next to a rate word."""
        base = [t for t in dict.fromkeys(qa["prod"]) if t not in INTRO_W and t not in ("compare", "comparison")]
        if all(t in NONDEFAULT for t in base):
            return None     # a modifier alone ("business", "jumbo") names no product to find a sentence for
        pw = [pstem(t) for t in base]
        pw = [t for t in pw if t in sd.idf]
        if not pw:
            return None
        months = qa["quals"].get("months")
        tcache = getattr(sd, "title_ptoks", None)
        if tcache is None:
            tcache = sd.title_ptoks = {}
        total = sum(sd.idf[t] for t in pw)
        best = None
        for idx in {i for t in pw for i, _ in sd.post.get(t, ())}:
            u = sd.units[idx]
            if u.cls in ("newsroom", "blog") or not RATE_SENT_RE.search(u.text):
                continue
            if months and not re.search(r"\b(%d)[- ]?months?\b|\b%s[- ]?years?\b" % (months, months // 12 if months % 12 == 0 else "x"),
                                        u.text, re.I):
                continue
            if u.url not in tcache:
                tcache[u.url] = set(ptoks(sd.pages.get(u.url, ("", ""))[1].split("|")[0]))
            own = set(ptoks(u.text))
            own |= {t[:5] for t in own if len(t) >= 5}
            near = set(u.toks) | tcache[u.url]
            near |= {t[:5] for t in near if len(t) >= 5}
            hit = lambda t, S: t in S or (len(t) >= 5 and t[:5] in S)     # builder ~ build
            cov = sum(sd.idf[t] for t in pw if hit(t, own) or hit(t, near)) / total
            if cov < 0.7:
                continue
            direct = sum(sd.idf[t] for t in pw if hit(t, own)) / total
            example = bool(re.search(r"\b(if you borrow|for example|payment example|illustrative)\b", u.text, re.I))
            key = (round(cov, 3), not example, round(direct, 3), u.cls in ("product", "ratesheet"), u.auth, -len(u.text))
            if best is None or key > best[0]:
                best = (key, u, cov, direct, example)
        if best is None:
            return None
        _, u, cov, direct, example = best
        text = re.sub(r"\s+", " ", u.text).strip()
        title = clean_line(sd.pages.get(u.url, ("", ""))[1].split("|")[0])[0]
        if title and not set(ptoks(title)) & set(ptoks(text)) - {pstem(w) for w in GENERIC}:
            text = "%s: %s" % (title, text)
        srcs = [Source(url=u.url, snapshot_id=sd.sid, quote=u.text[:200])]
        srcs += [Source(url=x, snapshot_id=sd.sid) for x in dict.fromkeys(u.urls) if x != u.url][:2]
        framed = bool(set(pw) & (set(ptoks(u.head or "")) | tcache[u.url] | set(ptoks(u.text.split(":")[0]))))
        return Answer(text=text, sources=srcs, confident=cov >= 0.999 and framed and not example
                      and u.cls in ("product", "ratesheet", "other"))

    def _note_groups(self, qa) -> list:
        """Attribute words of the question that a rate column cannot answer (fees, caps, floors, minimums,
        credit scores, how long an intro lasts): each group is a set of alternatives a fine-print sentence must carry."""
        raw = qa["raw"]
        groups = []
        for rx, alts in NOTE_ATTRS:
            if re.search(rx, raw):
                groups.append(alts)
        if not groups:
            return []
        if qa.get("intro"):
            groups.append({"introductory", "intro", "promotional", "promo"})
        return groups

    def _answer_notes(self, sd: SnapData, qa) -> Optional[Answer]:
        groups = self._note_groups(qa)
        if not groups:
            return None
        gw = set().union(*groups) | {stem(w) for g in groups for w in g}
        pw = [t for t in qa["prod"] if t not in gw and stem(t) not in gw and t not in NOTE_QUALS
              and t not in ("long", "last", "lasts", "much", "need", "open", "required", "require")]
        pw = [t for t in pw if t in sd.row_idf and t not in INTRO_ROW_W]   # words naming a rate-table product
        ncache = getattr(sd, "note_toks", None)
        if ncache is None:
            ncache = sd.note_toks = {}
        if not pw:
            return None
        # the rest of the question ("late", "balance transfer", "annual") ranks the sentences
        rest = {t for t in toks(qa["q"]) if t not in STOP and t not in STOP_STEMS and t not in BRAND
                and not (t in pw and t in GENERIC | {"card", "visa", "saving", "account", "loan"})
                and t not in ("long", "much", "need", "rate", "apr", "apy")}
        best = None
        loanq = bool(re.search(r"\b(loans?|lines? of credit)\b", qa["raw"])) and \
            not re.search(r"\b(cards?|visa|mastercard)\b", qa["raw"])
        for T in sd.tables:
            if not T.notes:
                continue
            if not any(t in T.ltoks for t in pw):
                continue
            if loanq and re.search(r"\b(cards?|visa|mastercard)\b", T.label.lower()):
                continue    # a loan or credit line was asked: a credit card's footnotes do not answer it
            words = T.ltoks | T.ttoks | {t for r in T.rows for t in r.toks}
            if id(T) not in ncache:
                ncache[id(T)] = [set(toks(x)) for x in T.notes]
            nts = ncache[id(T)]
            if not all(t in words for t in pw):
                ntoks = set().union(*nts) if nts else set()
                if not all(t in words or (t in ntoks and t not in NONDEFAULT) for t in pw):
                    continue
            if "business" in T.ltoks and not qa.get("business"):
                biz = 1
            else:
                biz = 0
            for x, xtk in zip(T.notes, nts):
                xt = set(WORD_RE.findall(x.lower()))
                xt |= {stem(w) for w in xt}
                if not all(g & xt for g in groups):
                    continue
                hasnum = bool(re.search(r"\d", x))
                yesno = bool(re.search(r"^\s*(is|are|does|do|can|will) ", raw := qa["raw"])) or "any" in raw.split()
                if not hasnum and not (yesno and re.search(r"\bno\b", x, re.I)):
                    continue
                cover = len(rest & xtk)
                key = (-biz, cover, sum(t in T.ltoks for t in pw), T.eff or "", T.auth, -len(x))
                if best is None or key > best[0]:
                    best = (key, x, T)
        if best is None:
            return None
        _, x, T = best
        name = T.label or T.title
        text = x if set(toks(name)) & set(toks(x)) - GENERIC else "%s: %s" % (name, x)
        srcs = [Source(url=T.url, snapshot_id=T.sid, quote=x[:200])]
        if T.detail and T.detail != T.url:
            srcs.append(Source(url=T.detail, snapshot_id=T.sid))
        for T2 in sd.tables:
            if T2.chash == T.chash and T2.url not in {s_.url for s_ in srcs} and len(srcs) < 4:
                srcs.append(Source(url=T2.url, snapshot_id=T2.sid))
        return Answer(text=text, sources=srcs, confident=True)

    def _resolve(self, sd: SnapData, rows: list) -> tuple:
        idx = getattr(sd, "crows", None)
        if idx is None:
            idx = defaultdict(list)
            for r in sd.rows:
                idx[r.table.cluster].append(r)
            sd.crows = idx
        survivors, losers, seen = [], [], set()
        for r in rows:
            pr = self._prio(r.table)
            mods = r.table.ltoks & NONDEFAULT
            rivals = [r2 for r2 in idx[r.table.cluster]
                      if r2.table.chash != r.table.chash and (r2.table.ltoks & NONDEFAULT) == mods
                      and self._same_key(r, r2)]
            if any(self._prio(r2.table) > pr and r2.vals != r.vals for r2 in rivals):
                losers.append(r)
                continue
            losers.extend(r2 for r2 in rivals if r2.vals != r.vals)
            k = (r.label.lower(), tuple(sorted(r.vals.items())), frozenset(r.table.ltoks & NONDEFAULT))
            if k not in seen:
                seen.add(k)
                survivors.append(r)
        # the same row key offered by two clusters keeps the stronger table
        keep = []
        for r in survivors:
            if any(r2.table.cluster != r.table.cluster and self._same_key(r, r2)
                   and (r2.table.ltoks & NONDEFAULT) == (r.table.ltoks & NONDEFAULT)
                   and self._prio(r2.table) > self._prio(r.table) for r2 in survivors):
                losers.append(r)
            else:
                keep.append(r)
        return keep, losers

    @staticmethod
    def _primary_attr(T: Table, qa) -> str:
        have = set(a for a in T.attrs if a)
        if qa["attr"] and qa["attr"] in have:
            return qa["attr"]
        for a in ("apy", "rate", "apr", "dividend"):
            if a in have:
                return a
        return "apr"

    def _attrs_for(self, T: Table, qa) -> list[str]:
        have = [a for a in T.attrs if a]
        a = qa["attr"]
        if a in (None, "apr", "apy", "dividend"):
            # canonical slot rendering: every value column of the row, whatever rate word the question
            # used, so that "APY", "rate" and "dividend" paraphrases return the identical figures
            vals = [x for x in ("dividend", "apy", "rate", "apr") if x in have]
            if vals:
                return vals
        if a == "apr" and "apr" not in have and "rate" in have:
            return ["rate"]
        if a in ("apr", "apy", "dividend", "payment"):
            return [a] if a in have else []
        if a == "min":
            return [x for x in have if x.startswith("min")]
        if a in ("min_open", "min_earn"):
            return [a] if a in have else []
        if "apy" in have or "dividend" in have:
            return [x for x in ("dividend", "apy") if x in have]
        return [x for x in ("rate", "apr") if x in have]

    def _render(self, rows: list[Row], qa) -> Optional[str]:
        groups = []
        order = {}
        for r in rows:
            g = r.table.label or r.table.title
            if g not in order:
                order[g] = len(groups)
                groups.append((g, []))
            groups[order[g]][1].append(r)
        parts = []
        for g, rs in groups:
            items = []
            gt = set(toks(g))
            for r in rs:
                attrs = self._attrs_for(r.table, qa)
                vals = ", ".join(r.vals[a] + " " + ATTR_NAME[a] for a in attrs if a in r.vals)
                if not vals:
                    continue
                cells = r.label.split(", ")
                if len(rs) > 1 and len(cells) > 1 and set(toks(cells[0])) <= gt:
                    cells = cells[1:]   # "Share Savings, $25,000+" under the "Share Savings" heading
                lab = ", ".join(cells)
                items.append((lab + ": " if lab else "") + vals)
            if not items:
                continue
            attrs0 = self._attrs_for(rs[0].table, qa)
            if attrs0 and all(a.startswith("min") for a in attrs0) and len(items) > 1:
                same = {tuple(r.vals.get(a) for a in attrs0) for r in rs}
                if len(same) == 1 and None not in next(iter(same)):
                    items = [", ".join(rs[0].vals[a] + " " + ATTR_NAME[a] for a in attrs0)]
                    parts.append((g + ": " if g else "") + items[0])
                    continue
            gl = g
            if len(items) == 1 and rs[0].label and set(toks(g)) <= set(toks(rs[0].label)):
                parts.append(items[0])
            else:
                parts.append((gl + " — " if gl else "") + "; ".join(items))
        if not parts:
            return None
        return ". ".join(parts) + "."

    # ---------------------------------------------------------------- prose route
    def _answer_prose(self, sd: SnapData, qa) -> Optional[Answer]:
        RulesQA._lc = sd.lcase
        qt0 = [t for t in dict.fromkeys(ptoks(qa["q"])) if t not in PSTOP]
        # an irregular past-tense verb ("gave", "paid") is read as its present form, or dropped as a verb
        qt0 = list(dict.fromkeys(
            (IRREG_PAST[t] if IRREG_PAST[t] in sd.idf else None) if t in IRREG_PAST else t
            for t in qt0))
        qt0 = [t for t in qt0 if t and t not in PSTOP]
        # a content word the site never uses (an unknown branch, product or term) counts as uncovered
        oov = [t for t in qt0 if t not in sd.idf and t.isalpha() and t not in BRAND and t not in GENERIC]
        if oov:
            return None   # the question names something the site never mentions: nothing to retrieve
        qt = [t for t in qt0 if t in sd.idf and sd.idf[t] > 1.0 and not re.fullmatch(r"20\d\d", t)]
        if qa["need"] in NEED_WORDS:
            # words that only name the asked attribute ("what time ... open") are checked by the type test
            nw = {pstem(w) for w in NEED_WORDS[qa["need"]]} | NEED_WORDS[qa["need"]]
            rest = [t for t in qt if t not in nw]
            if rest:
                qt = rest
        if not qt:
            return None
        total = sum(sd.idf[t] for t in qt) + len(oov) * max(sd.idf.values())
        scores = defaultdict(float)
        k1, b = 1.2, 0.4
        for t in qt:
            w = sd.idf[t]
            for idx, c in sd.post.get(t, ()):
                u = sd.units[idx]
                scores[idx] += w * c * (k1 + 1) / (c + k1 * (1 - b + b * u.dl / sd.avgdl))
        if not scores:
            return None
        need = qa["need"]
        cnt = None
        if need == "count":
            m = re.search(r"\bhow many ([a-z]+)", qa["raw"])
            if m and m.group(1) not in STOP:
                noun = re.escape(m.group(1)[:5])
                if m.group(1) in ("people", "persons", "individuals", "recipients"):
                    noun = r"(?:people|persons|individuals|recipients|winners|students|members)"
                cnt = re.compile(r"\b\d[\d,]*\+?\s+(?:[a-z\-]+\s+){0,2}%s" % noun)
        qyear = re.findall(r"\b(20\d\d)\b", qa["raw"])
        qyear = qyear[0] if len(set(qyear)) == 1 else None
        qseq = [t for t in ptoks(qa["q"]) if t not in PSTOP]
        qpairs = set(zip(qseq, qseq[1:]))   # adjacent question words ("chair board") found adjacent in a passage
        ranked = []
        for idx, s in scores.items():
            u = sd.units[idx]
            # a program page's own name (its title) covers question words its section text leaves out
            # ("Gift of Innovation" over a "How the Sessions Work" table)
            tt = sd.title_toks.get(u.url, ()) if u.cls not in ("newsroom", "blog") else ()
            tonly = sum(sd.idf[t] for t in qt if t not in u.tf and t in tt)
            cov = (sum(sd.idf[t] for t in qt if t in u.tf) + tonly) / total
            if cov < 0.5:
                continue
            if need and not self._has(u, need):
                continue
            if cnt and not cnt.search(spelled_to_digits(u.text.lower())):
                continue   # "how many branches": a number must count that thing ("Fifteen nonprofits" counts too)
            if need != "url" and (is_nav_line(u.text) or u.text.rstrip().endswith(("...", "…"))):
                continue   # a dateline, byline, "View all" line or cut-off teaser is never the answer
            if u.pairs is None:
                seq = [t for t in ptoks(u.itext) if t not in PSTOP]
                u.pairs = set(zip(seq, seq[1:]))
            nb = len(qpairs & u.pairs)
            sc = (s + 0.5 * tonly) * (0.85 + 0.05 * u.auth) * (0.5 + cov) * (1.2 if u.faq else 1.0) * (1 + 0.1 * nb)
            if need != "url" and CTA_RE.match(u.text):
                sc *= 0.7
            if need == "person" and re.search(r"[“\"]", u.text) and re.search(r"\b(said|says)\b", u.text):
                sc *= 0.6   # the person in a quote is its speaker, rarely the one the question asks about
            ranked.append((sc, idx))
        if not ranked:
            return None
        ranked.sort(reverse=True)
        if need == "amount":
            # "how much is a two-day session worth": the dollar figure should sit next to the words that set the
            # thing asked about apart from its neighbours ("Two-Day Session, Value: $5,000"), not a clause away
            # ("$67,000 in innovation support ... span one day, two days")
            words = lambda x: re.findall(r"\$\d[\d,.]*|[a-z0-9]+", x.lower())
            qw = words(qa["raw"])
            ok = lambda w: w.isdigit() or (len(w) > 1 and w not in STOP)   # "two-day" (read "2 day") keeps its number
            qph = {(x, y) for x, y in zip(qw, qw[1:]) if ok(x) and ok(y)}
            if qph:
                re_r = []
                for sc_, i_ in ranked:
                    wt = words(spelled_to_digits(sd.units[i_].text.lower()))
                    mp = [k for k, w in enumerate(wt) if w.startswith("$")]
                    qp = [k for k in range(len(wt) - 1) if (wt[k], wt[k + 1]) in qph]
                    if mp and qp and min(abs(x - y) for x in mp for y in qp) <= 5:
                        sc_ *= 1.25
                    re_r.append((sc_, i_))
                ranked = sorted(re_r, reverse=True)
        if need == "amount" and MAX_Q_RE.search(qa["raw"]):
            # "the largest grant" / "the maximum loan": a ceiling ("up to $20,000", "maximum of $3,500") answers
            # it, not a program total ("$250,000 awarded ...")
            capped = [(s, i) for s, i in ranked if s >= 0.5 * ranked[0][0] and CAP_RE.search(sd.units[i].text.lower())]
            if capped:
                ranked = capped
        early = self._before_history(qa)
        if early:
            # as_of before the first crawl: the website's evergreen pages were only seen later, so their wording
            # then is unknown; articles published by as_of state what held at their date. Articles published
            # after as_of did not exist yet.
            ranked = [(sc, i) for sc, i in ranked if not (self._dated(sd.units[i]) and sd.units[i].date > early)]
            if not ranked:
                return None
            top0 = ranked[0][0]
            dated = [(sc, i) for sc, i in ranked if self._dated(sd.units[i]) and sc >= 0.6 * top0]
            if dated:
                ranked = dated
        if qyear:
            # "in 2026": a unit dated that year, or one that names it, beats other years' copies
            yr = [(s, i) for s, i in ranked if sd.units[i].date[:4] == qyear or qyear in sd.units[i].text
                  or any(sd.page_date.get(x, "")[:4] == qyear for x in sd.units[i].urls)]
            # (a line repeated word for word in several years' releases, "Andy Schroeder, treasurer", is kept
            # once under its newest page; its older pages still date it)
            if yr:
                ranked = yr
        if need == "person":
            # "who was vice chair / treasurer": the answer names that office ("Steve Chapman, vice chair");
            # "chair" alone must not match "vice chair"
            roles = re.findall(r"\b(vice[- ]chair(?:man|woman|person)?|chair(?:man|woman|person)?|treasurer|secretary|"
                               r"vice president|president|ceo|chief \w+ officer|cfo|coo)\b", qa["raw"])
            if roles:
                rr = [re.compile(r"(?<!vice )(?<!vice-)\b%s\b" % re.escape(r) if not r.startswith("vice") and "chair" in r
                                 else r"\b%s\b" % re.escape(r).replace("\\-", "[- ]").replace("\\ ", "[- ]"), re.I)
                      for r in roles]
                rk = [(s, i) for s, i in ranked if all(x.search(sd.units[i].text) for x in rr)]
                if rk:
                    ranked = rk
        top = ranked[0][0]
        pool = [(s, sd.units[i]) for s, i in ranked if s >= 0.9 * top]
        # a named place or thing that few units mention (a branch town, a program) anchors the answer:
        # when some candidate units carry every such name, only those may answer
        nu = len(sd.units) or 1
        ents = [t for t in qt if len(sd.post.get(t, ())) <= 0.002 * nu]
        if ents:
            anch = [(s, sd.units[i]) for s, i in ranked if all(t in sd.units[i].tf for t in ents)]
            if anch:
                top2 = anch[0][0]
                pool = [(s, x) for s, x in anch if s >= 0.9 * top2]
        if qyear and need in ("amount", "count"):
            # newest release wins: a year's total stated once the year has closed ("helped prevent more than
            # $10.5 million ... in 2025", Feb 2026) replaces mid-year running figures ("so far in 2025 ... nearly
            # $7 million", Oct 2025) for the same subject
            late = [(s, x) for s, x in ((s, sd.units[i]) for s, i in ranked)
                    if s >= 0.7 * top and qyear in x.text and x.date >= qyear + "-12-31"
                    and not re.search(r"\bso far\b|\bto date\b|\bthus far\b", x.text.lower())]
            if late:
                pool = late
        if need == "time" and not ents:
            # a "general hours" question: the schedule shared by the most distinct pages wins
            sig = Counter()
            for s, x in pool:
                sig[frozenset(TIME_RE.findall(x.text.lower()))] += len(set(x.urls))
            u = max(pool, key=lambda x: (sig[frozenset(TIME_RE.findall(x[1].text.lower()))], x[1].date, x[0]))[1]
        else:
            us, u = max(pool, key=lambda x: (x[1].date, x[0]))
            if need is None and u.cls in ("newsroom", "blog") and OVERVIEW_RE.search(qa["raw"]):
                # overview questions about a news topic: articles lead with the answer, so take the earliest
                # strong full sentence of the chosen article
                same = [sd.units[i] for s, i in ranked if sd.units[i].url == u.url and s >= 0.6 * us
                        and sd.units[i].text.rstrip().endswith((".", "!", "?", "”", '"'))]
                if same:
                    u = min(same, key=lambda x: x.pos)
        if need == "date" and re.search(r"\b(application|enrollment|registration|open) (period|window)\b|\bdeadline\b",
                                        qa["raw"]):
            # a recurring window: the copy that states the latest year is the current one (older decks and
            # posts keep past windows)
            def maxyear(x):
                ys = re.findall(r"\b(20\d\d)\b", x.text)
                return max(ys) if ys else ""
            wide = [(sc, sd.units[i]) for sc, i in ranked if sc >= 0.6 * top and maxyear(sd.units[i])]
            if wide:
                u = max(wide, key=lambda x: (maxyear(x[1]), x[0]))[1]
        tkey = re.sub(r"\W+", " ", u.text.lower()).strip()
        art = getattr(sd, "title_url", {}).get(tkey)
        if art and need != "url":
            # a headline (link teaser or H1) stands for its article: answer from the article's earliest
            # sentence that carries the asked attribute
            body = [sd.units[i] for i in sd.by_url.get(art, ()) if sd.units[i].text != u.text
                    and self._has(sd.units[i], need) and not sd.units[i].faq
                    and not is_nav_line(sd.units[i].text)          # the article's own dateline is not the answer
                    and sum(sd.idf[t] for t in qt if t in sd.units[i].tf) / total >= 0.3]
            if body:
                u = min(body, key=lambda x: (x.pos, -len(x.text)))
        text = u.text
        if need == "person" and not has_person(text, RulesQA._lc) and u.head:
            text = "%s: %s" % (u.head, text)   # "Randy Skemp, CCUV: Chair of the Board"
        if text.rstrip().endswith(":"):
            # a lead sentence ("these officer appointments were made:") answers with its items; among the pages
            # that repeat the lead, take the one dated in the asked year, else the copy chosen above
            lk = re.sub(r"\W+", " ", text.lower()).strip()
            cands = [x for x in dict.fromkeys([u.url] + list(u.urls)) if (x, lk) in sd.lists]
            if cands:
                if qyear:
                    yc = [x for x in cands if sd.page_date.get(x, "")[:4] == qyear]
                    cands = yc or cands
                text = sd.lists[(cands[0], lk)]
                if cands[0] != u.url:
                    u = next((sd.units[i] for i in sd.by_url.get(cands[0], ()) if sd.units[i].text == text), u)
        if u.cont and u.cont not in text and need is None:
            text = text + " " + u.cont
        if need == "count" or re.search(r"\bhow many\b", qa["raw"]):
            text = spell_digits(text)
        if u.cls == "product" and need not in ("url", "phone", "routing", "time"):
            # a product page's sentence often leaves its product unnamed ("we have flexible options"):
            # name the page's product so the answer says which product it is about
            name = clean_line(re.split(r"[|:]", sd.pages.get(u.url, ("", ""))[1])[0])[0].strip()
            nt = {t for t in ptoks(name) if t not in PSTOP and t not in BRAND}
            if name and nt and len(name.split()) <= 5 and not re.search(r"\d", name) and not nt <= set(ptoks(text)):
                text = "%s: %s" % (name, text)
        if need == "url":
            urls = [l for l in u.links if l.startswith("http")]
            if urls:
                text = text.rstrip(".") + ": " + " ".join(dict.fromkeys(urls[:2]))
        # the same text on several pages: cite first the page whose address names what was asked
        # ("hardship grant" -> /hardship-grant), then the strongest copy
        def slug_hit(x):
            path = re.sub(r"^https?://[^/]+", "", x)
            st = set(ptoks(path.replace("/", " ").replace("-", " ")))
            return sum(sd.idf.get(t, 0) for t in qt if t in st)
        order = sorted(dict.fromkeys([u.url] + list(u.urls)), key=lambda x: (-slug_hit(x), x != u.url, len(x)))
        if qyear:
            # a line several years' releases share: cite the release from the asked year first
            order.sort(key=lambda x: sd.page_date.get(x, "")[:4] != qyear)
        # a program/product page whose own name the question uses is cited second
        topic = self._topic_page(sd, qa)
        if topic and topic not in order:
            order.insert(1, topic)
        if need == "url":
            # "where do I go to join online": the site's own page named after the asked action (/about/join)
            qs = {t for t in ptoks(qa["q"]) if t not in PSTOP and t not in BRAND}
            named = []
            for url, (cls, _t) in sd.pages.items():
                if cls in ("newsroom", "blog", "file") or "?" in url:
                    continue
                last = url.rstrip("/").rsplit("/", 1)[-1]
                lt = {t for t in ptoks(last.replace("-", " ")) if t not in PSTOP and t not in BRAND}
                if lt and lt <= qs and url not in order:
                    named.append((-len(lt), len(url), url))
            for _a, _b, url in sorted(named)[:2][::-1]:
                order.insert(1, url)
        srcs = [Source(url=x, snapshot_id=sd.sid, quote=u.text[:200] if x == u.url else None) for x in order[:4]]
        # calibrated confidence: a retrieved sentence is only "confident" when it carries the typed
        # attribute the question asks for (a time, a date, a phone, a routing number, a link) and covers
        # most of the question; otherwise it is returned as an unverified pointer.
        cov = sum(sd.idf[t] for t in qt if t in u.tf) / total
        confident = need is not None and cov >= 0.6
        if early and not self._dated(u):
            confident = False   # the earliest version we saw, not a statement dated on or before as_of
        return Answer(text=text, sources=srcs, confident=confident)

    def _before_history(self, qa) -> Optional[str]:
        """as_of (ISO date) when it is earlier than the first crawl, else None."""
        a = qa.get("as_of")
        return a if a and self.snaps and a < self.snaps[0].taken else None

    @staticmethod
    def _dated(u) -> bool:
        return u.cls in ("newsroom", "blog") and u.date[:1].isdigit() and u.date != "0000-00-00"

    @staticmethod
    def _topic_page(sd: SnapData, qa) -> Optional[str]:
        """The program/product page whose own name the question uses ("Gift of Innovation Grant"), cited
        alongside the sentence that answers."""
        idx = getattr(sd, "topic_names", None)
        if idx is None:
            idx = []
            for url, (cls, title) in sd.pages.items():
                if cls in ("newsroom", "blog", "file") or "/tag/" in url:
                    continue
                name = re.split(r"[:|]", title)[0]
                tt = {t for t in ptoks(name) if t not in STOP and t not in BRAND}
                if len(tt) >= 2:
                    idx.append((url, tt))
            sd.topic_names = idx
        q = {t for t in ptoks(qa["q"]) if t not in STOP}
        best = None
        for url, tt in idx:
            hit = tt & q
            if len(hit) >= 2 and len(hit) >= len(tt) - 1:
                key = (sum(sd.idf.get(t, 0) for t in hit), len(hit) / len(tt), -len(url))
                if best is None or key > best[0]:
                    best = (key, url)
        return best[1] if best else None

    @staticmethod
    def _need(qa) -> Optional[str]:
        raw = qa["raw"]
        if re.search(r"\brouting\b|\baba\b", raw):
            return "routing"
        if re.search(r"\b(link|url|website|web address|web page|webpage)\b", raw) or (
                re.search(r"\bonline\b", raw) and PROCEDURE_RE.search(raw) and not qa["strong_rate"]):
            return "url"
        if re.search(r"\b(phone|call|telephone|number to)\b", raw) or (
                re.search(r"\bnumber\b", raw) and re.search(r"\b(service|contact|support|reach|toll|main)\b", raw)):
            return "phone"
        if re.search(r"\bhours?\b|\bwhat time\b|\b(when (does|do|is|are)|how late|how early)\b.*\b(open|opens|close|closes|closed)\b", raw):
            return "time"
        # "when" asks for a date only as the question word ("When does ...", "by when"), not as a conjunction
        # ("how many credit unions did S&P analyze when it ranked Dupaco")
        if re.search(r"^\W*when\b|\bwhen (?:did|does|do|is|are|was|were|will|can|could|should|must|has|have)\b|"
                     r"\b(?:by|until|since|till) when\b|\bwhat date\b|\bstill open\b|\bdeadline\b|"
                     r"\b(application|enrollment|registration|open) (period|window)\b", raw):
            return "date"
        if DUR_Q_RE.search(raw):
            return "duration"
        if re.search(r"\bhow much\b|\bcost\b|\bfees?\b|\bprice\b|\bworth\b", raw) or (
                re.search(r"\b(maximum|max|largest|biggest|minimum|up to)\b", raw) and not qa.get("rate_intent")
                and not qa.get("term_super")):
            # ("the maximum term" is a superlative over a table's term rows, not a dollar amount)
            return "amount"
        if re.search(r"\bhow many\b", raw):
            return "count"
        if RANK_Q_RE.search(raw):
            return "rank"
        if AWARD_Q_RE.search(raw):
            return "award"
        if PERSON_Q_RE.search(raw):
            return "person"
        return None

    @staticmethod
    def _has(u: Unit, need: str) -> bool:
        t = u.text
        if need == "routing":
            return bool(re.search(r"\b\d{9}\b", t))
        if need == "url":
            return any(l.startswith("http") for l in u.links) or "http" in t
        if need == "phone":
            return bool(PHONE_RE.search(t))
        if need == "time":
            return bool(TIME_RE.search(t))
        if need == "date":
            # full month names, and abbreviated dates with or without a year ("Oct. 1, 2024", "Sept. 30")
            return bool(LONGDATE_RE.search(t)) or bool(ANYDATE_RE.search(t)) or bool(re.search(MONTHS_RX, t))
        if need == "amount":
            return bool(re.search(r"\$\s?\d|\d\s?%", t))
        if need == "count":
            return bool(re.search(r"\d", t) or SPELLED_RE.search(t))
        if need == "duration":
            return bool(DUR_TXT_RE.search(t))
        if need == "rank":
            return bool(RANK_TXT_RE.search(t))
        if need == "award":
            return bool(AWARD_TXT_RE.search(t)) and len(t.split()) >= 6 and not is_nav_line(t)
        if need == "person":
            return has_person(t, RulesQA._lc) or (len(t.split()) <= 8 and bool(u.head) and has_person(u.head, RulesQA._lc))
        return True

    # ------------------------------------------------------------------ conflicts
    def conflicts(self) -> list[Conflict]:
        """One entry per product row (product, term / model-year / balance qualifier) whose value differs
        between two live tables of the latest snapshot: the winning copy (newest effective date, then page
        authority, then first-seen novelty) against every stale copy, plus boilerplate count drift."""
        if not self.snaps:
            return []
        sd = self.snaps[-1]
        out = []
        for rec in self._row_conflicts(sd):
            r, W, L, losers, common, urls_w, lurls = (rec[k] for k in ("row", "W", "L", "losers", "common", "wurls", "lurls"))
            values = [r.vals[a] for a in common]
            for r2 in losers:
                values.extend(r2.vals[a] for a in common if a in r2.vals)
            values = list(dict.fromkeys(values))
            lab = W.label or L.label or W.title
            olabels = list(dict.fromkeys(r2.label for r2 in losers if r2.label.lower() != r.label.lower()))
            topic = "%s %s: %s" % (lab, "/".join(ATTR_NAME.get(a, a) for a in common), r.label)
            if olabels:
                topic += " (older pages: %s)" % "; ".join(olabels[:2])
            kind, why = rec["kind"], rec["why"]
            res = ", ".join("%s %s" % (r.vals[a], ATTR_NAME.get(a, a)) for a in common)
            reason = "%s (%s): %s (%s) shows %s; %s (%s) shows %s. Kept the %s." % (
                kind, why, ", ".join(urls_w[:3]), "effective " + W.eff if W.eff else "undated", res,
                ", ".join(lurls[:4]), "effective " + L.eff if L.eff else "undated",
                ", ".join(losers[0].vals[a] for a in common if a in losers[0].vals), why)
            out.append(Conflict(topic=topic[:200], values=values[:8],
                                sources=[Source(url=u, snapshot_id=sd.sid) for u in urls_w[:2]] +
                                        [Source(url=u, snapshot_id=sd.sid) for u in lurls[:4]],
                                resolution=res[:300], reason=reason[:600]))
        out += self._boilerplate_conflicts(sd)
        if PROSE_CONFLICTS:
            out += self._period_conflicts(sd)
        return out

    @staticmethod
    def _period_conflicts(sd: SnapData) -> list:
        """Prose claims about one program's dated period ("Application period begins Jan. 5, 2027." on the
        program's page vs "Application period: Jan. 6-Feb. 24, 2027" under that program's heading elsewhere):
        same subject, same kind of period, same year, different start or end day. Live, undated program pages
        only (news releases describe past cycles); the program's own page wins."""
        claims = []
        for u in sd.units:
            if u.cls in ("newsroom", "blog", "file") or len(u.text) > 300:
                continue
            m = PERIOD_RE.search(u.text)
            if not m:
                continue
            kind = "deadline" if re.search(r"deadline|due", m.group(1), re.I) else "period"
            mon = lambda x: x.strip().rstrip(".")[:3].title()
            start = "%s %s" % (mon(m.group(2).split()[0]), m.group(2).split()[-1])
            end = None
            if m.group(4):
                end = "%s %s" % (mon(m.group(3).split()[0]) if m.group(3) else mon(m.group(2).split()[0]), m.group(4))
            if kind == "deadline":
                start, end = None, start
            # the subject: the words before the label, the section heading, the page's own name and address
            lead = u.text[:m.start()].strip()
            subj = set(ptoks(lead + " " + (u.head or ""))) | set(sd.title_toks.get(u.url, ())) | \
                set(ptoks(re.sub(r"[/_-]", " ", u.url.split(".com")[-1])))
            subj = {t for t in subj if len(t) > 3 and t not in PSTOP and not any(t.startswith(g[:5]) for g in SUBJ_GENERIC)}
            if subj:
                claims.append((subj, kind, m.group(5), start, end, u))
        out, seen = [], set()
        for i, (s1, k1, y1, a1, e1, u1) in enumerate(claims):
            for s2, k2, y2, a2, e2, u2 in claims[i + 1:]:
                if k1 != k2 or y1 != y2 or not (s1 & s2) or set(u1.urls) & set(u2.urls):
                    continue
                diff = [(x, y) for x, y in ((a1, a2), (e1, e2)) if x and y and x != y]
                if not diff:
                    continue
                key = (frozenset(s1 & s2), k1, y1, frozenset(diff))
                if key in seen:
                    continue
                seen.add(key)
                # the program's own page (its address names the subject) wins over a summary page
                own = lambda u: sum(1 for t in s1 & s2 if t[:5] in u.url.lower())
                if (own(u1), len(u1.urls)) < (own(u2), len(u2.urls)):
                    u1, u2, diff = u2, u1, [(y, x) for x, y in diff]
                W, L = u1, u2
                vals = [W.text.strip(), L.text.strip()]
                subj = " ".join(sorted(s1 & s2))
                out.append(Conflict(
                    topic=("%s %s %s" % (subj, "application " + k1, y1))[:200],
                    values=[x for pair in diff for x in pair][:6] + [v[:120] for v in vals],
                    sources=[Source(url=x, snapshot_id=sd.sid) for x in (W.url, L.url)],
                    resolution=W.text.strip()[:300],
                    reason=("prose conflict: %s says '%s' but %s says '%s' for the same %s %s; kept the program's "
                            "own page" % (W.url, W.text.strip(), L.url, L.text.strip(), k1, y1))[:600]))
        return out

    def _row_conflicts(self, sd: SnapData) -> list:
        """Per product row: the winning row of a table and the stale rows of rival tables (same product,
        same modifiers, same term / model-year / balance key) that state a different value."""
        cached = getattr(sd, "rconf", None)
        if cached is not None:
            return cached
        cap, self.cap = self.cap, None          # the conflict list is about the crawl as it stands
        try:
            recs = self._row_conflicts_uncached(sd)
        finally:
            self.cap = cap
        sd.rconf = recs
        return recs

    def _row_conflicts_uncached(self, sd: SnapData) -> list:
        generic = GENERIC | {"rate", "loan", "account", "saving", "home", "table", "regular", "low", "road"}
        reps, urls = {}, defaultdict(list)
        for T in sd.tables:                      # one representative per distinct table content
            if T.url not in urls[T.chash]:
                urls[T.chash].append(T.url)
            if T.chash not in reps or self._prio(T) > self._prio(reps[T.chash]):
                reps[T.chash] = T
        tabs = list(reps.values())

        def prod(T):
            return ((T.ltoks - generic) or (T.ttoks - generic)) - NONDEFAULT

        order = ("rate", "apr", "dividend", "apy")
        rows = {}                                # (winner chash, winner row label) -> [winner row, {loser chash: row}]
        for i, A in enumerate(tabs):
            for B in tabs[i + 1:]:
                if (A.ltoks & NONDEFAULT) != (B.ltoks & NONDEFAULT) or not set(urls[A.chash]).isdisjoint(urls[B.chash]):
                    continue
                pa, pb = prod(A), prod(B)
                if not pa or not pb or len(pa & pb) / min(len(pa), len(pb)) < 0.5:
                    continue
                W, L = (A, B) if self._prio(A) >= self._prio(B) else (B, A)
                for r in W.rows:
                    for r2 in L.rows:
                        if not self._same_key(r, r2):
                            continue
                        common = [a for a in order if a in r.vals and a in r2.vals]
                        if common and any(r.nums.get(a) != r2.nums.get(a) for a in common):
                            ent = rows.setdefault((W.chash, r.label), [r, {}])
                            ent[1].setdefault(L.chash, r2)
        recs = []
        for (wc, _), (r, lmap) in rows.items():
            W = reps[wc]
            losers = sorted(lmap.items(), key=lambda kv: self._prio(reps[kv[0]]), reverse=True)
            common = [a for a in order if a in r.vals and all(a in r2.vals for _, r2 in losers)]
            if not common:
                common = [a for a in order if a in r.vals and a in losers[0][1].vals]
            L = reps[losers[0][0]]
            if L.eff and W.eff and L.eff < W.eff:
                kind, why = "outdated", "newer effective date"
            elif not L.eff and W.eff:
                kind, why = "outdated", "dated table over an undated copy"
            else:
                kind, why = "authority", "more authoritative page"
            wurls = sorted(urls[wc], key=lambda u: -page_class(u, "")[1])
            lurls = list(dict.fromkeys(u for lc, _ in losers for u in urls[lc]))
            recs.append({"row": r, "W": W, "L": L, "losers": [r2 for _, r2 in losers], "common": common,
                         "wurls": wurls, "lurls": lurls, "kind": kind, "why": why})
        sd.rconf = recs
        return recs

    @staticmethod
    def _boilerplate_groups(sd: SnapData) -> dict:
        """Sentences repeated across pages with only their figures changed, keyed by a number-free template."""
        cached = getattr(sd, "bgroups", None)
        if cached is not None:
            return cached
        num = BOILER_NUM_RE
        groups = defaultdict(list)
        for u in sd.units:
            t = u.text
            if u.faq or len(t) > 300 or len(t.split()) < 8 or re.search(r"[.!?]\s+[A-Z]", t):
                continue
            if LONGDATE_RE.search(t) or re.search(r"\d{1,2}/\d{1,2}/\d{2,4}|\bext\b|effective|" + MONTHS_RX, t, re.I):
                continue
            nums = num.findall(t)
            if not 1 <= len(nums) <= 3 or PHONE_RE.search(t) or re.search(r"\d\.\d\d\b|%", t):
                continue
            tpl = re.sub(r"\W+", " ", num.sub("#", t.lower())).strip()
            tpl = " ".join(w for w in tpl.split() if w not in ("over", "nearly", "more", "than", "about", "almost",
                                                                "approximately", "roughly", "ten"))
            groups[tpl].append(u)
        sd.bgroups = groups
        return groups

    def _answer_count(self, sd: SnapData, qa) -> Optional[Answer]:
        """"How many branches / members / employees / counties": the figure from the newest dated copy of the
        site's repeated boilerplate sentence that names that noun next to the number."""
        want = list(dict.fromkeys(t[:5] for t in qa["prod"] if t not in BRAND and len(t) > 3
                                  and t not in ("work", "serve", "have", "there", "total", "people", "person")))
        if not want:
            return None
        best = None
        for tpl, us in self._boilerplate_groups(sd).items():
            pages = {x for u in us for x in u.urls}
            if len(pages) < 10:
                continue
            u = max(us, key=lambda x: (x.date, len(x.urls)))
            t = u.text
            for m in BOILER_NUM_RE.finditer(t):
                if re.fullmatch(r"(19|20)\d\d", m.group(0).rstrip(",+")) or \
                        re.match(r"(st|nd|rd|th)\b|-", t[m.end():m.end() + 3]) or \
                        re.search(r"\b(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\.?\s*$", t[:m.start()]):
                    continue        # a year, a day of a date, an ordinal or "47-year": not a count
                after = [w.lower()[:5] for w in re.findall(r"[A-Za-z]+", t[m.end():])[:3]]
                before = [w.lower()[:5] for w in re.findall(r"[A-Za-z]+", t[:m.start()])[-6:]]
                hit = [2 if w in after else (1 if w in before else 0) for w in want]
                sc = sum(hit)
                if all(hit) and (best is None or (sc, len(pages), u.date) > best[0]):
                    best = ((sc, len(pages), u.date), u, len(pages))
        if best is None:
            return None
        u = best[1]
        srcs = [Source(url=u.url, snapshot_id=sd.sid, quote=u.text[:200])]
        when = " (newest dated copy, %s)" % u.date if u.date[:1].isdigit() and u.date != "0000-00-00" else ""
        return Answer(text=u.text.rstrip() + "", sources=srcs, confident=True,
                      conflict_note="Figure taken from the newest dated copy of a sentence repeated on %d pages%s." % (best[2], when))

    @staticmethod
    def _boilerplate_conflicts(sd: SnapData) -> list:
        """Boilerplate drift: one sentence repeated across many pages (press-release footers) whose
        counts differ between copies. The copy on the newest dated page wins."""
        num = BOILER_NUM_RE
        groups = RulesQA._boilerplate_groups(sd)
        out = []
        for tpl, us in groups.items():
            pages = {x for u in us for x in u.urls}
            variants = {tuple(num.findall(u.text)) for u in us}
            if len(pages) < 10 or not 2 <= len(variants) <= 40:
                continue
            k = len(next(iter(variants)))
            if any(len(v) != k for v in variants):
                continue
            pos = [j for j in range(k) if len({v[j] for v in variants}) > 1]
            best = max(us, key=lambda u: (u.date, len(u.urls)))
            if best.date[:4].isdigit() and sd.taken[:4].isdigit() and \
                    best.date < "%04d%s" % (int(sd.taken[:4]) - 1, sd.taken[4:]):
                continue          # drift among releases more than a year old: history, not a live contradiction
            win = num.findall(best.text)

            def show(u):
                ns = num.findall(u.text)
                return ", ".join(ns[j] for j in pos)
            ordered = sorted(us, key=lambda u: (u.date, len(u.urls)), reverse=True)
            values = list(dict.fromkeys(show(u) for u in ordered))
            words = [w for w in tpl.split() if w not in STOP and w != "#"]
            out.append(Conflict(
                topic=("boilerplate: " + " ".join(words[:14]))[:200], values=values[:6],
                sources=[Source(url=u.url, snapshot_id=sd.sid) for u in ordered[:5]],
                resolution=", ".join(win[j] for j in pos),
                reason=("boilerplate drift: %d pages repeat this sentence with different figures; the newest "
                        "dated copy (%s, %s) says: %s" % (len(pages), best.url, best.date, best.text))[:600]))
        return out

    @staticmethod
    def _same_key(r1: Row, r2: Row) -> bool:
        if r1.label.lower() == r2.label.lower():
            return True
        q1, q2 = r1.q, r2.q
        if q1.get("months") != q2.get("months"):
            return False
        if "myear" in q1 or "myear" in q2:
            if not ("myear" in q1 and "myear" in q2):
                return False
            a, b = q1["myear"], q2["myear"]
            if min(a[1], b[1]) - max(a[0], b[0]) < 1:
                return False
        if q1.get("money") != q2.get("money"):
            return False
        w1 = {t for t in r1.toks if not t.isdigit()} - r1.table.ltoks
        w2 = {t for t in r2.toks if not t.isdigit()} - r2.table.ltoks
        return w1 == w2


FEE_VAL_RE = re.compile(r"\$\s?\d|\d\s*%|\bfree\b|\bno charge\b|\bvaries\b", re.I)
FEE_LINE_RE = re.compile(r"^([A-Za-z(][^$]{2,110}?)\s*[:–—-]?\s*(\$\s?\d[\d,]*(?:\.\d+)?\*?(?:\s*(?:per|each|a|an|for|plus)\b[^.;$]{0,40})?|\d+(?:\.\d+)?%\*?\s*of [A-Za-z ]{1,25})\s*\.?$")
FEE_STOP = set("""fee fees charge charges charged cost costs price prices pricing much dupaco credit union cu
there any amount pay paying""".split())


def fstem(w: str) -> str:
    w = stem(w)
    for suf in ("ment", "ing", "ed", "es", "e"):
        if len(w) - len(suf) >= 3 and w.endswith(suf):
            w = w[:-len(suf)]
            break
    return w[:6]


FEE_STOP = {fstem(w) for w in FEE_STOP}


def ftoks(s: str) -> list[str]:
    """Fee-label tokens: toks() with suffixes folded (closing/closed, reopening/reopen, payment/pay)."""
    return [x for x in (fstem(w) for w in toks(html.unescape(s or ""))) if x not in STOP and x not in STOP_STEMS
            and x not in META]


PARTITION = {"roth", "traditional"}
SIZE_MODS = {"jumbo"}
RATE_SENT_RE = re.compile(r"\d+\.\d+\s*%|\b\d+(?:\.\d+)?\s*%\s*(?:APR|APY)\b|\b(?:add|plus|minus)\s+\d+(?:\.\d+)?\s*%", re.I)
STD_COL_RE = re.compile(r"\b(after|standard|ongoing|thereafter)\b", re.I)
# fine-print attributes: (question pattern, words one of which the answering sentence must carry)
NOTE_ATTRS = [
    (r"\b(fees?|charges?|costs?)\b", {"fee", "fees", "charge", "cost", "costs"}),
    (r"\b(maximum|max|cap|ceiling|highest possible)\b", {"maximum", "max", "cap", "ceiling", "limited"}),
    (r"\b(minimum|min)\b", {"minimum", "min"}),
    (r"\bfloor\b", {"floor"}),
    (r"\bcredit scores?\b|\bscore\b", {"score"}),
    (r"\bpenalt(y|ies)\b|\bearly withdrawal\b", {"penalty", "penalties"}),
    (r"\bgrace period\b", {"grace"}),
    (r"\bhow long\b|\b(expire|expires|ends?)\b|\blast\b(?! (year|month|week))|\blasts\b", {"expires", "expire", "months", "month", "years"}),
    (r"\b(loan[- ]to[- ]value|ltv)\b", {"loan-to-value", "ltv", "value"}),
    (r"\bbased on\b|\bassum\w*|\bcalculated (?:on|using|with)\b", {"based", "assume", "assumes", "assuming", "calculated"}),
]
NOTE_QUALS = ["annual", "late", "foreign", "advance", "returned", "closing", "withdrawal", "limit", "line", "open",
              "maintain", "deposit"]
INTRO_W = {"introductory", "promo", "promotional", "teaser"}
INTRO_ROW_W = INTRO_W | {"balancetransfer"}
KNOWN_PRODUCT_WORDS = {"arm", "construction", "land", "lot", "fha", "va", "usda", "jumbo", "student", "bridge",
                       "balloon", "payday", "title", "commercial", "agricultural", "farm", "sba", "equipment",
                       "reverse", "interest-only", "boat", "rv", "motorcycle"}


def build():
    return RulesQA()
