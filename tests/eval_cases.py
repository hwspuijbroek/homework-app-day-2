"""
The labelled questions the retrieval is measured against.

Kept apart from the harness because the labels are the expensive, opinionated
part and the arithmetic is not. Two things here are deliberate and were both
learned the hard way.

**Two tiers, reported separately.** `gewoon` is how someone would ordinarily
ask, using words that also appear in the corpus. `omschreven` describes the same
wish while avoiding the type name and the vocabulary of the purpose sentence in
venue_purpose.py. The first set measured 90% and the second 50% on the same
corpus — averaging them into one number hides the only interesting fact about
this system, which is that it copes with familiar phrasing and struggles with
paraphrase.

**A type set is not enough.** "Een rondje langs de kunst" returned Lange
Bretten, a park that carries `Beeldenroute Bretten` — a genuinely good answer
that a type-only label counted as a miss, because the type is `park`. So a case
may also name a pattern that makes a venue acceptable on its text. Labels
describe what a fair answer *is*, not which row was expected.

Labels were written from the question before any result was looked at. Where one
was later changed, it is because the label was wrong on its own terms, and the
change is noted on the line.
"""

# Shorthands for type groups that recur, so a label change lands in one place.
MUSEA = {"museum", "kunstmuseum", "museumhuis", "openluchtmuseum"}
KUNST = {"kunstmuseum", "museum", "museumhuis", "beeldenpark"}
HISTORIE = {"kasteel", "burcht", "fort", "museum", "museumhuis", "openluchtmuseum"}
GROEN = {"natuurgebied", "nationaal park", "park", "botanische tuin", "tuin",
         "beeldenpark"}
DIEREN = {"dierentuin", "aquarium"}
WATER = {"waterpark", "zwembad"}
BINNEN_KIND = {"speelparadijs", "trampolinepark", "klimhal"}
SPANNING = {"pretpark", "themapark"}
BINNEN_UIT = {"bioscoop", "theater", "bowlingbaan", "escaperoom"} | BINNEN_KIND | MUSEA | WATER

# (vraag, tier, acceptabele types, ook goed als de tekst hierop matcht)
CASES = [
    # ── gewoon: zoals iemand het gewoon vraagt ────────────────────────────────
    ("iets met dieren",                              "gewoon", DIEREN, None),
    ("waar kan ik dieren kijken",                    "gewoon", DIEREN, None),
    ("een dagje dierentuin",                         "gewoon", DIEREN, None),
    ("naar de dierentuin met de kinderen",           "gewoon", DIEREN, None),
    ("iets cultureels",                              "gewoon", MUSEA | {"theater", "beeldenpark"}, None),
    ("naar het theater",                             "gewoon", {"theater"}, None),
    ("een voorstelling kijken",                      "gewoon", {"theater", "bioscoop"}, None),
    ("een tentoonstelling bekijken",                 "gewoon", MUSEA | {"beeldenpark"}, None),
    ("schilderijen kijken",                          "gewoon", KUNST, r"kunst|schilder|museum"),
    ("moderne kunst bekijken",                       "gewoon", KUNST, r"kunst|beelden"),
    ("een museum bezoeken",                          "gewoon", MUSEA, None),
    ("geschiedenis van Nederland",                   "gewoon", HISTORIE, None),
    ("een kasteel bezoeken",                         "gewoon", {"kasteel", "burcht", "fort"}, None),
    ("een oude vesting",                             "gewoon", {"fort", "burcht", "kasteel"}, None),
    ("een ridderkasteel",                            "gewoon", {"kasteel", "burcht"}, None),
    ("iets met de vaderlandse geschiedenis",         "gewoon", HISTORIE, None),
    ("lekker zwemmen",                               "gewoon", WATER, None),
    ("een subtropisch zwemparadijs",                 "gewoon", WATER, None),
    ("zwemmen met de kinderen",                      "gewoon", WATER, None),
    ("wandelen in de natuur",                        "gewoon", GROEN, None),
    ("een natuurgebied in de buurt",                 "gewoon", GROEN, None),
    ("een mooie tuin",                               "gewoon", {"botanische tuin", "tuin", "park", "beeldenpark"}, r"tuin|park|bloem|plant"),
    ("een park om in te wandelen",                   "gewoon", GROEN, None),
    ("buiten wandelen met het gezin",                "gewoon", GROEN | DIEREN, None),
    ("naar de film",                                 "gewoon", {"bioscoop"}, None),
    ("een film kijken vanavond",                     "gewoon", {"bioscoop"}, None),
    ("een spannende attractie",                      "gewoon", SPANNING, None),
    ("achtbanen rijden",                             "gewoon", SPANNING, None),
    ("naar een pretpark",                            "gewoon", SPANNING, None),
    ("binnen spelen met kleine kinderen",            "gewoon", BINNEN_KIND, None),
    ("een springkussen voor de kinderen",            "gewoon", BINNEN_KIND, None),
    ("een indoor speeltuin",                         "gewoon", BINNEN_KIND, None),
    ("klimmen en klauteren",                         "gewoon", {"klimhal", "speelparadijs"}, None),
    ("boulderen",                                    "gewoon", {"klimhal"}, None),
    ("een potje bowlen",                             "gewoon", {"bowlingbaan"}, None),
    ("bowlen met vrienden",                          "gewoon", {"bowlingbaan"}, None),
    ("midgetgolf spelen",                            "gewoon", {"midgetgolf"}, None),
    ("minigolf",                                     "gewoon", {"midgetgolf"}, None),
    ("een escape room doen",                         "gewoon", {"escaperoom"}, None),
    ("puzzelen en ontsnappen",                       "gewoon", {"escaperoom"}, None),
    ("trampoline springen",                          "gewoon", {"trampolinepark"}, None),
    ("iets met water en vissen",                     "gewoon", DIEREN | WATER, None),
    ("een aquarium bezoeken",                        "gewoon", {"aquarium", "dierentuin"}, r"aquarium|vissen|onderwater"),
    ("een regenachtige dag met kinderen",            "gewoon", BINNEN_UIT, None),
    ("een zonnige dag buiten",                       "gewoon", GROEN | DIEREN | SPANNING | {"midgetgolf"}, None),
    ("iets rustigs voor een oudere bezoeker",        "gewoon", MUSEA | GROEN | {"theater", "kasteel"}, None),
    ("een uitje voor het hele gezin",                "gewoon", DIEREN | SPANNING | BINNEN_KIND | GROEN | MUSEA, None),
    ("iets doen met een groep vrienden",             "gewoon", {"bowlingbaan", "escaperoom", "midgetgolf", "klimhal", "bioscoop"}, None),
    ("een kinderfeestje vieren",                     "gewoon", BINNEN_KIND | {"bowlingbaan", "midgetgolf"}, None),
    ("een museum over geschiedenis",                 "gewoon", MUSEA | {"kasteel"}, None),
    ("iets binnen doen als het regent",              "gewoon", BINNEN_UIT, None),
    ("een dagje weg met slecht weer",                "gewoon", BINNEN_UIT, None),
    ("iets buiten doen bij mooi weer",               "gewoon", GROEN | DIEREN | SPANNING | {"midgetgolf"}, None),
    ("een botanische tuin",                          "gewoon", {"botanische tuin", "tuin", "park"}, r"tuin|plant|bloem"),
    ("beelden kijken in de openlucht",               "gewoon", {"beeldenpark", "park", "openluchtmuseum"}, r"beeld|kunst"),

    # ── omschreven: hetzelfde willen, andere woorden ──────────────────────────
    # Deliberately avoiding both the type name and the vocabulary of the purpose
    # sentence, because that is where this corpus was measured at half.
    ("beesten aaien met de kleintjes",               "omschreven", DIEREN, r"dieren|kinderboerderij"),
    ("waar lopen olifanten en apen",                 "omschreven", DIEREN, None),
    ("een gebouw uit de middeleeuwen bekijken",      "omschreven", HISTORIE, r"middeleeuw|\b1[2-5]\d\d\b"),
    ("waar leer ik iets over vroeger",               "omschreven", HISTORIE, None),
    ("iets met torens en grachten eromheen",         "omschreven", {"kasteel", "burcht", "fort"}, r"toren|gracht"),
    ("een rondje langs de kunst",                    "omschreven", KUNST, r"kunst|beelden|schilder"),
    ("waar hangen mooie doeken aan de muur",         "omschreven", KUNST, r"kunst|schilder"),
    ("de hele dag tussen het groen rondlopen",       "omschreven", GROEN, None),
    ("een middag met bloemen en planten",            "omschreven", {"botanische tuin", "tuin", "park", "beeldenpark"}, r"bloem|plant|tuin"),
    ("frisse lucht en vogels horen",                 "omschreven", GROEN, None),
    ("mijn zoon van vier moet zich uitleven",        "omschreven", BINNEN_KIND | {"speelparadijs"}, None),
    ("de kinderen moeten hun energie kwijt",         "omschreven", BINNEN_KIND | SPANNING, None),
    ("een verjaardag vieren met tieners",            "omschreven", {"bowlingbaan", "escaperoom", "trampolinepark", "klimhal", "bioscoop"}, None),
    ("het giet, we moeten naar binnen",              "omschreven", BINNEN_UIT, None),
    ("adrenaline en hard gaan",                      "omschreven", SPANNING | {"klimhal"}, None),
    ("samen een raadsel oplossen",                   "omschreven", {"escaperoom"}, r"escape|raadsel|puzzel"),
    ("baantjes trekken in het water",                "omschreven", WATER, None),
    ("plonzen en glijden",                           "omschreven", WATER, None),
    ("in het donker naar een groot scherm",          "omschreven", {"bioscoop"}, r"film|bioscoop"),
    ("acteurs op een podium zien",                   "omschreven", {"theater"}, r"theater|podium|voorstelling"),
    ("een balletje rollen naar de kegels",           "omschreven", {"bowlingbaan"}, r"bowl|kegel"),
    ("met een stokje een bal in een gaatje slaan",   "omschreven", {"midgetgolf"}, r"golf"),
    ("omhoog langs een wand met grepen",             "omschreven", {"klimhal"}, r"klim|boulder"),
    ("veren en op en neer stuiteren",                "omschreven", {"trampolinepark"}, r"trampoline|springen"),
    ("iets waar je stil van wordt",                  "omschreven", MUSEA | GROEN | {"theater"}, None),
    ("een plek met veel te lezen aan de muur",       "omschreven", MUSEA, None),
    ("waar staan opgezette dieren en oude spullen",  "omschreven", MUSEA, r"museum|verzameling|collectie"),
    ("iets ondernemen zonder ver te rijden",         "omschreven", None, None),   # alles telt: dit toetst alleen dat er iets komt
    ("een plek waar het droog blijft",               "omschreven", BINNEN_UIT, None),
    ("buiten zijn zonder in de zon te staan",        "omschreven", GROEN, r"bos|bomen|schaduw|natuur"),
    ("waar kan ik picknicken",                       "omschreven", GROEN, r"park|natuur|picknick"),
    ("een wandeling van een uur of twee",            "omschreven", GROEN, None),
    ("iets met de fiets erheen",                     "omschreven", None, None),
    ("waar zijn de kinderen een middag zoet",        "omschreven", BINNEN_KIND | SPANNING | DIEREN, None),
    ("iets dat ook leuk is voor oma",                "omschreven", MUSEA | GROEN | {"theater", "kasteel"}, None),
    ("een plek met een verhaal erachter",            "omschreven", HISTORIE | {"museum"}, None),
    ("waar kan ik iets bijzonders zien",             "omschreven", MUSEA | HISTORIE | DIEREN | {"beeldenpark"}, None),
    ("een dag zonder telefoon",                      "omschreven", GROEN | MUSEA | HISTORIE, None),
    ("iets waar je moe van wordt",                   "omschreven", BINNEN_KIND | SPANNING | GROEN | {"klimhal"}, None),
    ("een plek om te schuilen met twee kleuters",    "omschreven", BINNEN_KIND | {"museum", "bioscoop", "waterpark"}, None),
    ("waar kan ik het water in",                     "omschreven", WATER, None),
    ("iets met licht en geluid",                     "omschreven", {"bioscoop", "theater"}, None),
    ("een rustige plek om na te denken",             "omschreven", GROEN | MUSEA, None),
    ("waar staat iets ouds overeind",                "omschreven", HISTORIE, None),
    ("een middag binnen zonder scherm",              "omschreven", MUSEA | BINNEN_KIND | {"bowlingbaan", "escaperoom", "klimhal"}, None),
]

TIERS = ("gewoon", "omschreven")
