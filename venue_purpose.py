"""
What you would actually go to a place like this for, in words.

The venue corpus is built from encyclopaedia prose and OpenStreetMap tags, and
neither is written for the question being asked. Wikipedia describes what a
building *is* — who owned it in 1744, when the roof was replaced. OpenStreetMap
often supplies nothing at all: 346 of 1903 venues had a description of under 60
characters, the whole of it "Klimbos is een klimhal (binnen)."

A sentence that short carries almost no meaning, so its embedding lands near the
middle of the space — and the middle is close to everything. That is how a
bowling alley came to outrank an art centre on "een rondje langs de kunst", by
0.0013.

Measured on twelve questions that deliberately avoid these words, adding this
line moved the right kind of venue into the top four from 6/12 to 10/12. It is
document expansion, and worth naming as such: the model did not get better, the
corpus started saying more.

The vocabulary is deliberately how a visitor talks, not how a curator does —
"beesten" next to "dieren", "achtbanen" next to "attracties" — because the
questions are typed by visitors.

Written as sentences rather than as a comma-separated list of keywords, which is
what the first version was. That list ended up in an answer verbatim: "Honderd
Bunder Bos is een midgetgolf in Drunen waar je naar toe gaat voor midgetgolf en
minigolf spelen, buiten, gezin." The model was reading the keywords out, because
they were handed to it as if they were prose. The same words in a real sentence
keep the retrieval benefit and read like something a person wrote.
"""

PURPOSE = {
    "museum": "Je komt hier binnen voor een tentoonstelling, voor cultuur en "
              "geschiedenis, en voor wat de verzameling te zien geeft.",
    "kunstmuseum": "Je komt hier binnen om schilderijen en kunst te bekijken in "
                   "een tentoonstelling.",
    "museumhuis": "Je bezoekt hier binnen een historisch huis, om de cultuur en "
                  "geschiedenis ervan te zien.",
    "openluchtmuseum": "Je beleeft hier geschiedenis en cultuur in de buitenlucht.",
    "beeldenpark": "Je wandelt hier buiten door het park langs beelden en kunst.",
    "theater": "Je gaat hier binnen naartoe voor een voorstelling, toneel of een "
               "concert — uitgaan en cultuur.",
    "bioscoop": "Je gaat hier binnen naartoe om een film te kijken.",
    "kasteel": "Je bezoekt hier een kasteel: een historisch gebouw met "
               "geschiedenis, van ridders en van vroeger.",
    "burcht": "Je bezoekt hier een burcht en vesting, met de geschiedenis van "
              "ridders eromheen.",
    "fort": "Je bezoekt hier een fort en vesting, met een militair verleden.",
    "dierentuin": "Je gaat hier dieren kijken — apen, olifanten en andere beesten "
                  "— een dierenpark voor het hele gezin.",
    "aquarium": "Je kijkt hier binnen naar vissen en zeedieren in een "
                "onderwaterwereld.",
    "pretpark": "Je gaat hier voor attracties en achtbanen: spannend, kermisachtig, "
                "een dagje uit met het gezin.",
    "themapark": "Je gaat hier voor attracties en achtbanen in een themapark: "
                 "spannend, een dagje uit met het gezin.",
    "speelparadijs": "Jonge kinderen spelen hier binnen: klimmen, glijbanen en een "
                     "ballenbak.",
    "trampolinepark": "Kinderen en tieners springen hier binnen op trampolines en "
                      "bewegen zich uit.",
    "klimhal": "Je klimt en klautert hier binnen langs de wand, of je gaat "
               "boulderen.",
    "bowlingbaan": "Je gaat hier binnen bowlen of kegelen, met vrienden.",
    "midgetgolf": "Je speelt hier buiten midgetgolf of minigolf, met het gezin.",
    "escaperoom": "Je gaat hier met vrienden een escape room in: puzzelen, "
                  "raadsels oplossen en ontsnappen.",
    "waterpark": "Je gaat hier zwemmen in het water, van glijbanen tot een "
                 "subtropisch zwemparadijs.",
    "zwembad": "Je gaat hier zwemmen en baantjes trekken in het water.",
    "park": "Je wandelt hier buiten in het groen, en je kunt er picknicken.",
    "natuurgebied": "Je wandelt hier buiten in de natuur, in het groen, met rust "
                    "en vogels om je heen.",
    "nationaal park": "Je wandelt hier buiten in de natuur van een groot "
                      "natuurgebied, in alle rust.",
    "botanische tuin": "Je bekijkt hier planten en bloemen in de tuin, en je "
                       "wandelt er buiten rond.",
    "tuin": "Je bekijkt hier een tuin met bloemen, en je wandelt er buiten rond in "
            "alle rust.",
}

# The phrase the *old* version started with. Kept only so the rewrite can find
# and replace what it wrote before.
OLD_LEAD = "Hier ga je heen voor:"


def purpose_sentence(type_label):
    """The line to add for this kind of venue, or '' when the type is unknown."""
    return PURPOSE.get((type_label or "").strip().lower(), "")


def has_purpose(text, type_label):
    """True when this text already carries the line, so a rewrite stays idempotent."""
    sentence = purpose_sentence(type_label)
    return bool(sentence) and sentence in (text or "")
