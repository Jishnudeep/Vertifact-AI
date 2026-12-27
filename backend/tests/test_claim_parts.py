"""Splitting a compound claim. A part must follow from the claim: refuting a part has to refute the claim."""
import pytest

from app.services.claim_parts import ClaimParts, split_claim

WHOLE = ClaimParts()


@pytest.mark.parametrize("claim,parts", [
    ("The Earth is completely flat and encased in a giant dome surrounded by ice walls.",
     ("The Earth is completely flat.", "The Earth is encased in a giant dome surrounded by ice walls.")),
    ("COVID-19 mRNA vaccines enter the cell nucleus and permanently alter human genomic DNA.",
     ("COVID-19 mRNA vaccines enter the cell nucleus.", "COVID-19 mRNA vaccines permanently alter human genomic DNA.")),
    ("The bank raised rates in March, cut them in June and raised them again in July.",
     ("The bank raised rates in March.", "The bank cut them in June.", "The bank raised them again in July.")),
    ("Riverton's tap water is safe to drink and residents do not need to boil it.",
     ("Riverton's tap water is safe to drink.", "Residents do not need to boil it.")),
    # A shared auxiliary, opening phrase or complement stays with every part that needs it.
    ("Sea levels could rise by two metres and destroy many coastal cities.",
     ("Sea levels could rise by two metres.", "Sea levels could destroy many coastal cities.")),
    ("In 2025, the European Union banned gold jewelry and raised taxes on silver.",
     ("In 2025, the European Union banned gold jewelry.", "In 2025, the European Union raised taxes on silver.")),
    ("The Panama Canal opened in 1950 and is still owned and operated by the United States government.",
     ("The Panama Canal opened in 1950.", "The Panama Canal is still owned and operated by the United States government.")),
    # Each part keeps its own negation.
    ("The vaccine does not contain mercury and is safe for children.",
     ("The vaccine does not contain mercury.", "The vaccine is safe for children.")),
    # A verb belongs to the closest subject before it.
    ("The mayor resigned on Monday and the council met on Tuesday and elected a successor.",
     ("The mayor resigned on Monday.", "The council met on Tuesday.", "The council elected a successor.")),
    ("Smith won the vote in May, but Jones challenged the result in court and won the appeal.",
     ("Smith won the vote in May.", "Jones challenged the result in court.", "Jones won the appeal.")),
    ("Parliament approved the budget in a late-night vote, and it raises health spending and freezes fuel duty.",
     ("Parliament approved the budget in a late-night vote.", "It raises health spending.", "It freezes fuel duty.")),
    # What follows a participle like these is its own, not a limit on the adjective.
    ("The Moon is hollow and made of cheese.", ("The Moon is hollow.", "The Moon is made of cheese.")),
    ("Childhood vaccines are dangerous and linked to autism.", ("Childhood vaccines are dangerous.", "Childhood vaccines are linked to autism.")),
    ("The vaccine was developed by Pfizer and BioNTech in 2020 and approved by regulators in December.",
     ("The vaccine was developed by Pfizer and BioNTech in 2020.", "The vaccine was approved by regulators in December.")),
    ("Abortion is banned in Poland and punished with prison.", ("Abortion is banned in Poland.", "Abortion is punished with prison.")),
    ("Ice cream was invented in China and brought to Europe by Marco Polo.",
     ("Ice cream was invented in China.", "Ice cream was brought to Europe by Marco Polo.")),
    # Commas in lists, places and dates are no asides.
    ("The company makes phones, laptops and tablets and sells them in Europe.",
     ("The company makes phones, laptops and tablets.", "The company sells them in Europe.")),
    ("The plane left Paris, France in May, 2010 and crashed in the Alps.",
     ("The plane left Paris, France in May, 2010.", "The plane crashed in the Alps.")),
    # What describes the subject stays with it, a source included.
    ("The drug, which doctors say is safe, lowers blood pressure and prevents strokes.",
     ("The drug, which doctors say is safe, lowers blood pressure.", "The drug, which doctors say is safe, prevents strokes.")),
    ("The drug in high doses damages the liver and causes kidney failure.",
     ("The drug in high doses damages the liver.", "The drug in high doses causes kidney failure.")),
    # "became" and "went" are no participles, so "was" does not reach them.
    ("Alaska was purchased from Russia in 1867 and became the 49th US state in 1959.",
     ("Alaska was purchased from Russia in 1867.", "Alaska became the 49th US state in 1959.")),
    ("The man was arrested in May and went to prison in June.", ("The man was arrested in May.", "The man went to prison in June.")),
    ("Kim is 34 years old and became mayor in May.", ("Kim is 34 years old.", "Kim became mayor in May.")),
    # "%" and brackets belong to their statement.
    ("Inflation fell to 3% and wages rose by 5% in 2024.", ("Inflation fell to 3%.", "Wages rose by 5% in 2024.")),
    ("The WHO approved a malaria vaccine (R21) and shipped it to Africa.",
     ("The WHO approved a malaria vaccine (R21).", "The WHO shipped it to Africa.")),
    # Whom "he" means is not guessed.
    ("Smith sued Jones in 2010 and he lost the case.", ("Smith sued Jones in 2010.", "He lost the case.")),
])
def test_joined_statements_become_parts_that_cover_the_claim(claim, parts):
    assert split_claim(claim) == ClaimParts(parts, cover_claim=True)


@pytest.mark.parametrize("claim,part", [
    ("Vaccines cause autism in children due to cellular heavy metal poisoning.", "Vaccines cause autism in children."),
    ("The Kingsway Bridge remains closed to all traffic because of cracks in two beams.", "The Kingsway Bridge remains closed to all traffic."),
    ("Prices rose because demand grew and supply fell.", "Prices rose."),
    ("Prices rose partly because of demand.", "Prices rose."),
])
def test_a_stated_cause_leaves_the_effect_as_a_part_that_does_not_cover_the_claim(claim, part):
    # The page may deny only the cause, so the whole claim must still be judged on its own.
    assert split_claim(claim) == ClaimParts((part,), cover_claim=False)


@pytest.mark.parametrize("claim", [
    "The vaccine did not reduce infections and prevent deaths.",                    # one "not" for both
    "The ship was not built in Belfast and launched in 1911.",
    "Vaccines do not cause autism because they contain no mercury.",
    "The bridge is not closed because of the weather.",
    "No vaccine is safe and effective.",                                            # each alone may be true of some
    "Few banks failed and closed their branches in 2008.",
    "Only adults can vote and stand for office.",
    "If the dam breaks, the valley will flood and thousands of people will die.",   # condition
    "Coffee cures cancer or prevents dementia.",
    "The senator said that the bill was dead and that he would resign.",            # attribution
    "The senator said the bill was dead and resigned the next day.",
    "Officials say the bridge collapsed because of an earthquake.",
    "Scientists found that coffee is healthy and prevents cancer.",
    "The suspect allegedly stole a car and fled the country.",
    "It is false that the mayor resigned and left the country.",
    "There is no evidence that vaccines cause autism and damage the brain.",
    "The war between Russia and Ukraine began in 2014.",
    "NASA's Apollo missions successfully landed astronauts on the Moon between 1969 and 1972.",
    "Electric cars are cheaper and cleaner than petrol cars.",                      # comparison
    "The vaccine is both safe and effective in children.",
    "Trinidad and Tobago won the match against Barbados.",                          # names
    "The company designed and built the bridge in 1990.",                           # shared object
    "The crash was due to ice on the wings.",                                       # nothing left without the cause
    "A penny dropped from the Empire State Building reaches sufficient speed to crack human bone.",
    "Did the mayor resign and leave the country?",
    "The vaccine is not safe and effective.",
    "The bridge is no longer safe and open to traffic.",
    "Vaccines are no longer free and available to everyone.",
    # A limit at the end may hold for both adjectives.
    "Guns are legal and cheap in Texas.",
    "Marijuana is legal and widely sold in Canada.",
    "Marijuana is legal and sold in Canada.",
    "Thalidomide is safe and effective for leprosy patients.",
    "Aspirin is safe and effective only in low doses.",
    "Vaccines are safe and effective until they expire.",
    "Bananas are radioactive and dangerous when eaten in large amounts.",
    "The drug relieves pain and lowers fever when it is taken with food.",
    # A word before the first verb or adjective may hold for the next one too.
    "The senator probably took bribes in 2010 and lied to Congress about it.",
    "The mayor has apparently resigned from office and fled the country.",
    "The mayor likely resigned from office and fled the country.",
    "The mayor is likely corrupt and incompetent.",
    "The patient was nearly blind and deaf.",
    "The dam nearly collapsed in 2017 and killed thousands of people.",
    "The pill only reduces fever and relieves pain.",
    "Electric cars are less reliable and efficient than petrol cars.",
    "The moon is as big and heavy as the Earth.",
    "The Earth is flat and encased in a dome, according to flat-earthers.",
    "The mayor resigned in May and no councillor voted for the budget and supported the plan.",
    "The road is due to open in June.",
    # Whose statement it is, or when it holds, said between the subject and its verb.
    "The senator, according to prosecutors, took bribes in 2010 and lied to Congress.",
    "The company, former staff say, dumped chemicals in the river for ten years and lied to inspectors about it.",
    "The hospital, according to a leaked memo, turned away 200 patients in January and falsified its waiting times.",
    "The drug, when taken daily, lowers blood pressure and prevents strokes.",
    "The company dumped chemicals in the river for ten years, former staff say, and lied to inspectors about it.",
    "The hospital turned away 200 patients in January, a leaked memo says, and falsified its waiting times.",
    "The senator took bribes in 2010, prosecutors say, and lied to Congress.",
    "The senator took bribes in 2010, as prosecutors say, and lied to Congress.",
    "The senator took bribes in 2010, a report found, and lied to Congress.",
    # The same when the next statement has a subject of its own.
    "The hospital, according to a leaked memo, turned away 200 patients in January and managers falsified its waiting times.",
    "The company, former staff say, dumped chemicals in the river for ten years and its boss lied to inspectors.",
    "The school, parents claim, ignored bullying for years and teachers destroyed the records.",
    "The company dumped chemicals in the river for ten years, former staff say, and its boss lied to inspectors.",
    # A limit after the last statement that the parser gives to the first.
    "Diet soda causes weight gain and raises blood sugar, but only in mice.",
    "Diet soda causes weight gain and raises blood sugar, although the evidence is weak.",
    # "may have", "appears to" and "was" hold for the next verb too.
    "The senator may have taken bribes in 2010 and lied to Congress about it.",
    "Russia may have hacked the party in 2016 and leaked its emails.",
    "The senator may have taken bribes in 2010 and went to prison for it.",
    "The mayor appears to have resigned in May and left the city.",
    "Greta Thunberg was arrested in Germany and deported to Sweden.",
    "The boy was kidnapped in Mexico and sold to a gang.",
    "The bridge has not collapsed in the storm and been closed by police.",
    "Israel struck Iran in June and Iran fired missiles at Israel and closed the Strait of Hormuz.",     # misparsed by spaCy
    "The mayor resigned. She left the country and sold her house.",
    "The Earth is flat.", "Flat Earth", "", "   ",
])
def test_a_claim_that_cannot_be_split_safely_stays_whole(claim):
    assert split_claim(claim) == WHOLE


def test_a_long_list_of_statements_stays_whole():
    # Bounded NLI work; dropping the extra parts would leave them unjudged.
    claim = "The city opened a park, closed a school, built a bridge, sold a library and bought a stadium."
    assert split_claim(claim) == WHOLE


# Two joined statements with one shared subject, and with a subject each: (subject, first verb phrase, second statement).
JOINED = [
    ("The senator", "took bribes in 2010", "lied to Congress"),
    ("The company", "dumped chemicals in the river for ten years", "lied to inspectors about it"),
    ("The army", "shelled a school on Sunday", "soldiers hid the bodies"),
    ("The hospital", "turned away 200 patients in January", "falsified its waiting times"),
    ("The mayor", "sold the park in 2019", "his brother kept the money"),
    ("The regulator", "ignored warnings about the reactor", "it buried the inspection files"),
    ("The football club", "paid the referee before the final", "wiped the security footage"),
]
SOURCES = ["prosecutors say", "former staff said", "parents claim", "a court heard", "a report found", "local media report",
           "leaked emails reveal", "sources told Reuters", "as critics allege", "it is claimed", "according to a leaked memo",
           "in the view of critics", "the BBC has learned", "police believe", "a study suggests", "documents show",
           # none of these ends in a word the splitter knows
           "per court filings", "apparently", "a leaked recording proves", "rumour has it", "at least on paper", "in prosecutors' words",
           # a name after a name or date looks like "Paris, France"
           "NATO estimates", "Amnesty International notes", "Reuters estimates", "said the Guardian"]


@pytest.mark.parametrize("before, after", [(", ", ", "), (" – ", " – "), (" — ", " — "), (" - ", " - "), (" (", ") ")])
def test_a_source_named_in_passing_is_never_lost(before, after):
    lost = []
    for subject, first, second in JOINED:
        assert split_claim(f"{subject} {first} and {second}.").parts, "without a source the claim splits"
        for source in SOURCES:
            aside = f"{before}{source}{after}"
            for claim in (f"{subject}{aside}{first} and {second}.", f"{subject} {first}{aside}and {second}.",
                          f"{subject} {first} and {second}{aside.rstrip(', –—-')}."):
                lost += [(claim, part) for part in split_claim(claim).parts if source not in part]
    assert not lost


@pytest.mark.parametrize("statement, rest", [
    ("Vaccines cause autism in children", " because of heavy metals"), ("Prices rose in May", " due to a strike"),
    ("The Earth is flat", " and encased in a dome"), ("The water is unsafe", " and polluted with lead"),
])
def test_a_source_is_not_lost_from_a_cause_or_an_adjective_either(statement, rest):
    assert split_claim(f"{statement}{rest}.").parts, "without a source the claim splits"
    claims = [(source, claim) for source in SOURCES for left, right in ((", ", ","), (" – ", " –"), (" (", ")"))
              for claim in (f"{statement}{left}{source}{right}{rest}.", f"{statement}{rest}{left}{source}{right.strip(', –')}.")]
    assert not [(claim, part) for source, claim in claims for part in split_claim(claim).parts if source not in part]
