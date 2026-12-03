"""Fixed synthetic study scenes. Each column is one language, each row one use case."""
LANGUAGES = ("en", "hi", "mr", "mixed")
DRAFTS = {
    "sequence": (
        "Sita gave Hari the pass. Hari hid it to protect Sita.",
        "सीता ने हरि को पास दिया। हरि ने सीता को बचाने के लिए पास छिपा दिया।",
        "सीताने हरीला पास दिला. हरीने सीताला वाचवण्यासाठी पास लपवला.",
        "Sita ne Hari ko pass diya. Hari ne Sita ko bachane ke liye pass chhupaya."),
    "character": (
        "Asha defended Noor. Noor refused to speak for Asha.",
        "आशा ने नूर का बचाव किया। नूर ने आशा के लिए बोलने से मना किया।",
        "आशाने नूरची बाजू घेतली. नूरने आशासाठी बोलण्यास नकार दिला.",
        "Asha ne Noor ka saath diya. Noor ne Asha ke liye bolne se mana kiya."),
    "wording": (
        "Ira waited in the rain. The steps echoed again.",
        "इरा बारिश में रुकी रही। कदमों की आहट फिर गूँजी।",
        "इरा पावसात थांबली. पुन्हा पावलांचा आवाज घुमला.",
        "Ira baarish mein ruki rahi. Kadmon ki aahat phir goonji."),
    "delayed": (
        "Zoya promised to keep the photograph safe until dawn.",
        "ज़ोया ने सुबह तक तस्वीर सँभालने का वादा किया।",
        "झोयाने पहाटेपर्यंत फोटो जपण्याचे वचन दिले.",
        "Zoya ne subah tak tasveer sambhalne ka vaada kiya."),
    "ending": (
        "Nikhil returned the medal. The crowd fell silent.",
        "निखिल ने पदक लौटा दिया। भीड़ शांत हो गई।",
        "निखिलने पदक परत केले. गर्दी शांत झाली.",
        "Nikhil ne medal lauta diya. Bheed chup ho gayi."),
}
PAYOFF = dict(zip(LANGUAGES, (
    "Zoya turned the photograph over at dawn.", "ज़ोया ने सुबह तस्वीर पलटी।",
    "झोयाने पहाटे फोटो उलटला.", "Zoya ne subah tasveer palti."), strict=True))
REFERENCE = ("Reva gave Jai a ticket. Jai tore it in half.",
             "रेवा ने जय को टिकट दिया। जय ने टिकट फाड़ दिया।",
             "रेवाने जयला तिकीट दिले. जयने तिकीट फाडले.",
             "Reva ne Jai ko ticket diya. Jai ne ticket phaad diya.")
PAIRED = {lang: (DRAFTS["sequence"][i], REFERENCE[i]) for i,lang in enumerate(LANGUAGES)}


def cases():
    for kind, lines in DRAFTS.items():
        for lang, text, ref in zip(LANGUAGES, lines, REFERENCE, strict=True):
            yield lang, kind, text, ref


def usable(plan):
    review = plan.get("edit_review") or {}
    return bool(plan.get("replacement") and "repeated_direction" in review and not
                (plan.get("requires_revision") or review["repeated_direction"]))
