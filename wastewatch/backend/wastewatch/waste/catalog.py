"""Waste item catalogue for Hajj / Makkah: item names (Arabic + English) and bins.

Each item lists one or more English text prompts for the open-vocabulary
detector. All prompts of an item map back to that item, so synonyms improve
recall without changing what is reported.

Bins follow a four-stream scheme:
    recyclable  - clean plastic, metal, paper/cardboard, glass
    organic     - food and plant waste
    general     - mixed / contaminated / non-recyclable waste
    hazardous   - sharps, batteries, medical waste (needs separate handling)

The bin is a sorting suggestion from the item type alone; contamination
(e.g. a bottle full of food) can change the correct bin.
"""
from __future__ import annotations

BINS = {
    "recyclable": {"ar": "قابل لإعادة التدوير", "en": "Recyclable", "color": "#2563EB"},
    "organic": {"ar": "عضوي / بقايا طعام", "en": "Organic / food", "color": "#16A34A"},
    "general": {"ar": "نفايات عامة", "en": "General waste", "color": "#6B7280"},
    "hazardous": {"ar": "خطرة", "en": "Hazardous", "color": "#DC2626"},
}
# Not a bin: shown when the object was located but could not be named.
REVIEW = {"ar": "يحتاج مراجعة", "en": "Needs review", "color": "#DC2626"}

# id, Arabic name, English name, bin, material, English prompts
ITEMS = [
    # Recyclable
    ("plastic_bottle", "قارورة بلاستيك", "Plastic bottle", "recyclable", "plastic",
     ["plastic bottle", "water bottle"]),
    ("zamzam_container", "جالون / عبوة زمزم", "Water jerrycan", "recyclable", "plastic",
     ["plastic water jug", "jerrycan"]),
    ("bottle_cap", "غطاء قارورة", "Bottle cap", "recyclable", "plastic",
     ["bottle cap"]),
    ("can", "علبة معدنية (ألمنيوم)", "Aluminium can", "recyclable", "metal",
     ["aluminum can", "soda can", "drink can"]),
    ("glass_bottle", "قارورة زجاج", "Glass bottle", "recyclable", "glass",
     ["glass bottle"]),
    ("cardboard", "كرتون", "Cardboard box", "recyclable", "paper",
     ["cardboard box", "cardboard"]),
    ("paper", "ورق", "Paper", "recyclable", "paper",
     ["paper sheet", "newspaper", "brochure"]),
    ("plastic_cup", "كوب بلاستيك", "Plastic cup", "recyclable", "plastic",
     ["plastic cup"]),
    ("plastic_container", "علبة بلاستيك", "Plastic container", "recyclable", "plastic",
     ["plastic food container", "plastic tub"]),
    # Organic
    ("food", "بقايا طعام", "Food leftovers", "organic", "organic",
     ["food leftovers", "rice", "bread"]),
    ("fruit_peel", "قشر فواكه", "Fruit peel", "organic", "organic",
     ["banana peel", "fruit peel", "orange peel"]),
    ("dates", "تمر / نوى تمر", "Dates", "organic", "organic",
     ["dates fruit"]),
    # General (non-recyclable or usually contaminated)
    ("plastic_bag", "كيس بلاستيك", "Plastic bag", "general", "plastic",
     ["plastic bag", "shopping bag"]),
    ("garbage_bag", "كيس نفايات", "Garbage bag", "general", "mixed",
     ["garbage bag", "black trash bag"]),
    ("litter", "نفايات غير محددة", "Unidentified litter", "general", "mixed",
     ["trash", "litter"]),
    ("paper_cup", "كوب ورقي", "Paper cup", "general", "mixed",
     ["paper cup", "coffee cup"]),
    ("foam_container", "علبة فلين", "Foam food container", "general", "foam",
     ["styrofoam food container", "foam box"]),
    ("food_wrapper", "غلاف وجبة / سناك", "Snack wrapper", "general", "mixed",
     ["snack wrapper", "chips bag", "candy wrapper"]),
    ("tissue", "مناديل", "Tissue", "general", "paper",
     ["tissue paper", "napkin"]),
    ("straw", "مصاصة", "Straw", "general", "plastic",
     ["drinking straw"]),
    ("plastic_cutlery", "ملاعق وشوك بلاستيك", "Plastic cutlery", "general", "plastic",
     ["plastic spoon", "plastic fork"]),
    ("pen", "قلم", "Pen", "general", "mixed",
     ["pen", "ballpoint pen"]),
    ("cigarette", "عقب سيجارة", "Cigarette butt", "general", "mixed",
     ["cigarette butt", "cigarette"]),
    ("sandal", "نعال", "Sandal / slipper", "general", "mixed",
     ["sandal", "slipper"]),
    ("umbrella", "مظلة", "Umbrella", "general", "mixed",
     ["umbrella"]),
    ("textile", "قماش / إحرام", "Cloth / textile", "general", "textile",
     ["cloth", "towel"]),
    # Hazardous
    ("razor", "شفرة / موس حلاقة", "Razor blade", "hazardous", "metal",
     ["razor", "razor blade"]),
    ("battery", "بطارية", "Battery", "hazardous", "battery",
     ["battery"]),
    ("syringe", "حقنة", "Syringe", "hazardous", "medical",
     ["syringe"]),
    ("face_mask", "كمامة", "Face mask", "hazardous", "medical",
     ["face mask", "surgical mask"]),
    ("medicine", "أدوية / شريط حبوب", "Medicine pack", "hazardous", "medical",
     ["pill blister pack", "medicine box"]),
]

CATALOG = [
    dict(id=i, ar=ar, en=en, bin=b, material=m, prompts=list(p))
    for i, ar, en, b, m, p in ITEMS
]
BY_ID = {item["id"]: item for item in CATALOG}


def prompt_table():
    """Return (prompts, prompt_index -> item id) for the open-vocabulary model."""
    prompts, owners = [], []
    for item in CATALOG:
        for prompt in item["prompts"]:
            prompts.append(prompt)
            owners.append(item["id"])
    return prompts, owners


def unidentified() -> dict:
    """Description for a located object that could not be named."""
    return dict(item_id="unidentified", name_ar="جسم غير محدد", name_en="Unidentified object",
                material="unknown", bin="review", bin_ar=REVIEW["ar"], bin_en=REVIEW["en"],
                bin_color=REVIEW["color"], recyclable=None)


def describe(item_id: str) -> dict:
    """Public description of an item with its bin labels."""
    item = BY_ID[item_id]
    bin_info = BINS[item["bin"]]
    return dict(item_id=item_id, name_ar=item["ar"], name_en=item["en"],
                material=item["material"], bin=item["bin"],
                bin_ar=bin_info["ar"], bin_en=bin_info["en"], bin_color=bin_info["color"],
                recyclable=item["bin"] == "recyclable")
