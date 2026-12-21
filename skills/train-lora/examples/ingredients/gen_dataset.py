# /// script
# requires-python = ">=3.10"
# dependencies = []
# ///
"""A toy dataset that shows how to build one: recipe ingredient lines -> JSON.

Three habits worth copying into a real dataset:

1. Each builder makes the question and its label from the same state, so the label is
   right by construction and never needs a larger model or a reviewer to supply it.
2. Each rule has a control: a row that looks alike but must NOT trigger it. Without the
   control, the model learns the trigger word instead of the rule.
3. What varies at run time varies per row. Here the list of allowed units is sampled for
   every row, so the model has to read it instead of memorising one list.

  uv run gen_dataset.py --rows 600 --seed 1 --out train.jsonl
  uv run gen_dataset.py --rows 150 --seed 2 --out eval.jsonl --avoid train.jsonl
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

HERE = Path(__file__).resolve().parent

UNITS = {"cup": "cups", "tablespoon": "tablespoons", "teaspoon": "teaspoons", "gram": "grams",
         "kilogram": "kilograms", "millilitre": "millilitres", "litre": "litres", "pinch": "pinches",
         "can": "cans", "clove": "cloves", "slice": "slices", "bunch": "bunches", "sprig": "sprigs",
         "stick": "sticks", "packet": "packets", "jar": "jars"}
ITEMS = ["flour", "sugar", "butter", "olive oil", "milk", "rice", "lentils", "tomato paste", "yoghurt",
         "garlic", "ginger", "cumin seeds", "black pepper", "salt", "honey", "soy sauce", "chickpeas",
         "coconut milk", "basil", "parsley", "cheddar", "bread", "vanilla extract", "cocoa powder",
         "oats", "spinach", "mustard", "vinegar", "paprika", "cinnamon"]
COUNTABLE = ["egg", "onion", "carrot", "lemon", "potato", "tomato", "banana", "apple", "lime", "courgette"]
NUMBERED_ITEMS = ["7-spice blend", "5-grain mix", "3-bean salad", "00 flour", "12-month cheddar",
                  "5-spice powder", "9-grain bread", "3-cheese blend", "4-berry jam", "10-year balsamic"]
NO_AMOUNT = ["{item}, to taste", "{item} to taste", "some {item}", "a little {item}", "{item}, as needed",
             "{item}, for serving", "{item} for garnish"]
NOTES_AFTER = ["finely chopped", "diced", "melted", "at room temperature", "sifted", "peeled", "rinsed"]
NOTES_PAREN = ["large", "small", "ripe", "optional", "packed"]
FRACTIONS = {"1/2": 0.5, "1/4": 0.25, "3/4": 0.75, "1/3": 0.333, "2/3": 0.667, "1/8": 0.125}


def _plural(unit: str, quantity: float) -> str:
    return unit if quantity <= 1 else UNITS[unit]


def b_unit(rng, units):
    """Plain amount, unit from the allowed list."""
    unit, quantity, item = rng.choice(units), rng.randint(1, 12), rng.choice(ITEMS)
    return f"{quantity} {_plural(unit, quantity)} {item}", {"quantity": quantity, "unit": unit, "item": item}


def b_unit_not_allowed(rng, units):
    """Control for b_unit: the unit word is NOT in this row's list, so it belongs to the item."""
    missing = [u for u in UNITS if u not in units]
    if not missing:
        return b_unit(rng, units)
    unit, quantity, item = rng.choice(missing), rng.randint(2, 9), rng.choice(ITEMS)
    word = UNITS[unit]
    return f"{quantity} {word} {item}", {"quantity": quantity, "unit": None, "item": f"{word} {item}"}


def b_fraction(rng, units):
    unit, item = rng.choice(units), rng.choice(ITEMS)
    text, value = rng.choice(sorted(FRACTIONS.items()))
    return f"{text} {unit} {item}", {"quantity": value, "unit": unit, "item": item}


def b_mixed_number(rng, units):
    unit, item, whole = rng.choice(units), rng.choice(ITEMS), rng.randint(1, 4)
    text, value = rng.choice(sorted(FRACTIONS.items()))
    return (f"{whole} {text} {UNITS[unit]} {item}",
            {"quantity": round(whole + value, 3), "unit": unit, "item": item})


def b_count(rng, units):
    """No unit at all: '3 eggs'."""
    quantity, item = rng.randint(1, 8), rng.choice(COUNTABLE)
    shown = item if quantity == 1 else (item + "es" if item.endswith(("o", "sh")) else item + "s")
    return f"{quantity} {shown}", {"quantity": quantity, "unit": None, "item": shown}


def b_no_amount(rng, units):
    item = rng.choice(ITEMS)
    return rng.choice(NO_AMOUNT).format(item=item), {"quantity": None, "unit": None, "item": item}


def b_note(rng, units):
    unit, quantity, item = rng.choice(units), rng.randint(1, 6), rng.choice(ITEMS)
    if rng.random() < 0.5:
        line = f"{quantity} {_plural(unit, quantity)} {item}, {rng.choice(NOTES_AFTER)}"
    else:
        line = f"{quantity} {_plural(unit, quantity)} {item} ({rng.choice(NOTES_PAREN)})"
    return line, {"quantity": quantity, "unit": unit, "item": item}


def b_numbered_item(rng, units):
    """The item's own number is not the amount."""
    unit, quantity, item = rng.choice(units), rng.randint(1, 5), rng.choice(NUMBERED_ITEMS)
    return f"{quantity} {_plural(unit, quantity)} {item}", {"quantity": quantity, "unit": unit, "item": item}


def b_numbered_item_no_amount(rng, units):
    """Control for b_numbered_item: only the item's number is present, so there is no amount."""
    item = rng.choice(NUMBERED_ITEMS)
    return rng.choice(NO_AMOUNT).format(item=item), {"quantity": None, "unit": None, "item": item}


BUILDERS = [(b_unit, 5), (b_unit_not_allowed, 3), (b_fraction, 3), (b_mixed_number, 2), (b_count, 3),
            (b_no_amount, 2), (b_note, 3), (b_numbered_item, 2), (b_numbered_item_no_amount, 1)]


def make_row(rng: random.Random, template: str) -> dict:
    units = sorted(rng.sample(sorted(UNITS), rng.randint(5, 11)))
    builder = rng.choices([b for b, _ in BUILDERS], weights=[w for _, w in BUILDERS])[0]
    line, label = builder(rng, units)
    assert set(label) == {"quantity", "unit", "item"}, builder.__name__
    assert label["unit"] is None or label["unit"] in units, builder.__name__
    assert label["item"] and label["item"] in line, builder.__name__
    return {
        "category": builder.__name__[2:],
        "messages": [
            {"role": "system", "content": template.replace("{units}", ", ".join(units))},
            {"role": "user", "content": line},
            {"role": "assistant", "content": json.dumps(label, ensure_ascii=False)},
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate the toy ingredient dataset.")
    parser.add_argument("--rows", type=int, default=600)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--avoid", type=Path, help="skip questions that appear in this file (for a held-out set)")
    args = parser.parse_args()

    template = (HERE / "prompt.txt").read_text(encoding="utf-8").strip()
    avoid: set[str] = set()
    if args.avoid:
        with open(args.avoid, encoding="utf-8") as handle:
            avoid = {json.loads(line)["messages"][1]["content"] for line in handle if line.strip()}

    rng = random.Random(args.seed)
    rows, seen, attempts = [], set(avoid), 0
    while len(rows) < args.rows and attempts < args.rows * 200:
        attempts += 1
        row = make_row(rng, template)
        question = row["messages"][1]["content"]
        if question in seen:      # one question, one row: a repeat could also carry a different unit list
            continue
        seen.add(question)
        rows.append(row)

    with open(args.out, "w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"wrote {len(rows)} rows to {args.out}")
    if len(rows) < args.rows:
        print(f"WARNING: only {len(rows)} distinct questions exist for these settings; asked for {args.rows}")


if __name__ == "__main__":
    main()
