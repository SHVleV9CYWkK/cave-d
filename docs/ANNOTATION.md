# Identity attribute annotation

Attributes are labelled once per identity, by two annotators working independently. They are
never produced by a vision-language model (that would make the evaluation circular). Labels do not depend on the
person detector, so the material is built from the ground-truth-box candidates, which contain
every identity.

## Material

```bash
CA=".venv/bin/python -m cave_analysis"
$CA candidates --dataset wildtrack --root data/wildtrack/raw/Wildtrack --zones data/wildtrack/zones.json \
               --gt-boxes --out-dir data/wildtrack
$CA labels packet --candidates data/wildtrack/candidates.jsonl --out data/wildtrack/labels --dataset wildtrack
```

`labels packet` writes `labels/sheets/` (one contact sheet per identity) and one folder per
annotator, `labels/packet_A/` and `labels/packet_B/`, each with the sheets, an empty
`identity_attrs_<A|B>.csv`, `manifest.js` and `label_tool.html`. A contact sheet shows up to
8 crops of the identity, its most visible views (`labels.visibility`: tall boxes, not covered
by people closer to the camera, not cut by the image border), at most 2 per camera, spread
over time.

| Dataset | Identities | Crops per sheet |
|---|---|---|
| WildTrack | 313 | ≤ 8 |

The contact sheets contain dataset pixels and are not released; the labels, the two annotators' raw
labels, the disagreements and their adjudication are (`data/wildtrack/labels/`).

## Labelling

Open `label_tool.html` in a desktop browser (double-click; no network access is needed). For
each identity choose one value per attribute and export the CSV at the end (and from time to
time as a backup; progress is also kept in the browser). The two annotators work alone and do
not compare notes before both CSVs are complete.

| Attribute | Values | Rule |
|---|---|---|
| `upper` | black, white, gray, red, blue, green, yellow, brown, pink, purple, orange, beige | Dominant colour of the outermost upper-body garment as seen in most views (an open jacket counts if it covers most of the torso). A one-piece dress gives the same colour for `upper` and `lower` |
| `lower` | same colours | Dominant colour of trousers, shorts or skirt. Light and dark jeans are blue unless they look black or gray |
| `bag` | none, backpack, handbag, shoulder bag | backpack: carried on the back with shoulder straps; handbag: held in the hand or on the forearm; shoulder bag: single strap over the shoulder or across the body (messenger, tote on the shoulder). Several bags: the largest. `none` only if the bag area is clearly visible in some view |
| `hat` | no, yes | yes: any headwear covering the top of the head (cap, beanie, hat, helmet, hood worn up) |

Colour groups: gray includes silver and charcoal that is not black; beige includes khaki, tan
and cream; brown includes dark tan and camel; purple includes violet; navy that cannot be told
from black is black.

Use `unknown` when the value cannot be decided from any view (too small, occluded, the views
show different people, or two colours are equally dominant). The person to label is the one
centred in each crop; if a few crops show someone else, follow the majority of the clear views.

## Agreement and adjudication

```bash
D=data/wildtrack
$CA labels agree --a $D/labels/identity_attrs_A.csv --b $D/labels/identity_attrs_B.csv --out $D/labels
$CA labels adjudicate --disagreements $D/labels/disagreements.csv --out $D/labels/adjudication
# open adjudication/adjudicate_tool.html, decide every disagreement (both annotators together,
# or a third person), Export CSV → $D/labels/disagreements_adjudicated.csv
$CA labels merge --a $D/labels/identity_attrs_A.csv --b $D/labels/identity_attrs_B.csv \
                 --adjudicated $D/labels/disagreements_adjudicated.csv --out $D/labels/identity_attrs.csv
```

`agree` rejects values outside the vocabulary and reports Cohen's κ and raw agreement per
attribute (docs/records/data_prep.md gives the values). The adjudication page shows one identity at a time
with only its disputed attributes; both annotators' values are marked without saying who chose
which, and any other value may be chosen. In `merge`, agreed values are kept, adjudicated values
replace disagreements, and anything else becomes `unknown` (never used in a query).
