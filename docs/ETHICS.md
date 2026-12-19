# Ethics and responsible use

## Real people in the source data

WildTrack records real pedestrians in a public outdoor space. The CAVE-D authors did not film anyone
and do not redistribute any WildTrack image, crop or video. The release contains only what is needed to
run the benchmark without pixels:

- person boxes, ground positions and the anonymous identity numbers that come with the WildTrack
  annotations;
- appearance labels per identity (upper- and lower-body colour, bag type, hat), made by two annotators
  from crops of the original dataset;
- answers of vision-language models to yes/no questions about crops, and short model-generated text
  descriptions of crops (for the free-text baseline). The descriptions describe clothing and visible
  belongings; they were generated automatically and were not reviewed one by one.

No names, faces, biometric templates or image embeddings are released. Anyone who wants the crops must
obtain WildTrack from its owners and accept its terms; `scripts/rebuild_crops.py` then recreates the
crops locally.

## Misuse risk

The benchmark's task, finding the zone where a described person stands across several cameras, is
close to cross-camera person search. The same data and code could be used to study or build systems
that track people across cameras or over time. The authors consider the added risk small, because the
release contains no pixels, covers one scene and a few minutes of footage, and the best on-device judges
are far from reliable (false-positive rate 0.42 or more at a true-positive rate of 0.8). Still:

- Do not use the data or code to identify, re-identify or track real people, or to build surveillance
  systems.
- Do not try to link WildTrack identities to real persons or to other datasets.
- Do not combine the appearance labels or descriptions with other sources to profile individuals.

Appearance descriptions can encode stereotypes; the labels were restricted to clothing colour, bag and
hat on purpose, and contain no gender, age, ethnicity or other sensitive attributes.

## Devices and experimenters

The device logs come from the authors' own devices. Before release they were checked field by field;
they hold device ids 0–3 and model classes, OS versions and hardware model codes, but no device names,
serial numbers, UDIDs, user names, paths or locations. The Xcode project ships with a placeholder bundle
identifier and no signing team.

## Models

The model answers were produced with publicly released models under their licences (Qwen3-VL:
Apache 2.0; LFM2.5-VL: LFM Open License v1.0; FastVLM: Apple Machine Learning Research Model licence,
research use only). The FastVLM answer files inherit the research-only restriction.

## Reporting problems

If you find personal information in the release or a use that worries you, open an issue in the code
repository or write to the contact address in MAINTENANCE.md. Affected files will be removed or fixed.
