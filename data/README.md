# Own phone test set (`data/test_phone/`)

339 photos of 10 fruit classes, all taken by me with my phone (Redmi Note 8 Pro) on 2026-12-19 and 2026-12-20.
This folder is the **test set only**. It is never used for training, model selection, threshold choice
or temperature fitting; those use the validation splits in `data/splits/`.

Rebuild everything from the originals and the hand labels:

```
python scripts/build_test_set.py --raw raw-dataset --labels data/labels_manual.csv --out data/test_phone
python scripts/make_review_sheets.py      # optional: contact sheets with labels, for checking by eye
```

## How this test set was made

1. **Photos.** I bought 10 kinds of fruit and took pictures of them myself with my phone
   (Redmi Note 8 Pro) on 19–20 Dec 2026: in a shop (crates, bags, in my hand), at home in the evening
   (lamp, phone flash, torch), at home in daylight (windowsill) and outside (bench, snow, in my hand
   against sky and buildings).
2. **Sorting.** I sorted the photos into folders by condition and by fruit
   (e.g. `home/with_flash/kiwi/`, `outside/apple/on_snow/`). The fruit folder is the class label:
   I photographed one kind of fruit at a time, so I know the class of every photo.
3. **Setups.** I described my shooting setups (table, plate from the side, hand in front of the wall,
   black hoodie, plate on the chair, torch from the side, ...). These became the setup codes below.
4. **Script.** From my folder structure and setup descriptions, Claude wrote
   `scripts/build_test_set.py`. It copies the photos into `images/<class>/`, reads date and flash from EXIF,
   and builds `metadata.csv`. It stops with an error if a label is missing or if flash/torch labels
   disagree with the EXIF flash tag.
5. **Per-photo labels.** Claude looked at every photo one by one and pre-filled
   `setup`, `n_fruits`, `variety`, `other_class_visible` and `notes` in `labels_manual.csv`.
   I decided the unclear cases myself (all kiwis are normal brown kiwis; the red nets under the orange bags
   held oranges) and checked every row using the review sheets (`python scripts/make_review_sheets.py`).
6. **Privacy.** No GPS in EXIF, no faces (only my hands), no names, phone numbers or order numbers;
   EXIF in the copies is reduced to phone model, date and flash. The full-size originals
   (`raw-dataset/`) are not in the repo; I keep them to show at the defense.

## Files

```
data/
  labels_manual.csv               hand labels, one row per original photo (keyed by orig_path)
  test_phone/
    images/<class>/<image_id>.jpg long side 1280 px, EXIF orientation applied
    metadata.csv                  one row per photo: hand labels + automatic fields
```

The originals (4624×3472, full EXIF) stay local in `raw-dataset/` because they total ~1.3 GB.
`orig_sha256` is the hash of each original file, so every image in the repo can be matched to its original.
Pushed copies keep only Make, Model, DateTimeOriginal and Flash in EXIF. The originals contain no GPS data.

## Setup codes in `labels_manual.csv`

`labels_manual.csv` uses short codes in the `setup` column. The build script expands each code into the full
setup name and the `background`, `support` and `view` columns of `metadata.csv`.
The first letter is the condition: **L**amp, **F**lash folder (flash or torch), **D**aylight, **O**utside, **S**hop.
For L and D the number is the setup number from my shooting protocol.

| Code | Full name in `metadata.csv` | Meaning |
|---|---|---|
| L1 | lamp_1_topdown | Lamp: single fruit on the white tablecloth, top-down |
| L2 | lamp_2_topdown | Lamp: several fruits on the white tablecloth, top-down |
| L3 | lamp_3_plate_side | Lamp: single fruit on a plate, from the side |
| L4 | lamp_4_plate_side | Lamp: several fruits on a plate, from the side |
| L5 | lamp_5_hand | Lamp: fruit in hand, in front of the wall |
| L6 | lamp_6_hoodie | Lamp: single fruit on the black hoodie |
| L7 | lamp_7_hoodie | Lamp: several fruits on the black hoodie |
| L8 | lamp_8_plate_chair | Lamp: single fruit on a plate on the chair, almost horizontal view, wall behind |
| L9 | lamp_9_plate_chair | Lamp: several fruits on a plate on the chair, almost horizontal view, wall behind |
| Ft | flash_table | Phone flash: on the white tablecloth, top-down (t = table) |
| Fh | flash_hand | Phone flash: in hand, in front of the wall (h = hand) |
| Fk | flash_hoodie | Phone flash: on the black hoodie (k for hoodie, since h was taken) |
| Fp | torch_plate_chair | Torch: plate on the chair in the dark, torch from the side, slightly behind the camera (p = plate) |
| D1 | daylight_1_plate | Daylight: single fruit on a plate on the windowsill, top-down |
| D2 | daylight_2_plate | Daylight: several fruits on a plate on the windowsill, top-down |
| Ob | outside_bench | Outside: on the wooden bench |
| Os | outside_snow | Outside: on snow |
| Oh | outside_hand | Outside: in hand, looking slightly upward, sky and buildings behind |
| Sc | shop_crate | Shop: fruit in a crate |
| Sb | shop_bag | Shop: fruit in a plastic bag |
| Sh | shop_hand | Shop: fruit in hand |

Other columns in `labels_manual.csv`:
- `n_fruits`: single (1), several (2 to about 6), many (a full crate or pile)
- `variety`: apple red / green / yellow / mixed; grape green / dark / mixed; empty for other classes
  (all kiwis are the normal brown kind and all pears are red-blush, so these classes have no variety)
- `other_class_visible`: 1 if a fruit of another of the 10 classes is in the frame, else 0
- `notes`: free text for anything unusual

## Class counts

| apple | banana | grape | kiwi | lemon | orange | pear | persimmon | pomegranate | tangerine | total |
|---|---|---|---|---|---|---|---|---|---|---|
| 55 | 27 | 55 | 28 | 29 | 31 | 28 | 27 | 27 | 32 | 339 |

## Shooting protocol (`setup`)

| location | time | light | setup | background / support / view | n |
|---|---|---|---|---|---|
| home | evening | lamp | `lamp_1_topdown` single, `lamp_2_topdown` several | white_cloth / surface / top_down | |
| home | evening | lamp | `lamp_3_plate_side` single, `lamp_4_plate_side` several | white_cloth / plate / side | |
| home | evening | lamp | `lamp_5_hand` single | wall / hand / side | |
| home | evening | lamp | `lamp_6_hoodie` single, `lamp_7_hoodie` several | black_hoodie / surface / top_down | |
| home | evening | lamp | `lamp_8_plate_chair` single, `lamp_9_plate_chair` several | wall / plate / horizontal | 109 total |
| home | evening | flash | `flash_table` | white_cloth / surface / top_down | |
| home | evening | flash | `flash_hand` | wall / hand / side | |
| home | evening | flash | `flash_hoodie` | black_hoodie / surface / top_down | 37 total |
| home | evening | torch | `torch_plate_chair`: in the dark, torch from the side, slightly behind the camera | wall / plate / horizontal | 12 |
| home | day | daylight | `daylight_1_plate` single, `daylight_2_plate` several, on the windowsill | windowsill / plate / top_down | 28 |
| outside | day | daylight | `outside_bench` | bench / surface / side | 25 |
| outside | day | daylight | `outside_snow` | snow / surface / top_down | 24 |
| outside | day | daylight | `outside_hand`: looking slightly upward | sky_buildings / hand / upward | 11 |
| shop | evening | shop_light | `shop_crate` | shop_crate / crate / top_down | 40 |
| shop | evening | shop_light | `shop_bag` | shop_bag / bag / top_down | 25 |
| shop | evening | shop_light | `shop_hand` | shop / hand / side | 28 |

Flash vs torch is checked against the EXIF Flash tag. The build script stops if a `torch` photo has the flash
fired, or a `flash` photo does not.

## `metadata.csv` columns

| column | source | values |
|---|---|---|
| image_id | auto | `<class>_<nnn>` |
| path | auto | relative to `data/test_phone/` |
| label | folder | apple, banana, grape, kiwi, lemon, orange, pear, persimmon, pomegranate, tangerine |
| location | folder | home, outside, shop |
| time_of_day | EXIF hour | day (06–17 h), evening |
| light | folder + EXIF | lamp, flash, torch, daylight, shop_light |
| setup | hand label | see the shooting protocol |
| background, support, view | derived from setup | see the shooting protocol |
| n_fruits | hand label | single (1), several (2 to about 6), many (a full crate or pile) |
| variety | hand label | apple: red / green / yellow / mixed; grape: green / dark / mixed; empty for other classes |
| other_class_visible | hand label | 1 if a fruit of **another of the 10 classes** is visible, else 0 |
| group_id | auto | near-duplicate group: same class and setup, taken ≤ 20 s after the previous photo |
| taken_at, flash_fired, device | EXIF | |
| notes | hand label | free text for anything unusual |
| orig_path, orig_sha256, orig_width, orig_height | auto | link to the original file |

## Labeling rules

1. **One label per photo:** the class of the main fruit, meaning the one in focus, in the hand, or filling the frame.
   I photographed one class at a time, so the label is the class I bought and placed. It is never inferred from the image.
2. **Other classes in the frame** (e.g. oranges in a red net under a bag of lemons) do not change the label.
   These photos get `other_class_visible = 1`. Example: `lemon_` shop bag photos with the red net.
   Vegetables (onions, cucumbers) are not one of the 10 classes, so they are only mentioned in `notes`.
3. **Varieties stay in one class:** red/green/yellow apples are `apple`, green/dark grapes are `grape`,
   The variety goes in `variety`. Some brown kiwis look golden under flash/lamp light (`kiwi_004`, `kiwi_011`);
   they are still normal brown kiwis.
4. **Grapes:** one bunch = `single`, two bunches = `several`, a crate = `many`. Photos of 1–3 loose berries
   are kept and marked in `notes` ("single loose berries"); they are a hard but real case.
5. **Look-alike pairs:**
   - `tangerine` vs `orange`: tangerine is small, flattened at the poles, with thin loose peel, often with leaves;
     orange is larger and round, with thicker peel.
   - `persimmon` vs `tangerine` / `orange`: persimmon has a four-leaf calyx on top and smooth glossy skin without pores.
   - `pomegranate` vs `apple`: pomegranate has a crown-shaped calyx and leathery skin.
   - `pear` vs `apple`: pear narrows toward the stem.
6. **Text on packaging** (e.g. "Kiwi" on a net bag) is allowed and mentioned in `notes`.
7. **Unusable photos** (class not identifiable from the photo itself, e.g. fully hidden or heavily blurred) are removed,
   not guessed. None were removed so far.
8. **Near-duplicates:** burst shots share a `group_id`. The test set is not split, but burst shots are not fully
   independent, which makes the bootstrap CI slightly too narrow. This is a known limitation.
9. **Privacy:** no faces, names, phone numbers, receipts or car plates. Only my hands appear. Outside photos show
   generic apartment buildings, with no addresses or signs readable.

## History

- 2026-12-19/20: photos taken (shop and home evening on Dec 19–20 night; outside and daylight on Dec 20 morning).