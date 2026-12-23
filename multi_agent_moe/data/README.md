# data/ — inputs for the multi-agent MoE project

| Folder / file | What | In git? |
|---|---|---|
| `input_image_reference/` | three Venice photos you supplied, used for the step-by-step walkthrough (behaviour only: no labels) | yes |
| `coco_sample/sample.json` | the **real open-source** evaluation sample: 59 COCO val2017 vehicle objects (id, box, category, colour, the human captions it came from) | yes (small json) |
| images and annotation files | downloaded on demand into `MAMOE_DATA_CACHE` (default `~/mamoe_data_cache`), outside the repository | **no** |

## Real data, no synthetic items

```bash
python -m mamoe dataset build          # picks the sample, downloads only the ~59 images + the annotation zip (253 MB, once), draws the audit sheet
python -m mamoe eval --coco --detector --threads 4     # end-to-end: boxes from the real YOLOX detector
python scripts/coco_stats.py           # 95 % Wilson intervals + exact McNemar tests
python scripts/make_realdata_figure.py # docs/diagrams/fig12_real_data_result.png
```

Settings live in `configs/default.yaml` under `dataset:` (categories, sample size, seed, minimum box size, cache dir).
**huggingface.co is never contacted**: `source: huggingface` is refused unless `allow_huggingface: true`, and no loader exists for it.
To use only your own pictures, set `source: local_folder` (behaviour only, no accuracy).

## How the colour label is made (silver standard)

COCO has boxes and five human captions per image, but no per-object colour field. An object gets a colour label only if

1. it is the only non-crowd instance of its class in the image (so the caption's noun refers to it),
2. at least two captions name the **same single colour directly before that noun** ("a red double decker bus"),
3. no caption names a different colour or two colours for that noun ("red and white bus" is dropped).

Gray and silver are accepted as equivalent. Labels are noisy (a caption may describe another object, or a colour seen in shade): `docs/diagrams/coco_sample_audit.png`
shows 30 crops with their labels so you can check them by eye. Treat accuracy differences of one or two items as noise.

## Why not COCO-Attributes?

It was the first choice (crowd-sourced attributes for COCO objects). Its 1.2 GB annotation file was downloaded and inspected: **it contains 204 attributes
and none of them is a colour** (nothing like red, black or blue), so it cannot label colour. The file was deleted.

## Licences

COCO annotations: CC BY 4.0. COCO images come from Flickr and carry their own licences: **do not redistribute them**; this repository stores none.
