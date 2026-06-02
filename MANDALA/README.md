# MANDALA

MANDALA is a benchmark for evaluating **multi-script table detection (MTD)** in document images. Existing table detection datasets are predominantly English-centric, often limiting the ability of models to generalize across diverse scripts and languages. MANDALA addresses this gap by providing a challenging evaluation benchmark spanning multiple languages, scripts, document types, and layouts.

The benchmark comprises **2,323 document pages** covering **18 languages** and **15 writing scripts**, including Bengali, Greek, Gujarati, Hindi, Japanese, Kannada, Khmer, Malayalam, Marathi, Odia, Persian, Punjabi, Russian, Tamil, Telugu, Thai, Ukrainian, and Urdu. The dataset contains a diverse collection of real-world documents such as textbooks, dictionaries, reports, forms, bills, and administrative records, featuring both simple and complex table layouts.

MANDALA is intended to facilitate research on multilingual document understanding and script-agnostic table detection by providing a challenging benchmark for evaluating the robustness and generalization capabilities of modern table detection systems.

## Dataset Resources

The MANDALA dataset resources are distributed as follows:

| Resource | Description |
|-----------|-------------|
| Images | Document page images used in the benchmark |
| Annotations | Table detection annotations in COCO JSON format |
| Sources | Source metadata and document provenance information |

### Downloads

| Resource | Link |
|-----------|------|
| Images | [Google Drive Folder](https://drive.google.com/drive/folders/1VwGXo1g9tA3hYxuhVRi_PICsErhjJpn2?usp=sharing) |
| Annotations | Available in this directory (`*.json`) |
| Sources | Available in this directory (`.xlsx`) |

## File Naming Convention

Each image in MANDALA follows the naming convention:

```text
<language-source>-<page_number>
```

where:

- The first three characters represent the language code (e.g., `hin`, `mar`, `guj`, `tam`, `tel`).
- The remaining characters before the hyphen identify the source document.
- The page number corresponds to the page extracted from the source document.
- The source identifier and page number are separated by a hyphen (`-`).

### Examples

```text
hin-a-001
hin-a-023
mar-a-105
tel-b-017
guj-d-056
```

In the above examples:

- `hin`, `mar`, `tel`, and `guj` denote the language.
- `a`, `b`, `c`, and `d` identify unique source documents within that language.
- The numeric suffix denotes the page number within the corresponding source document.

The accompanying source metadata file provides a mapping between each source identifier and its original document.
```
