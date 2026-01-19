# Importing Wikipedia Biographies

The Historical Absence pipeline supports transitioning from synthetic "mock" data to real-world archival datasets. This guide explains how to structure your Wikipedia biography downloads for the pipeline.

## 1. Automated Acquisition (Recommended)

You can now automatically fetch biographies by name using the `wikipedia_downloader.py` tool.

### Usage

#### Single-category (Legacy)

```bash
python src/wikipedia_downloader.py --category female_biographies --names "Marie Curie, Ada Lovelace"
```

#### Multi-category (Recommended)

You can now build your entire contrastive dataset in one command:

```bash
# Simultaneous command-line names
python src/wikipedia_downloader.py --male_names "Albert Einstein" --female_names "Marie Curie"

# Simultaneous file-based lists (one name per line)
python src/wikipedia_downloader.py --male_file data/men.txt --female_file data/women.txt
```

You can also mix and match, e.g., using a file for one category and CLI for another.

## 2. Manual Directory Structure

- Each biography should be saved as an individual `.txt` file.
- Use UTF-8 encoding.
- Ensure the text is cleaned of Wikipedia-specific markdown/markup (plain text is best).

## 3. Recommended Balance

For a valid contrastive analysis:

- **Balance counts**: Aim for an equal number of male and female biographies (e.g., 500 each).
- **Match context**: Try to select biographies from the same era or field (e.g., "19th Century Scientists") to ensure the neural features identified are truly group-specific and not just "field-specific."

## 4. Triggering the Load

Once your files are in place, simply run:

```bash
python src/setup_historical.py
```

The script will detect the `data/raw` directories, load your files, and create a processed HuggingFace dataset at `data/biography_corpus`.

## 5. Next Steps

After generating the dataset, follow the standard benchmarking workflow:

1. `python src/train_sae_history.py` (Train on the "Dominant" group)
2. `python src/find_absence.py` (Discover missing features in the "Marginalized" group)
