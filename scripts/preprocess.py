"""
Preprocess PDF: extract tables with pdfplumber and write CSV.
Usage:
  python scripts/preprocess.py --input data/input.pdf --output data/processed.csv

If tables are found, they are concatenated and written to CSV. If no tables
are found the script will extract plain text to `data/raw_text.txt`.
"""
import argparse
import os
import pdfplumber
import pandas as pd


def extract_tables_from_pdf(pdf_path):
    tables = []
    with pdfplumber.open(pdf_path) as pdf:
        for page in pdf.pages:
            page_tables = page.extract_tables()
            for t in page_tables:
                # Convert table (list of rows) to DataFrame if valid
                if t and any(any(cell is not None and str(cell).strip() for cell in row) for row in t):
                    df = pd.DataFrame(t)
                    tables.append(df)
    return tables


def save_raw_text(pdf_path, out_txt):
    texts = []
    with pdfplumber.open(pdf_path) as pdf:
        for page in pdf.pages:
            texts.append(page.extract_text() or "")
    with open(out_txt, "w", encoding="utf-8") as f:
        f.write("\n\n".join(texts))


def normalize_tables(tables):
    # Heuristic: treat first non-null row as header if repeated shape
    dfs = []
    for df in tables:
        # Drop rows that are all None/empty
        df = df.dropna(how='all')
        # Convert all cells to string and strip
        df = df.applymap(lambda x: str(x).strip() if x is not None else "")
        # If first row looks like header (no numeric data) set as header
        header = df.iloc[0].tolist()
        if any(h == '' for h in header):
            # fallback: keep as-is
            dfs.append(df)
        else:
            df.columns = header
            df = df.iloc[1:]
            dfs.append(df.reset_index(drop=True))
    return dfs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', required=True, help='Input PDF file path')
    parser.add_argument('--output', required=True, help='Output CSV path for processed data')
    args = parser.parse_args()

    os.makedirs(os.path.dirname(args.output), exist_ok=True)

    tables = extract_tables_from_pdf(args.input)
    if not tables:
        raw_txt = os.path.splitext(args.output)[0] + '_raw.txt'
        print('No tables found in PDF. Saving extracted text to', raw_txt)
        save_raw_text(args.input, raw_txt)
        return

    dfs = normalize_tables(tables)

    # Try to unify columns by outer join
    try:
        df_all = pd.concat(dfs, axis=0, ignore_index=True, sort=False)
    except Exception:
        df_all = pd.DataFrame()
        for d in dfs:
            df_all = pd.concat([df_all, d], ignore_index=True, sort=False)

    df_all.to_csv(args.output, index=False)
    print('Saved processed table data to', args.output)


if __name__ == '__main__':
    main()
