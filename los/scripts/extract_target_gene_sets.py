#!/usr/bin/env python3
"""Extract enrichment-target gene lists from supplementary spreadsheets.

Sources (already downloaded to bsBSLMM/data/enrichment/):
- Morris 2019 Nat Genet supp tables 18-20 (prioritized BMD genes via TS / TWAS /
  coding / eQTL evidence) — `morris2019_supp_genes/41588_2018_302_MOESM3_ESM_supp_tables.xlsx`
- Al-Barghouthi 2022 eLife supp file 1, sheet 1c (TWAS+coloc significant BMD genes) —
  `albarghouthi2022_twas_coloc/elife-77285-supp1-v1.xlsx`
- Su 2024 Data 4 (regulatory-overlap) — already extracted to G_LOS-SV-BMD_data4_regulatory.txt
- Su 2024 Data 3 (TWAS overlap) — already extracted to G_LOS-SV-TWAS.txt

Outputs (one gene symbol per line, sorted unique):
- bsBSLMM/data/enrichment/morris2019_supp_genes/G_Morris-BMD.txt
- bsBSLMM/data/enrichment/albarghouthi2022_twas_coloc/G_BMD-TWAS-coloc.txt

Run via sbatch (never on login node):
    sbatch los/scripts/extract_target_gene_sets.batch
"""
import os
import re
import sys
from pathlib import Path

import pandas as pd

ROOT = Path('/path/to/bsBSLMM/data/enrichment')


def write_gene_list(genes, out_path, source_label, n_total_rows):
    genes_clean = sorted({g.strip() for g in genes if isinstance(g, str)
                          and g.strip()
                          and g.strip().upper() not in {'NA', 'NAN', 'NONE', '-', '.'}})
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, 'w') as f:
        f.write('\n'.join(genes_clean) + '\n')
    print(f'  → {out_path}')
    print(f'    {len(genes_clean)} unique genes (from {n_total_rows} rows in {source_label})')


def extract_morris():
    """Morris 2019 BMD-prioritized gene list.

    The Morris 2019 supp workbook stores the table TITLE in row 0; real
    headers are in row 1, data from row 2. So pass `header=1` when reading.

    Primary set: **Supp Table 9** — "Target genes implicated by both
    conditionally-independent SNPs (p<6.6e-9) AND log10BF >3 SNPs in 426,824
    UK Biobank participants." This is Morris's canonical prioritized BMD gene
    set (~2,500 genes) per the paper's Figure 4 and downstream enrichment
    analyses.

    Sensitivity sub-sets also extracted:
      - Table 17 (~130 genes): mouse-knockout follow-up genes
      - Table 21 (~22 genes): fracture-validated subset
    """
    print('=== Morris 2019 BMD-prioritized genes ===')
    fn = ROOT / 'morris2019_supp_genes' / '41588_2018_302_MOESM3_ESM_supp_tables.xlsx'
    xl = pd.ExcelFile(fn)

    def extract_table(table_num, header_row, gene_col, out_name, label):
        sheet = next((s for s in xl.sheet_names
                      if re.search(rf'\b{table_num}\b', s)), None)
        if sheet is None:
            print(f'  WARNING: cannot find Table {table_num}')
            return
        df = xl.parse(sheet, header=header_row)
        if gene_col not in df.columns:
            print(f'  ERROR: Table {table_num} has no column "{gene_col}". '
                  f'Available: {list(df.columns)[:8]}')
            return
        all_genes = set()
        for v in df[gene_col].dropna():
            for g in re.split(r'[;,/\s]+', str(v)):
                g = g.strip()
                if g:
                    all_genes.add(g)
        print(f'  Table {table_num} (sheet "{sheet}", {len(df)} rows, '
              f'col "{gene_col}"): {len(all_genes)} unique genes')
        write_gene_list(all_genes, ROOT / 'morris2019_supp_genes' / out_name,
                        label, len(df))

    # Table 9: row 2 is header; gene column is "C.GENE.P" — ~2,500 genes
    extract_table(9, 2, 'C.GENE.P', 'G_Morris-BMD.txt',
                  'Morris 2019 supp Table 9 (Target Genes via COJO + BF3)')
    # Table 21: row 2 is header; gene column is "Target Gene" — ~22 genes
    extract_table(21, 2, 'Target Gene', 'G_Morris-BMD_fracture.txt',
                  'Morris 2019 supp Table 21 (fracture-validated mouse-KO)')


def extract_albarghouthi():
    """Al-Barghouthi 2022 G_BMD-TWAS-coloc = sheet 1c of supp file 1.

    Sheet 1c lists 512 TWAS+coloc significant genes for BMD. Sheet 1i (137 RCP>=0.5)
    is also extracted as a stricter sensitivity set."""
    print('\n=== Al-Barghouthi 2022 BMD TWAS+coloc genes (sheet 1c) ===')
    fn = ROOT / 'albarghouthi2022_twas_coloc' / 'elife-77285-supp1-v1.xlsx'
    xl = pd.ExcelFile(fn)
    print(f'  Sheets in workbook ({len(xl.sheet_names)}): {xl.sheet_names}')

    # sheet "1c" — name may have variants like "1c", "Supp 1c", or just "Sheet 3"
    # Try direct name first
    candidates_main = [s for s in xl.sheet_names if re.match(r'^\s*1c\b|^Suppl?\s*1c|sheet\s*1c', s, re.IGNORECASE)]
    candidates_strict = [s for s in xl.sheet_names if re.match(r'^\s*1i\b|^Suppl?\s*1i', s, re.IGNORECASE)]

    def extract_from(sheet, label, out_path):
        df = xl.parse(sheet)
        gene_cols = [c for c in df.columns if isinstance(c, str)
                     and re.search(r'gene|symbol', str(c), re.IGNORECASE)]
        print(f'    sheet "{sheet}" ({len(df)} rows): gene cols = {gene_cols}')
        if not gene_cols:
            print(f'    WARNING: no gene column; columns={list(df.columns)[:10]}')
            return
        all_genes = set()
        for col in gene_cols:
            for v in df[col].dropna():
                for g in re.split(r'[;,/\s]+', str(v)):
                    g = g.strip()
                    if g:
                        all_genes.add(g)
        write_gene_list(all_genes, out_path, label, len(df))

    if candidates_main:
        extract_from(candidates_main[0],
                     'Al-Barghouthi 2022 supp1 sheet 1c (TWAS+coloc)',
                     ROOT / 'albarghouthi2022_twas_coloc' / 'G_BMD-TWAS-coloc.txt')
    else:
        print(f'  ERROR: could not find sheet 1c. Sheet names: {xl.sheet_names}')

    if candidates_strict:
        extract_from(candidates_strict[0],
                     'Al-Barghouthi 2022 supp1 sheet 1i (RCP>=0.5)',
                     ROOT / 'albarghouthi2022_twas_coloc' / 'G_BMD-TWAS-coloc_strict.txt')
    else:
        print(f'  (no strict-set sheet 1i found)')


def main():
    extract_morris()
    extract_albarghouthi()
    print('\nDone. Final gene-set inventory:')
    for p in sorted(ROOT.glob('**/G_*.txt')):
        with open(p) as f:
            n = sum(1 for _ in f)
        print(f'  {p.relative_to(ROOT)}  {n} genes')


if __name__ == '__main__':
    main()
