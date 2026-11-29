# ============================================================
# Export TCGA somatic-mutation CLASSIFICATION labels for MAPPER
# ============================================================
#
# Companion to export_tcga_expr_and_survival.R (same barcode / sorting
# conventions), but the phenotype here is a *mutation* label instead of
# survival. The bulk EXPRESSION matrix is unchanged -- you keep using the
# existing  TCGA_<TUMOR>_TPM_<OS|PFI>_expression.csv  files. This script only
# produces the per-sample driver-mutation status that feeds MAPPER's
# classification head (phenotype_type = "classification").
#
# Output file:
#   TCGA_<TUMOR>_mutation_<LABEL>.csv
#
#   columns (meta contract, mirrors data/ICB/*_meta.csv style):
#     submitter_id            12-char TCGA patient barcode (e.g. TCGA-XX-XXXX)
#     mutation                primary label: MUT if ANY target gene is mutated,
#                             else WT  (this is class_col for mapper())
#     <GENE>_status           per-gene MUT / WT, one column per requested gene
#
#   Rows are the patients that were (a) somatically sequenced in TCGA and
#   (b) of the requested sample type. Patients present in the expression file
#   but NOT somatically sequenced are reported and dropped (they are NA, not
#   WT -- absence of a call is not wild-type).
#
# Alignment:
#   Pass align_expr_file = "data/TCGA_<TUMOR>_TPM_<EP>_expression.csv" to
#   intersect the label set with the teacher expression columns. The output is
#   then restricted to shared patients and SORTED by submitter_id, matching the
#   sorted() alignment contract (see CLAUDE.md "bulk 样本必须排序对齐").
#
# A sample is MUT for gene G iff it carries >= 1 non-silent somatic mutation in
# G (gene-level, the standard driver call). nonsilent_only = FALSE counts any
# variant classification instead.
#
# Example:
#   source("export_tcga_mutation_labels.R")
#   res <- export_tcga_mutation_labels(
#     project_id      = c("TCGA-GBM", "TCGA-LGG"),   # glioma = GBM + LGG
#     genes           = c("IDH1", "IDH2"),
#     label_name      = "IDH",
#     tumor_label     = "GBMLGG",
#     output_dir      = ".",
#     align_expr_file = "../../TCGA_GBMLGG_TPM_OS_expression.csv"
#   )
# ============================================================


export_tcga_mutation_labels <- function(
    project_id,                     # char scalar or vector of TCGA-* projects
    genes,                          # char vector of HGNC symbols, e.g. c("IDH1","IDH2")
    output_dir      = ".",
    label_name      = NULL,         # label used in filename + `mutation` meaning; default = paste(genes)
    tumor_label     = NULL,         # TCGA_<tumor_label>_... ; default derived from project_id
    sample.type     = "Primary Tumor",   # "Primary Tumor" | "Metastatic" | vector | "Tumor" (01-09) | NULL (no filter)
    nonsilent_only  = TRUE,
    align_expr_file = NULL,         # optional existing expression csv to intersect + sort against
    overwrite       = FALSE
) {
  if (is.null(label_name))  label_name  <- paste(genes, collapse = "_")
  if (is.null(tumor_label)) tumor_label <- paste(gsub("^TCGA-", "", project_id), collapse = "")

  output_prefix <- paste0("TCGA_", tumor_label, "_mutation_", label_name)

  if (!dir.exists(output_dir)) dir.create(output_dir, recursive = TRUE)
  out_file <- file.path(output_dir, paste0(output_prefix, ".csv"))

  if (file.exists(out_file) && !overwrite) {
    message(">>> Existing label file detected, overwrite = FALSE. Skipping: ", out_file)
    return(list(labels = read.csv(out_file, stringsAsFactors = FALSE),
                label_file = out_file, skipped = TRUE))
  }

  # ------------------------------------------------------------
  # packages
  # ------------------------------------------------------------
  if (!requireNamespace("TCGAbiolinks", quietly = TRUE))
    stop("TCGAbiolinks not installed. Use conda env r_env (TCGAbiolinks 2.30).")
  suppressPackageStartupMessages({
    library(TCGAbiolinks)
  })

  message(">>> Projects: ", paste(project_id, collapse = ", "))
  message(">>> Genes:    ", paste(genes, collapse = ", "), "  (label = ", label_name, ")")
  message(">>> Sample type: ", if (is.null(sample.type)) "ALL (no filter)" else paste(sample.type, collapse = ", "))
  message(">>> Output:   ", out_file)

  # ------------------------------------------------------------
  # 1. Download + prepare MAF (Masked Somatic Mutation) per project, rbind
  # ------------------------------------------------------------
  maf_list <- lapply(project_id, function(pid) {
    message(">>> Querying MAF for ", pid, " ...")
    q <- GDCquery(
      project       = pid,
      data.category = "Simple Nucleotide Variation",
      data.type     = "Masked Somatic Mutation",
      workflow.type = "Aliquot Ensemble Somatic Variant Merging and Masking"
    )
    GDCdownload(q)
    m <- GDCprepare(q)
    m <- as.data.frame(m)
    keep <- c("Hugo_Symbol", "Variant_Classification", "Tumor_Sample_Barcode",
              "HGVSp_Short")
    keep <- intersect(keep, colnames(m))
    m[, keep, drop = FALSE]
  })
  maf <- do.call(rbind, maf_list)
  message(">>> MAF rows (all variants): ", nrow(maf))

  # ------------------------------------------------------------
  # 2. patient barcode + sample-type filter
  # ------------------------------------------------------------
  # Tumor_Sample_Barcode is a 16+ char aliquot barcode; field 4 (chars 14-15)
  # encodes the sample type (01-09 tumor, 01 = Primary Tumor, 06 = Metastatic).
  sample_code <- as.integer(substr(maf$Tumor_Sample_Barcode, 14, 15))

  code_ok <- if (is.null(sample.type)) {
    rep(TRUE, nrow(maf))
  } else if (identical(sample.type, "Tumor")) {
    !is.na(sample_code) & sample_code >= 1 & sample_code <= 9
  } else {
    wanted <- unlist(lapply(sample.type, function(s) switch(
      s,
      "Primary Tumor" = 1L,
      "Recurrent Tumor" = 2L,
      "Primary Blood Derived Cancer - Peripheral Blood" = 3L,
      "Additional - New Primary" = 5L,
      "Metastatic" = 6L,
      "Additional Metastatic" = 7L,
      stop("Unsupported sample.type: ", s)
    )))
    !is.na(sample_code) & sample_code %in% wanted
  }
  maf <- maf[code_ok, , drop = FALSE]
  maf$patient <- substr(maf$Tumor_Sample_Barcode, 1, 12)
  message(">>> MAF rows after sample-type filter: ", nrow(maf),
          "  (", length(unique(maf$patient)), " sequenced patients)")

  # universe of somatically-sequenced patients of the requested type
  sequenced <- sort(unique(maf$patient))

  # ------------------------------------------------------------
  # 3. non-silent filter + per-gene MUT patients
  # ------------------------------------------------------------
  NONSILENT <- c("Missense_Mutation", "Nonsense_Mutation", "Nonstop_Mutation",
                 "Frame_Shift_Del", "Frame_Shift_Ins", "In_Frame_Del",
                 "In_Frame_Ins", "Splice_Site", "Translation_Start_Site")
  maf_eff <- if (nonsilent_only) {
    maf[maf$Variant_Classification %in% NONSILENT, , drop = FALSE]
  } else maf

  status <- data.frame(submitter_id = sequenced, stringsAsFactors = FALSE)
  for (g in genes) {
    mut_pat <- unique(maf_eff$patient[maf_eff$Hugo_Symbol == g])
    status[[paste0(g, "_status")]] <- ifelse(status$submitter_id %in% mut_pat, "MUT", "WT")
    message(sprintf(">>> %-8s MUT = %d / %d sequenced", g, length(mut_pat), length(sequenced)))
  }

  gene_cols <- paste0(genes, "_status")
  any_mut <- apply(status[, gene_cols, drop = FALSE] == "MUT", 1, any)
  status$mutation <- ifelse(any_mut, "MUT", "WT")
  status <- status[, c("submitter_id", "mutation", gene_cols)]
  message(sprintf(">>> combined label '%s': MUT = %d, WT = %d",
                  label_name, sum(status$mutation == "MUT"), sum(status$mutation == "WT")))

  # ------------------------------------------------------------
  # 4. optional alignment to the teacher expression matrix
  # ------------------------------------------------------------
  if (!is.null(align_expr_file)) {
    if (!file.exists(align_expr_file))
      stop("align_expr_file not found: ", align_expr_file)
    message(">>> Aligning to expression columns from: ", align_expr_file)
    # read header only -> expression columns are 12-char patient barcodes
    hdr <- readLines(align_expr_file, n = 1)
    expr_cols <- strsplit(hdr, ",")[[1]][-1]           # drop the index column name
    expr_cols <- gsub('"', '', expr_cols)
    expr_cols <- substr(expr_cols, 1, 12)

    # One row per EXPRESSION patient so the file COVERS every teacher column:
    # io_bulk._align requires it, and io_bulk._classification then drops the
    # rows whose label is NA.  Patients with no somatic call therefore stay in
    # the file as NA (never silently relabelled WT); intersecting instead would
    # drop them as rows and _align would raise.
    expr_patients <- sort(unique(expr_cols))                    # sorted() contract
    n_typed <- length(status$submitter_id)
    status <- status[match(expr_patients, status$submitter_id), , drop = FALSE]
    status$submitter_id <- expr_patients                        # fixes the NA-match rows
    n_na <- sum(is.na(status$mutation))
    message(">>> expression patients: ", length(expr_patients),
            " | sequenced+typed: ", n_typed,
            " | labelled: ", sum(!is.na(status$mutation)),
            " | NA (no somatic call, dropped at load): ", n_na)
    message(sprintf(">>> labelled: MUT = %d, WT = %d",
                    sum(status$mutation == "MUT", na.rm = TRUE),
                    sum(status$mutation == "WT", na.rm = TRUE)))
  } else {
    status <- status[order(status$submitter_id), , drop = FALSE]
  }

  if (nrow(status) == 0)
    stop("No patients left after filtering/alignment. Check project_id / sample.type / align_expr_file.")

  # ------------------------------------------------------------
  # 5. write
  # ------------------------------------------------------------
  write.csv(status, out_file, row.names = FALSE, quote = FALSE)
  message(">>> Wrote ", nrow(status), " rows -> ", out_file)

  list(labels = status, label_file = out_file,
       project_id = project_id, genes = genes, label_name = label_name,
       skipped = FALSE)
}


# ============================================================
# Run set for MAPPER (2026-10-15): three cohorts with a WT contrast and a
# matching genotyped target slice. Expression files already live in ../../.
# ============================================================

if (identical(environment(), globalenv()) && sys.nframe() == 0L) {
  here <- tryCatch(dirname(normalizePath(sys.frame(1)$ofile)), error = function(e) ".")
}

# --- glioma: GBM + LGG, IDH1/IDH2  (target: Tirosh spatial IDHm, GSE89567/131928)
# res_glioma <- export_tcga_mutation_labels(
#   project_id      = c("TCGA-GBM", "TCGA-LGG"),
#   genes           = c("IDH1", "IDH2"),
#   label_name      = "IDH",
#   tumor_label     = "GBMLGG",
#   output_dir      = ".",
#   align_expr_file = "../../TCGA_GBMLGG_TPM_OS_expression.csv"
# )

# --- melanoma: SKCM, BRAF  (target: GSE72056)
# SKCM expression is Primary Tumor + Metastatic; match that here.
# res_skcm <- export_tcga_mutation_labels(
#   project_id      = "TCGA-SKCM",
#   genes           = "BRAF",
#   label_name      = "BRAF",
#   sample.type     = c("Primary Tumor", "Metastatic"),
#   output_dir      = ".",
#   align_expr_file = "../../TCGA_SKCM_TPM_OS_expression.csv"
# )

# --- lung adeno: LUAD, EGFR + KRAS  (target: Nat Commun 2024 LUAD Visium)
# res_luad <- export_tcga_mutation_labels(
#   project_id      = "TCGA-LUAD",
#   genes           = c("EGFR", "KRAS"),
#   label_name      = "EGFR_KRAS",
#   output_dir      = ".",
#   align_expr_file = "../../TCGA_LUAD_TPM_PFI_expression.csv"
# )
