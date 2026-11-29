# ============================================================
# Export TCGA expression and survival data for MAPPER
# ============================================================
#
# Output files:
#   TCGA_<TUMOR>_<EXPRTYPE>_<ENDPOINT>_expression.csv
#   TCGA_<TUMOR>_<EXPRTYPE>_<ENDPOINT>_survival.csv
#
# Expression:
#   - rows: gene symbols
#   - columns: TCGA patient barcodes
#   - TPM/FPKM are transformed by log2(x + 1)
#   - counts are kept as raw counts
#
# Survival:
#   - exactly 3 columns:
#       submitter_id
#       survival_time
#       vital_status
#   - vital_status: 1 = event, 0 = censored
#
# Example:
#   res <- export_tcga_expr_and_survival(
#     project_id = "TCGA-LIHC",
#     output_dir = "./TCGA_LIHC",
#     expression_type = "TPM",
#     survival_endpoint = "PFI"
#   )
# ============================================================


export_tcga_expr_and_survival <- function(
    project_id = "TCGA-LIHC",
    output_dir = ".",
    expression_type = c("TPM", "FPKM", "counts"),
    survival_endpoint = c("OS", "PFI", "DFI", "DSS"),
    sample.type = "Primary Tumor",
    collapse_method = c("max_mean", "sum"),
    overwrite = FALSE
) {
  expression_type <- match.arg(expression_type)
  survival_endpoint <- match.arg(survival_endpoint)
  collapse_method <- match.arg(collapse_method)

  tumor_type <- gsub("^TCGA-", "", project_id)

  expr_label <- switch(
    expression_type,
    "counts" = "counts",
    "TPM" = "TPM",
    "FPKM" = "FPKM"
  )

  output_prefix <- paste0(
    "TCGA_",
    tumor_type,
    "_",
    expr_label,
    "_",
    survival_endpoint
  )

  if (!dir.exists(output_dir)) {
    dir.create(output_dir, recursive = TRUE)
  }

  out_expression <- file.path(
    output_dir,
    paste0(output_prefix, "_expression.csv")
  )

  out_survival <- file.path(
    output_dir,
    paste0(output_prefix, "_survival.csv")
  )

  # ============================================================
  # 0. Skip if standardized output files already exist
  # ============================================================

  if (file.exists(out_expression) && file.exists(out_survival) && !overwrite) {
    message(">>> Existing standardized MAPPER input files detected.")
    message(">>> Skip downloading and processing because overwrite = FALSE.")
    message("Existing files:")
    message(" - ", out_expression)
    message(" - ", out_survival)

    expr_existing <- read.csv(
      out_expression,
      row.names = 1,
      check.names = FALSE
    )

    survival_existing <- read.csv(
      out_survival,
      stringsAsFactors = FALSE
    )

    return(list(
      expression = expr_existing,
      survival = survival_existing,
      expression_file = out_expression,
      survival_file = out_survival,
      project_id = project_id,
      tumor_type = tumor_type,
      expression_type = expression_type,
      survival_endpoint = survival_endpoint,
      skipped = TRUE
    ))
  }

  # ============================================================
  # 1. Install and load required packages
  # ============================================================

  if (!requireNamespace("BiocManager", quietly = TRUE)) {
    install.packages("BiocManager")
  }
  if (!requireNamespace("TCGAbiolinks", quietly = TRUE)) {
    BiocManager::install("TCGAbiolinks")
  }
  if (!requireNamespace("SummarizedExperiment", quietly = TRUE)) {
    BiocManager::install("SummarizedExperiment")
  }
  if (!requireNamespace("dplyr", quietly = TRUE)) {
    install.packages("dplyr")
  }

  suppressPackageStartupMessages({
    library(TCGAbiolinks)
    library(SummarizedExperiment)
    library(dplyr)
  })

  message(">>> Project: ", project_id)
  message(">>> Expression type: ", expression_type)
  message(">>> Survival endpoint: ", survival_endpoint)
  sample_type_label <- if (is.null(sample.type)) {
    "all (including normal, no filter)"
  } else if (identical(sample.type, "Tumor")) {
    "all tumor (codes 01-09, post-download filter)"
  } else {
    paste(sample.type, collapse = ", ")
  }
  message(">>> Sample type: ", sample_type_label)
  message(">>> Output expression file: ", out_expression)
  message(">>> Output survival file: ", out_survival)

  # ============================================================
  # 2. Download TCGA expression data
  # ============================================================

  message(">>> Querying TCGA expression data...")

  gdc_sample_type <- if (identical(sample.type, "Tumor")) NULL else sample.type

  query <- GDCquery(
    project = project_id,
    data.category = "Transcriptome Profiling",
    data.type = "Gene Expression Quantification",
    workflow.type = "STAR - Counts",
    sample.type = gdc_sample_type
  )

  message(">>> Downloading TCGA expression data...")
  GDCdownload(query)

  message(">>> Preparing SummarizedExperiment object...")
  data <- GDCprepare(query)

  if (identical(sample.type, "Tumor")) {
    barcodes <- colnames(data)
    sample_codes <- sapply(strsplit(barcodes, "-"), function(x) {
      if (length(x) >= 4) as.integer(substr(x[4], 1, 2)) else NA_integer_
    })
    is_tumor <- !is.na(sample_codes) & sample_codes >= 1 & sample_codes <= 9
    data <- data[, is_tumor, drop = FALSE]
    message(
      ">>> Retained tumor samples: ", sum(is_tumor),
      " / ", length(barcodes)
    )
  }

  message(">>> Available assays:")
  print(assayNames(data))

  assay_name <- switch(
    expression_type,
    "counts" = "unstranded",
    "TPM" = "tpm_unstrand",
    "FPKM" = "fpkm_unstrand"
  )

  if (!assay_name %in% assayNames(data)) {
    stop(
      "Assay not found: ", assay_name,
      "\nAvailable assays are: ",
      paste(assayNames(data), collapse = ", ")
    )
  }

  message(">>> Extracting assay: ", assay_name)
  expr <- assay(data, assay_name)

  # ============================================================
  # 3. Normalize TPM / FPKM
  # ============================================================

  if (expression_type == "TPM") {
    message(">>> Applying log2(TPM + 1) normalization...")
    expr <- log2(expr + 1)
  }

  if (expression_type == "FPKM") {
    message(">>> Applying log2(FPKM + 1) normalization...")
    expr <- log2(expr + 1)
  }

  if (expression_type == "counts") {
    message(">>> Using raw counts without log normalization...")
  }

  # ============================================================
  # 4. Gene annotation
  # ============================================================

  message(">>> Processing gene annotations...")

  row_annot <- as.data.frame(rowData(data))

  if ("gene_name" %in% colnames(row_annot)) {
    gene_symbols <- row_annot$gene_name
  } else if ("external_gene_name" %in% colnames(row_annot)) {
    gene_symbols <- row_annot$external_gene_name
  } else if ("hgnc_symbol" %in% colnames(row_annot)) {
    gene_symbols <- row_annot$hgnc_symbol
  } else {
    stop(
      "Cannot find gene symbol column in rowData(data). ",
      "Please check colnames(rowData(data))."
    )
  }

  expr_df <- as.data.frame(expr, check.names = FALSE)
  expr_df$gene_symbol <- gene_symbols

  n_before_filter <- nrow(expr_df)
  expr_df <- expr_df[
    !is.na(expr_df$gene_symbol) &
      expr_df$gene_symbol != "" &
      !grepl("^ENSG", expr_df$gene_symbol),
  ]
  message(">>> Filtered out ", n_before_filter - nrow(expr_df),
          " rows with missing/Ensembl-only gene symbols (", nrow(expr_df), " remaining).")

  # ============================================================
  # 5. Collapse duplicated gene symbols
  # ============================================================

  message(">>> Collapsing duplicated gene symbols by method: ", collapse_method)

  if (collapse_method == "sum") {
    expr_collapsed <- expr_df %>%
      group_by(gene_symbol) %>%
      summarise(
        across(where(is.numeric), ~ sum(.x, na.rm = TRUE)),
        .groups = "drop"
      )

    expr_final <- as.data.frame(expr_collapsed)
    rownames(expr_final) <- expr_final$gene_symbol
    expr_final$gene_symbol <- NULL
  }

  if (collapse_method == "max_mean") {
    sample_cols <- setdiff(colnames(expr_df), "gene_symbol")

    expr_df$mean_expr <- rowMeans(
      expr_df[, sample_cols, drop = FALSE],
      na.rm = TRUE
    )

    expr_final <- expr_df %>%
      arrange(gene_symbol, desc(mean_expr)) %>%
      distinct(gene_symbol, .keep_all = TRUE) %>%
      as.data.frame()

    rownames(expr_final) <- expr_final$gene_symbol
    expr_final$gene_symbol <- NULL
    expr_final$mean_expr <- NULL
  }

  # ============================================================
  # 6. Convert expression sample barcodes to patient barcodes
  # ============================================================

  # Sort aliquot barcodes so that:
  #   1. Tumor samples (codes 01-09) always come before normal/control samples
  #      (codes 10+), so that when mixed sample types are present (sample.type =
  #      NULL), a normal sample never overwrites a tumor sample after dedup.
  #   2. Within the same sample type, sort by full barcode descending so that
  #      the most recently processed aliquot (largest Portion / Plate field) is
  #      kept when a patient has multiple aliquots of the same type.
  sample_codes_full <- sapply(strsplit(colnames(expr_final), "-"), function(x) {
    if (length(x) >= 4) as.integer(substr(x[4], 1, 2)) else NA_integer_
  })
  is_tumor_col <- !is.na(sample_codes_full) & sample_codes_full >= 1 & sample_codes_full <= 9
  expr_final <- expr_final[
    , order(!is_tumor_col, colnames(expr_final), decreasing = c(FALSE, TRUE), method = "radix"),
    drop = FALSE
  ]
  colnames(expr_final) <- substr(colnames(expr_final), 1, 12)

  n_dup <- sum(duplicated(colnames(expr_final)))
  if (n_dup > 0) {
    message(">>> Removing ", n_dup, " duplicate patient barcode(s) (keeping most recent aliquot by barcode order).")
  }
  expr_final <- expr_final[, !duplicated(colnames(expr_final)), drop = FALSE]

  # ============================================================
  # 7. Download curated TCGA survival endpoints internally
  # ============================================================

  message(">>> Downloading curated TCGA survival endpoint table...")

  survival_url <- paste0(
    "https://pancanatlas.xenahubs.net/download/",
    "Survival_SupplementalTable_S1_20171025_xena_sp"
  )

  survival_table <- tryCatch(
    {
      read.delim(
        survival_url,
        header = TRUE,
        stringsAsFactors = FALSE,
        check.names = FALSE
      )
    },
    error = function(e) {
      stop(
        "Failed to download curated TCGA survival table from UCSC Xena.\n",
        "Please check your internet connection.\n",
        "Original error: ",
        e$message
      )
    }
  )

  # ============================================================
  # 8. Standardize survival endpoint
  # ============================================================

  message(">>> Preparing survival endpoint: ", survival_endpoint)

  possible_id_cols <- c(
    "bcr_patient_barcode",
    "sample",
    "submitter_id",
    "patient",
    "_PATIENT",
    "PatientID"
  )

  id_col <- possible_id_cols[possible_id_cols %in% colnames(survival_table)][1]

  if (is.na(id_col)) {
    stop(
      "Cannot find patient barcode column in survival table.\n",
      "Available columns are:\n",
      paste(colnames(survival_table), collapse = ", ")
    )
  }

  possible_type_cols <- c(
    "type",
    "cancer type abbreviation",
    "cancer_type",
    "cohort"
  )

  type_col <- possible_type_cols[possible_type_cols %in% colnames(survival_table)][1]

  if (!is.na(type_col)) {
    survival_table <- survival_table[survival_table[[type_col]] == tumor_type, ]
  } else {
    survival_table <- survival_table[
      substr(survival_table[[id_col]], 1, 12) %in% colnames(expr_final),
    ]
  }

  event_col <- survival_endpoint
  time_col <- paste0(survival_endpoint, ".time")

  if (!event_col %in% colnames(survival_table)) {
    stop(
      "Cannot find endpoint event column: ", event_col,
      "\nAvailable columns are:\n",
      paste(colnames(survival_table), collapse = ", ")
    )
  }

  if (!time_col %in% colnames(survival_table)) {
    stop(
      "Cannot find endpoint time column: ", time_col,
      "\nAvailable columns are:\n",
      paste(colnames(survival_table), collapse = ", ")
    )
  }

  survival_out <- survival_table[, c(id_col, time_col, event_col)]

  colnames(survival_out) <- c(
    "submitter_id",
    "survival_time",
    "vital_status"
  )

  survival_out$submitter_id <- substr(
    as.character(survival_out$submitter_id),
    1,
    12
  )

  survival_out$survival_time <- as.numeric(survival_out$survival_time)
  survival_out$vital_status <- as.numeric(survival_out$vital_status)

  survival_out <- survival_out[
    !is.na(survival_out$submitter_id) &
      !is.na(survival_out$survival_time) &
      !is.na(survival_out$vital_status),
  ]

  survival_out <- survival_out[survival_out$survival_time > 0, ]
  survival_out <- survival_out[!duplicated(survival_out$submitter_id), ]
  survival_out <- survival_out[survival_out$vital_status %in% c(0, 1), ]

  message(">>> Survival samples before matching: ", nrow(survival_out))
  message(">>> Event number before matching: ", sum(survival_out$vital_status == 1))
  message(">>> Censored number before matching: ", sum(survival_out$vital_status == 0))

  # ============================================================
  # 9. Match expression and survival
  # ============================================================

  message(">>> Matching expression and survival data...")

  # Sort to produce a deterministic, reproducible sample order in the output.
  common_samples <- sort(intersect(colnames(expr_final), survival_out$submitter_id))

  if (length(common_samples) == 0) {
    stop(
      "No matched samples found between expression matrix and survival table.\n",
      "Please check project_id and survival endpoint."
    )
  }

  expr_matched <- expr_final[
    ,
    match(common_samples, colnames(expr_final)),
    drop = FALSE
  ]

  survival_matched <- survival_out[
    match(common_samples, survival_out$submitter_id),
    ,
    drop = FALSE
  ]

  stopifnot(all(colnames(expr_matched) == survival_matched$submitter_id))

  message(">>> Matched samples: ", ncol(expr_matched))
  message(">>> Matched event number: ", sum(survival_matched$vital_status == 1))
  message(">>> Matched censored number: ", sum(survival_matched$vital_status == 0))

  # ============================================================
  # 10. Export standardized matched files only
  # ============================================================

  message(">>> Exporting standardized MAPPER input files...")

  write.csv(expr_matched, out_expression, quote = FALSE)
  write.csv(survival_matched, out_survival, row.names = FALSE, quote = FALSE)

  message("Finish.")
  message("Generated files:")
  message(" - ", out_expression)
  message(" - ", out_survival)

  return(list(
    expression = expr_matched,
    survival = survival_matched,
    expression_file = out_expression,
    survival_file = out_survival,
    project_id = project_id,
    tumor_type = tumor_type,
    expression_type = expression_type,
    survival_endpoint = survival_endpoint,
    skipped = FALSE
  ))


}




# ============================================================
# Example usage
# ============================================================

# Example 1: LIHC + log2(TPM + 1) + PFI
# res <- export_tcga_expr_and_survival(
#   project_id = "TCGA-LIHC",
#   output_dir = "./TCGA_LIHC",
#   expression_type = "TPM",
#   survival_endpoint = "PFI"
# )

# Example 2: PAAD + log2(FPKM + 1) + OS
# res <- export_tcga_expr_and_survival(
#   project_id = "TCGA-PAAD",
#   output_dir = "./TCGA_PAAD",
#   expression_type = "FPKM",
#   survival_endpoint = "OS"
# )

# Example 3: BRCA + raw counts + DSS
# res <- export_tcga_expr_and_survival(
#   project_id = "TCGA-BRCA",
#   output_dir = "./TCGA_BRCA",
#   expression_type = "counts",
#   survival_endpoint = "DSS"
# )

# Example 4: Force regeneration even if output files already exist
# res <- export_tcga_expr_and_survival(
#   project_id = "TCGA-LIHC",
#   output_dir = "./TCGA_LIHC",
#   expression_type = "TPM",
#   survival_endpoint = "PFI",
#   overwrite = TRUE
# )







# res <- export_tcga_expr_and_survival(
#   project_id = "TCGA-PAAD",
#   output_dir = "/home/chencan/projects/60.MAPPER/test/version1/",
#   sample.type = NULL,
#   expression_type = "TPM",
#   survival_endpoint = "OS"
# )

# res <- export_tcga_expr_and_survival(
#   project_id = "TCGA-PAAD",
#   output_dir = "/home/chencan/projects/60.MAPPER/test/version2/",
#   sample.type = "Tumor",
#   expression_type = "TPM",
#   survival_endpoint = "OS"
# )

# res <- export_tcga_expr_and_survival(
#   project_id = "TCGA-PAAD",
#   output_dir = "/home/chencan/projects/60.MAPPER/test/version3/",
#   sample.type = "Primary Tumor",
#   expression_type = "TPM",
#   survival_endpoint = "OS"
# )

res <- export_tcga_expr_and_survival(
  project_id = "TCGA-PAAD",
  output_dir = "/home/chencan/projects/60.MAPPER/data/",
#    sample.type = NULL,
  sample.type = 'Tumor',   
  expression_type = "TPM",
  survival_endpoint = "OS"
)


res <- export_tcga_expr_and_survival(
  project_id = "TCGA-PRAD",
  output_dir = "/home/chencan/projects/60.MAPPER/data",
  expression_type = "TPM",
  survival_endpoint = "PFI"
)


# res <- export_tcga_expr_and_survival(
#   project_id = "TCGA-PRAD",
#   output_dir = "/home/chencan/projects/60.MAPPER/test/version1/",
#   sample.type = 'Tumor',
#   expression_type = "TPM",
#   survival_endpoint = "PFI"
# )




res <- export_tcga_expr_and_survival(
  project_id = "TCGA-GBM",
  output_dir = "/home/chencan/projects/60.MAPPER/data",
  expression_type = "TPM",
  survival_endpoint = "OS"
)


res <- export_tcga_expr_and_survival(
  project_id = "TCGA-HNSC",
  sample.type = "Tumor",  
  output_dir = "/home/chencan/projects/60.MAPPER/data/",
  expression_type = "TPM",
  survival_endpoint = "PFI"
)



res <- export_tcga_expr_and_survival(
  project_id = "TCGA-SKCM",
  output_dir = "/home/chencan/projects/60.MAPPER/data",
  expression_type = "TPM",
  survival_endpoint = "OS"
)


res <- export_tcga_expr_and_survival(
  project_id = "TCGA-LIHC",
  output_dir = "/home/chencan/projects/60.MAPPER/data",
  expression_type = "TPM",
  survival_endpoint = "OS"
)


res <- export_tcga_expr_and_survival(
  project_id = "TCGA-CESC",
  output_dir = "/home/chencan/projects/60.MAPPER/data/",
  expression_type = "TPM",
  survival_endpoint = "PFI"
)



# res <- export_tcga_expr_and_survival(
#   project_id = "TCGA-KIRC",
#   output_dir = "/home/chencan/projects/60.MAPPER/data",
#   expression_type = "TPM",
#   survival_endpoint = "PFI"
# )


res <- export_tcga_expr_and_survival(
  project_id = "TCGA-BRCA",
  output_dir = "/home/chencan/projects/60.MAPPER/data",
  sample.type = c("Primary Tumor", "Metastatic"),
  expression_type = "TPM",
  survival_endpoint = "PFI"
)


# res <- export_tcga_expr_and_survival(
#   project_id = "TCGA-COAD",
#   output_dir = "/home/chencan/projects/60.MAPPER/data",
#   expression_type = "TPM",
#   survival_endpoint = "PFI"
# )
