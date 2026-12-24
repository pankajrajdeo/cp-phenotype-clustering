# Apply a saved CP multimorbidity classifier in R (base R only, no packages needed).
# Same model and output as apply_model.py; useful in R-only environments such as
# the CHOP-hosted PEDSnet RStudio.
#
# Usage:
#   Rscript apply_model.R <model_dir> <input_long.csv> <output.csv> [person_col] [phecode_col]
# The input has one row per patient-diagnosis: person_id, phecode.

args <- commandArgs(trailingOnly = TRUE)
if (length(args) < 3) stop("Usage: Rscript apply_model.R <model_dir> <input.csv> <output.csv> [person_col] [phecode_col]")
model_dir <- args[1]; input_path <- args[2]; out_path <- args[3]
person_col <- if (length(args) >= 4) args[4] else "person_id"
phecode_col <- if (length(args) >= 5) args[5] else "phecode"
low_confidence <- 0.5

canonical_phecode <- function(x) {
  x <- trimws(sub("^phe_", "", as.character(x)))
  num <- suppressWarnings(as.numeric(gsub("_", ".", x)))
  ifelse(is.na(num), x, format(num, drop0trailing = TRUE, scientific = FALSE, trim = TRUE))
}

coef <- read.csv(file.path(model_dir, "coefficients.csv"), colClasses = c(phecode = "character"), check.names = FALSE)
intercept <- as.numeric(coef[coef$phecode == "(intercept)", -1])
weights <- coef[coef$phecode != "(intercept)", ]
codes <- canonical_phecode(weights$phecode)
W <- as.matrix(weights[, -1]); rownames(W) <- codes
classes <- colnames(W)

long <- read.csv(input_path, colClasses = "character")
long <- data.frame(person_id = long[[person_col]], phecode = canonical_phecode(long[[phecode_col]]))
# Rows without a Phecode or a patient are dropped, as pandas does in apply_model.py.
blank <- c("", "NA", "N/A", "NaN", "nan", "NULL", "null", "None")
long <- long[!(trimws(long$phecode) %in% blank | long$person_id %in% blank), ]
long <- unique(long[!is.na(long$person_id) & !is.na(long$phecode), ])
persons <- sort(unique(long$person_id))

X <- matrix(0, nrow = length(persons), ncol = length(codes), dimnames = list(persons, codes))
hits <- long[long$phecode %in% codes, ]
X[cbind(match(hits$person_id, persons), match(hits$phecode, codes))] <- 1

scores <- X %*% W + matrix(intercept, nrow = nrow(X), ncol = length(intercept), byrow = TRUE)
scores <- scores - apply(scores, 1, max)
proba <- exp(scores); proba <- proba / rowSums(proba)
colnames(proba) <- paste0("p_", classes)

top <- apply(proba, 1, max)
out <- data.frame(person_id = persons, predicted = classes[max.col(proba, ties.method = "first")], proba,
                  top_probability = top, low_confidence = top < low_confidence,
                  n_model_phecodes = as.integer(rowSums(X)), check.names = FALSE)
# A patient with no model Phecode gets no prediction: the model would return its baseline class.
empty <- out$n_model_phecodes == 0
out[empty, c("predicted", "top_probability", colnames(proba))] <- NA
out$low_confidence[empty] <- TRUE
write.csv(out, out_path, row.names = FALSE, na = "")

cat(sprintf("wrote %d predictions to %s\n", nrow(out), out_path))
cat(sprintf("  model_phecodes_seen_in_input: %d of %d\n", sum(codes %in% long$phecode), length(codes)))
cat(sprintf("  share_low_confidence: %.4f\n", mean(out$low_confidence[!empty])))
cat(sprintf("  patients_with_no_model_phecodes (empty prediction): %d\n", sum(empty)))
if (sum(codes %in% long$phecode) < 0.5 * length(codes))
  cat("  WARNING: fewer than half of the model's Phecodes appear in the input; check the vocabulary mapping.\n")
print(round(prop.table(table(out$predicted)), 4))
