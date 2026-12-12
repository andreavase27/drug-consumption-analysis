# ============================================================================
# DRUGS PROJECT - Extension: calibration analysis
# ----------------------------------------------------------------------------
# Run AFTER analysis.R (e.g. source("analysis.R") first): it reuses the fitted models
# (models_coke, models_heroin, models_lsd) and the test sets
# (test_coke, test_heroin, test_lsd).
#
# Discrimination (AUC) says whether the model RANKS users above non-users.
# Calibration says whether the predicted PROBABILITIES match observed rates:
# among people given P(user) = 0.30, about 30% should actually be users.
# ============================================================================

library(ggplot2)
library(dplyr)
library(flextable)

# ---- Helpers ----------------------------------------------------------------

# Predicted probabilities and observed outcome (0/1) on the test set
get_preds <- function(model, test_data, response) {
  data.frame(prob = predict(model, newdata = test_data, type = "prob")[, "user"],
             obs  = as.numeric(test_data[[response]] == "user"))
}

# Calibration metrics
#  - Brier score: mean squared error of probabilities (lower = better)
#  - Brier (null): Brier of a model that always predicts the prevalence
#  - Calibration intercept (calibration-in-the-large): ideal 0
#  - Calibration slope: ideal 1 (< 1 = predictions too extreme, > 1 = too modest)
calib_metrics <- function(p) {
  eps   <- 1e-6
  prob  <- pmin(pmax(p$prob, eps), 1 - eps)   # avoid infinite logits
  lp    <- qlogis(prob)
  slope <- coef(glm(p$obs ~ lp, family = binomial))[2]
  intc  <- coef(glm(p$obs ~ offset(lp), family = binomial))[1]
  prev  <- mean(p$obs)
  c(Brier      = mean((p$prob - p$obs)^2),
    Brier_null = mean((prev - p$obs)^2),
    Intercept  = unname(intc),
    Slope      = unname(slope))
}

# Binned reliability data: 10 bins of predicted probability (deciles)
calib_bins <- function(p, n_bins = 10) {
  brks <- unique(quantile(p$prob, probs = seq(0, 1, length.out = n_bins + 1)))
  p$bin <- cut(p$prob, breaks = brks, include.lowest = TRUE)
  p %>%
    group_by(bin) %>%
    summarise(pred = mean(prob), observed = mean(obs), n = n(), .groups = "drop")
}

# ---- Compute for all drugs x models -----------------------------------------

sets <- list(
  Cocaine = list(models = models_coke,   test = test_coke,   resp = "Coke"),
  Heroin  = list(models = models_heroin, test = test_heroin, resp = "Heroin"),
  LSD     = list(models = models_lsd,    test = test_lsd,    resp = "LSD")
)

metrics_rows <- list()
bins_rows    <- list()

for (drug in names(sets)) {
  s <- sets[[drug]]
  for (m in names(s$models)) {
    p <- get_preds(s$models[[m]], s$test, s$resp)
    metrics_rows[[paste(drug, m)]] <- data.frame(Drug = drug, Model = m,
                                                 t(round(calib_metrics(p), 3)))
    b <- calib_bins(p); b$Drug <- drug; b$Model <- m
    bins_rows[[paste(drug, m)]] <- b
  }
}

calib_table <- do.call(rbind, metrics_rows); rownames(calib_table) <- NULL
calib_bins_all <- do.call(rbind, bins_rows)

calib_table

# ---- Reliability plot ---------------------------------------------------------

calib_plot <- ggplot(calib_bins_all, aes(pred, observed, colour = Model)) +
  geom_abline(slope = 1, intercept = 0, linetype = "dashed", colour = "grey50") +
  geom_line() +
  geom_point(aes(size = n), alpha = 0.8) +
  facet_wrap(~ Drug) +
  coord_equal(xlim = c(0, 1), ylim = c(0, 1)) +
  scale_size_continuous(range = c(1, 3), guide = "none") +
  labs(x = "mean predicted P(user)", y = "observed user rate", colour = NULL) +
  theme(legend.position = "top")   # inherits theme_set() from the main script (Times New Roman)

print(calib_plot)
ggsave("figures/fig_calibration.png", calib_plot, width = 9, height = 3.8, dpi = 300)

# ---- Word-ready table -------------------------------------------------------

ft_calib <- flextable(calib_table)
ft_calib <- merge_v(ft_calib, j = "Drug")
ft_calib <- valign(ft_calib, j = "Drug", valign = "top")
ft_calib <- hline(ft_calib, i = c(3, 6))
ft_calib <- autofit(bold(ft_calib, part = "header"))
ft_calib <- set_caption(ft_calib,
  "Test-set calibration by drug and model (Brier: lower = better; intercept ideal 0; slope ideal 1)")
ft_calib
save_as_docx("Calibration" = ft_calib, path = "report_tables_calibration.docx")

# ---- What to look for when interpreting -------------------------------------
# 1. Logistic regression is fitted by maximum likelihood on the log-odds scale,
#    so it is usually well calibrated: expect slope close to 1, intercept close to 0.
# 2. Naive Bayes assumes independent predictors and tends to push probabilities
#    towards 0 and 1 (slope well below 1). The Youden threshold of 0.007 for
#    heroin in the main report is already a hint of this.
# 3. Random Forest probabilities (share of trees voting "user") are often
#    squeezed towards the middle (slope above 1).
# 4. Two models with the same AUC can differ a lot in calibration: AUC is about
#    ranking, calibration is about whether the probabilities can be trusted as
#    probabilities - which is what matters when they feed a decision.
