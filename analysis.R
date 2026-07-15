# ============================================================================
# DRUGS PROJECT - Statistical Learning
# ============================================================================

# ---- Libraries --------------------------------------------------------------
# install.packages(c("car", "broom", "dplyr", "tidyr", "ggplot2", "caret",
#                     "randomForest", "naivebayes", "pROC", "flextable", "cluster"))
library(car)          # vif()
library(broom)        # tidy()
library(dplyr)        # filter()
library(tidyr)        # pivot_longer(), pivot_wider()
library(ggplot2)      # plots
library(caret)        # train(), createDataPartition(), createFolds(), getTrainPerf()
library(randomForest) # method = "rf", importance(), varImpPlot()
library(naivebayes)   # method = "naive_bayes"
library(pROC)         # roc(), coords(), ggroc()
library(flextable)    # Word-ready tables
library(cluster)      # silhouette()

# Times New Roman everywhere (macOS resolves it natively for the graphics device).
tnr <- "Times New Roman"

# ---- Shared look & feel -----------------------------------------------------
# NOTE: figure titles are intentionally omitted - captions are added in the report.
theme_set(theme_minimal(base_size = 12, base_family = tnr))
update_geom_defaults("text",  list(family = tnr))
update_geom_defaults("label", list(family = tnr))

set_flextable_defaults(font.family = "Times New Roman", font.size = 10,
                        padding = 4, theme_fun = theme_booktabs)

col_use <- c("0" = "#A6CEE3", "1" = "#FDBF6F")   # light blue / light orange = non-user / user
brown   <- "#8B4513"                             # highlight colour for significant odds / best AUC

# ---- Cluster labels ---------------------------------------------------------
# Cluster 1 = Controlled  (high C/A, low SS/Impulsive, lower consumption)
# Cluster 2 = Disinhibited (high SS/Impulsive, low C/A, higher consumption)
cluster_labels <- c("1" = "Controlled", "2" = "Disinhibited")


# 1. DATA CLEANING ============================================================

drugs <- read.csv("drug_consumption.data",
                  header = FALSE)
dim(drugs)
names(drugs) <- c("Id", "Age", "Gender", "Education", "Country", "Ethnicity", "Nscore",
                  "Escore", "Oscore", "Ascore", "Cscore", "Impulsive", "SS", "Alcohol",
                  "Amphet", "Amyl", "Benzos", "Caff", "Cannabis", "Choc", "Coke", "Crack",
                  "Ecstasy", "Heroin", "Ketamine", "Legalh", "LSD", "Meth", "Mushrooms",
                  "Nicotine", "Semer", "VSA")

# Remove respondents who claimed to consume "Semer" (a fictitious drug, used as
# an attention/honesty check): 1885 -> 1877 observations.
drugs <- drugs[drugs$Semer == "CL0", ]

drugs$Country <- factor(drugs$Country,
                        levels = c("-0.09765", "0.24923", "-0.46841", "-0.28519",
                                   "0.21128", "0.96082", "-0.57009"),
                        labels = c("Australia", "Canada", "New Zealand", "Other",
                                   "Republic of Ireland", "UK", "USA"))

drugs$Gender <- factor(drugs$Gender,
                       levels = c("0.48246", "-0.48246"),
                       labels = c("Female", "Male"))

drugs$Ethnicity <- factor(drugs$Ethnicity,
                          levels = c("-0.50212", "-1.10702", "1.90725", "0.126",
                                     "-0.22166", "0.1144", "-0.31685"),
                          labels = c("Asian", "Black", "Mixed-Black/Asian", "Mixed-White/Asian",
                                     "Mixed-White/Black", "Other", "White"))

table(drugs$Country)
table(drugs$Gender)
table(drugs$Ethnicity)
sum(is.na(drugs$Country))
sum(is.na(drugs$Gender))
sum(is.na(drugs$Ethnicity))

# Recode the three drug responses as binary: CL0 = non-user (0), CL1-CL6 = user (1).
drugs$Coke <- factor(drugs$Coke,
                     levels = c("CL0", "CL1", "CL2", "CL3", "CL4", "CL5", "CL6"),
                     labels = c("0", "1", "1", "1", "1", "1", "1"))

drugs$Heroin <- factor(drugs$Heroin,
                       levels = c("CL0", "CL1", "CL2", "CL3", "CL4", "CL5", "CL6"),
                       labels = c("0", "1", "1", "1", "1", "1", "1"))

drugs$LSD <- factor(drugs$LSD,
                    levels = c("CL0", "CL1", "CL2", "CL3", "CL4", "CL5", "CL6"),
                    labels = c("0", "1", "1", "1", "1", "1", "1"))

head(drugs)

# Ethnicity excluded: ~91% White, other categories too sparse for reliable estimates.
table(drugs$Ethnicity, drugs$Coke)
# Country: merge small Anglophone countries into "Anglo" to avoid unstable coefficients.
table(drugs$Country, drugs$Coke)

drugs$Country <- factor(drugs$Country,
                        levels = c("Australia", "Canada", "New Zealand", "Other",
                                   "Republic of Ireland", "UK", "USA"),
                        labels = c("Anglo", "Anglo", "Anglo", "Other", "Anglo", "UK", "USA"))
table(drugs$Country)

# Contingency tables motivating the focus on Coke, Heroin and LSD.
table(drugs$Coke, drugs$Heroin)
table(drugs$Coke, drugs$LSD)
table(drugs$Heroin, drugs$LSD)

# Phi correlations among the three responses (Pearson on binary = phi coefficient).
coke_num   <- as.numeric(drugs$Coke) - 1
heroin_num <- as.numeric(drugs$Heroin) - 1
lsd_num    <- as.numeric(drugs$LSD) - 1
drugs_cor  <- data.frame(coke_num, heroin_num, lsd_num)
cor(drugs_cor)

# Build the clean dataset: drop Id, Ethnicity and the other drugs.
drugs_clean <- drugs[ , c("Age", "Gender", "Education", "Country",
                          "Nscore", "Escore", "Oscore", "Ascore", "Cscore",
                          "Impulsive", "SS", "Coke", "Heroin", "LSD")]

# Set UK as the baseline for Country.
drugs_clean$Country <- relevel(drugs_clean$Country, ref = "UK")

dim(drugs_clean)   # 1877 x 14
str(drugs_clean)


# 2. EXPLORATORY ANALYSIS =====================================================

traits <- c("Nscore", "Escore", "Oscore", "Ascore", "Cscore", "Impulsive", "SS")

## 2.1 Response prevalence ----
round(prop.table(table(drugs_clean$Coke)),   3)   # ~45% users
round(prop.table(table(drugs_clean$Heroin)), 3)   # ~14% users -> imbalanced
round(prop.table(table(drugs_clean$LSD)),    3)   # ~43% users

## 2.2 Personality scores by use: coloured boxplots ----
boxplot_traits <- function(drug) {
  long <- pivot_longer(drugs_clean[, c(traits, drug)],
                       cols = all_of(traits), names_to = "trait", values_to = "score")
  long$trait <- factor(long$trait, levels = traits)
  ggplot(long, aes(x = trait, y = score, fill = .data[[drug]])) +
    geom_boxplot(outlier.size = 0.5, outlier.alpha = 0.25, linewidth = 0.4) +
    scale_fill_manual(values = col_use, labels = c("non-user", "user")) +
    labs(x = NULL, y = "standardised score", fill = NULL) +
    theme(legend.position = "top")
}
ggsave("fig_boxplot_coke.png",   boxplot_traits("Coke"),   width = 7, height = 4, dpi = 300)
ggsave("fig_boxplot_heroin.png", boxplot_traits("Heroin"), width = 7, height = 4, dpi = 300)
ggsave("fig_boxplot_lsd.png",    boxplot_traits("LSD"),    width = 7, height = 4, dpi = 300)

## 2.3 Share of users within each level of the categorical/ordinal predictors ----
prop.table(table(drugs_clean$Country,   drugs_clean$Coke),   margin = 1)
prop.table(table(drugs_clean$Gender,    drugs_clean$Coke),   margin = 1)
prop.table(table(drugs_clean$Age,       drugs_clean$Coke),   margin = 1)
prop.table(table(drugs_clean$Education, drugs_clean$Coke),   margin = 1)

prop.table(table(drugs_clean$Country,   drugs_clean$Heroin), margin = 1)
prop.table(table(drugs_clean$Gender,    drugs_clean$Heroin), margin = 1)
prop.table(table(drugs_clean$Age,       drugs_clean$Heroin), margin = 1)
prop.table(table(drugs_clean$Education, drugs_clean$Heroin), margin = 1)

prop.table(table(drugs_clean$Country,   drugs_clean$LSD),    margin = 1)
prop.table(table(drugs_clean$Gender,    drugs_clean$LSD),    margin = 1)
prop.table(table(drugs_clean$Age,       drugs_clean$LSD),    margin = 1)
prop.table(table(drugs_clean$Education, drugs_clean$LSD),    margin = 1)

## 2.4 Correlation among numeric predictors ----
# Max correlation is 0.62 (Impulsive vs SS); VIF check in 3.1 confirms no
# problematic multicollinearity.
cor(drugs_clean[ , -c(2, 4, 12, 13, 14)])

## 2.5 Report tables (EDA, Word-ready) ----
# variable overview
var_overview <- data.frame(
  Variable    = c("Age", "Gender", "Education", "Country",
                  "Nscore", "Escore", "Oscore", "Ascore", "Cscore", "Impulsive", "SS",
                  "Coke", "Heroin", "LSD"),
  Type        = c("ordinal (quantified)", "categorical (2)", "ordinal (quantified)",
                  "categorical (4)", rep("continuous", 7), "binary", "binary", "binary"),
  Role        = c(rep("predictor", 11), "response", "response", "response"),
  Description = c("age band (standardised)", "respondent gender",
                  "education level (standardised)", "country (UK / Anglo / Other / USA)",
                  "Neuroticism (NEO-FFI-R)", "Extraversion (NEO-FFI-R)",
                  "Openness (NEO-FFI-R)", "Agreeableness (NEO-FFI-R)",
                  "Conscientiousness (NEO-FFI-R)", "Impulsivity (BIS-11)",
                  "Sensation seeking (ImpSS)", "cocaine use (0/1)",
                  "heroin use (0/1)", "LSD use (0/1)"))
ft_overview <- autofit(bold(flextable(var_overview), part = "header"))
ft_overview <- set_caption(ft_overview, "Variables retained in the analysis")
ft_overview

# user prevalence
prevalence <- data.frame(
  Drug      = c("Cocaine", "Heroin", "LSD"),
  Users     = c(sum(drugs_clean$Coke   == "1"),
                sum(drugs_clean$Heroin == "1"),
                sum(drugs_clean$LSD    == "1")),
  User_rate = round(c(mean(drugs_clean$Coke   == "1"),
                      mean(drugs_clean$Heroin == "1"),
                      mean(drugs_clean$LSD    == "1")), 3))
ft_prev <- autofit(bold(flextable(prevalence), part = "header"))
ft_prev <- set_caption(ft_prev, "User prevalence per drug")
ft_prev

# phi correlations among the three responses
phi <- cor(drugs_cor)
dimnames(phi) <- list(c("Cocaine", "Heroin", "LSD"), c("Cocaine", "Heroin", "LSD"))
phi_df <- data.frame(Drug = rownames(phi), round(phi, 2), row.names = NULL, check.names = FALSE)
ft_corr <- autofit(bold(flextable(phi_df), part = "header"))
ft_corr <- set_caption(ft_corr, "Phi correlations among the three drug responses")
ft_corr

save_as_docx("Variable overview"    = ft_overview,
             "User prevalence"       = ft_prev,
             "Response correlations" = ft_corr,
             path = "report_tables_eda.docx")


# 3. SUPERVISED ANALYSIS ======================================================

## 3.1 Logistic regressions (inference, full data) ----
drugs_clean_coke   <- drugs_clean[ , -c(13, 14)]   # drop Heroin, LSD
drugs_clean_heroin <- drugs_clean[ , -c(12, 14)]   # drop Coke, LSD
drugs_clean_LSD    <- drugs_clean[ , -c(12, 13)]   # drop Coke, Heroin

glm_coke   <- glm(Coke   ~ ., data = drugs_clean_coke,   family = binomial)
glm_heroin <- glm(Heroin ~ ., data = drugs_clean_heroin, family = binomial)
glm_LSD    <- glm(LSD    ~ ., data = drugs_clean_LSD,    family = binomial)

summary(glm_coke);   vif(glm_coke)    # all VIF < 1.6: no multicollinearity
summary(glm_heroin); vif(glm_heroin)
summary(glm_LSD);    vif(glm_LSD)

# NOTE (interpretation / external validity):
# CountryUSA is the largest coefficient for every drug, and it is also the top
# random-forest predictor (see 3.5). This almost certainly reflects how the
# SAMPLE was RECRUITED - a self-selected online survey skewed towards the USA and
# UK - rather than a causal effect of nationality on drug use. Country should be
# read as a proxy for the recruitment channel; the substantive, transferable
# findings are the personality-trait effects.

## 3.2 Odds-ratio table and dot-whisker plot ----
tidy_coke   <- broom::tidy(glm_coke);   tidy_coke$drug   <- "Coke"
tidy_heroin <- broom::tidy(glm_heroin); tidy_heroin$drug <- "Heroin"
tidy_LSD    <- broom::tidy(glm_LSD);    tidy_LSD$drug    <- "LSD"
tidy_drugs  <- rbind(tidy_coke, tidy_heroin, tidy_LSD)

z <- qnorm(0.975)
tidy_drugs$conf.low  <- tidy_drugs$estimate - z * tidy_drugs$std.error
tidy_drugs$conf.high <- tidy_drugs$estimate + z * tidy_drugs$std.error

tidy_plot        <- filter(tidy_drugs, term %in% traits)
tidy_plot$signif <- tidy_plot$conf.low * tidy_plot$conf.high > 0

# dot-and-whisker plot
dw_plot <- ggplot(tidy_plot, aes(x = term, y = estimate, color = drug, alpha = signif)) +
  scale_alpha_manual(values = c("FALSE" = 0.40, "TRUE" = 1)) +
  geom_point(position = position_dodge(width = 0.6)) +
  geom_errorbar(aes(ymin = conf.low, ymax = conf.high),
                position = position_dodge(width = 0.6)) +
  geom_hline(yintercept = 0, linetype = "dashed") +
  labs(x = "personality trait", y = "log-odd estimate", color = "drug") +
  coord_flip()
print(dw_plot)
ggsave("fig_dotwhisker.png", dw_plot, width = 6, height = 5, dpi = 300)

# odds-ratio table
tidy_plot$OR      <- exp(tidy_plot$estimate)
tidy_plot$OR_low  <- exp(tidy_plot$conf.low)
tidy_plot$OR_high <- exp(tidy_plot$conf.high)
tidy_plot$cell    <- paste0(round(tidy_plot$OR, 2), " [",
                            round(tidy_plot$OR_low, 2), "-",
                            round(tidy_plot$OR_high, 2), "]")

odds_comparison_table <- pivot_wider(tidy_plot, id_cols = term,
                                     names_from = drug, values_from = cell)
signif_wide           <- pivot_wider(tidy_plot, id_cols = term,
                                     names_from = drug, values_from = signif)

## 3.3 Cross-validation, threshold selection and test-set comparison ----
# Recode responses as user/nonuser. NOTE: must come AFTER the glm fits in 3.1.
drugs_clean_coke$Coke     <- factor(drugs_clean_coke$Coke,
                                    levels = c(1, 0), labels = c("user", "nonuser"))
drugs_clean_heroin$Heroin <- factor(drugs_clean_heroin$Heroin,
                                    levels = c(1, 0), labels = c("user", "nonuser"))
drugs_clean_LSD$LSD       <- factor(drugs_clean_LSD$LSD,
                                    levels = c(1, 0), labels = c("user", "nonuser"))

youden_threshold <- function(model) {
  oof <- model$pred
  r   <- roc(oof$obs, oof$user, levels = c("nonuser", "user"), direction = "<")
  thr <- coords(r, x = "best", best.method = "youden",
                ret = "threshold", transpose = FALSE)$threshold
  thr[1]
}

metrics_at <- function(model, test_data, response, thr) {
  truth <- test_data[[response]]
  prob  <- predict(model, newdata = test_data, type = "prob")[, "user"]
  pred  <- factor(ifelse(prob >= thr, "user", "nonuser"), levels = levels(truth))
  cm    <- confusionMatrix(pred, truth, positive = "user")
  auc   <- as.numeric(roc(truth, prob, levels = c("nonuser", "user"), direction = "<")$auc)
  c(Threshold   = round(thr, 3),
    Accuracy    = unname(cm$overall["Accuracy"]),
    Sensitivity = unname(cm$byClass["Sensitivity"]),
    Specificity = unname(cm$byClass["Specificity"]),
    BalancedAcc = unname(cm$byClass["Balanced Accuracy"]),
    AUC         = unname(auc))
}

fit_models <- function(formula, train_data, ctrl) {
  set.seed(1); m_glm <- train(formula, data = train_data, method = "glm",
                              family = "binomial", trControl = ctrl, metric = "ROC")
  set.seed(1); m_nb  <- train(formula, data = train_data, method = "naive_bayes",
                              trControl = ctrl, metric = "ROC")
  set.seed(1); m_rf  <- train(formula, data = train_data, method = "rf",
                              trControl = ctrl, metric = "ROC", importance = TRUE)
  list(Logistic = m_glm, NaiveBayes = m_nb, RandomForest = m_rf)
}

compare_models <- function(models, test_data, response, threshold = 0.5) {
  rows <- lapply(models, function(m) {
    thr <- if (identical(threshold, "youden")) youden_threshold(m) else threshold
    metrics_at(m, test_data, response, thr)
  })
  round(do.call(rbind, rows), 3)
}

### COKE ###
set.seed(1)
idx_coke   <- createDataPartition(drugs_clean_coke$Coke, p = 0.75, list = FALSE)
train_coke <- drugs_clean_coke[idx_coke, ];  test_coke <- drugs_clean_coke[-idx_coke, ]
folds_coke <- createFolds(train_coke$Coke, k = 10, returnTrain = TRUE)
ctrl_coke  <- trainControl(index = folds_coke, classProbs = TRUE,
                           summaryFunction = twoClassSummary, savePredictions = "final")
models_coke       <- fit_models(Coke ~ ., train_coke, ctrl_coke)
test_metrics_coke <- compare_models(models_coke, test_coke, "Coke", threshold = 0.5)
test_metrics_coke

### HEROIN ###
set.seed(1)
idx_heroin   <- createDataPartition(drugs_clean_heroin$Heroin, p = 0.75, list = FALSE)
train_heroin <- drugs_clean_heroin[idx_heroin, ]; test_heroin <- drugs_clean_heroin[-idx_heroin, ]
folds_heroin <- createFolds(train_heroin$Heroin, k = 10, returnTrain = TRUE)
ctrl_heroin  <- trainControl(index = folds_heroin, classProbs = TRUE,
                             summaryFunction = twoClassSummary, savePredictions = "final")
models_heroin          <- fit_models(Heroin ~ ., train_heroin, ctrl_heroin)
test_metrics_heroin    <- compare_models(models_heroin, test_heroin, "Heroin", threshold = 0.5)
test_metrics_heroin_yj <- compare_models(models_heroin, test_heroin, "Heroin", threshold = "youden")
test_metrics_heroin
test_metrics_heroin_yj

### LSD ###
set.seed(1)
idx_lsd   <- createDataPartition(drugs_clean_LSD$LSD, p = 0.75, list = FALSE)
train_lsd <- drugs_clean_LSD[idx_lsd, ]; test_lsd <- drugs_clean_LSD[-idx_lsd, ]
folds_lsd <- createFolds(train_lsd$LSD, k = 10, returnTrain = TRUE)
ctrl_lsd  <- trainControl(index = folds_lsd, classProbs = TRUE,
                          summaryFunction = twoClassSummary, savePredictions = "final")
models_lsd       <- fit_models(LSD ~ ., train_lsd, ctrl_lsd)
test_metrics_lsd <- compare_models(models_lsd, test_lsd, "LSD", threshold = 0.5)
test_metrics_lsd

## 3.4 Heroin: probability distributions and Youden threshold ----
mod_h <- models_heroin$Logistic
oof_h <- mod_h$pred
thr_h <- youden_threshold(mod_h)

heroin_density <- ggplot(oof_h, aes(x = user, fill = obs, color = obs)) +
  geom_density(alpha = 0.35) +
  scale_fill_manual(values  = c(user = "#D55E00", nonuser = "#0072B2")) +
  scale_color_manual(values = c(user = "#D55E00", nonuser = "#0072B2")) +
  geom_vline(xintercept = thr_h, linetype = "dashed") +
  annotate("text", x = thr_h, y = 0.2, hjust = -0.05, family = tnr,
           label = paste0("Youden = ", round(thr_h, 3))) +
  labs(x = "predicted P(user)", y = "density",
       fill = "true class", color = "true class")
print(heroin_density)
ggsave("fig_heroin_density.png", heroin_density, width = 6, height = 4, dpi = 300)

## 3.5 Random forest variable importance (permutation) ----
# Permutation importance (type = 1) less biased than Gini.
# CountryUSA ranks first everywhere: consistent with the logistic but most
# plausibly a sampling artifact (see note in 3.1), not a causal effect.
imp_coke   <- randomForest::importance(models_coke$RandomForest$finalModel,   type = 1)
imp_heroin <- randomForest::importance(models_heroin$RandomForest$finalModel, type = 1)
imp_lsd    <- randomForest::importance(models_lsd$RandomForest$finalModel,    type = 1)

imp_coke[order(-imp_coke[, 1]), , drop = FALSE]
imp_heroin[order(-imp_heroin[, 1]), , drop = FALSE]
imp_lsd[order(-imp_lsd[, 1]), , drop = FALSE]

par(family = tnr)   # Times New Roman for base-R plots
varImpPlot(models_coke$RandomForest$finalModel,   type = 1, main = "")
varImpPlot(models_heroin$RandomForest$finalModel, type = 1, main = "")
varImpPlot(models_lsd$RandomForest$finalModel,    type = 1, main = "")

## 3.6 ROC curves on the test set ----
roc_one <- function(model, test_data, response) {
  roc(test_data[[response]],
      predict(model, newdata = test_data, type = "prob")[, "user"],
      levels = c("nonuser", "user"), direction = "<")
}
roc_set <- function(models, test_data, response) {
  list(Logistic     = roc_one(models$Logistic,     test_data, response),
       NaiveBayes   = roc_one(models$NaiveBayes,   test_data, response),
       RandomForest = roc_one(models$RandomForest, test_data, response))
}

roc_coke_plot <- ggroc(roc_set(models_coke, test_coke, "Coke")) +
  geom_abline(slope = 1, intercept = 1, linetype = "dashed")
print(roc_coke_plot)
ggsave("fig_roc_coke.png", roc_coke_plot, width = 5, height = 5, dpi = 300)

roc_heroin_plot <- ggroc(roc_set(models_heroin, test_heroin, "Heroin")) +
  geom_abline(slope = 1, intercept = 1, linetype = "dashed")
print(roc_heroin_plot)
ggsave("fig_roc_heroin.png", roc_heroin_plot, width = 5, height = 5, dpi = 300)

roc_lsd_plot <- ggroc(roc_set(models_lsd, test_lsd, "LSD")) +
  geom_abline(slope = 1, intercept = 1, linetype = "dashed")
print(roc_lsd_plot)
ggsave("fig_roc_lsd.png", roc_lsd_plot, width = 5, height = 5, dpi = 300)

## 3.7 Report tables (supervised, Word-ready) ----
mat_to_df <- function(m, label) {
  data.frame(setNames(list(rownames(m)), label), m,
             row.names = NULL, check.names = FALSE)
}

# odds-ratio table
ft_odds <- flextable(as.data.frame(odds_comparison_table))
for (dr in c("Coke", "Heroin", "LSD")) {
  rows_sig <- which(signif_wide[[dr]])
  if (length(rows_sig) > 0) {
    ft_odds <- bold(ft_odds,  i = rows_sig, j = dr, bold = TRUE)
    ft_odds <- color(ft_odds, i = rows_sig, j = dr, color = brown)
  }
}
ft_odds <- autofit(bold(ft_odds, part = "header"))
ft_odds <- set_caption(ft_odds,
  "Odds ratios for personality traits [95% Wald CI] (bold/brown = significant)")
ft_odds

# consolidated test-performance table
tag_metrics <- function(m, drug) {
  df <- as.data.frame(m); df$Model <- rownames(df); df$Drug <- drug
  df[, c("Drug", "Model", "AUC", "BalancedAcc", "Sensitivity", "Specificity", "Accuracy")]
}
metrics_all <- rbind(tag_metrics(test_metrics_coke,   "Cocaine"),
                     tag_metrics(test_metrics_heroin, "Heroin"),
                     tag_metrics(test_metrics_lsd,    "LSD"))
rownames(metrics_all) <- NULL

ft_metrics <- flextable(metrics_all)
ft_metrics <- merge_v(ft_metrics, j = "Drug")
ft_metrics <- valign(ft_metrics, j = "Drug", valign = "top")
ft_metrics <- hline(ft_metrics, i = c(3, 6))
for (d in unique(metrics_all$Drug)) {
  rows_d <- which(metrics_all$Drug == d)
  best   <- rows_d[which.max(metrics_all$AUC[rows_d])]
  ft_metrics <- bold(ft_metrics,  i = best, j = "AUC", bold = TRUE)
  ft_metrics <- color(ft_metrics, i = best, j = "AUC", color = brown)
}
ft_metrics <- autofit(bold(ft_metrics, part = "header"))
ft_metrics <- set_caption(ft_metrics,
  "Test-set performance by drug and model (threshold 0.5; AUC threshold-independent, best per drug in bold)")
ft_metrics

# heroin at Youden threshold
ft_heroin_yj <- autofit(bold(flextable(mat_to_df(test_metrics_heroin_yj, "Model")), part = "header"))
ft_heroin_yj <- set_caption(ft_heroin_yj,
  "Test-set performance - Heroin (Youden threshold, corrects for class imbalance)")
ft_heroin_yj

# CV-AUC (training) vs test-AUC: stability / overfitting check (all drugs x models)
cv_vs_test <- function(models, test_metrics, drug) {
  cv <- sapply(models, function(m) getTrainPerf(m)$TrainROC)
  data.frame(Drug     = drug,
             Model    = names(models),
             CV_AUC   = round(as.numeric(cv), 3),
             Test_AUC = round(test_metrics[names(models), "AUC"], 3),
             row.names = NULL)
}
auc_all <- rbind(cv_vs_test(models_coke,   test_metrics_coke,   "Cocaine"),
                 cv_vs_test(models_heroin, test_metrics_heroin, "Heroin"),
                 cv_vs_test(models_lsd,    test_metrics_lsd,    "LSD"))
rownames(auc_all) <- NULL

ft_auc <- flextable(auc_all)
ft_auc <- merge_v(ft_auc, j = "Drug")
ft_auc <- valign(ft_auc, j = "Drug", valign = "top")
ft_auc <- hline(ft_auc, i = c(3, 6))
ft_auc <- autofit(bold(ft_auc, part = "header"))
ft_auc <- set_caption(ft_auc,
  "Cross-validation AUC (training) vs test-set AUC, by drug and model (stability check)")
ft_auc

save_as_docx("Odds ratios"        = ft_odds,
             "Test performance"   = ft_metrics,
             "Heroin (Youden)"    = ft_heroin_yj,
             "CV vs test AUC"     = ft_auc,
             path = "report_tables_supervised.docx")


# 4. UNSUPERVISED ANALYSIS ====================================================
# PCA + k-means on the 7 personality traits only.
# Demographics and drug responses are used ONLY as profiling overlays after
# clustering - they never enter the distance matrix (that would be circular).

## 4.1 PCA ----
X <- scale(drugs_clean[, traits])

pca <- prcomp(X, center = TRUE, scale. = FALSE)
summary(pca)
round(pca$rotation[, 1:3], 2)

# scree plot (% variance explained)
ve    <- pca$sdev^2 / sum(pca$sdev^2)
scree <- data.frame(PC = factor(1:length(ve)), prop = ve)
scree_plot <- ggplot(scree, aes(PC, prop)) +
  geom_col(fill = "#4A90D9") +
  geom_text(aes(label = paste0(round(prop * 100), "%")), vjust = -0.4, size = 3.5) +
  scale_y_continuous(labels = function(x) paste0(round(x * 100), "%"),
                     expand = expansion(mult = c(0, 0.1))) +
  labs(x = "component", y = "% variance explained")
print(scree_plot)
ggsave("fig_scree.png", scree_plot, width = 6, height = 4, dpi = 300)

# loadings biplot: the 7 trait arrows on the PC1-PC2 plane (interprets the axes)
load_df <- as.data.frame(pca$rotation[, 1:2])
load_df$trait <- rownames(load_df)
loadings_plot <- ggplot(load_df) +
  geom_segment(aes(x = 0, y = 0, xend = PC1, yend = PC2),
               arrow = arrow(length = unit(0.2, "cm")), color = "#4A90D9", linewidth = 0.6) +
  geom_text(aes(x = PC1, y = PC2, label = trait), vjust = -0.4, size = 3.5) +
  geom_hline(yintercept = 0, linetype = "dashed", color = "grey70") +
  geom_vline(xintercept = 0, linetype = "dashed", color = "grey70") +
  scale_x_continuous(expand = expansion(mult = 0.2)) +
  scale_y_continuous(expand = expansion(mult = 0.15)) +
  coord_equal() +
  labs(x = paste0("PC1 (", round(ve[1] * 100), "%)"),
       y = paste0("PC2 (", round(ve[2] * 100), "%)"))
print(loadings_plot)
ggsave("fig_loadings.png", loadings_plot, width = 5.5, height = 5, dpi = 300)

## 4.2 Choosing k ----
par(family = tnr)   # Times New Roman for base-R plots
set.seed(1)
wss <- sapply(1:10, function(k) kmeans(X, centers = k, nstart = 25, iter.max = 50)$tot.withinss)
plot(1:10, wss, type = "b", xlab = "k", ylab = "within-cluster SS", main = "")

sil <- sapply(2:10, function(k) {
  km <- kmeans(X, centers = k, nstart = 25, iter.max = 50)
  mean(silhouette(km$cluster, dist(X))[, 3])
})
plot(2:10, sil, type = "b", xlab = "k", ylab = "avg silhouette", main = "")

# k = 2: best silhouette (~0.19); weak structure (continuum, not discrete types)
# -> reported honestly. k = 2 splits the sample along the disinhibition axis.
set.seed(1)
km <- kmeans(X, centers = 2, nstart = 25, iter.max = 50)

# label the clusters
drugs_clean$cluster <- factor(km$cluster, levels = c(1, 2),
                               labels = c("Controlled", "Disinhibited"))
table(drugs_clean$cluster)

## 4.3 Visualisation on PC1-PC2 ----
viz <- data.frame(PC1    = pca$x[, 1],
                  PC2    = pca$x[, 2],
                  cluster = drugs_clean$cluster,
                  Coke    = drugs_clean$Coke,
                  Heroin  = drugs_clean$Heroin,
                  LSD     = drugs_clean$LSD)

plot_use <- function(drug) {
  ggplot(viz, aes(PC1, PC2, color = .data[[drug]])) +
    geom_point(alpha = 0.5) +
    scale_color_manual(values = c("0" = "#0072B2", "1" = "#D55E00"),
                       labels = c("non-user", "user")) +
    labs(color = drug)
}

pca_cluster_plot <- ggplot(viz, aes(PC1, PC2, color = cluster)) +
  geom_point(alpha = 0.5) +
  scale_color_manual(values = c(Controlled = "#0072B2", Disinhibited = "#D55E00"))
print(pca_cluster_plot)
ggsave("fig_pca_clusters.png", pca_cluster_plot, width = 6, height = 5, dpi = 300)

ggsave("fig_pca_coke.png",   plot_use("Coke"),   width = 6, height = 5, dpi = 300)
ggsave("fig_pca_heroin.png", plot_use("Heroin"), width = 6, height = 5, dpi = 300)
ggsave("fig_pca_lsd.png",    plot_use("LSD"),    width = 6, height = 5, dpi = 300)

## 4.4 Cluster profiling ----
round(km$centers, 2)
round(prop.table(table(drugs_clean$cluster, drugs_clean$Coke),   1), 2)
round(prop.table(table(drugs_clean$cluster, drugs_clean$Heroin), 1), 2)
round(prop.table(table(drugs_clean$cluster, drugs_clean$LSD),    1), 2)
round(prop.table(table(drugs_clean$cluster, drugs_clean$Gender),  1), 2)
round(prop.table(table(drugs_clean$cluster, drugs_clean$Country), 1), 2)
aggregate(cbind(Age, Education) ~ cluster, data = drugs_clean, FUN = mean)

# --- heatmap 1: personality profile (diverging scale, centred at 0) ---
centers_df <- as.data.frame(km$centers)
centers_df$cluster <- c("Controlled", "Disinhibited")
centers_long <- pivot_longer(centers_df, cols = all_of(traits),
                             names_to = "trait", values_to = "mean")
centers_long$trait   <- factor(centers_long$trait,   levels = rev(traits))
centers_long$cluster <- factor(centers_long$cluster, levels = c("Controlled", "Disinhibited"))

heatmap1 <- ggplot(centers_long, aes(x = cluster, y = trait, fill = mean)) +
  geom_tile(color = "white", linewidth = 1.2) +
  geom_text(aes(label = sprintf("%.2f", mean)), size = 4) +
  scale_fill_gradient2(low = "#4575B4", mid = "white", high = "#D73027",
                       midpoint = 0, name = "std. mean") +
  labs(x = NULL, y = NULL) +
  theme(panel.grid = element_blank())
print(heatmap1)
ggsave("fig_heatmap_personality.png", heatmap1, width = 5, height = 5, dpi = 300)

# --- heatmap 2: drug consumption rates per cluster (sequential scale) ---
rate <- function(x) tapply(x, drugs_clean$cluster, mean)
cons <- data.frame(
  Cluster      = factor(c("Controlled", "Disinhibited"), levels = c("Controlled", "Disinhibited")),
  `Cocaine`    = as.numeric(rate(drugs_clean$Coke   == "1")),
  `Heroin`     = as.numeric(rate(drugs_clean$Heroin == "1")),
  `LSD`        = as.numeric(rate(drugs_clean$LSD    == "1")),
  check.names  = FALSE)
cons_long <- pivot_longer(cons, cols = -Cluster, names_to = "drug", values_to = "pct")
cons_long$drug <- factor(cons_long$drug, levels = rev(c("Cocaine", "Heroin", "LSD")))

heatmap2 <- ggplot(cons_long, aes(x = Cluster, y = drug, fill = pct)) +
  geom_tile(color = "white", linewidth = 1.2) +
  geom_text(aes(label = paste0(round(pct * 100), "%")), size = 4) +
  scale_fill_gradient(low = "#FFF5EB", high = "#D94801",
                      labels = function(x) paste0(round(x * 100), "%"),
                      name = "user rate") +
  labs(x = NULL, y = NULL) +
  theme(panel.grid = element_blank())
print(heatmap2)
ggsave("fig_heatmap_consumption.png", heatmap2, width = 5, height = 4, dpi = 300)

## 4.5 PC1/PC2 means by drug (exploratory complement to supervised) ----
pcs <- data.frame(PC1 = pca$x[, 1], PC2 = pca$x[, 2],
                  Coke = drugs_clean$Coke, Heroin = drugs_clean$Heroin, LSD = drugs_clean$LSD)
aggregate(cbind(PC1, PC2) ~ Coke,   data = pcs, FUN = mean)
aggregate(cbind(PC1, PC2) ~ Heroin, data = pcs, FUN = mean)
aggregate(cbind(PC1, PC2) ~ LSD,    data = pcs, FUN = mean)

## 4.6 Report tables (unsupervised, Word-ready) ----
cluster_profile <- data.frame(
  Cluster = c("Controlled", "Disinhibited"),
  round(km$centers, 2),
  row.names = NULL, check.names = FALSE)
ft_profile <- autofit(bold(flextable(cluster_profile), part = "header"))
ft_profile <- set_caption(ft_profile, "Cluster personality profiles (standardised means)")
ft_profile

cluster_consumption <- data.frame(
  Cluster = c("Controlled", "Disinhibited"),
  Cocaine = round(as.numeric(rate(drugs_clean$Coke   == "1")), 2),
  Heroin  = round(as.numeric(rate(drugs_clean$Heroin == "1")), 2),
  LSD     = round(as.numeric(rate(drugs_clean$LSD    == "1")), 2),
  N       = as.integer(table(drugs_clean$cluster)),
  row.names = NULL)
ft_consumption <- flextable(cluster_consumption)
for (dr in c("Cocaine", "Heroin", "LSD")) {
  hi <- which.max(cluster_consumption[[dr]])
  ft_consumption <- bold(ft_consumption,  i = hi, j = dr, bold = TRUE)
  ft_consumption <- color(ft_consumption, i = hi, j = dr, color = brown)
}
ft_consumption <- autofit(bold(ft_consumption, part = "header"))
ft_consumption <- set_caption(ft_consumption,
  "User rate per cluster (bold/brown = higher rate) and cluster size")
ft_consumption

save_as_docx("Cluster personality profiles" = ft_profile,
             "User rate per cluster"         = ft_consumption,
             path = "report_tables_unsupervised.docx")
