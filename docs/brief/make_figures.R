# Build the brief's figures with ggplot2.
# Run from the repository root:  Rscript docs/brief/make_figures.R
#
# The architecture diagram is drawn here. The decision curve, subgroup audit and feature
# importance are drawn from ../results/metrics.json, mirroring src/readmit/plots.py. The
# reliability and ROC plots need test-set predictions, which are not stored, so they are copied
# from ../results/ as produced by the pipeline.

suppressPackageStartupMessages(library(jsonlite))

args <- commandArgs(trailingOnly = FALSE)
script <- sub("^--file=", "", args[grep("^--file=", args)])
HERE <- if (length(script)) dirname(normalizePath(script)) else getwd()
source(file.path(HERE, "theme_brief.R"))
FIG <- file.path(HERE, "figures")
RESULTS <- file.path(dirname(HERE), "results")
dir.create(FIG, showWarnings = FALSE)

MODEL_COL <- c(xgboost = BRIEF_PAL[["navy"]], logistic = BRIEF_PAL[["teal"]], mlp = BRIEF_PAL[["ochre"]])
MODEL_LAB <- c(xgboost = "XGBoost", logistic = "logistic regression", mlp = "neural network")

# ---- Study design -----------------------------------------------------------
architecture <- function() {
  nodes <- data.frame(
    id = c("data", "clean", "train", "calib", "test", "models", "select", "disc", "dca"),
    x  = c(0.95, 3.025, 5.225, 5.225, 5.225, 7.425, 7.425, 9.85, 9.85),
    y  = c(2.0, 2.0, 3.15, 2.0, 0.85, 3.15, 2.0, 2.95, 1.2),
    w  = c(1.85, 1.85, 1.65, 1.65, 1.65, 1.95, 1.95, 2.0, 2.0),
    h  = c(0.95, 1.6, 0.8, 0.8, 0.8, 0.8, 0.95, 1.1, 1.45),
    label = c("UCI Diabetes 130
101,766 encounters",
              "Clean + build
features (drop
death/hospice,
ICD-9 groups,
patient history)",
              "Train 60%
(patients)", "Calibration 20%
(patients)", "Test 20%
(patients)",
              "LogReg / XGBoost
/ MLP", "Select model;
Platt / isotonic /
Venn-Abers",
              "Discrimination +
calibration
(clustered
bootstrap CIs)",
              "Decision curve,
subgroup audit,
SHAP, model card"),
    kind = c("plain", "plain", "main", "main", "main", "plain", "plain", "plain", "plain")
  )
  ar <- arrow(length = unit(0.12, "cm"), type = "closed")
  seg <- function(x, y, xend, yend) data.frame(x = x, y = y, xend = xend, yend = yend)
  # Connector lines without heads: the split spine and the selection spine.
  lines <- rbind(seg(3.95, 2.0, 4.15, 2.0), seg(4.15, 0.85, 4.15, 3.15),
                 seg(8.4, 2.0, 8.6, 2.0), seg(8.6, 1.2, 8.6, 2.95))
  arrows <- rbind(seg(1.875, 2.0, 2.1, 2.0),
                  seg(4.15, 3.15, 4.4, 3.15), seg(4.15, 2.0, 4.4, 2.0), seg(4.15, 0.85, 4.4, 0.85),
                  seg(6.05, 3.15, 6.45, 3.15), seg(6.05, 2.0, 6.45, 2.0),
                  seg(7.425, 2.75, 7.425, 2.475),
                  seg(8.6, 2.95, 8.85, 2.95), seg(8.6, 1.2, 8.85, 1.2),
                  seg(6.05, 0.6, 8.75, 0.6))
  # Both evaluation boxes are computed on the test split, so the test arrow enters a dashed
  # frame around them rather than one box.
  p <- diagram_brief(nodes, xlim = c(0, 10.97), ylim = c(0.25, 3.75), size = 2.8) +
    annotate("rect", xmin = 8.75, xmax = 10.95, ymin = 0.3, ymax = 3.7, fill = NA,
             colour = BRIEF_PAL[["slate"]], linewidth = 0.45, linetype = "dashed") +
    geom_segment(data = lines, aes(x = x, y = y, xend = xend, yend = yend),
                 colour = "#555555", linewidth = 0.45) +
    geom_segment(data = arrows, aes(x = x, y = y, xend = xend, yend = yend),
                 colour = "#555555", linewidth = 0.45, arrow = ar)
  save_brief(p, file.path(FIG, "architecture.png"), width = 6.3, height = 2.1)
}

# ---- Decision curve ---------------------------------------------------------
decision_curve <- function(metrics) {
  d <- metrics$decision_curve
  t <- unlist(d$thresholds)
  models <- intersect(names(MODEL_COL), names(d))
  lev <- c(paste0(MODEL_LAB[models], " (Venn-Abers)"), "flag everyone", "flag no one")
  curves <- do.call(rbind, lapply(models, function(m)
    data.frame(t = t, nb = unlist(d[[m]]), series = paste0(MODEL_LAB[[m]], " (Venn-Abers)"))))
  refs <- rbind(data.frame(t = t, nb = unlist(d$treat_all), series = "flag everyone"),
                data.frame(t = t, nb = unlist(d$treat_none), series = "flag no one"))
  all <- rbind(curves, refs)
  all$series <- factor(all$series, levels = lev)
  cols <- setNames(c(unname(MODEL_COL[models]), BRIEF_MUTE, BRIEF_INK), lev)
  ltys <- setNames(c(rep("solid", length(models)), "dotted", "solid"), lev)
  lwds <- setNames(c(rep(0.7, length(models)), 0.6, 0.35), lev)
  ymax <- max(curves$nb)
  p <- ggplot(all, aes(t, nb, colour = series, linetype = series, linewidth = series)) +
    geom_vline(xintercept = metrics$decision_threshold, colour = "#a8a8a8", linewidth = 0.35,
               linetype = "dashed") +
    geom_line() +
    scale_colour_manual(values = cols) + scale_linetype_manual(values = ltys) +
    scale_linewidth_manual(values = lwds) +
    coord_cartesian(ylim = c(-0.01, ymax * 1.3 + 1e-3)) +
    labs(x = "Threshold probability", y = "Net benefit") +
    theme_brief(base_size = 9) +
    theme(legend.position = "inside", legend.position.inside = c(0.99, 0.99),
          legend.justification = c(1, 1), legend.key.width = unit(1.2, "lines"),
          legend.key.height = unit(0.7, "lines"), legend.text = element_text(size = 7.2),
          legend.background = element_rect(fill = "white", colour = NA))
  save_brief(p, file.path(FIG, "decision_curve.png"), width = 3.3, height = 2.3)
}

# ---- Subgroup audit ---------------------------------------------------------
subgroups <- function(metrics) {
  rows <- Filter(function(r) !is.null(r$tpr), metrics$subgroup_audit)
  lab <- vapply(rows, function(r) sprintf("%s: %s (n=%s)", sub("_band", "", r$attribute), r$group,
                                          format(r$n, big.mark = ",")), "")
  panel <- c(tpr = "Sensitivity (TPR) at 0.15", oe_ratio = "Observed / expected ratio")
  df <- do.call(rbind, lapply(names(panel), function(k) data.frame(
    label = lab, panel = panel[[k]],
    est = vapply(rows, function(r) r[[k]], 0),
    lo = vapply(rows, function(r) r[[paste0(k, "_ci")]][[1]], 0),
    hi = vapply(rows, function(r) r[[paste0(k, "_ci")]][[2]], 0))))
  df$label <- factor(df$label, levels = rev(lab))
  df$panel <- factor(df$panel, levels = unname(panel))
  ref <- data.frame(panel = factor(panel[["oe_ratio"]], levels = unname(panel)), x = 1)
  p <- ggplot(df, aes(y = label)) +
    geom_vline(data = ref, aes(xintercept = x), colour = BRIEF_MUTE, linewidth = 0.35,
               linetype = "dashed") +
    geom_errorbar(aes(xmin = lo, xmax = hi), orientation = "y", width = 0.3,
                  colour = BRIEF_HILITE, linewidth = 0.4) +
    geom_point(aes(x = est), colour = BRIEF_HILITE, size = 1.4) +
    facet_wrap(~panel, scales = "free_x") +
    labs(x = NULL, y = NULL) +
    theme_brief(base_size = 9, grid = "x") +
    theme(strip.text = element_text(size = 8, face = "bold", hjust = 0))
  save_brief(p, file.path(FIG, "subgroup_audit.png"), width = 5.2, height = 2.5)
}

# ---- Feature importance (kept in the figures folder, not cited in the brief) ----
importance <- function(metrics) {
  imp <- metrics$xgboost_mean_abs_shap_top15
  if (is.null(imp)) return(invisible())
  df <- data.frame(feature = names(imp), value = unlist(imp))
  df$feature <- factor(df$feature, levels = rev(df$feature))
  p <- ggplot(df, aes(value, feature)) +
    geom_col(fill = BRIEF_HILITE, width = 0.7) +
    geom_text(aes(label = sprintf("%.3f", value)), hjust = -0.15, size = 2.6, family = BRIEF_FONT,
              colour = BRIEF_INK) +
    scale_x_continuous(expand = expansion(mult = c(0, 0.12))) +
    labs(x = "Mean |SHAP| (log-odds), one-hot levels summed", y = NULL) +
    theme_brief(base_size = 9, grid = "x")
  save_brief(p, file.path(FIG, "importance.png"), width = 5.0, height = 3.6)
}

metrics <- fromJSON(file.path(RESULTS, "metrics.json"), simplifyVector = FALSE)
architecture()
decision_curve(metrics)
subgroups(metrics)
importance(metrics)
for (name in c("reliability.png", "roc.png")) {
  src <- file.path(RESULTS, name)
  if (file.exists(src)) file.copy(src, file.path(FIG, name), overwrite = TRUE)
}
