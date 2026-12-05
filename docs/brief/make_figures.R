# Build the brief's figures with ggplot2.
# Run from the repository root:  Rscript docs/brief/make_figures.R
#
# The architecture diagram is drawn here. Every other figure is drawn from the result files in
# ../results/ (metrics.json from `readmit run-all`, shift.json from `readmit shift`). Set the
# environment variable READMIT_RESULTS to read the result files from another folder.

suppressPackageStartupMessages(library(jsonlite))

args <- commandArgs(trailingOnly = FALSE)
script <- sub("^--file=", "", args[grep("^--file=", args)])
HERE <- if (length(script)) dirname(normalizePath(script)) else getwd()
source(file.path(HERE, "theme_brief.R"))
FIG <- file.path(HERE, "figures")
RESULTS <- Sys.getenv("READMIT_RESULTS", file.path(dirname(HERE), "results"))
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

# ---- Follow-up programme by capacity ----------------------------------------
dollars_k <- function(x) ifelse(is.na(x), NA, paste0(ifelse(x < 0, "−", ""), "$", abs(x), "k"))

program_capacity <- function(metrics) {
  fp <- metrics$follow_up_program
  pol <- fp$transitional_care$policies
  tops <- grep("^top_[0-9.]+$", names(pol), value = TRUE)
  panel <- c(reached = "Readmissions reached per 1,000 discharges",
             net = "Net saving per 1,000 discharges ($ thousands)")
  one <- function(p, series) {
    r <- pol[[p]]$reached; n <- pol[[p]]$net_saving
    data.frame(x = pol[[p]]$contacted$est / 1000,
               est = c(r$est, n$est / 1000),
               lo = c(r$ci[[1]], n$ci[[1]] / 1000), hi = c(r$ci[[2]], n$ci[[2]] / 1000),
               panel = unname(panel), series = series)
  }
  model <- do.call(rbind, lapply(c(tops, if (!is.null(pol$threshold_pstar)) "threshold_pstar"),
                                 one, series = "model, top k%"))
  model <- model[order(model$x), ]
  every <- one("everyone", "call everyone")
  pts <- rbind(model, every,
               data.frame(x = 0, est = 0, lo = 0, hi = 0, panel = unname(panel),
                          series = "call nobody"))
  if (!is.null(pol$rule_prior_inpatient))
    pts <- rbind(pts, one("rule_prior_inpatient", "rule: inpatient stay in prior year"))
  laces <- grep("^lace_ge_", names(pol), value = TRUE)
  if (length(laces))
    pts <- rbind(pts, do.call(rbind, lapply(laces, one, series = "adapted LACE cutoffs")))
  lev <- c("model, top k%", "call everyone", "call nobody", "rule: inpatient stay in prior year",
           "adapted LACE cutoffs")
  pts$series <- factor(pts$series, levels = lev)
  pts$panel <- factor(pts$panel, levels = unname(panel))
  line <- rbind(data.frame(x = 0, est = 0, lo = 0, hi = 0, panel = unname(panel),
                           series = "model, top k%"), model, every)
  line$panel <- factor(line$panel, levels = unname(panel))
  rand <- data.frame(x = c(0, 1), est = c(0, 1000 * fp$prevalence),
                     panel = factor(panel[["reached"]], levels = unname(panel)))
  hl <- data.frame(x = pol[["top_0.20"]]$contacted$est / 1000)
  cols <- setNames(c(BRIEF_HILITE, BRIEF_PAL[["ochre"]], BRIEF_INK, BRIEF_PAL[["brick"]],
                     BRIEF_PAL[["teal"]]), lev)
  shp <- setNames(c(16, 15, 1, 17, 18), lev)
  p <- ggplot(pts, aes(x, est)) +
    geom_hline(yintercept = 0, colour = "#9a9a9a", linewidth = 0.3) +
    geom_vline(data = hl, aes(xintercept = x), colour = "#bdbdbd", linewidth = 0.3,
               linetype = "dashed") +
    geom_line(data = rand, aes(x, est), colour = BRIEF_MUTE, linewidth = 0.4,
              linetype = "dotted") +
    geom_line(data = line, aes(x, est), colour = BRIEF_HILITE, linewidth = 0.5) +
    geom_errorbar(aes(ymin = lo, ymax = hi, colour = series), width = 0.02, linewidth = 0.4) +
    geom_point(aes(colour = series, shape = series), size = 1.6) +
    scale_colour_manual(values = cols) + scale_shape_manual(values = shp) +
    scale_x_continuous(labels = percent_format(accuracy = 1), breaks = seq(0, 1, 0.2)) +
    facet_wrap(~panel, scales = "free_y") +
    labs(x = "Share of discharges contacted", y = NULL) +
    theme_brief(base_size = 9) +
    guides(colour = guide_legend(nrow = 2), shape = guide_legend(nrow = 2)) +
    theme(legend.text = element_text(size = 7.4), strip.text = element_text(size = 8))
  save_brief(p, file.path(FIG, "program_capacity.png"), width = 6.4, height = 2.9)
}

# ---- One-way sensitivity (tornado) -----------------------------------------
tornado_plot <- function(metrics) {
  t <- metrics$follow_up_program[["tornado_top_0.20"]]
  base <- t$base_net_saving / 1000
  fmt <- function(name, v) {
    if (grepl("relative risk", name)) sprintf("RR %.2f", v)
    else paste0("$", format(round(v), big.mark = ","))
  }
  df <- do.call(rbind, lapply(t$rows, function(r) data.frame(
    parameter = r$parameter,
    lo_val = r$net_saving_at_low / 1000, hi_val = r$net_saving_at_high / 1000,
    lo_lab = fmt(r$parameter, r$low_value), hi_lab = fmt(r$parameter, r$high_value))))
  df$span <- abs(df$hi_val - df$lo_val)
  df$parameter <- factor(df$parameter, levels = df$parameter[order(df$span)])
  df$yy <- as.numeric(df$parameter)
  df$xmin <- pmin(df$lo_val, df$hi_val); df$xmax <- pmax(df$lo_val, df$hi_val)
  df$lab_min <- ifelse(df$lo_val < df$hi_val, df$lo_lab, df$hi_lab)
  df$lab_max <- ifelse(df$lo_val < df$hi_val, df$hi_lab, df$lo_lab)
  rng <- range(c(df$xmin, df$xmax, 0))
  pad <- diff(rng) * 0.28
  p <- ggplot(df) +
    geom_vline(xintercept = 0, colour = "#9a9a9a", linewidth = 0.3) +
    geom_rect(aes(xmin = xmin, xmax = xmax, ymin = yy - 0.3, ymax = yy + 0.3), fill = BRIEF_BASE) +
    geom_vline(xintercept = base, colour = BRIEF_HILITE, linewidth = 0.5) +
    geom_text(aes(x = xmin, y = yy, label = lab_min), hjust = 1.08, size = 2.4,
              family = BRIEF_FONT, colour = BRIEF_INK) +
    geom_text(aes(x = xmax, y = yy, label = lab_max), hjust = -0.08, size = 2.4,
              family = BRIEF_FONT, colour = BRIEF_INK) +
    scale_y_continuous(breaks = df$yy, labels = as.character(df$parameter)) +
    scale_x_continuous(labels = dollars_k, limits = c(rng[1] - pad, rng[2] + pad)) +
    labs(x = "Net saving per 1,000 discharges", y = NULL) +
    theme_brief(base_size = 8.5, grid = "x")
  save_brief(p, file.path(FIG, "tornado.png"), width = 3.25, height = 1.7)
}

# ---- Where the model adds value over the better default ---------------------
value_surface_plot <- function(metrics) {
  vs <- metrics$follow_up_program$value_surface
  df <- data.frame(rr = vapply(vs, function(r) r$rr, 0),
                   cost = vapply(vs, function(r) r$contact_cost, 0),
                   gain = vapply(vs, function(r) r$model_minus_best_default, 0) / 1000,
                   everyone = vapply(vs, function(r) r$everyone, 0) / 1000)
  sc <- metrics$follow_up_program$scenarios
  pts <- data.frame(cost = vapply(sc, function(s) s$contact_cost, 0),
                    rr = vapply(sc, function(s) s$rr, 0),
                    lab = vapply(sc, function(s) s$name, ""))
  pts$hj <- ifelse(pts$cost < 20, -0.12, 1.08)
  w <- mean(diff(log10(sort(unique(df$cost)))))
  p <- ggplot(df, aes(log10(cost), rr)) +
    geom_tile(aes(fill = gain), width = w, height = 0.01) +
    geom_contour(aes(z = everyone), breaks = 0, colour = BRIEF_PAL[["ochre"]], linewidth = 0.5,
                 linetype = "dashed") +
    geom_point(data = pts, shape = 21, fill = "white", colour = BRIEF_INK, size = 1.8,
               stroke = 0.5) +
    geom_text(data = pts, aes(label = lab, hjust = hj), vjust = -0.7, size = 2.3,
              family = BRIEF_FONT, colour = BRIEF_INK) +
    scale_fill_gradient2(low = BRIEF_PAL[["brick"]], mid = "#ffffff", high = BRIEF_PAL[["navy"]],
                         midpoint = 0, name = "Gain", labels = dollars_k) +
    scale_x_continuous(breaks = log10(c(2, 10, 50, 200, 1000)),
                       labels = c("$2", "$10", "$50", "$200", "$1,000"), expand = c(0, 0)) +
    scale_y_continuous(expand = c(0, 0)) +
    labs(x = "Cost per patient contacted", y = "Intervention relative risk") +
    theme_brief(base_size = 8.5, grid = "none") +
    theme(legend.position = "right", legend.title = element_text(size = 7, colour = BRIEF_MUTE),
          legend.key.height = unit(1.3, "lines"), legend.key.width = unit(0.5, "lines"),
          legend.text = element_text(size = 6.6))
  save_brief(p, file.path(FIG, "value_surface.png"), width = 3.25, height = 2.3)
}

# ---- Deployment-style holdouts ---------------------------------------------
HOLDOUT_LAB <- c(later_encounters = "Later 20% of encounters", emergency = "Admitted via emergency",
                 referral = "Admitted on referral", transfer = "Transferred in",
                 InternalMedicine = "Internal medicine", `Emergency/Trauma` = "Emergency/trauma",
                 `Family/GeneralPractice` = "Family/general practice", Cardiology = "Cardiology",
                 Surgery = "Surgery (all)")

shift_plot <- function(shift) {
  hs <- shift$holdouts
  lab <- vapply(hs, function(h) sprintf("%s (n=%s)", HOLDOUT_LAB[[h$name]],
                                        format(h$n, big.mark = ",")), "")
  panel <- c(auroc = "AUROC", cal_in_the_large = "Calibration in the large",
             cal_slope = "Calibration slope")
  df <- do.call(rbind, lapply(names(panel), function(k) data.frame(
    label = lab, panel = panel[[k]], est = vapply(hs, function(h) h[[k]], 0),
    lo = vapply(hs, function(h) h[[paste0(k, "_ci")]][[1]], 0),
    hi = vapply(hs, function(h) h[[paste0(k, "_ci")]][[2]], 0))))
  ref <- do.call(rbind, lapply(seq_along(hs), function(i) {
    r <- hs[[i]]$reference_model_same_group
    if (is.null(r)) return(NULL)
    data.frame(label = lab[i], panel = c(panel[["auroc"]], panel[["cal_in_the_large"]]),
               est = c(r$auroc, r$cal_in_the_large))
  }))
  lines <- data.frame(panel = unname(panel[c("cal_in_the_large", "cal_slope")]), x = c(0, 1))
  lev <- rev(lab)
  df$label <- factor(df$label, levels = lev)
  ref$label <- factor(ref$label, levels = lev)
  df$panel <- factor(df$panel, levels = unname(panel))
  ref$panel <- factor(ref$panel, levels = unname(panel))
  lines$panel <- factor(lines$panel, levels = unname(panel))
  p <- ggplot(df, aes(y = label)) +
    geom_vline(data = lines, aes(xintercept = x), colour = BRIEF_MUTE, linewidth = 0.35,
               linetype = "dashed") +
    geom_errorbar(aes(xmin = lo, xmax = hi), orientation = "y", width = 0.3,
                  colour = BRIEF_HILITE, linewidth = 0.4) +
    geom_point(aes(x = est, shape = "model developed without this setting"),
               colour = BRIEF_HILITE, size = 1.4) +
    geom_point(data = ref, aes(x = est, shape = "random-split model, same group"),
               colour = BRIEF_PAL[["ochre"]], size = 1.6, stroke = 0.7) +
    scale_shape_manual(values = c(`model developed without this setting` = 16,
                                  `random-split model, same group` = 4)) +
    facet_wrap(~panel, scales = "free_x") +
    labs(x = NULL, y = NULL) +
    theme_brief(base_size = 9, grid = "x") +
    theme(strip.text = element_text(size = 8, face = "bold", hjust = 0),
          legend.text = element_text(size = 7.4))
  save_brief(p, file.path(FIG, "shift.png"), width = 6.4, height = 2.9)
}

# ---- Reliability and ROC (from the curve points stored in metrics.json) ------
CAL_LAB <- c(uncalibrated = "raw", platt = "Platt", isotonic = "isotonic", venn_abers = "Venn-Abers")

reliability_plot <- function(metrics) {
  cv <- metrics$curves$reliability
  m <- metrics$selected_model
  df <- do.call(rbind, lapply(names(cv), function(k) data.frame(
    x = unlist(cv[[k]]$mean_pred), y = unlist(cv[[k]]$observed),
    series = sprintf("%s (ECE %.3f)", CAL_LAB[[k]], metrics$test_metrics[[m]][[k]]$ece))))
  df$series <- factor(df$series, levels = unique(df$series))
  top <- max(df$x, df$y) * 1.05
  p <- ggplot(df, aes(x, y, colour = series)) +
    geom_abline(slope = 1, intercept = 0, colour = BRIEF_MUTE, linewidth = 0.35,
                linetype = "dashed") +
    geom_line(linewidth = 0.45) + geom_point(size = 1.1) +
    scale_colour_manual(values = unname(BRIEF_PAL[c("slate", "teal", "ochre", "navy")])) +
    coord_equal(xlim = c(0, top), ylim = c(0, top)) +
    labs(x = "Mean predicted risk (decile)", y = "Observed readmission rate") +
    theme_brief(base_size = 9, grid = "both") +
    theme(legend.position = "inside", legend.position.inside = c(0.02, 0.98),
          legend.justification = c(0, 1), legend.text = element_text(size = 7))
  save_brief(p, file.path(FIG, "reliability.png"), width = 3.2, height = 3.0)
}

roc_plot <- function(metrics) {
  cv <- metrics$curves$roc
  models <- intersect(names(MODEL_COL), names(cv))
  df <- do.call(rbind, lapply(models, function(m) data.frame(
    fpr = unlist(cv[[m]]$fpr), tpr = unlist(cv[[m]]$tpr),
    series = sprintf("%s (AUROC %.3f)", MODEL_LAB[[m]],
                     metrics$test_metrics[[m]]$uncalibrated$auroc))))
  df$series <- factor(df$series, levels = unique(df$series))
  p <- ggplot(df, aes(fpr, tpr, colour = series)) +
    geom_abline(slope = 1, intercept = 0, colour = BRIEF_MUTE, linewidth = 0.35,
                linetype = "dashed") +
    geom_line(linewidth = 0.5) +
    scale_colour_manual(values = unname(MODEL_COL[models])) +
    coord_equal() +
    labs(x = "False positive rate", y = "True positive rate") +
    theme_brief(base_size = 9, grid = "both") +
    theme(legend.position = "inside", legend.position.inside = c(0.98, 0.02),
          legend.justification = c(1, 0), legend.text = element_text(size = 7))
  save_brief(p, file.path(FIG, "roc.png"), width = 3.2, height = 3.0)
}

metrics <- fromJSON(file.path(RESULTS, "metrics.json"), simplifyVector = FALSE)
architecture()
decision_curve(metrics)
subgroups(metrics)
importance(metrics)
if (!is.null(metrics$follow_up_program)) {
  program_capacity(metrics)
  tornado_plot(metrics)
  value_surface_plot(metrics)
}
if (!is.null(metrics$curves)) {
  reliability_plot(metrics)
  roc_plot(metrics)
}
shift_file <- file.path(RESULTS, "shift.json")
if (file.exists(shift_file)) shift_plot(fromJSON(shift_file, simplifyVector = FALSE))
