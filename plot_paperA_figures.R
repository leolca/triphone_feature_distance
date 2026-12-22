#!/usr/bin/env Rscript
# Revised publication-grade ggplot2 figures for Paper A (addressing M1-M11 & m1-m24)

user_lib <- Sys.getenv("R_LIBS_USER")
if (nzchar(user_lib)) .libPaths(c(user_lib, .libPaths()))

library(ggplot2)
library(ggrepel)
library(patchwork)

dir.create("figures", showWarnings = FALSE)

theme_pub <- theme_minimal(base_size = 10.5) +
  theme(
    panel.grid.minor = element_blank(),
    panel.grid.major.y = element_line(color = "grey92", linewidth = 0.4),
    panel.grid.major.x = element_line(color = "grey92", linewidth = 0.4),
    strip.text = element_text(face = "bold", size = 10.5),
    legend.position = "bottom",
    legend.title = element_blank(),
    plot.title = element_text(face = "bold", size = 11),
    plot.subtitle = element_text(size = 9, color = "grey30")
  )

# 1. LOLO RSA Comparison (including L1 nested baseline)
lolo <- read.csv("results/paperA_rev_lolo.csv")
ord_codes <- lolo$code[order(lolo$mfcc_w)]
lolo$label <- factor(paste0(lolo$language, " (", lolo$code, ")"),
                     levels = paste0(lolo$language[order(lolo$mfcc_w)], " (", ord_codes, ")"))

df_rsa <- rbind(
  data.frame(label = lolo$label, metric = "Random Perm.", rho = lolo$mfcc_rand, target = "A. LDA-MFCC Euclidean"),
  data.frame(label = lolo$label, metric = "Unweighted Hamming", rho = lolo$mfcc_ham, target = "A. LDA-MFCC Euclidean"),
  data.frame(label = lolo$label, metric = "Unweighted L1", rho = lolo$mfcc_l1, target = "A. LDA-MFCC Euclidean"),
  data.frame(label = lolo$label, metric = "LOLO Weighted (d_w)", rho = lolo$mfcc_w, target = "A. LDA-MFCC Euclidean"),
  data.frame(label = lolo$label, metric = "Random Perm.", rho = lolo$is_rand, target = "B. Symmetric Itakura-Saito"),
  data.frame(label = lolo$label, metric = "Unweighted Hamming", rho = lolo$is_ham, target = "B. Symmetric Itakura-Saito"),
  data.frame(label = lolo$label, metric = "Unweighted L1", rho = lolo$is_l1, target = "B. Symmetric Itakura-Saito"),
  data.frame(label = lolo$label, metric = "LOLO Weighted (d_w)", rho = lolo$is_w, target = "B. Symmetric Itakura-Saito")
)
df_rsa$metric <- factor(df_rsa$metric, levels = c("Random Perm.", "Unweighted Hamming", "Unweighted L1", "LOLO Weighted (d_w)"))

seg_df <- rbind(
  data.frame(label = lolo$label, x0 = lolo$mfcc_rand, x1 = lolo$mfcc_w, target = "A. LDA-MFCC Euclidean"),
  data.frame(label = lolo$label, x0 = lolo$is_rand, x1 = lolo$is_w, target = "B. Symmetric Itakura-Saito")
)

p1 <- ggplot() +
  geom_segment(data = seg_df, aes(x = x0, xend = x1, y = label, yend = label),
               color = "grey78", linewidth = 0.65) +
  geom_point(data = df_rsa, aes(x = rho, y = label, color = metric, shape = metric), size = 2.4) +
  facet_wrap(~target, scales = "free_x") +
  scale_color_manual(values = c("Random Perm." = "#7F7F7F",
                                "Unweighted Hamming" = "#56B4E9",
                                "Unweighted L1" = "#0072B2",
                                "LOLO Weighted (d_w)" = "#D55E00")) +
  scale_shape_manual(values = c("Random Perm." = 4, "Unweighted Hamming" = 1, "Unweighted L1" = 16, "LOLO Weighted (d_w)" = 17)) +
  labs(subtitle = "17-lang means — LDA-MFCC: Rand 0.358, Ham 0.438, L1 0.468, d_w 0.631 | IS: Rand 0.262, Ham 0.339, L1 0.354, d_w 0.491",
       x = expression("Out-of-sample Spearman " * rho * " with acoustic-model distance"), y = NULL) +
  theme_pub

ggsave("figures/paperA_lolo_rsa.pdf", p1, width = 8.8, height = 5.2, device = cairo_pdf)

# 2. Acoustic Weights vs Measured Sequential MI Profile (M1)
fprof <- read.csv("results/paperA_rev_feat_seq_profile.csv")
feat_ord <- fprof$feature[order(-fprof$w_mfcc, -fprof$w_is, fprof$feature)]
fprof$feature <- factor(fprof$feature, levels = rev(feat_ord))

w_long <- rbind(
  data.frame(feature = fprof$feature, val = fprof$w_mfcc, panel = "A. Learned Acoustic Weights (mean = 1.0)", grp = "LDA-MFCC Weights"),
  data.frame(feature = fprof$feature, val = fprof$w_is, panel = "A. Learned Acoustic Weights (mean = 1.0)", grp = "Itakura-Saito Weights"),
  data.frame(feature = fprof$feature, val = fprof$seq_mi_excess, panel = "B. Measured Sequential MI Excess (bits)", grp = "Adjacent MI Excess")
)

p2a <- ggplot(subset(w_long, panel == "A. Learned Acoustic Weights (mean = 1.0)"),
              aes(x = val, y = feature, color = grp, shape = grp)) +
  geom_vline(xintercept = 0, linetype = "dotted", color = "grey65", linewidth = 0.5) +
  geom_vline(xintercept = 1.0, linetype = "dashed", color = "grey45", linewidth = 0.6) +
  geom_point(position = position_dodge(width = 0.45), size = 2.3) +
  scale_color_manual(values = c("LDA-MFCC Weights" = "#0072B2", "Itakura-Saito Weights" = "#D55E00")) +
  labs(title = "A. Acoustic Feature Weights", x = "Normalized weight", y = NULL) +
  theme_pub

p2b <- ggplot(fprof, aes(x = seq_mi_excess, y = feature)) +
  geom_vline(xintercept = 0, linetype = "dashed", color = "grey45", linewidth = 0.6) +
  geom_segment(aes(x = 0, xend = seq_mi_excess, y = feature, yend = feature), color = "#009E73", linewidth = 0.6) +
  geom_errorbarh(aes(xmin = seq_mi_excess - seq_mi_se, xmax = seq_mi_excess + seq_mi_se),
                 height = 0.35, color = "#009E73", linewidth = 0.45, alpha = 0.85) +
  geom_point(color = "#009E73", size = 2.3) +
  labs(title = "B. Sequential Coupling Profile", x = expression("Mean adjacent " * Delta * "MI (bits)"), y = NULL) +
  theme_pub +
  theme(axis.text.y = element_blank())

p2 <- p2a + p2b + plot_layout(widths = c(1.3, 1))
ggsave("figures/paperA_feature_weights.pdf", p2, width = 8.6, height = 5.6, device = cairo_pdf)

# 3. Procrustes Disparity (Hamming, L1, LOLO-w) & 2D MDS of Languages
proc <- lolo
proc$code <- factor(proc$code, levels = proc$code[order(proc$disp_w_mfcc)])
proc_long <- rbind(
  data.frame(code = proc$code, disp = proc$disp_ham_mfcc, metric = "Hamming"),
  data.frame(code = proc$code, disp = proc$disp_l1_mfcc, metric = "Unweighted L1"),
  data.frame(code = proc$code, disp = proc$disp_w_mfcc, metric = "LOLO Weighted (d_w)")
)
proc_long$metric <- factor(proc_long$metric, levels = c("Hamming", "Unweighted L1", "LOLO Weighted (d_w)"))

p3a <- ggplot(proc_long, aes(x = disp, y = code, color = metric, shape = metric)) +
  geom_segment(data = proc, aes(x = disp_w_mfcc, xend = disp_ham_mfcc, y = code, yend = code),
               inherit.aes = FALSE, color = "grey75", linewidth = 0.65) +
  geom_point(size = 2.4) +
  scale_color_manual(values = c("Hamming" = "#56B4E9", "Unweighted L1" = "#0072B2", "LOLO Weighted (d_w)" = "#D55E00")) +
  labs(title = "A. 2D Procrustes Disparity vs. MFCC Map",
       x = "Procrustes disparity (lower = closer)", y = NULL) +
  theme_pub

mds <- read.csv("results/paperA_mds_langs.csv")
ve <- round(100 * mds$var_exp[1], 1)
p3b <- ggplot(mds, aes(x = mds1, y = mds2, color = family_broad)) +
  geom_hline(yintercept = 0, linetype = "dotted", color = "grey70") +
  geom_vline(xintercept = 0, linetype = "dotted", color = "grey70") +
  geom_point(size = 2.8) +
  geom_text_repel(aes(label = paste0(language, " (", code, ")")), size = 2.8, max.overlaps = 20, show.legend = FALSE) +
  labs(title = paste0("B. 2D MDS of Acoustic Weight Profiles (", ve, "% var.)"),
       x = "MDS Dimension 1", y = "MDS Dimension 2") +
  theme_pub +
  theme(legend.position = "none")

p3 <- p3a + p3b + plot_layout(widths = c(1, 1.25))
ggsave("figures/paperA_mds_procrustes.pdf", p3, width = 9.5, height = 4.8, device = cairo_pdf)

# 4. Quantile 12-Bin Sequential Coupling Delta NMI (all 6 measures, including L1 & w_IS)
seq <- read.csv("results/paperA_rev_seq.csv")
seq$label <- factor(paste0(seq$language, " (", seq$code, ")"),
                    levels = paste0(seq$language[order(seq$q_l1)], " (", seq$code[order(seq$q_l1)], ")"))
seq_long <- rbind(
  data.frame(label = seq$label, dnmi = seq$q_l1, metric = "Unweighted L1"),
  data.frame(label = seq$label, dnmi = seq$q_ham, metric = "Unweighted Hamming"),
  data.frame(label = seq$label, dnmi = seq$q_wi, metric = "LOLO d_w (IS)"),
  data.frame(label = seq$label, dnmi = seq$q_wm, metric = "LOLO d_w (MFCC)"),
  data.frame(label = seq$label, dnmi = seq$q_di, metric = "Direct Itakura-Saito"),
  data.frame(label = seq$label, dnmi = seq$q_dm, metric = "Direct LDA-MFCC")
)
seq_long$metric <- factor(seq_long$metric,
                          levels = c("Unweighted Hamming", "Unweighted L1",
                                     "Direct LDA-MFCC", "Direct Itakura-Saito",
                                     "LOLO d_w (MFCC)", "LOLO d_w (IS)"))

p4 <- ggplot(seq_long, aes(x = dnmi, y = label, color = metric, shape = metric)) +
  geom_vline(xintercept = 0, linetype = "dashed", color = "grey45") +
  geom_vline(xintercept = 0.0206, linetype = "dotted", color = "#0072B2", linewidth = 0.55) +
  geom_vline(xintercept = 0.0203, linetype = "dotted", color = "#E69F00", linewidth = 0.55) +
  geom_point(size = 2.3) +
  scale_color_manual(values = c("Unweighted Hamming" = "#56B4E9",
                                "Unweighted L1" = "#0072B2",
                                "Direct LDA-MFCC" = "#CC79A7",
                                "Direct Itakura-Saito" = "#009E73",
                                "LOLO d_w (MFCC)" = "#D55E00",
                                "LOLO d_w (IS)" = "#E69F00")) +
  labs(subtitle = "17-lang means: Ham 0.0158 | L1 0.0206 | dirMFCC 0.0134 | dirIS 0.0184 | d_w(MFCC) 0.0157 | d_w(IS) 0.0203",
       x = expression("12-bin quantile sequential coupling excess " * Delta * "NMI (Real - C/V-shuffled)"), y = NULL) +
  theme_pub

ggsave("figures/paperA_direct_triphones.pdf", p4, width = 8.4, height = 5.2, device = cairo_pdf)
cat("Generated all 4 revised ggplot2 figures cleanly!\n")
