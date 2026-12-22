#!/usr/bin/env Rscript
# Render 3 publication-grade ggplot2 heatmaps for Paper A

user_lib <- Sys.getenv("R_LIBS_USER")
if (nzchar(user_lib)) .libPaths(c(user_lib, .libPaths()))

library(ggplot2)

theme_hm <- theme_minimal(base_size = 10) +
  theme(
    panel.grid = element_blank(),
    strip.text = element_text(face = "bold", size = 10.5),
    legend.position = "right"
  )

# Heatmap 1: 17 languages x 24 PanPhon features (ordered by language family)
hm1 <- read.csv("results/paperA_hm1_weights.csv")
fprof <- read.csv("results/paperA_rev_feat_seq_profile.csv")
feat_ord <- fprof$feature[order(-fprof$w_mfcc, -fprof$w_is, fprof$feature)]
hm1$feature <- factor(hm1$feature, levels = feat_ord)

fam_codes <- c("en", "de", "pt", "es", "fr", "pl", "ru", "hi",
               "hu", "fi", "tr", "id", "ko", "ta", "mt", "vi", "yo")
code_to_name <- setNames(hm1$language, hm1$code)
# Reverse factor levels so English appears at top of ggplot y-axis
fam_labels_rev <- rev(paste0(code_to_name[fam_codes], " (", fam_codes, ")"))
hm1$lang_label <- factor(paste0(hm1$language, " (", hm1$code, ")"), levels = fam_labels_rev)

p_hm1 <- ggplot(hm1, aes(x = feature, y = lang_label, fill = pmin(weight, 6.0))) +
  geom_tile(color = "white", linewidth = 0.25) +
  geom_hline(yintercept = c(1.5, 2.5, 3.5, 4.5, 5.5, 6.5, 7.5, 9.5),
             color = "grey30", linewidth = 0.35, alpha = 0.6) +
  scale_fill_viridis_c(option = "inferno", direction = -1, name = "Weight\n(capped 6)") +
  labs(x = "PanPhon feature (ordered by universal LDA-MFCC weight)", y = NULL) +
  theme_hm +
  theme(axis.text.x = element_text(angle = 45, hjust = 1, size = 9.5))

ggsave("figures/paperA_heatmap_weights.pdf", p_hm1, width = 9.0, height = 4.8, device = cairo_pdf)

# Heatmap 2: Korean (37x37) Phone-by-Phone Distance Matrices (Optimal Leaf Ordering)
hm2 <- read.csv("results/paperA_hm2_korean.csv")
hm2$metric <- factor(hm2$metric,
                     levels = c("A. Acoustic LDA-MFCC", "B. LOLO Weighted (d_w)", "C. Unweighted Hamming"))

p_hm2 <- ggplot(hm2, aes(x = i + 1, y = j + 1, fill = dist)) +
  geom_tile() +
  geom_vline(xintercept = c(12.5, 18.5, 31.5), color = "white", linetype = "dashed", linewidth = 0.35, alpha = 0.7) +
  geom_hline(yintercept = c(12.5, 18.5, 31.5), color = "white", linetype = "dashed", linewidth = 0.35, alpha = 0.7) +
  facet_wrap(~metric, nrow = 1) +
  scale_x_continuous(breaks = c(1, 12, 18, 31, 37), expand = c(0, 0)) +
  scale_y_reverse(breaks = c(1, 12, 18, 31, 37), expand = c(0, 0)) +
  scale_fill_viridis_c(option = "mako", direction = -1, name = "Normalized\ndistance") +
  coord_fixed() +
  labs(x = "Phone index (identical OLO order across panels; see caption)",
       y = "Phone index") +
  theme_hm +
  theme(axis.text = element_text(size = 7.5))

ggsave("figures/paperA_heatmap_phonematrix.pdf", p_hm2, width = 9.5, height = 3.5, device = cairo_pdf)

# Heatmap 3: 2D (d1, d2) Quantile Triphone Log2(P_real / P_CV)
hm3 <- read.csv("results/paperA_hm3_triphones.csv")
hm3$metric <- factor(hm3$metric, levels = c("Unweighted L1", "Direct Itakura-Saito"))

p_hm3 <- ggplot(hm3, aes(x = d1, y = d2, fill = log2_ratio)) +
  geom_tile() +
  facet_grid(metric ~ language) +
  scale_fill_gradient2(low = "#2166AC", mid = "white", high = "#B2182B",
                       midpoint = 0, limits = c(-1.5, 1.5),
                       name = expression(log[2](P[real] / P[CV]))) +
  scale_x_continuous(breaks = c(1, 4, 8, 12)) +
  scale_y_continuous(breaks = c(1, 4, 8, 12)) +
  coord_fixed() +
  labs(x = expression("Incoming quantile bin " * d[1]),
       y = expression("Outgoing quantile bin " * d[2])) +
  theme_hm

ggsave("figures/paperA_heatmap_triphones.pdf", p_hm3, width = 7.6, height = 5.4, device = cairo_pdf)
cat("Generated all 3 ggplot2 heatmaps cleanly!\n")
