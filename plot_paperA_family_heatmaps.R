#!/usr/bin/env Rscript
# Render 2 multi-family OLO heatmap grids (4 languages x 3 metrics each) for Appendix B

user_lib <- Sys.getenv("R_LIBS_USER")
if (nzchar(user_lib)) .libPaths(c(user_lib, .libPaths()))

library(ggplot2)

df <- read.csv("results/paperA_hm_families.csv")
df$metric <- factor(df$metric,
                    levels = c("A. Acoustic LDA-MFCC", "B. LOLO Weighted (d_w)", "C. Unweighted Hamming"))

plot_group <- function(codes_vec, out_pdf) {
  sub <- df[df$code %in% codes_vec, ]
  ord_labels <- unique(sub[match(codes_vec, sub$code), "lang_label"])
  sub$lang_label <- factor(sub$lang_label, levels = ord_labels)

  p <- ggplot(sub, aes(x = i, y = j, fill = dist)) +
    geom_tile() +
    facet_grid(lang_label ~ metric) +
    scale_y_reverse(breaks = c(0, 0.5, 1), labels = NULL, expand = c(0, 0)) +
    scale_x_continuous(breaks = c(0, 0.5, 1), labels = NULL, expand = c(0, 0)) +
    scale_fill_viridis_c(option = "mako", direction = -1, name = "Norm.\ndist.") +
    coord_fixed() +
    labs(x = "Normalized OLO phone index", y = "Normalized OLO phone index") +
    theme_minimal(base_size = 9.5) +
    theme(
      panel.grid = element_blank(),
      strip.text.x = element_text(face = "bold", size = 9.5),
      strip.text.y = element_text(face = "bold", size = 8.5, angle = 0),
      axis.ticks = element_blank(),
      legend.position = "right"
    )
  ggsave(out_pdf, p, width = 8.8, height = 7.8, device = cairo_pdf)
}

plot_group(c("en", "fi", "tr", "id"), "figures/paperA_heatmap_families_1.pdf")
plot_group(c("ta", "mt", "vi", "yo"), "figures/paperA_heatmap_families_2.pdf")
cat("Rendered both family-representative heatmap grids cleanly!\n")
