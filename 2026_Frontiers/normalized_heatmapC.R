library(pvclust)
library(dendextend)
library(vegan)      # for mantel()
library(reshape2)


orgpath <- 'C:/Users/Milton/Documents/R/BRAIN-R/'

# using subjects 3, 4, 6, 9
remove_subjects <- c(1)
df_eeg <- read.csv(paste0(orgpath, 'normmean_ICA_EEG.csv'))
df_eeg <- df_eeg[!(df_eeg$Subject %in% remove_subjects),]

# using subjects
df_emp <- read.csv(paste0(orgpath, 'normmean_nowinsor_bvp_eda.csv'))
df_emp <- df_emp[,-1]
df_emp <- df_emp[ , colnames(df_emp) != "hr_mad"]

## ---------------------------------------------------------------
## 0. Restrict to SUBJECTS PRESENT IN BOTH MODALITIES (fixes mismatch)
## ---------------------------------------------------------------
common_subj <- intersect(unique(df_eeg$Subject), unique(df_emp$Subject))
df_eeg_c <- df_eeg[df_eeg$Subject %in% common_subj, ]
df_emp_c <- df_emp[df_emp$Subject %in% common_subj, ]

## ---------------------------------------------------------------
## 1. Collapse to SUBJECT-LEVEL medians (not just Scene-level)
##    This gives pvclust a meaningful resampling unit (subjects, n=6-10)
##    instead of scenes (n=4).
## ---------------------------------------------------------------
agg_eeg_subj <- aggregate(. ~ Subject + Scene,
                          data = df_eeg_c[, !(names(df_eeg_c) %in% "Subject_extra")],
                          FUN = median)
agg_emp_subj <- aggregate(. ~ Subject + Scene, data = df_emp_c, FUN = median)

merged_subj <- merge(agg_eeg_subj, agg_emp_subj, by = c("Subject", "Scene"))
# merged_subj <- pmax(pmin(merged_subj,3),-3)

num_cols <- sapply(merged_subj, is.numeric)

merged_subj[num_cols] <- lapply(
     merged_subj[num_cols],
     function(x) pmax(pmin(x, 6), -6)
)


## Matrix for subject-level clustering: rows = Subject x Scene, cols = features
x_subj <- as.matrix(merged_subj[, !(names(merged_subj) %in% c("Subject","Scene"))])

## PRIMARY pvclust: bootstrap over subjects (proper resampling unit)
# result_subj <- pvclust(x_subj, method.dist = "correlation",
set.seed(65)
result_subj <- pvclust(x_subj, method.dist = function(x) as.dist(1 - cor(x, method = "spearman")),
                       method.hclust = "complete", nboot = 1000)
plot(result_subj, main = "Primary: subject-level bootstrap (n=%d subjects)")
pvrect(result_subj, alpha = 0.95)

## ---------------------------------------------------------------
## 2. SECONDARY / original scene-level pvclust — label as descriptive
##    (kept for comparison, but n=4 scenes limits bootstrap power)
## ---------------------------------------------------------------
df_eeg2 <- df_eeg_c[, !(colnames(df_eeg_c) %in% c('Subject'))]
agg_eeg <- aggregate(. ~ Scene, data = df_eeg2, FUN = median)
df_emp2 <- df_emp_c[, !(colnames(df_emp_c) %in% c('Subject'))]
agg_emp <- aggregate(. ~ Scene, data = df_emp2, FUN = median)
agg_df  <- merge(agg_eeg, agg_emp, by = "Scene")
x <- as.matrix(agg_df[, -1])

result_scene <- pvclust(x, method.dist = "correlation",
                        method.hclust = "average", nboot = 1000)
plot(result_scene, main = "Secondary: scene-level (n=4, descriptive only)")
pvrect(result_scene, alpha = 0.95)

## ---------------------------------------------------------------
## 3. LINKAGE / DISTANCE-METRIC ROBUSTNESS (systematic, not eyeballed)
## ---------------------------------------------------------------
set.seed(65)
methods_link <- c("average", "complete", "ward.D2", "single")
coph_cors <- sapply(methods_link, function(m) {
     hc <- hclust(as.dist(1 - cor(t(x_subj), method = "spearman")), method = m)
     cor(cophenetic(hc), as.dist(1 - cor(t(x_subj), method = "spearman")))
})
print(coph_cors)   # report as one summary table/line, not per-method narrative

dl <- dendlist(
     as.dendrogram(hclust(as.dist(1 - cor(t(x_subj), method = "spearman")), "average")),
     as.dendrogram(hclust(as.dist(1 - cor(t(x_subj), method = "spearman")), "complete")),
     as.dendrogram(hclust(as.dist(1 - cor(t(x_subj), method = "spearman")), "ward.D2")),
     as.dendrogram(hclust(as.dist(1 - cor(t(x_subj), method = "spearman")), "single"))
)
baker_agreement <- cor.dendlist(dl, method = "baker")
print(baker_agreement)



## ---------------------------------------------------------------
## 4. NORMALIZATION / ARTIFACT CONTROL
##    Re-run primary clustering on non-normalized (raw) data
## ---------------------------------------------------------------
# x_subj_raw <- <raw, non-z-scored version of merged_subj features>
# result_subj_raw <- pvclust(x_subj_raw, method.dist = "correlation",
#                             method.hclust = "average", nboot = 1000)
# compare cluster membership visually / via Baker's gamma vs result_subj

## ---------------------------------------------------------------
## 5. DIRECT CROSS-MODAL COUPLING TEST (Mantel test)
##    Addresses R1's "cannot confirm coupling" directly
## ---------------------------------------------------------------

set.seed(65)
eeg_cols <- setdiff(names(agg_eeg_subj), c("Subject","Scene"))
emp_cols <- setdiff(names(agg_emp_subj), c("Subject","Scene"))

d_eeg <- as.dist(1 - cor(t(merged_subj[, eeg_cols]), method = "spearman"))
d_emp <- as.dist(1 - cor(t(merged_subj[, emp_cols]), method = "spearman"))

# d_eeg <- dist(merged_subj[, eeg_cols])
# d_emp <- dist(merged_subj[, emp_cols])

mantel_result <- mantel(d_eeg, d_emp, method = "spearman", permutations = 1000)
print(mantel_result)   # gives r statistic + permutation-based p-value

## ---------------------------------------------------------------
## 6. Baseline-significance annotation (separate from AU)
##    Keep your prior Bonferroni-corrected permutation-vs-baseline results
##    as a SEPARATE annotation layer (e.g., asterisk row) alongside the
##    heatmap/dendrogram — do NOT merge with AU values.
## ---------------------------------------------------------------

library(lattice)
library(viridis)
library(latticeExtra)
x_clipped <- merged_subj[,!(colnames(merged_subj) %in% c('Subject'))]
x_clipped <- aggregate(. ~ Scene, data = x_clipped, FUN = median)
x_clipped <- x_clipped[x_clipped$Scene != 0, ]
x_clipped <- x_clipped[,!(colnames(x_clipped) %in% c('Scene'))]

# x_clipped <- x_clipped
num_cols <- sapply(x_clipped, is.numeric)
x_clipped[num_cols] <- lapply(x_clipped[num_cols], function(x) pmax(pmin(x, 3), -3))

dend_subj <- as.dendrogram(result_subj$hclust)
row.ord <- order.dendrogram(dend_subj)

n <- 100; cpalette <- viridis(n) # rev(brewer.pal(n, "RdBu")); 
lattice.options(axis.padding=list(factor=0.4))
row.names(x_clipped) <- c('E', 'N', 'R', 'F')
# x_clipped still holds scene-level normalized medians, rows = features
lvlplot <- levelplot(t(x_clipped)[row.ord, ], ylab = "Scenes", xlab = '',
                     at = seq(-3, 3, length.out = n), col.regions = cpalette,
                     colorkey = list(space = 'bottom'),
                     legend = list(top = list(fun = dendrogramGrob, 
                                                args = list(x = dend_subj, ord = row.ord,
                                                            side = "top", size = 5))),
                     scales = list(rot = 0, tck = c(1, 0)),
                     contour = FALSE, region = TRUE, border = NA, pretty = TRUE)
print(lvlplot)













library(viridis); library(pvclust); library(lattice); library(grid)
library(latticeExtra); library(shadowtext); library(scales)





x_clipped <- merged_subj[,!(colnames(merged_subj) %in% c('Subject'))]
x_clipped <- aggregate(. ~ Scene, data = x_clipped, FUN = median)
x_clipped <- x_clipped[x_clipped$Scene != 0, ]
x_clipped <- x_clipped[,!(colnames(x_clipped) %in% c('Scene'))]

# x_clipped <- x_clipped
num_cols <- sapply(x_clipped, is.numeric)
x_clipped[num_cols] <- lapply(x_clipped[num_cols], function(x) pmax(pmin(x, 3), -3))

dend_subj <- as.dendrogram(result_subj$hclust)
row.ord   <- order.dendrogram(dend_subj)

n <- 100; cpalette <- viridis(n)
# lattice.options(axis.padding = list(factor = 0.4))

jpeg('Fig4.jpg', width = 6, height = 4, units = 'in', res = 300, quality = 300)
row.names(x_clipped) <- c('Embodied', 'Conceptual', 'Discursive', 'Integrative')
x_clipped <- x_clipped[nrow(x_clipped):1, ]
print(rownames(t(x_clipped)[row.ord, ]))
lvlplot <- levelplot(t(x_clipped)[row.ord, ], ylab = "Scenes", xlab = '',
                     at = seq(-3, 3, length.out = n), col.regions = cpalette,
                     colorkey = list(space = 'right', height = 1, width = 1,
                                     labels = list(at = c(-3, 0, 3), cex = 0.8),
                                     title = list(rot = 90, label = 'z-score', cex = 0.8),
                                     title.control = list(side = "right", padding = 0.05)),
                     legend = list(top = list(fun = dendrogramGrob,
                                              args = list(x = dend_subj, ord = row.ord,
                                                          side = "top", size = 5))),
                     par.settings = list(
                          layout.heights = list(key.top = 1, axis.top = 0.5),  # reduce gap above panel
                          layout.widths  = list(key.right = 0.5, axis.key.space = 0.2, right.padding = 2),
                          axis.text = list(cex = 0.8) # if key is on the side instead
                     ),
                     scales = list(tck = c(0, 0), 
                                   x = list(rot = 90, labels = c('EDA', 'SCL', 'LF/HF', expression(SCR[P]), 
                                                       expression(beta[Frontal]), expression(theta[Frontal]), expression(alpha[Frontal]),
                                                       'Fatigue', 'Engagement', 'Excitement', expression(beta[Parietal]), expression(theta[Parietal]), 
                                                       expression(alpha[Parietal]), expression(theta[Occipital]), expression(alpha[Occipital]),
                                                       expression(beta[Occipital]), expression(beta[Central]), expression(theta[Central]), 
                                                       expression(alpha[Central]), expression(Sigma~SCR[A]), expression(SCR[A]), expression(SCR[trise]),
                                                       expression(SCR[trec]), 'BPM', 'LF', 'HF', 'Total P', 'SDNN', 'RMSSD', 'pnn50')),
                                   y = list(rot = 0)),
                     contour = FALSE, region = TRUE, border = NA, pretty = TRUE, col = NA)
print(lvlplot)


# AU 


hc      <- result_subj$hclust
axes    <- pvclust:::hc2axes(hc)     # columns are x.axis, y.axis (NOT x1, y1)
au_vals <- round(result_subj$edges$au * 100)
n_leaves <- length(row.ord)

trellis.focus("legend", side = "top", clip.off = TRUE, highlight = FALSE)

vp <- current.viewport()
pv <- pvpick(result_subj, alpha = 0.95, pv = "au")
leaf_labels <- labels(dend_subj)   # plotted leaf order, matches row.ord positions 1..n

for (i in seq_along(pv$clusters)) {
     members <- pv$clusters[[i]]
     
     # x-range: positions (1..n_leaves) of these leaves in the PLOTTED order
     leaf_pos <- match(members, leaf_labels)
     x.range  <- range(leaf_pos)
     
     # height at which this cluster merges = hc$height at the corresponding edge
     merge.ht <- hc$height[pv$edges[i]]
     
     x0 <- rescale(x.range[1] - 0.5, to = vp$xscale, from = c(0.5, n_leaves + 0.5))
     x1 <- rescale(x.range[2] + 0.5, to = vp$xscale, from = c(0.5, n_leaves + 0.5))
     y0 <- rescale(0,        to = vp$yscale, from = c(0, max(hc$height)))
     y1 <- rescale(merge.ht, to = vp$yscale, from = c(0, max(hc$height)))
     
     grid.rect(x = unit((x0 + x1)/2, "native"),
               y = unit(y0, "native"),
               width  = unit(x1 - x0, "native"),
               height = unit(y1 - y0+0.02, "native"),
               just = c("center", "bottom"),
               gp = gpar(col = "red", fill = NA, lwd = 1))
}
trellis.unfocus()

trellis.focus("legend", side = "top", clip.off = TRUE, highlight = FALSE)

vp <- current.viewport()

x_mapped <- rescale(axes$x.axis, to = vp$xscale, from = c(0.5, n_leaves + 0.5))
y_mapped <- rescale(axes$y.axis, to = vp$yscale, from = c(0, max(hc$height)))

y_mapped[5] <- y_mapped[5] +0.08
y_mapped[6] <- y_mapped[6] +0.035

# shadowtextGrob creates text with a background outline halo
stg <- shadowtextGrob(label = au_vals, 
                      x = unit(x_mapped, "native"), 
                      y = unit(y_mapped, "native") + unit(2, "mm"), 
                      gp = gpar(col = "red", cex = 0.6),
                      bg.colour = "white", bg.r = 0.2)
grid.draw(stg)

trellis.unfocus()
dev.off()