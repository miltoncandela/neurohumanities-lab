
library(reshape2)
library(lattice)
library(RColorBrewer)
library(latticeExtra)
library(viridis)

orgpath <- 'C:/Users/Milton/Documents/R/BRAIN-R/'

# using subjects 3, 4, 6, 9
remove_subjects <- c(1)
df_eeg <- read.csv(paste0(orgpath, 'normmean_ICA_EEGc.csv'))
df_eeg <- df_eeg[!(df_eeg$Subject %in% remove_subjects),]

# using subjects
df_emp <- read.csv(paste0(orgpath, 'normmean_nowinsor_bvp_eda.csv'))
df_emp <- df_emp[,-1]

# aggregate through median by Scene
df_eeg2 <- df_eeg[,!(colnames(df_eeg) %in% c('Subject'))]
agg_eeg <- aggregate(. ~ Scene, data = df_eeg2, FUN = median)
df_emp2 <- df_emp[,!(colnames(df_emp) %in% c('Subject'))]
agg_emp <- aggregate(. ~ Scene, data = df_emp2, FUN = median)

# merge both by Scene
agg_df <- merge(agg_eeg, agg_emp, by = "Scene")
long_df <- melt(agg_df, id.vars = "Scene")

library(pvclust)
x  <- as.matrix(agg_df[,-1])
dd.col <- as.dendrogram(hclust(dist(t(x))))
col.ord <- order.dendrogram(dd.col)
x_clipped <- pmax(pmin(x,3),-3)
# x_clipped <- pmax(pmin(x, 1), -1)

# pvclust
result <- pvclust(x,method.dist='correlation',method.hclust='average',nboot=1000)
plot(result)
pvrect(result, alpha=0.95)

# pretty_labels <- sapply(colnames(agg_df)[-1], make_label, USE.NAMES = FALSE)

# pdf('normalized_heatmap.pdf')
n <- 100; cpalette <- viridis(n) # rev(brewer.pal(n, "RdBu")); 
# cpalette[n/2+1] <- '#FFFFFF'; cpalette[n/2] <- '#FFFFFF' #cpalette[n/2+2] <- '#FFFFFF'
row.names(x_clipped) <- c('B', 'E', 'N', 'R', 'F')
lattice.options(axis.padding=list(factor=0.4))
lvlplot <- levelplot(x_clipped[, col.ord], xlab = "Scenes", ylab = '',
                     at=seq(-3, 3, length.out=n), col.regions = cpalette,
                     colorkey = list(space = 'top'),
                     # scales = list(x = list(rot = 45)),
                     legend = list(right = list(fun = dendrogramGrob, 
                                                args = list(x = dd.col, ord = col.ord,
                                                            side = "right", size = 5))),
                     contour = FALSE,          # <<< remove contour lines
                     region = TRUE,            # ensures filled, no outlines
                     border = NA, pretty = TRUE)               # no cell borders)
print(lvlplot)
# dev.off()


region_map <- c(Fro = "Frontal", Cen = "Central", Par = "Parietal", Occ = "Occipital")
band_map   <- c(Theta = expression(theta),
                Alpha = expression(alpha),
                Beta  = expression(beta))

make_label <- function(colname) {
     parts <- strsplit(colname, "_")[[1]]
     region <- region_map[parts[1]]
     band   <- band_map[[parts[2]]]
     # paste with plotmath
     bquote(.(region) ~ .(band))
}

library(latticeExtra)
data(mtcars)


dd.col <- as.dendrogram(hclust(dist(t(x))))
col.ord <- order.dendrogram(dd.col)

#df_lat_bueno <- df_lattice(1)
#df_lat_malo <- df_lattice(2)

#new_df <- rbind(df_lat_bueno, df_lat_malo)

#min_val <- 0.001
#new_df[new_df$value < 0.001, 'value'] <- 0.001 # 0.01, 0.005
#new_df[new_df$value > 0.0535, 'value'] <- 0.0535 # 0.5, 0.1

n <- 16
paleta <- colorRampPalette(brewer.pal(n, "YlOrRd")) # terrain.colors(n), magma(n)

# if (image_id == 1){png(paste0(camino, 'figures/r/P_heatmap2_labels.png'), width = 700, height = 600)}
# else if (image_id == 2){pdf(paste0(camino, 'figures/r/P_heatmap2_labels.pdf'), width = 10, height = 7)}

plot_obj <- levelplot(. ~ Scene, data = df2,
                      main = 'Normalized values',
                      col.regions = paleta, xlab = 'Spectral Band', ylab = 'Channel',
                      at=seq(min(new_df$value), max(new_df$value), length.out=n),
                      panel = function(x, y, z, ..., subscripts=subscripts) {
                           panel.levelplot(x=x, y=y, z=z, ..., subscripts=subscripts)
                           
                           l_labels <- c()
                           for (z_value in z[subscripts]){
                                if (z_value > 0.05){
                                     l_labels <- c(l_labels, '> 0.05')
                                } else if (z_value == min_val) {
                                     l_labels <- c(l_labels, paste0('< ', min_val))
                                } else {
                                     l_labels <- c(l_labels, round(z_value, 3))}}
                           
                           panel.text(x=x[subscripts], y=y[subscripts], labels=l_labels)},
                      pretty = TRUE, contour = FALSE)
print(plot_obj)
