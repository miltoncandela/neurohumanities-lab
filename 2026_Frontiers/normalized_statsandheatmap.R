
library(reshape2)
library(lattice)
library(RColorBrewer)
library(latticeExtra)
library(viridis)
library(lmerTest)

orgpath <- 'C:/Users/Milton/PycharmProjects/neurohumanities-lab/2026_Elsevier/pross/'

# Using subjects 3, 4, 6, 9
# remove_subjects <- c(1)
remove_subjects <- c(1, 2)
df_eeg <- read.csv(paste0(orgpath, 'PSD_TAB_QZ_norm.csv'))
df_eeg <- df_eeg[!(df_eeg$Subject %in% remove_subjects),]

orgpath <- 'C:/Users/Milton/PycharmProjects/neurohumanities-lab/OfflineProcessing/Biometrics/Outputs/outlier_elim/quant_outlier/'
remove_subjects <- c(3)

df_emp <- data.frame()
for (scene in c(1, 2, 3, 4)){
     df_temp <- read.csv(paste0(orgpath, 'biometric_feat_mat_scene_', scene, '_zscore.csv'))
     df_temp['Scene'] <- scene
     df_emp <- rbind(df_emp, df_temp)
     # df <- df[!(df$Subject %in% remove_subjects),]
}
df_emp <- aggregate(. ~ Subject+Scene, data = df_emp, FUN = mean)

tab <- table(df_emp$Subject, df_emp$Scene)
valid_subjects <- rownames(tab)[rowSums(tab > 0) == ncol(tab)]
df_emp <- df_emp[df_emp$Subject %in% valid_subjects, ]

friedman.test(bpm ~ Scene | Subject, data = df_emp)

# EEG
orgpath <- 'C:/Users/Milton/PycharmProjects/neurohumanities-lab/2026_Elsevier/pross/'

# Using subjects 3, 4, 6, 9
# remove_subjects <- c(1)
# remove_subjects <- c(1, 2)
df_eeg <- read.csv(paste0(orgpath, 'PSD_TABC_ICA_NZ_norm.csv'))

# one datapoint per subject
df_eeg <- aggregate(. ~ Subject+Scene, data = df_eeg, FUN = mean)

write.csv(df_eeg, 'normmean_ICA_EEGc.csv', row.names = FALSE)

library(rstatix)
library(tidyr)
library(dplyr)

data_long <- as.data.frame(matlab_matrix) %>%
     mutate(Subject = factor(row_number())) %>%
     pivot_longer(cols = starts_with("Cond"), 
                  names_to = "Condition", 
                  values_to = "Value") %>%
     mutate(Condition = factor(Condition))

friedman.test(C4_Theta ~ Scene | Subject, data = df_eeg)
pairwise.wilcox.test(df_eeg$C4_Theta, df_eeg$Scene, paired = TRUE, p.adjust.method = "bonferroni")

barplot(df_eeg$FP2_Beta, df)