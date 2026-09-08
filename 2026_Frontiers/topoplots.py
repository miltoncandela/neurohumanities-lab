
import mne
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

channels = ['Fp1', 'Fp2', 'C3', 'C4', 'P7', 'P8', 'O1', 'O2']
bands = ['Theta', 'Alpha', 'Beta']

df = pd.read_csv('pross/PSD_TABC_ICA_NZ_norm.csv')
print(df.shape)
# df = df[df.Subject.isin([3, 4, 6, 9])]
# df = df[df.Subject != 1]
# df = df[df.Subject != 1]
print(df.shape)
# df = df.drop('Subject', axis=1)
# mdf = df.groupby('Scene').median().T

# previously on submission
# df = df.groupby(['Subject', 'Scene']).median().reset_index().drop(columns=['Subject'])
# mdf = df.groupby('Scene').median().T

# now on rev1
df = df.groupby(['Subject', 'Scene']).mean().reset_index().drop(columns=['Subject'])
mdf = df.groupby('Scene').median().T
mdf = mdf.drop(0,axis=1)# drop scene 0

print(mdf)


# minmax = (mdf.min().min(), mdf.max().max())
minmax = (-1.5, 1.5)
fig, axes = plt.subplots(3, 4, dpi=300)

for j, band in enumerate(bands):
    df = mdf.iloc[range(j, mdf.shape[0], 3), :]
    df.columns = ['Embodied', 'Conceptual', 'Discursive', 'Integrative']
    df.index = channels

    montage = mne.channels.make_standard_montage("biosemi128")
    n_channels = len(montage.ch_names)
    data = df.reindex(montage.ch_names)

    info = mne.create_info(ch_names=montage.ch_names, sfreq=250, ch_types='eeg')
    evoked = mne.EvokedArray(np.array(data), info)
    evoked.set_montage(montage)

    for i in range(df.shape[1]):
        mne.viz.plot_topomap(evoked.data[:, i], evoked.info, cmap='viridis', axes=axes[j][i], show=False, vlim=minmax)
        # mne.viz.plot_topomap(evoked.data[:, i], evoked.info, cmap='Spectral_r', axes=axes[j][i], show=False, vlim=minmax)
        if j == 0:
            axes[j][i].set_title(list(data.columns)[i], fontsize=14)
        if i == 0:
            axes[j][i].set_ylabel(band, rotation=90, labelpad=5, fontsize=14)

cbar = fig.colorbar(axes[0][0].images[0], ax=axes, orientation='horizontal', shrink=0.5, pad=0.02)
# plt.show()
cbar.set_ticks([-1.5,0,1.5]); cbar.set_label('z-score', fontsize=14)
plt.subplots_adjust(wspace=0.01, hspace=0.01, bottom=0.26)
# plt.savefig('figs/power_Topoplot_zscore7.pdf', dpi=300, bbox_inches='tight')
# plt.savefig('figs/Fig2_v22.jpg', dpi=300, bbox_inches='tight')
# plt.savefig('figs/power_Topoplot_zscore3.png', dpi=300, bbox_inches='tight')
