import os
import numpy as np
import matplotlib.pyplot as plt

from estimate_spectral_density import estimate_spectral_density


def Figure_2(BN_cycle):

    M1 = 12 * np.sqrt(189) + 1

    norm_freq = []
    spec_density = []
    CI = []

    for idx in [0, 14, 20]:

        nf, sd, ci = estimate_spectral_density(
            BN_cycle[:, idx],
            M1
        )

        norm_freq.append(nf)
        spec_density.append(sd)
        CI.append(ci)

    norm_freq = np.vstack(norm_freq)
    spec_density = np.vstack(spec_density)
    CI = np.stack(CI, axis=2)

    gap_ref = [
        'Output Gap',
        'Housing Cycle',
        'Credit Cycle',
        'Stock Market Cycles'
    ]

    fig = plt.figure(figsize=(11, 8.5))

    for jj in range(3):

        ax = fig.add_subplot(3, 1, jj + 1)

        ylimit = 1.1 * np.max(CI[1, :, jj])

        ax.fill(
            [0.0313, 0.0313, 0.1667, 0.1667],
            [0, ylimit, ylimit, 0],
            color=[0.9, 0.9, 0.9],
            linewidth=0
        )

        ax.fill(
            [0.025, 0.025, 0.0313, 0.0313],
            [0, ylimit, ylimit, 0],
            color=[0.6, 0.6, 0.6],
            linewidth=0
        )

        ax.fill(
            [0.0125, 0.0125, 0.025, 0.025],
            [0, ylimit, ylimit, 0],
            color=[0.4, 0.4, 0.4],
            linewidth=0
        )

        ax.plot(
            norm_freq[jj, :] / 2,
            spec_density[jj, :],
            '-k',
            linewidth=3
        )

        ax.plot(
            norm_freq[jj, :] / 2,
            CI[0, :, jj],
            '-.k',
            linewidth=1.5
        )

        ax.plot(
            norm_freq[jj, :] / 2,
            CI[1, :, jj],
            '-.k',
            linewidth=1.5
        )

        ax.set_xlim([0, 0.5])
        ax.set_ylim([0, ylimit])

        ax.set_title(gap_ref[jj])

        ax.tick_params(labelsize=12)

    fig.supxlabel('Frequency')

    fig.legend([
        '1.5-8 Years',
        '8-10 Years',
        '10-20 Years'
    ])

    out = os.path.join(
        os.getcwd(),
        'Plots',
        'Figure_2.pdf'
    )

    os.makedirs(os.path.dirname(out), exist_ok=True)

    fig.savefig(out, bbox_inches='tight')

    return fig