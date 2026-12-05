import os
import numpy as np
import matplotlib.pyplot as plt

from NBERbc import NBERbc


COLORS = [
    [0.75, 0.75, 0],
    [1, 0, 0],
    [0, 0.75, 0.75],
    [0, 0, 1],
    [0, 1, 0],
]


def _stacked_signed_bars(ax, dates, Jpos, Jneg):

    pos_bottom = np.zeros(len(dates))
    neg_bottom = np.zeros(len(dates))

    bars = []

    for i in range(Jpos.shape[1]):

        b = ax.bar(
            dates,
            Jpos[:, i],
            bottom=pos_bottom,
            color=COLORS[i],
            edgecolor=COLORS[i],
            width=0.18
        )

        bars.append(b)

        pos_bottom += Jpos[:, i]

    for i in range(Jneg.shape[1]):

        ax.bar(
            dates,
            Jneg[:, i],
            bottom=neg_bottom,
            color=COLORS[i],
            edgecolor=COLORS[i],
            width=0.18
        )

        neg_bottom += Jneg[:, i]

    return bars


def Figures_3_4(
    dates,
    BN_cycle,
    Info_decom,
    ind,
    Variables,
    fin_target_variable_pos
):

    # ============================================================
    # FIGURE 4
    # ============================================================

    Jpos = Info_decom['cycle'][:, ind['Fin_var'], 0].copy()
    Jpos[Jpos < 0] = 0

    Jneg = Info_decom['cycle'][:, ind['Fin_var'], 0].copy()
    Jneg[Jneg > 0] = 0

    fig4 = plt.figure(figsize=(11, 8.5))

    ax = fig4.add_subplot(2, 1, 1)

    NBERbc(
        dates,
        BN_cycle[:, 0],
        ['-'],
        [3],
        ['k'],
        ax=ax
    )

    bars = _stacked_signed_bars(
        ax,
        dates,
        Jpos,
        Jneg
    )

    ax.plot(
        dates,
        BN_cycle[:, 0],
        '-k',
        linewidth=3
    )

    ax.plot(
        [dates[0], dates[-1]],
        np.zeros(2),
        '-k',
        linewidth=2
    )

    ax.set_title('Estimated Output Gap')

    ax.tick_params(labelsize=14)

    ax.legend(
        [b[0] for b in bars],
        [Variables[i] for i in ind['Fin_var']],
        loc='lower right',
        ncol=5
    )

    for ii in range(2):

        Jpos = Info_decom['cycle'][:, ind['Fin_var'], ii + 1].copy()
        Jpos[Jpos < 0] = 0

        Jneg = Info_decom['cycle'][:, ind['Fin_var'], ii + 1].copy()
        Jneg[Jneg > 0] = 0

        ax = fig4.add_subplot(2, 2, 2 + ii + 1)

        idx = fin_target_variable_pos[ii]

        NBERbc(
            dates,
            BN_cycle[:, idx],
            ['-'],
            [3],
            ['k'],
            ax=ax
        )

        _stacked_signed_bars(
            ax,
            dates,
            Jpos,
            Jneg
        )

        ax.plot(
            dates,
            BN_cycle[:, idx],
            '-k',
            linewidth=3
        )

        ax.plot(
            [dates[0], dates[-1]],
            np.zeros(2),
            '-k',
            linewidth=2
        )

        ax.set_title(
            f'Estimated {Variables[idx]} Cycle'
        )

        ax.tick_params(labelsize=14)

    out4 = os.path.join(
        os.getcwd(),
        'Plots',
        'Figure_4.pdf'
    )

    os.makedirs(os.path.dirname(out4), exist_ok=True)

    fig4.savefig(out4, bbox_inches='tight')

    # ============================================================
    # FIGURE 3
    # ============================================================

    fig3 = plt.figure(figsize=(11, 8.5))

    ax = fig3.add_subplot(2, 1, 1)

    NBERbc(
        dates,
        BN_cycle[:, 0],
        ['-'],
        [3],
        ['k'],
        ax=ax
    )

    h2 = ax.bar(
        dates,
        np.sum(
            Info_decom['cycle'][:, ind['Fin_var'], 0],
            axis=1
        ),
        color='r',
        edgecolor='r',
        width=0.18
    )

    ax.plot(
        dates,
        BN_cycle[:, 0],
        '-k',
        linewidth=3
    )

    ax.plot(
        [dates[0], dates[-1]],
        np.zeros(2),
        '-k',
        linewidth=2
    )

    ax.set_title('Estimated Output Gap')

    ax.tick_params(labelsize=14)

    ax.legend(
        [h2],
        ['Contribution of Forecast Errors from Financial Variables'],
        loc='lower right'
    )

    for pos, ii in zip([3, 4], range(2)):

        ax = fig3.add_subplot(2, 2, pos)

        idx = fin_target_variable_pos[ii]

        NBERbc(
            dates,
            BN_cycle[:, idx],
            ['-'],
            [3],
            ['k'],
            ax=ax
        )

        ax.bar(
            dates,
            np.sum(
                Info_decom['cycle'][:, ind['Fin_var'], ii + 1],
                axis=1
            ),
            color='r',
            edgecolor='r',
            width=0.18
        )

        ax.plot(
            dates,
            BN_cycle[:, idx],
            '-k',
            linewidth=3
        )

        ax.plot(
            [dates[0], dates[-1]],
            np.zeros(2),
            '-k',
            linewidth=2
        )

        if ii == 0:
            ax.set_title('Estimated Housing Cycle')
        else:
            ax.set_title('Estimated Credit Cycle')

        ax.tick_params(labelsize=14)

    out3 = os.path.join(
        os.getcwd(),
        'Plots',
        'Figure_3.pdf'
    )

    fig3.savefig(out3, bbox_inches='tight')

    return fig3, fig4