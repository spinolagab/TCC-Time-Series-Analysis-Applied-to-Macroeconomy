import os
import numpy as np
import matplotlib.pyplot as plt

from NBERbc import NBERbc


def Figures_6_8(
    dates,
    BN_cycle,
    fin_target_variable_pos,
    shock_decom_cholesky,
    shock_decom_PF,
    shock_decom_sign
):

    # ============================================================
    # FIGURE 6
    # ============================================================

    fig6 = plt.figure(figsize=(11, 8.5))

    titles = [
        'Cholesky',
        'Penalty Function',
        'Sign Restrictions'
    ]

    series = [
        shock_decom_cholesky['cycle'][:, 15, 0],
        shock_decom_PF['cycle'][:, 0, 0],
        shock_decom_sign['cycle'][:, 0, 0],
    ]

    for k in range(3):

        ax = fig6.add_subplot(2, 2, k + 1)

        NBERbc(
            dates,
            BN_cycle[:, 0],
            ['-'],
            [3],
            ['k'],
            ax=ax
        )

        ax.bar(
            dates,
            series[k],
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

        ax.set_title(titles[k])

        ax.tick_params(labelsize=14)

    out6 = os.path.join(
        os.getcwd(),
        'Plots',
        'Figure_6.pdf'
    )

    os.makedirs(os.path.dirname(out6), exist_ok=True)

    fig6.savefig(out6, bbox_inches='tight')

    # ============================================================
    # FIGURE 8
    # ============================================================

    fig8 = plt.figure(figsize=(13, 8.5))

    rows = [
        fin_target_variable_pos[0],
        fin_target_variable_pos[1]
    ]

    decs = [
        [
            shock_decom_cholesky['cycle'][:, 15, 1],
            shock_decom_PF['cycle'][:, 0, 1],
            shock_decom_sign['cycle'][:, 0, 1],
        ],
        [
            shock_decom_cholesky['cycle'][:, 15, 2],
            shock_decom_PF['cycle'][:, 0, 2],
            shock_decom_sign['cycle'][:, 0, 2],
        ],
    ]

    for r in range(2):

        for c in range(3):

            ax = fig8.add_subplot(
                2,
                3,
                r * 3 + c + 1
            )

            NBERbc(
                dates,
                BN_cycle[:, rows[r]],
                ['-'],
                [3],
                ['k'],
                ax=ax
            )

            ax.bar(
                dates,
                decs[r][c],
                color='r',
                edgecolor='r',
                width=0.18
            )

            ax.plot(
                dates,
                BN_cycle[:, rows[r]],
                '-k',
                linewidth=3
            )

            ax.plot(
                [dates[0], dates[-1]],
                np.zeros(2),
                '-k',
                linewidth=2
            )

            if r == 0:
                ax.set_title(titles[c])

            ax.tick_params(labelsize=13)

    fig8.text(
        0.01,
        0.72,
        'Estimated\nHousing Cycle',
        fontsize=14,
        weight='bold',
        va='center'
    )

    fig8.text(
        0.01,
        0.28,
        'Estimated\nCredit\nCycle',
        fontsize=14,
        weight='bold',
        va='center'
    )

    out8 = os.path.join(
        os.getcwd(),
        'Plots',
        'Figure_8.pdf'
    )

    fig8.savefig(out8, bbox_inches='tight')

    return fig6, fig8