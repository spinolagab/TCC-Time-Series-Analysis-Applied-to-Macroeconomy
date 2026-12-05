import os
import numpy as np
import matplotlib.pyplot as plt

from NBERbc import NBERbc


def Figures_1_5(
    dates,
    BN_cycle,
    Std_err,
    fin_target_variable_pos,
    BN_cycle_no_finance
):

    fig1 = plt.figure(figsize=(11, 8.5))

    ax = fig1.add_subplot(2, 1, 1)

    NBERbc(
        dates,
        np.column_stack([
            BN_cycle[:, 0] + 1.96 * Std_err[0],
            BN_cycle[:, 0] - 1.96 * Std_err[0]
        ]),
        ['-.', '-.'],
        [1.5, 1.5],
        ['k', 'k'],
        ax=ax
    )

    ax.plot(
        dates,
        BN_cycle[:, 0],
        '-r',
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

    ax = fig1.add_subplot(2, 2, 3)

    i = fin_target_variable_pos[0]

    NBERbc(
        dates,
        np.column_stack([
            BN_cycle[:, i] + 1.96 * Std_err[i],
            BN_cycle[:, i] - 1.96 * Std_err[i]
        ]),
        ['-.', '-.'],
        [1.5, 1.5],
        ['k', 'k'],
        ax=ax
    )

    ax.plot(
        dates,
        BN_cycle[:, i],
        '-r',
        linewidth=3
    )

    ax.plot(
        [dates[0], dates[-1]],
        np.zeros(2),
        '-k',
        linewidth=2
    )

    ax.set_title('Estimated Housing Cycle')

    ax.tick_params(labelsize=14)

    ax = fig1.add_subplot(2, 2, 4)

    i = fin_target_variable_pos[1]

    NBERbc(
        dates,
        np.column_stack([
            BN_cycle[:, i] + 1.96 * Std_err[i],
            BN_cycle[:, i] - 1.96 * Std_err[i]
        ]),
        ['-.', '-.'],
        [1.5, 1.5],
        ['k', 'k'],
        ax=ax
    )

    ax.plot(
        dates,
        BN_cycle[:, i],
        '-r',
        linewidth=3
    )

    ax.plot(
        [dates[0], dates[-1]],
        np.zeros(2),
        '-k',
        linewidth=2
    )

    ax.set_title('Estimated Credit Cycle')

    ax.tick_params(labelsize=14)

    out1 = os.path.join(
        os.getcwd(),
        'Plots',
        'Figure_1.pdf'
    )

    os.makedirs(os.path.dirname(out1), exist_ok=True)

    fig1.savefig(out1, bbox_inches='tight')

    fig5 = plt.figure(figsize=(11, 8.5))

    ax = fig5.add_subplot(1, 1, 1)

    h1, _ = NBERbc(
        dates,
        BN_cycle[:, 0],
        ['-'],
        [3],
        ['r'],
        ax=ax
    )

    h2 = ax.plot(
        dates,
        BN_cycle_no_finance[:, 0],
        '-.b',
        linewidth=2
    )[0]

    ax.plot(
        [dates[0], dates[-1]],
        np.zeros(2),
        '-k',
        linewidth=1
    )

    ax.set_title('Estimated Output Gap')

    ax.legend(
        [h1[0], h2],
        [
            'Benchmark 23 Variable BVAR',
            '18 Variable BVAR excluding financial variables'
        ]
    )

    ax.tick_params(labelsize=14)

    out5 = os.path.join(
        os.getcwd(),
        'Plots',
        'Figure_5.pdf'
    )

    fig5.savefig(out5, bbox_inches='tight')

    return fig1, fig5