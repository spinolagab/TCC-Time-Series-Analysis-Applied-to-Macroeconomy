import os
import numpy as np
import matplotlib.pyplot as plt

from absolute_loss import absolute_loss
from plot_bounds import plot_bounds
from generate_posterior_IRF_shares import generate_posterior_IRF_shares


def Figure_7(y, p, lambda_, dates, shock_decom_sign_all=None):
    n_posterior_draws = 1000
    nhor = 40

    IRF_chol, shares_chol = generate_posterior_IRF_shares(
        y,
        p,
        lambda_,
        n_posterior_draws,
        nhor,
        'Choleski'
    )

    IRF_PF, shares_PF = generate_posterior_IRF_shares(
        y,
        p,
        lambda_,
        n_posterior_draws,
        nhor,
        'Penalty_Function'
    )

    IRF_sign, shares_sign = generate_posterior_IRF_shares(
        y,
        p,
        lambda_,
        n_posterior_draws,
        nhor,
        'FRS_Sign_Narrative'
    )

    alpha = 0.16

    IRF_chol['optimal'], IRF_chol['cred_set'] = absolute_loss(
        IRF_chol['posterior'],
        alpha
    )

    IRF_PF['optimal'], IRF_PF['cred_set'] = absolute_loss(
        IRF_PF['posterior'],
        alpha
    )

    IRF_sign['optimal'], IRF_sign['cred_set'] = absolute_loss(
        IRF_sign['posterior'],
        alpha
    )

    alpha = 0.05

    IRF_chol['optimal'], IRF_chol['cred_set2'] = absolute_loss(
        IRF_chol['posterior'],
        alpha
    )

    IRF_PF['optimal'], IRF_PF['cred_set2'] = absolute_loss(
        IRF_PF['posterior'],
        alpha
    )

    IRF_sign['optimal'], IRF_sign['cred_set2'] = absolute_loss(
        IRF_sign['posterior'],
        alpha
    )

    shares_chol['optimal'], shares_chol['cred_set'] = absolute_loss(
        shares_chol['posterior'],
        alpha
    )

    shares_PF['optimal'], shares_PF['cred_set'] = absolute_loss(
        shares_PF['posterior'],
        alpha
    )

    shares_sign['optimal'], shares_sign['cred_set'] = absolute_loss(
        shares_sign['posterior'],
        alpha
    )

    ind_start = 2002
    ind_end = 2005.75

    yearlab_start = np.where(dates == ind_start)[0][0]
    yearlab_end = np.where(dates == ind_end)[0][0]

    pointwise_quantiles = {}
    point_estimate = {}
    IK_est = {}
    IK_cred_set = {}
    IK_cred_set2 = {}

    # Cholesky
    pointwise_quantiles['chol'] = np.quantile(
        shares_chol['posterior'][yearlab_end, :] - shares_chol['posterior'][yearlab_start, :],
        [0.16, 0.84]
    )

    point_estimate['chol'] = (
        shares_chol['mode'][yearlab_end]
        - shares_chol['mode'][yearlab_start]
    )

    IK_est['chol'] = (
        shares_chol['posterior'][yearlab_end, IRF_chol['optimal']]
        - shares_chol['posterior'][yearlab_start, IRF_chol['optimal']]
    )

    IK_cred_set['chol'] = (
        shares_chol['posterior'][yearlab_end, IRF_chol['cred_set']]
        - shares_chol['posterior'][yearlab_start, IRF_chol['cred_set']]
    )

    IK_cred_set2['chol'] = (
        shares_chol['posterior'][yearlab_end, IRF_chol['cred_set2']]
        - shares_chol['posterior'][yearlab_start, IRF_chol['cred_set2']]
    )

    # Penalty Function
    pointwise_quantiles['PF'] = np.quantile(
        shares_PF['posterior'][yearlab_end, :] - shares_PF['posterior'][yearlab_start, :],
        [0.16, 0.84]
    )

    point_estimate['PF'] = (
        shares_PF['mode'][yearlab_end]
        - shares_PF['mode'][yearlab_start]
    )

    IK_est['PF'] = (
        shares_PF['posterior'][yearlab_end, IRF_PF['optimal']]
        - shares_PF['posterior'][yearlab_start, IRF_PF['optimal']]
    )

    IK_cred_set['PF'] = (
        shares_PF['posterior'][yearlab_end, IRF_PF['cred_set']]
        - shares_PF['posterior'][yearlab_start, IRF_PF['cred_set']]
    )

    IK_cred_set2['PF'] = (
        shares_PF['posterior'][yearlab_end, IRF_PF['cred_set2']]
        - shares_PF['posterior'][yearlab_start, IRF_PF['cred_set2']]
    )

    # Sign
    pointwise_quantiles['sign'] = np.quantile(
        shares_sign['posterior'][yearlab_end, :] - shares_sign['posterior'][yearlab_start, :],
        [0.16, 0.84]
    )

    IK_est['sign'] = (
        shares_PF['posterior'][yearlab_end, IRF_sign['optimal'][0]]
        - shares_PF['posterior'][yearlab_start, IRF_sign['optimal'][0]]
    )

    IK_cred_set['sign'] = (
        shares_PF['posterior'][yearlab_end, IRF_sign['cred_set']]
        - shares_PF['posterior'][yearlab_start, IRF_sign['cred_set']]
    )

    IK_cred_set2['sign'] = (
        shares_PF['posterior'][yearlab_end, IRF_sign['cred_set2']]
        - shares_PF['posterior'][yearlab_start, IRF_sign['cred_set2']]
    )

    if shock_decom_sign_all is None:
        point_estimate['sign'] = np.nan
    else:
        N_draws = shock_decom_sign_all['cycle'].shape[3]

        point_estimate['sign'] = 0.0

        for jj in range(N_draws):
            point_estimate['sign'] += (
                shock_decom_sign_all['cycle'][yearlab_end, 0, 0, jj]
                - shock_decom_sign_all['cycle'][yearlab_start, 0, 0, jj]
            )

        point_estimate['sign'] = point_estimate['sign'] / N_draws

    fig = plt.figure(figsize=(11, 8.5))
    ax = fig.add_subplot(1, 1, 1)

    h1 = ax.plot(
        [-1, -1],
        np.zeros(2),
        '-.k'
    )[0]

    # Cholesky
    plot_bounds(pointwise_quantiles['chol'], 1, ax=ax)

    h3 = ax.scatter(
        np.ones(np.size(IK_cred_set2['chol'])),
        np.ravel(IK_cred_set2['chol']),
        s=100,
        c='b',
        marker='x'
    )

    h2 = ax.scatter(
        np.ones(np.size(IK_cred_set['chol'])),
        np.ravel(IK_cred_set['chol']),
        s=100,
        c='r',
        marker='x'
    )

    h4 = ax.scatter(
        1,
        point_estimate['chol'],
        s=200,
        c='k'
    )

    h5 = ax.scatter(
        1,
        np.ravel(IK_est['chol'])[0],
        s=200,
        c='r'
    )

    # Penalty Function
    plot_bounds(pointwise_quantiles['PF'], 2, ax=ax)

    ax.scatter(
        2 * np.ones(np.size(IK_cred_set2['PF'])),
        np.ravel(IK_cred_set2['PF']),
        s=100,
        c='b',
        marker='x'
    )

    ax.scatter(
        2 * np.ones(np.size(IK_cred_set['PF'])),
        np.ravel(IK_cred_set['PF']),
        s=100,
        c='r',
        marker='x'
    )

    ax.scatter(
        2,
        point_estimate['PF'],
        s=200,
        c='k'
    )

    ax.scatter(
        2,
        np.ravel(IK_est['PF'])[0],
        s=200,
        c='r'
    )

    # Sign
    plot_bounds(pointwise_quantiles['sign'], 3, ax=ax)

    ax.scatter(
        3 * np.ones(np.size(IK_cred_set2['sign'])),
        np.ravel(IK_cred_set2['sign']),
        s=100,
        c='b',
        marker='x'
    )

    ax.scatter(
        3 * np.ones(np.size(IK_cred_set['sign'])),
        np.ravel(IK_cred_set['sign']),
        s=100,
        c='r',
        marker='x'
    )

    ax.scatter(
        3,
        point_estimate['sign'],
        s=200,
        c='k'
    )

    ax.scatter(
        3,
        np.ravel(IK_est['sign'])[0],
        s=200,
        c='r'
    )

    ax.plot(
        [0, 3.5],
        np.zeros(2),
        '-k'
    )

    ax.set_xlim([0.5, 3.5])

    ax.legend(
        [h1, h2, h3, h4, h5],
        [
            'Bounds of Pointwise 68% Credible Interval',
            'Within 68% Credible Set',
            'Within 90% Credible Set',
            'Point Estimate',
            'Point Estimate Under Absolute Loss'
        ],
        loc='lower center'
    )

    ax.set_xticks([1, 2, 3])
    ax.set_xticklabels([
        'Cholesky',
        'Penalty Function',
        'Sign Restriction'
    ])

    ax.tick_params(labelsize=14)

    ax.set_ylabel('Percent')

    out = os.path.join(
        os.getcwd(),
        'Plots',
        'Figure_7.pdf'
    )

    os.makedirs(os.path.dirname(out), exist_ok=True)

    fig.savefig(out, bbox_inches='tight')

    return fig