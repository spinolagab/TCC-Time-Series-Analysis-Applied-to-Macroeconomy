import numpy as np


def Table_1(
    shock_decom_sign_all,
    cross_correlation_cholesky,
    cross_correlation_PF
):

    # sign restriction correlation is calculated using the estimated
    # correlation of the draws as this is computationally too intensive to
    # calculate it as set up in the paper

    n_draws = shock_decom_sign_all['cycle'].shape[3]

    sign_restrictions_percent_negative = np.full(
        (3, 3),
        np.nan
    )

    for ii in range(3):

        for kk in range(3):

            lag_correl = np.zeros(1000)

            for jj in range(n_draws):

                x = shock_decom_sign_all['cycle'][4:, 0, ii, jj]
                y = shock_decom_sign_all['cycle'][:-4, 0, kk, jj]

                lag_correl[jj] = np.corrcoef(x, y)[0, 1]

            sign_restrictions_percent_negative[kk, ii] = (
                np.sum(lag_correl < 0) / 10
            )

    print('Table 1')
    print('Unconditional Cross-Correlations')
    print('Contemporaneous')
    print(
        cross_correlation_cholesky[
            'unconditional_contemporaneous'
        ][:3, :3]
    )

    print('4 Quarter Lag')
    print(
        cross_correlation_cholesky[
            'lag_4_unconditional_Xcorrel'
        ][:3, :3]
    )

    print('Conditional Cross-Correlations')
    print('Cholesky')
    print(
        cross_correlation_cholesky[
            'lag_4_conditional_Xcorrel'
        ][:3, :3]
    )

    print('Penalty Function')
    print(
        cross_correlation_PF[
            'lag_4_conditional_Xcorrel'
        ][:3, :3]
    )

    print('Sing Restrictions, percentage of negative correlations')
    print(sign_restrictions_percent_negative)

    return sign_restrictions_percent_negative