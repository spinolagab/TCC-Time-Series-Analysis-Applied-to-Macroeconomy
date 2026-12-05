% sign restriction correlation is calculated using the estimated
% correlation of the draws as this is computationally too intensive to
% calculate it as set up in the paper

n_draws = size(shock_decom_sign_all.cycle,4);

sign_restrictions_percent_negative = NaN(3,3);

for ii = 1:3
    for kk = 1:3
        lag_correl = zeros(1000,1);

        for jj = 1:n_draws

            lag_correl(jj,:) = corr(shock_decom_sign_all.cycle(5:end,1,ii,jj),shock_decom_sign_all.cycle(1:end-4,1,kk,jj));

        end

        sign_restrictions_percent_negative(kk,ii) = sum(lag_correl<0)/10;

    end
end

%%
disp('Table 1')
disp('Unconditional Cross-Correlations')
disp('Contemporaneous')
disp(cross_correlation_cholesky.unconditional_contemporaneous(1:3,1:3))
disp('4 Quarter Lag')
disp(cross_correlation_cholesky.lag_4_unconditional_Xcorrel(1:3,1:3))

disp('Conditional Cross-Correlations')

disp('Cholesky')
disp(cross_correlation_cholesky.lag_4_conditional_Xcorrel(1:3,1:3))

disp('Penalty Function')
disp(cross_correlation_PF.lag_4_conditional_Xcorrel(1:3,1:3))

disp('Sing Restrictions, percentage of negative correlations')
disp(sign_restrictions_percent_negative)
