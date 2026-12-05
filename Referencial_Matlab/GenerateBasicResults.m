
addpath(genpath('_func'))
addpath('Plotting_scripts')
addpath('Plots')

warning off

%================================================================================
%% OPTIONS
%================================================================================
p = 4;                              % lag order
dates = (1973:0.25:2020)';       % The date range is constrained by the GZ spread

%================================================================================
%% SET UP DATASET
%================================================================================
rawdata.FRED = xlsread('BRW_dataset_baseline_variables.xlsx','FRED_data','B7:R196');
rawdata.mydata = xlsread('BRW_dataset_baseline_variables.xlsx','my_data','B2:G191');

rawdata.trans_code = xlsread('BRW_dataset_baseline_variables.xlsx','Data_transformation');

data = [rawdata.FRED rawdata.mydata];

%calculate q-o-q growth rates if identifier = 1
for jj = 1:size(rawdata.trans_code,1)
    if rawdata.trans_code(jj,1) == 1
        data(:,jj) = [NaN; 100*diff(log(data(:,jj)))];
    elseif rawdata.trans_code(jj,1) == 2
        data(:,jj) = [100*log(data(:,jj))];
    end

end

% rearrange so we can do cholesky ordering
y = [data(:,1:13) data(:,[21 23]) data(:,19) data(:,14:18) data(:,[20 22])];


Variables = {'Real GDP','CPI','Employees','Consumption','Industrial Production','Capacity Utilization','Unemployment',...
    'Housing Starts','PPI','Hours Worked','Productivity','Income','Investment','Real Energy Prices','House Prices'...
    'Excess Bond Premium','Federal Funds Rate','10 year Rate','M1','M2',...
    'Credit','S&P500','VIX',}';

% index of variables to cumulate the IRF
cumvar = [(1:5)';(8:15)';(19:22)'];

% cut first observation as zero for growth rates
y = y(2:end,:);

[T, N] = size(y);

% Do STATIONARITY ADJUSTMENT
% two sample t-test for independent samples with equal length with H0='means are equal'
t = round(T/2);
for jj = 1:N
    [h, pvalue] = ttest2(y(1:t,jj),y(t+1:end,jj));
    if pvalue < 0.1
        y(:,jj) = supFadjustment(y(:,jj),dates,Variables(jj));
    end
end

%pick Real Credit, Excess Bond Premium, Stock Market Index, VIX, House
%Prices
ind.Fin_var = [21 16 22 23 15];           % To sum up the influence of the financial variables in the informational decomposition
pos_target_variable = 1;               % target variable is GDP, which is ordered position 1
fin_target_variable_pos = [15 21 22]'; % To mark out house price, credit and stock price cycle,


%Break in 2008Q2 for real credit. Obtained using Bai-Perron Test
indbreak = find(dates==2008);
y(1:indbreak,21) = y(1:indbreak,21)-mean(y(1:indbreak,21));
y(indbreak+1:end,21) = y(indbreak+1:end,21)-mean(y(indbreak+1:end,21));

tic

%================================================================================
%% MINIMISING ONE STEP AHEAD OUT OF SAMPLE RMSE
%================================================================================

% The shrinkage parameter 'lambda' is chosen such that the
% one-step-ahead out of sample RMSE is minimized targeting first difference
% in real GDP

options.optimisation = optimset('Display','off','TolX',1e-8);
%arbitrary starting value for shrinkage parameter
lambda0 = 1;
lambda = fminsearch(@(lambda0) BN_BVAR_oos_RMSE(y,p,lambda0,1,pos_target_variable),0,options.optimisation);


%================================================================================
%% MAIN ESTIMATION
%================================================================================

% %-- CHOLESKY --%
% % Estimate base model with cholesky identification of the 16th shock
[BN_cycle,Info_decom,shock_decom_cholesky,IRF_temp,~,cross_correlation_cholesky] = ...
    BN_BVAR_Fshock(y,p,lambda,1,[pos_target_variable;fin_target_variable_pos],'Decomposition','Cross_Correlations','Choleski');
% JR: save IRFs for shock to the EBP ordered position 16
IRF{1,1} = IRF_temp(15*N+1:16*N,:);
Std_err = cross_correlation_cholesky.Std_err; % For plotting: pull out estimated std. of output gap

FEVD =cumsum(IRF_temp.^2,2);
for jj = 1:N
    total_variance(jj,:) = sum(FEVD(jj:N:end,:));
end

FEVD_chol = 100*FEVD./repmat(total_variance,N,1);


%
% %-- PENALTY FUNCTION APPROACH --%
% % Estimate the Penalty Function Approach here
[~,Info_decom_PF,shock_decom_PF,IRF_temp,~,cross_correlation_PF] = ...
    BN_BVAR_Fshock(y,p,lambda,1,[pos_target_variable;fin_target_variable_pos],'Decomposition','Cross_Correlations','Penalty_Function');
IRF{2,1} = IRF_temp(1:N,:);

FEVD =cumsum(IRF_temp.^2,2);


FEVD_PF = 100*FEVD./repmat(total_variance,N,1);


if strcmp(structural_decomposition,'1') == 1 || strcmp(financial_shocks_share,'1') == 1 %only if we are identifying financial shocks



    %-- NARRATIVE SIGN RESTRICTIONS --%
    % Estimate the Sign Restriction with the Narrative Restriction here
    %[~,~,shock_decom_sign_all,IRF_temp,~,~] = BN_BVAR_Fshock(y,p,lambda,[pos_target_variable;fin_target_variable_pos],'Decomposition','FRS_Sign_Narrative');
    [~,~,shock_decom_sign_all,IRF_temp,~,~] = BN_BVAR_Fshock(y,p,lambda,1,[pos_target_variable;fin_target_variable_pos],'Decomposition','FRS_Sign_Narrative');
    IRF{3,1} = IRF_temp.MT(1:N,:);
    IRF_all_signs = IRF_temp.all;
    shock_decom_sign.cycle = mean(shock_decom_sign_all.cycle,4);
    shock_decom_sign.trend = mean(shock_decom_sign_all.trend,4);

    if strcmp(financial_shocks_share,'1') == 1
        % This is only to get the point estimates of the posterior
        % distribution when we plot the shares
        save sign_results shock_decom_sign_all dates
    end

    %Variance decomposition using the total variance

    for jj = 1:size(IRF_temp.all,3)

        FEVD_sign(:,:,jj) = 100*cumsum(IRF_temp.all(:,:,jj).^2,2)./total_variance;

    end

end


%%

% creating dataset without financial variables
y_no_finance = y;
y_no_finance(:,ind.Fin_var) = [];


[BN_cycle_no_finance,~] = ...
    BN_BVAR_Fshock(y_no_finance,p,lambda,1,[pos_target_variable;fin_target_variable_pos]);

disp('Basic Results Estimation Done')
toc


