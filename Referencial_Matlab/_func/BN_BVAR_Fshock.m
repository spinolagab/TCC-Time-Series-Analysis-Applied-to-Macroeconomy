 function [BN_cycle,Info_decom,shock_decom,IRF,FEVD,Cross_Correl] =...
    BN_BVAR_Fshock(y,p,lambda,demean,target_variable,varargin)
% Benjamin Wong
% Monash University
% October 2019
% Estimates large BVAR by using the Normal-Wishart version of the Minnesota Prior.
% Subsequently performs BN decomposition and decomposes the BN trend and cycle into sources of multivariate
% information and shocks like Morley and Wong (JAE)
% Identification of Financial Shock in a variety of methods
%
% Implements choice for multiple options on the decompositions
% To do: get the cross correlations in the function
%      : IRF confidence interval
%
%% INPUTS
%
%y                  Time series
%p                  number of lags
%lambda             Shrinkage hyper-parameter (see Banbura, Giannone and Reichlin, JAE, 2010)
%target_variable    the index (or column in y) of the target variable. Output growth in our application
%varargin           input 'Decomposition' to do information and structural decomposition
%                   input ' Standard_Errors' to generate BN cycle standard errors.
%                   This calculation is documented in Section A4 of the
%                   online appendix of Kamber, Morley and Wong (REStat,
%                   2018)
%                     Identification methods
%                     Choleski
%                     Penalty_Function
%                     FRS_Pure_Sign
%                     FRS_Sign_Narrative
%
%% OUTPUTS
%BN_cycle                   The estimated BN cycle
%
% The following outputs will only be produced with the varargin options
%
%Info_decom                 Stores the informational decomposition of both trend and
%                           cycle
%shock_decom                Stores the structural decomposition of both
%                           trend and cycle
%FEVD                       Forecast error variance decomposition of trend
%                           and cycle.
%Std_err                    Reports the standard errors of the BN cycle
%                           according to the calculation in Kamber, Morley
%                           and Wong (REStat, 2018)

%% Preliminaries

[T, N] = size(y);

if demean == 1
%demean time series
y = y - repmat(mean(y),T,1);
end



%backcast data
y = [zeros(p,N);y];

K = p*N;        %number of parameters per equation

small_sig2 =  zeros(N,1);
Stack_AR_coeff = zeros(p,N);

for i = 1:N
    %     calculate variance for each equation to set prior
    %     by fitting an AR(4) per equation
    [~,small_sig2(i,1),~,~,~] = olsvar(y(:,i),p,1);
end

%Create Data Matrices
Y = y(p+1:end,:);     %Cut Away first p lags (the backcasted stuff)
X = [];

for i = 1:p           %JR: backcast all variables
    Z = y(p+1-i:end-i,:);
    X = [X Z];
end

%% Set up dummy observations 
%JR: value for shrinkage parameter lambda obtained in previous step

Y_d = [zeros(N*p,N);        %JR: zeros(K,N) as K defined above
    diag(sqrt(small_sig2))];

for i = 1:p                 %JR: why is this so complicated as only multiplying with 0?
    Y_d((i-1)*N+1:i*N,:) = diag(Stack_AR_coeff(i,:)'.*repmat(i,N,1).*sqrt(small_sig2))/lambda; 
end

X_d = [kron(diag(1:p),diag(sqrt(small_sig2)/lambda));
    zeros(N,K)];

%% Do Least Squares to get posterior
Y_star = [Y; Y_d]; X_star = [X; X_d];

%Get VAR coefficients
A_post = (X_star'*X_star)\(X_star'*Y_star);

%Get BVAR residuals and calcuate posterior covariance matrix
U = Y-X*A_post;                                             % JR: BVAR reduced form residuals
U_star = Y_star-X_star*A_post;                              % JR: reduced form residuals with dummy observation
SIGMA = (U_star'*U_star)/(size(Y_star,1)-size(A_post,1));   % JR: posterior covariance matrix


%% BN Decomposition Starts here
%Add current period in to incoporate current information set to do BN decomposition

X = [X(2:end,:);
    Y(end,:) X(end,1:end-N)];

Companion = [A_post';
    eye(N*(p-1)) zeros(N*(p-1),N)];

bigeye = eye(N*p);

phi = -Companion*((bigeye-Companion)\eye(N*p)); %JR: Gamma = -F*(I - F)^{-1} in the Morley/Wong manuscript
BN_cycle = phi*X';                              %JR: Eq. (6) in Morley/Wong manuscript
BN_cycle = BN_cycle(1:N,:)';                    %JR: pick the first 23 rows to drop the lags

%% Do decompositons of BN trend and cycle
% Setup inputs to calculating the informational and shock decomposition
bigeye_sec = [eye(N) zeros(N,N*(p-1))];     %JR: this should be matrix H in the Morley/Wong manuscript
Info_decom = [];
shock_decom = [];
FEVD = [];
Std_err = [];

% account for number of variables to do decomposition for
selector_vec = zeros(size(target_variable,1),N);
% JR: assign 1 at the respective positions of the target variable to pick
% the influence of a shock to either target variable (output gap, credit cycle, house price cycle, asset price cycle)
for jj = 1:size(target_variable,1)
    selector_vec(jj,target_variable(jj)) = 1;
end
IRF = [];

% JR: Structural identification depending on the identification strategy
if sum(strcmp(varargin,'Decomposition')) == 1
    %-- Cholesky --%
    if sum(strcmp(varargin,'Choleski'))>0
        A0 = chol(SIGMA,'lower');
        [HD_Chol,VIX_Chol] = Historical_decomposition(A0,Companion,U); %JR: why is second output labeled VIX_Chol? Are just 23 structural shocks
        %save('HD_Chol','HD_Chol','VIX_Chol')
    
    %-- Penalty function approach --%
    elseif sum(strcmp(varargin,'Penalty_Function'))>0
        RR = zeros(N,N);
        RR(16,1) = 1;
        RR(23,2) = 1;
        
        [A0,fflag] = ...
            uhligpenalty(chol(SIGMA,'lower'),Companion,sqrt(diag(SIGMA)),RR,3,1);
        [HD_PF,PF_ss] = Historical_decomposition(A0,Companion,U);
        %save('HD_PF','HD_PF','PF_ss')
    
    %-- Penalty function approach 2 shocks --%
    elseif sum(strcmp(varargin,'Penalty_Function_2'))>0
        RR = zeros(N,N);
        RR(23,1) = 1;   % JR: Stock market
        RR(16,2) = 1;   % JR: EBP
        
        [A0,fflag] = ...
            uhligpenalty(chol(SIGMA,'lower'),Companion,sqrt(diag(SIGMA)),RR,3,1);
    
    %-- Sign restrictions --%
    % -- Narrative sign restrictions --%
    elseif sum(strcmp(varargin,'FRS_Sign_Narrative'))>0
        %Sign Restriction Matrix
        %First column financial shock
        RR = [-1;...% 1	'Real GDP'
            -1;...% 2	'Prices'
            -1;...% 3	'Employees'
            -1;...% 4	'Consumption'
            -1;...% 5	'IP'
            -1;...% 6	'CAP U'
            1;...% 7	'Unemployment'
            -1;... % 8	'Housing Starts'
            0;... % 9	'PPI'
            0;... % 10	'Hours Worked'
            0;... % 11	'Productivity'
            -1;...% 12	'Income'
            -1;...% 13	'GDI'
            0;... % 14	'Oil Price'
            -1;...% 15	'House Prices'
            1;...% 16	'EBP'
            -1;...% 17	'FFR'
            0;... % 18  '10 year rate'
            0;...% 19	'M1'
            0;...% 20	'M2'
            -1;...% 21	'Real Credit'
            -1;... % 22	'Stock Market'
            1];...% 23	'VIX'
            
        
        RR = RR(:,1);
        
        [A0,A0_draws] = FSR_financial_shock_sign_restriction_narrative_change(SIGMA,Companion,RR,U);
        %A0 = A0_draws(:,:,1);
    end
    
    if sum(strcmp(varargin,'Choleski'))>0 || sum(strcmp(varargin,'Penalty_Function'))>0
        [IRF] = calculate_IRF(Companion,N,p,A0,20);
    elseif  sum(strcmp(varargin,'FRS_Sign_Narrative'))>0
        IRF.MT = calculate_IRF(Companion,N,p,A0,20);
        IRF_all = NaN(N,21,size(A0_draws,3));
        parfor  ii = 1:size(A0_draws,3)
            IRF_temp = calculate_IRF(Companion,N,p,A0_draws(:,:,ii),20);
            IRF_all(:,:,ii) = IRF_temp(1:N,:);
        end
        IRF.all = IRF_all;
        clear IRF_all
    end
    
    
    %% construct historical structural shocks
    
    if sum(strcmp(varargin,'Choleski'))>0 || sum(strcmp(varargin,'Penalty_Function'))>0
        
        eta = zeros(size(U));
        %A0 = chol(SIGMA,'lower');
        A0_inv = A0\eye(N);
        %JR: structural shocks are already calculated stored in the
        %historical decomposition
        for ii = 1:T
            eta(ii,:) = A0_inv*U(ii,:)';
            
        end
        
        
        cf_U  = zeros(size(U)); %counterfactual reduced form fe turning on only financial shocks
        cf_eta = zeros(size(U));
        if sum(strcmp(varargin,'Choleski'))>0
           cf_eta(:,16) = eta(:,16); 
        elseif sum(strcmp(varargin,'Penalty_Function'))>0
            cf_eta(:,1) = eta(:,1);
        end
        
        for ii = 1:T
            cf_U(ii,:) = A0*cf_eta(ii,:)';
            
        end
        
        
        
        
        
        
        
        %JR: calculate informational and structural decomposition for all
        %target variables
        Info_decom.cycle = zeros(size(X,1),N,size(target_variable,1));
        Info_decom.trend = zeros(size(X,1),N,size(target_variable,1));
        
        %couterfactual only turning on financial shocks
        Info_decom.cycle_cf = zeros(size(X,1),N,size(target_variable,1));
        
        shock_decom.cycle = zeros(size(X,1),N,size(target_variable,1));
        shock_decom.trend = zeros(size(X,1),N,size(target_variable,1));
        
        % see formulaes in the paper
        for jj = 1:size(X,1) %JR: index running over t
            count = 0; %JR: COUNT IS ALWAYS 0! 
            
            for ii = jj:-1:1 %JR: index running backwards over t
                shock_vec = diag(U(ii,:)); %JR: pick
                shock_vec_cf = diag(cf_U(ii,:)); %JR: pick
                s_shocks_vec = diag(eta(ii,:));
                if ii == jj
                    Info_decom.trend(jj,:,:) = (selector_vec*bigeye_sec*((bigeye-Companion)\eye(N*p))*bigeye_sec'*shock_vec)';
                    shock_decom.trend(jj,:,:) = (selector_vec*bigeye_sec*((bigeye-Companion)\eye(N*p))*bigeye_sec'*A0*s_shocks_vec)';
                end
                %JR: HOW DOES THIS MATCH WITH THE EQ(7) IN MANUSCRIPT?
                %JR: phi = -Companion*((bigeye-Companion)\eye(N*p)) 
                %JR: phi in manuscript: -F*(I-F)^-1 in eq. (6)
                %JR: if count = 0 at any time, Companion^count is always Identity matrix
                Info_decom.cycle(jj,:,:)= squeeze(Info_decom.cycle(jj,:,:))+ ...
                    (selector_vec*bigeye_sec*(phi*(Companion^count))*bigeye_sec'*shock_vec)';
                
                Info_decom.cycle_cf(jj,:,:)= squeeze(Info_decom.cycle_cf(jj,:,:))+ ...
                    (selector_vec*bigeye_sec*(phi*(Companion^count))*bigeye_sec'*shock_vec_cf)';
                
                shock_decom.cycle(jj,:,:)= squeeze(shock_decom.cycle(jj,:,:))+ ...
                    (selector_vec*bigeye_sec*(phi*(Companion^count))*bigeye_sec'*A0*s_shocks_vec)';
                
                count = count + 1;
            end
        end
        
    end
    
    %% CONSTRUCT THE Decompositions for the sign_restricted draws
    
    if sum(strcmp(varargin,'FRS_Sign_Narrative'))>0
        
        n_Sign_draws = size(A0_draws,3);
        
        Info_decom.cycle = zeros(size(X,1),N,size(target_variable,1));
        Info_decom.trend = zeros(size(X,1),N,size(target_variable,1));
        
        %Do reduced form once first
        for jj = 1:size(X,1)
            count = 0;
            
            for ii = jj:-1:1
                shock_vec = diag(U(ii,:));
                if ii == jj
                    Info_decom.trend(jj,:,:) = (selector_vec*bigeye_sec*((bigeye-Companion)\eye(N*p))*bigeye_sec'*shock_vec)';
                end
                
                Info_decom.cycle(jj,:,:)= squeeze(Info_decom.cycle(jj,:,:))+ ...
                    (selector_vec*bigeye_sec*(phi*(Companion^count))*bigeye_sec'*shock_vec)';
                
                
                count = count + 1;
            end
        end
        
        shock_decom_cycle = zeros(size(X,1),N,size(target_variable,1),n_Sign_draws);
        shock_decom_trend = zeros(size(X,1),N,size(target_variable,1),n_Sign_draws);
        
        
        %parpool(8)
        parfor kk = 1:n_Sign_draws %1000 draws from posterior distribution
            %         Companion_draw = Companion;
            shock_decom_temp_trend = zeros(size(X,1),N,size(target_variable,1));
            shock_decom_temp_cycle = zeros(size(X,1),N,size(target_variable,1));
            %
            %         % Take a draw from posterior distribution
            %         A_draw = A_post(:) + chol(kron(SIGMA,(X_star'*X_star)\eye(N*p)),'lower')*randn(size(A_post(:),1),1);
            %         A_draw = reshape(A_draw,N*p,N);
            %
            %         SIGMA_draw = iwishrnd(U_star'*U_star,size(U_star,1)-size(A_post,1)-1);
            %
            %         %Get BVAR residuals and calcuate posterior covariance matrix
            %         U_draw = Y-X*A_draw;
            %eta = zeros(size(U_draw));
            % This potentially differs between identifications
            %A0_draw = chol(SIGMA_draw,'lower');
            A0_inv_draw = A0_draws(:,:,kk)\eye(N);
            eta = zeros(size(U));
            for ii = 1:T
                eta(ii,:) = A0_inv_draw*U(ii,:)';
            end
            
            %         Companion_draw(1:N,:) =  A_draw';
            %         phi_draw = -Companion_draw*((bigeye-Companion_draw)\eye(N*p));
            
            
            % see formulaes in the paper
            for jj = 1:size(X,1)
                count = 0;
                
                for ii = jj:-1:1
                    %shock_vec = diag(U(ii,:));
                    s_shocks_vec = diag(eta(ii,:));
                    if ii == jj
                        %Info_decom_distribution.trend(jj,:,kk) = selector_vec*bigeye_sec*((bigeye-Companion_draw)\eye(N*p))*bigeye_sec'*shock_vec;
                        shock_decom_temp_trend(jj,:,:) = (selector_vec*bigeye_sec*((bigeye-Companion)\eye(N*p))*bigeye_sec'*A0_draws(:,:,kk)*s_shocks_vec)';
                    end
                    %Info_decom_distribution.cycle(jj,:,kk)= Info_decom_distribution.cycle(jj,:,kk)+ ...
                    %selector_vec*bigeye_sec*(phi_draw*(Companion_draw^count))*bigeye_sec'*shock_vec;
                    
                    shock_decom_temp_cycle(jj,:,:)= squeeze(shock_decom_temp_cycle(jj,:,:))+ ...
                        (selector_vec*bigeye_sec*(phi*(Companion^count))*bigeye_sec'*A0_draws(:,:,kk)*s_shocks_vec)';
                    
                    count = count + 1;
                end
            end
            
            
            shock_decom_cycle(:,:,:,kk) = shock_decom_temp_cycle;
            shock_decom_trend(:,:,:,kk) = shock_decom_temp_trend;
            
            
            
        end
        
        shock_decom.cycle = shock_decom_cycle;
        shock_decom.trend = shock_decom_trend;
        
        clear shock_decom_cycle shock_decom_trend
        
    end
    
    
    
    %% Calculate FEVD
    %JR: why only 101 periods instead of 184?
    nFEVD = 101;    %number of FEVD periods to compute
    FEVD.cycle = zeros(N,size(target_variable,1),nFEVD); %Group by variables
    %JR: cycle
    for i = 1:nFEVD
        temp = bigeye_sec*phi*(Companion^(i-1))*bigeye_sec'*A0;
        temp = temp(target_variable,:).^2;
        if i == 1
            FEVD.cycle(:,:,1) = temp';
        else
            FEVD.cycle(:,:,i) = FEVD.cycle(:,:,i-1)+temp';
        end
    end
    %trend
    BigPhi = (bigeye-Companion)\eye(N*p);
    FEVD.trend = reshape(bigeye_sec*BigPhi*bigeye_sec'*A0,[],N);
    FEVD.trend = (FEVD.trend(target_variable,:).^2)';
    FEVD.trend = 100*FEVD.trend./repmat(sum(FEVD.trend),N,1);
    
end

%% Calculate Standard  Error
Cross_Correl = [];


% create cross correlation matrix for the cycle up for 4 lags
if sum(strcmp(varargin,'Cross_Correlations')) == 1
    Q = zeros(N*5,N*5);                                                  %JR: N*5 because contemporaneous and 4 lags; Eq. (16) in draft
    Q(1:N,1:N) = SIGMA;                                                  %JR: Sigma variance covariance matrix (contemporaneous), forecasr error variances
    Companion = zeros(size(Q));
    Companion(1:N,1:N*p) = A_post';
    Companion(N+1:end,1:4*N) = eye(4*N);
    
    phi = -Companion*((eye(5*N)-Companion)\eye(N*5));                    %JR: -F(I-F)^-1
    
    tic
    % See Kamber Morley and Wong (REStat,2018, online appendx)
    SIGMA_X = (eye(size(Companion,1)^2)-kron(Companion,Companion))\Q(:); %JR: vec(SIGMA_Omega) = (I - F kron F )^-1 vec(Q) in draft
    SIGMA_X = reshape(SIGMA_X,5*N,5*N);                                  %JR: OMEGA in draft eq. (15)
    Covar_mat.unconditional = phi*SIGMA_X*phi';                          %JR: Lambda in eq. (15) 
    % Calculates the standard errors for the BN cycle (See Kamber Morley
    % Wong, REStat, 2018 online appendix)
    Cross_Correl.Std_err= sqrt(diag(Covar_mat.unconditional(1:N,1:N)));  %JR: picks the variance of the 23 BNcycles 
                                                                         % and calculates the standard deviation
    %obtain 4th order cross correlation
    % NORMALIZE covariance matrix into a correlation matrix
    %Corrcov command will not work, so normalize it myself
    dyn_uncond_correl = Covar_mat.unconditional./repmat(sqrt(diag(Covar_mat.unconditional)),1,N*5); %JR: corr = Cov(X_i*X_j)/sqrt(Var(X_i)*Var(X_j))
    dyn_uncond_correl = dyn_uncond_correl./repmat(sqrt(diag(Covar_mat.unconditional))',N*5,1);      %JR: actually, this is Lambda
    
    %JR: preallocate memory for storing the correlations of interest
    Cross_Correl.lag_4_unconditional_Xcorrel = zeros(size(target_variable,1),size(target_variable,1));
    Cross_Correl.unconditional_contemporaneous = zeros(size(target_variable,1),size(target_variable,1));
    %JR: pick the corr at the fourth lag and the contemp. correlation
    for jj = 1:size(target_variable,1)
        Cross_Correl.lag_4_unconditional_Xcorrel(:,jj) = ...
            dyn_uncond_correl(4*N+target_variable,target_variable(jj)); %JR: fourth lags starts in row 4*N + 1; picks rows [93 107 113 114]' for running over columns of target variables
        Cross_Correl.unconditional_contemporaneous(:,jj) = dyn_uncond_correl(target_variable,target_variable(jj)); %JR: contemp. corrl. is first block
    end
    
    
    
    
    % Calculate conditional dynamic correlation on an identified financial shock
    if sum(strcmp(varargin,'Choleski'))>0 || sum(strcmp(varargin,'Penalty_Function'))>0
        Q_restricted = zeros(size(Companion));
        A0_restricted = zeros(N,N);
        
        if sum(strcmp(varargin,'Choleski'))>0
            A0_restricted = zeros(N,N);
            A0_restricted(:,16) = A0(:,16); %JR: EBP is 16th shock
        elseif sum(strcmp(varargin,'Penalty_Function'))>0
            A0_restricted = zeros(N,N);
            A0_restricted(:,1) = A0(:,1);
        end
        SIGMA_restricted = A0_restricted*A0_restricted';
        Q_restricted(1:N,1:N) = SIGMA_restricted;
        
        % See Kamber Morley and Wong (REStat,2018, online appendx)
        SIGMA_X_restricted = (eye(size(Companion,1)^2)-kron(Companion,Companion))\Q_restricted(:);
        SIGMA_X_restricted = reshape(SIGMA_X_restricted,5*N,5*N);
        Covar_mat.conditional = phi*SIGMA_X_restricted*phi';
        
        %obtain 4th order conditional cross correlation
        % normalize covariance matrix into a correlation matrix
        %Corrcov command will not work, so normalize it myself
        dyn_cond_correl = Covar_mat.conditional./repmat(sqrt(diag(Covar_mat.conditional)),1,N*5);
        dyn_cond_correl = dyn_cond_correl./repmat(sqrt(diag(Covar_mat.conditional))',N*5,1);
        
        
        Cross_Correl.lag_4_conditional_Xcorrel = zeros(size(target_variable,1),size(target_variable,1));
        Cross_Correl.conditional_contemporaneous = zeros(size(target_variable,1),size(target_variable,1));
        
        for jj = 1:size(target_variable,1)
            Cross_Correl.lag_4_conditional_Xcorrel(:,jj) = ...
                dyn_cond_correl(4*N+target_variable,target_variable(jj));
            Cross_Correl.conditional_contemporaneous(:,jj) = dyn_cond_correl(target_variable,target_variable(jj));
        end
        
    elseif sum(strcmp(varargin,'FRS_Sign_Narrative'))>0
        
        n_Sign_draws = size(A0_draws,3);
        Cross_Correl_lag_4_conditional_Xcorrel = zeros(size(target_variable,1),size(target_variable,1),size(A0_draws,3));
        Cross_Correl_conditional_contemporaneous = zeros(size(target_variable,1),size(target_variable,1),size(A0_draws,3));
        disp('We are now calculating Conditional Correlations for Sign Restrictions')

        
        parfor kk = 1:n_Sign_draws
            Cross_Correl_temp = zeros(size(target_variable,1),size(target_variable,1));
            Conditional_Contemporaneous_temp=zeros(size(target_variable,1),size(target_variable,1));
            Q_restricted = zeros(size(Companion));
            A0_restricted = zeros(N,N);
            A0_restricted(:,1) = A0_draws(:,kk);
            SIGMA_restricted = A0_restricted*A0_restricted';
            Q_restricted(1:N,1:N) = SIGMA_restricted;
            
            % See Kamber Morley and Wong (REStat,2018, online appendx)
            SIGMA_X_restricted = (eye(size(Companion,1)^2)-kron(Companion,Companion))\Q_restricted(:);
            SIGMA_X_restricted = reshape(SIGMA_X_restricted,5*N,5*N);
            conditional_convariance = phi*SIGMA_X_restricted*phi';
            
            %obtain 4th order conditional cross correlation
            % normalize covariance matrix into a correlation matrix
            %Corrcov command will not work, so normalize it myself
            dyn_cond_correl = conditional_convariance./repmat(sqrt(diag(conditional_convariance)),1,N*5);
            dyn_cond_correl = dyn_cond_correl./repmat(sqrt(diag(conditional_convariance))',N*5,1);
                        
            
            for jj = 1:size(target_variable,1)
                Cross_Correl_temp(:,jj) = ...
                    dyn_cond_correl(4*N+target_variable,target_variable(jj));
                Conditional_Contemporaneous_temp(:,jj) = dyn_cond_correl(target_variable,target_variable(jj));
            end
            
            Cross_Correl_lag_4_conditional_Xcorrel(:,:,kk) = Cross_Correl_temp;
            Cross_Correl_conditional_contemporaneous(:,:,kk) = Conditional_Contemporaneous_temp;
            
        end
        delete(gcp)
        Cross_Correl.lag_4_conditional_Xcorrel = Cross_Correl_lag_4_conditional_Xcorrel;
        Cross_Correl.conditional_contemporaneous = Cross_Correl_conditional_contemporaneous;
    end
    
    
end

end