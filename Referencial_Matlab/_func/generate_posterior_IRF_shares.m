function [IRF,shares] =...
    generate_posterior_IRF_shares(y,p,lambda,n_posterior_draws,nhor,varargin)
% Benjamin Wong
% Monash University
% October 2019
%
% To be used in conjuction with BN_BVAR_F_shocks
%
% Simulate posterior distributions for IRFs, as well as the decompositions
%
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
%IRF        impulse response functions
%shares     Historical decomposition of the share of financial shocks

%% Preliminaries

[T N] = size(y);

%demean time series
y = y - repmat(mean(y),T,1);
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

for i = 1:p
    Z = y(p+1-i:end-i,:);
    X = [X Z];
end

%% Set up dummy observations


Y_d = [zeros(N*p,N);
    diag(sqrt(small_sig2))];

for i = 1:p
    Y_d((i-1)*N+1:i*N,:) = diag(Stack_AR_coeff(i,:)'.*repmat(i,N,1).*sqrt(small_sig2))/lambda;
end

X_d = [kron(diag(1:p),diag(sqrt(small_sig2)/lambda));
    zeros(N,K)];

%% Do Least Squares to get posterior
Y_star = [Y;Y_d]; X_star = [X; X_d];

%Get VAR coefficients
A_post = (X_star'*X_star)\(X_star'*Y_star);

%Get BVAR residuals and calcuate posterior covariance matrix
U = Y-X*A_post;
U_star = Y_star-X_star*A_post;
SIGMA = (U_star'*U_star)/(size(Y_star,1)-size(A_post,1));

%% BN Decomposition Starts here
%Add current period in to incoporate current information set to do BN decomposition

% X = [X(2:end,:);
%     Y(end,:) X(end,1:end-N)];
%
Companion = [A_post';
    eye(N*(p-1)) zeros(N*(p-1),N)];
%
bigeye = eye(N*p);
%
phi = -Companion*((bigeye-Companion)\eye(N*p));
% BN_cycle = phi*X';
% BN_cycle = BN_cycle(1:N,:)';

%% Calculate IRF at posterior mode

if sum(strcmp(varargin,'Choleski'))>0
    A0 = chol(SIGMA,'lower');
    % EBP is 16th variable, put this 1st, so we can just extract first
    % shock
    A0 = [A0(:,16) A0(:,1:15) A0(:,17:N)];
    IRF_temp = calculate_IRF(Companion,N,p,A0,nhor);
    IRF.mode = IRF_temp(1:N,:);     %JR: picks the response of the 23 vars to the first shock (EBP)
elseif sum(strcmp(varargin,'Penalty_Function'))>0
    RR = zeros(N,N);
    RR(16,1) = 1;
    %RR(2,2) = 1;
    [A0,fflag] = ...
        uhligpenalty(chol(SIGMA,'lower'),Companion,sqrt(diag(SIGMA)),RR,3,1);
    IRF_temp = calculate_IRF(Companion,N,p,A0,nhor);
    IRF.mode = IRF_temp(1:N,:);
    
elseif sum(strcmp(varargin,'FRS_Sign_Narrative'))>0
    %     %Put the RR matrix here
    %     RR = [-1;...% 1	'Real GDP'
    %         -1;...% 2	'Prices'
    %         -1;...% 3	'Employees'
    %         -1;...% 4	'Consumption'
    %         -1;...% 5	'IP'
    %         -1;...% 6	'CAP U'
    %         1;...% 7	'Unemployment'
    %         -1;... % 8	'Housing Starts'
    %         0;... % 9	'PPI'
    %         0;... % 10	'Hours Worked'
    %         0;... % 11	'Productivity'
    %         -1;...% 12	'Income'
    %         -1;...% 13	'GDI'
    %         0;... % 14	'Oil Price'
    %         -1;...% 15	'House Prices'
    %         1;...% 16	'GZ Spread'
    %         -1;...% 17	'FFR'
    %         0;... % 18  ' 10 year rate'
    %         0;...% 19	'M1'
    %         0;...% 20	'M2'
    %         -1;...% 21	'Real Credit'
    %         -1;... % 22	'Stock Market'
    %         1];...% 23	'VIX'
    
end



%%


IRF_all = zeros(N,nhor+1,n_posterior_draws);
shares_all = zeros(T,n_posterior_draws);
% shock_decom_distribution.cycle = zeros(size(X,1),n_posterior_draws);
% shock_decom_distribution.trend = zeros(size(X,1),n_posterior_draws);
reweights = zeros(n_posterior_draws,1);
%parfor kk = 1:n_posterior_draws
parfor kk = 1:n_posterior_draws
    % These are just to placehold the variables at the top of the loop
    A_draw = [];
    A0_draw = zeros(N,N);
    Companion_draw = Companion;
    
%     shock_decom_temp_trend = zeros(size(X,1),N);
%     shock_decom_temp_cycle = zeros(size(X,1),N);
    
    if sum(strcmp(varargin,'Choleski'))>0 || sum(strcmp(varargin,'Penalty_Function'))>0
        
        % Take a draw from posterior distribution
        A_draw = A_post(:) + chol(kron(SIGMA,(X_star'*X_star)\eye(N*p)),'lower')*randn(size(A_post(:),1),1);
        A_draw = reshape(A_draw,N*p,N);
        
        SIGMA_draw = iwishrnd(U_star'*U_star,size(U_star,1)-size(A_post,1)-1);
        Companion_draw(1:N,:) =  A_draw';
        
        if sum(strcmp(varargin,'Choleski'))>0
            A0_draw = chol(SIGMA_draw,'lower');
            % EBP is 16th variable, put this 1st, so we can just extract first
            % shock
            A0_draw = [A0_draw(:,16) A0_draw(:,1:15) A0_draw(:,17:N)];
        elseif sum(strcmp(varargin,'Penalty_Function'))>0
            RR = zeros(N,N);
            RR(16,1) = 1;
            %RR(2,2) = 1;
            [A0_draw,fflag] = ...
                uhligpenalty(chol(SIGMA_draw,'lower'),Companion_draw,sqrt(diag(SIGMA_draw)),RR,3,1);
        end
        
    elseif sum(strcmp(varargin,'FRS_Sign_Narrative'))>0
        
        draw_found = 0;
        while draw_found == 0
            
            %Put the RR matrix here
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
                0;... % 18  ' 10 year rate'
                0;...% 19	'M1'
                0;...% 20	'M2'
                -1;...% 21	'Real Credit'
                -1;... % 22	'Stock Market'
                1];...% 23	'VIX'
                
            
            % Take a draw from posterior distribution
            A_draw = A_post(:) + chol(kron(SIGMA,(X_star'*X_star)\eye(N*p)),'lower')*randn(size(A_post(:),1),1);
            A_draw = reshape(A_draw,N*p,N);
            U_draw = Y-X*A_draw;
            
            SIGMA_draw = iwishrnd(U_star'*U_star,size(U_star,1)-size(A_post,1)-1);
            Companion_draw(1:N,:) =  A_draw';
            
            % Calculate the total change for the Type B narrative restriction
            [HD_temp,ss_temp] = Historical_decomposition(chol(SIGMA_draw,'lower'),Companion_draw,U_draw);
            total_variation = squeeze(sum(HD_temp,1));
            
            total_change_in_spread = total_variation(144,16)-total_variation(143,16);
            %total_change_in_spread = total_variation(143,16)-total_variation(142,16);
            
            
            Q = randn(N,N);
            Q = Q*Q';
            [Q R] = qr(Q);
            
            A0_candidate = chol(SIGMA_draw,'lower')*Q;
            
            for jj = 1:N        %normalize the sign of GDP to be negative
                if A0_candidate(1,jj) > 0
                    A0_candidate(:,jj) = -A0_candidate(:,jj);
                end
            end
            
            shocks_found = 0;
            
            %Check sign restrictions
            check_sign = repmat(RR(:,1),1,N)./A0_candidate;
            % Check if investment greater than GDP
            check_sign = [check_sign;A0_candidate(13,:)./A0_candidate(1,:)-1];
            match_sign = find(sum(check_sign < 0)==0);
            
            if size(match_sign,2) > 0
                for ii = 1:size(match_sign,2) % In case we find multiple shocks with sign pattern and narratives (unlikely!)
                    % add another loop if multiple shocks
                    A0_less_shock = A0_candidate;
                    A0_less_shock(:,match_sign(1,ii)) = [];
                    A0_match_sign = [A0_candidate(:,match_sign(1,ii)) A0_less_shock]; %JR: order identified shock first
                    
                    ss_shocks_temp = NaN(144,N);
                    IRF_temp = NaN(N,144);
                    F = NaN(N,N,144);
                    
                    % collect sequence of IRF
                    for jj = 1:144
                        F(:,:,jj) = [eye(N) zeros(N,N*(p-1))]*(Companion_draw^(jj-1))*[eye(N) zeros(N,N*(p-1))]';
                    end
                    
                    %JR: we need the historical decomposition and the structural
                    %shocks for each period to put the narrative restriction on the
                    %change. The restriction is then that the narrative has to
                    %explain at least 50% of the widening of the change in the
                    %GZ-spread and in the change of the stock prices between 2008Q2 and 2008Q3
                    for jj = 1:144
                        ss_shocks_temp(jj,:) = (A0_match_sign\U_draw(jj,:)')'; %JR: calculate structural shocks until 2008Q4, where only the frist is identified and the remaining 22 are not
                        IRF_temp(:,jj) = F(:,:,jj)*A0_candidate(:,match_sign(1,ii)); %JR: calculate structural IRF for shock in GZ-spread
                    end
                    
                    financial_shocks_temp = ss_shocks_temp(:,1);
                    share_price_IRF = IRF_temp(22,:); %JR: picks the on impact IRF of stock prices
                    spread_IRF = IRF_temp(16,:);      %JR: picks the on impact IRF of GZ-spread
                    
                    
                    %JR: dot(A,B) returns the scalar product of A and B
                    %JR: returns the HD for a certain period; all past shocks
                    %(142,141,140,...,1) influence the HD of a variable
                    %HD_check1 = dot(share_price_IRF(:,1:143),financial_shocks_temp(143:-1:1,:));
                    %HD_check2 = dot(share_price_IRF,financial_shocks_temp(144:-1:1,:));
                    %HD_spread08Q2 = dot(spread_IRF(:,1:142),financial_shocks_temp(142:-1:1,:));
                    HD_spread08Q3 = dot(spread_IRF(:,1:143),financial_shocks_temp(143:-1:1,:));
                    HD_spread08Q4 = dot(spread_IRF(:,1:144),financial_shocks_temp(144:-1:1,:));
                    HD_check3 = HD_spread08Q4 - HD_spread08Q3;
                    %HD_check3 = HD_spread08Q3 - HD_spread08Q2;
                    
                    
                    %JR: positive financial shock in 2008Q3 & 2008Q4 is widening of
                    %the GZ-spread
                    %JR: this narrative checks whether in response to an increase in
                    %the GZ-spread (a 'positive' financial shock)...
                    %1) the GZ-spread (level) went up in 08Q3 and 08Q4
                    %(financial_shocks_temp(143/144,1)>0) AND
                    %2) the change of the stock market from 08Q2 to 08Q3 was at least
                    %-4% (HD_check1) AND
                    %3) the overall response of the stock market to a shock in 08Q4
                    %was negative (HD_check2) AND
                    %4) the financial shock in 08Q3 explains at least 50% of the change
                    % in the GZ-spread between 08Q2 and 08Q3 (HD_check3)
                    % && HD_check1 < -2 && HD_check2 < 0
                    if financial_shocks_temp(143,1) >0 && financial_shocks_temp(144,1) > 0 && ...
                            HD_check3 > total_change_in_spread/2
                        draw_found = 1;
                        A0_draw = A0_match_sign;
                        
                        temp_weights = zeros(1000,1);
                        %Do reweighting
                        for jj = 1:1000 %do 1000 replications to calculate weights
                            simulated_shocks = randn(T,N);
                            [HD_sim,~] = Historical_decomposition(A0_draw,Companion_draw,simulated_shocks);
                            total_variation_sim = squeeze(sum(HD_sim,1));
                            %total_change_in_spread_sim = total_variation_sim(143,16)-total_variation_sim(142,16);
                            total_change_in_spread_sim = total_variation_sim(144,16)-total_variation_sim(143,16);

                            
                            ss_shocks_temp_sim = NaN(144,N);
                            IRF_temp_sim = NaN(N,144);
                            
                            for ll = 1:144
                                ss_shocks_temp_sim(ll,:) = (A0_draw\simulated_shocks(ll,:)')'; %JR: calculate structural shocks until 2008Q4, where only the frist is identified and the remaining 22 are not
                                IRF_temp_sim(:,ll) = F(:,:,ll)*A0_draw(:,1); %JR: calculate structural IRF for shock in GZ-spread
                            end
                            
                            financial_shocks_temp_sim = ss_shocks_temp_sim(:,1);
                            share_price_IRF_sim = IRF_temp_sim(22,:); %JR: picks the on impact IRF of stock prices
                            spread_IRF_sim = IRF_temp_sim(16,:);      %JR: picks the on impact IRF of GZ-spread
                            
                            %JR: dot(A,B) returns the scalar product of A and B
                            %JR: returns the HD for a certain period; all past shocks
                            %(142,141,140,...,1) influence the HD of a variable
                            %                     HD_check1 = dot(share_price_IRF(:,1:143),financial_shocks_temp(143:-1:1,:));
                            %                     HD_check2 = dot(share_price_IRF,financial_shocks_temp(144:-1:1,:));
                            %HD_spread08Q2_sim = dot(spread_IRF_sim(:,1:142),financial_shocks_temp_sim(142:-1:1,:));
                            HD_spread08Q3_sim = dot(spread_IRF_sim(:,1:143),financial_shocks_temp_sim(143:-1:1,:));
                            HD_spread08Q4_sim = dot(spread_IRF_sim(:,1:144),financial_shocks_temp_sim(144:-1:1,:));
                            %HD_check3_sim = HD_spread08Q3_sim - HD_spread08Q2_sim;
                            HD_check3_sim = HD_spread08Q4 - HD_spread08Q3;
                            
                            if financial_shocks_temp_sim(143,1) >0 && financial_shocks_temp_sim(144,1) > 0 && ...
                                    HD_check3_sim > total_change_in_spread_sim/2
                                temp_weights(jj,1) = 1;
                            end
                            
                            
                            
                        end
                        reweights(kk,1) = 1000/sum(temp_weights);
                        
                    end
                    
                end
            end
            
            
            
            
            
        end
        
        
    end
    
    IRF_temp = calculate_IRF(Companion_draw,N,p,A0_draw,nhor);
    
    shares_temp = cycle_share(Y,X,A_draw,A0_draw);
    

    
         IRF_all(:,:,kk) = IRF_temp(1:N,:);
         shares_all(:,kk) = shares_temp(:,1);
end

%% Get posterior mode of shares just for PF and Cholesky


if sum(strcmp(varargin,'Choleski'))>0 || sum(strcmp(varargin,'Penalty_Function'))>0
   shares_temp =  cycle_share(Y,X,A_post,A0);
   
   shares.mode = shares_temp(:,1);
    
end

 

%% REWEIGHTING FOR SIGN RESTRICTIONS

if sum(strcmp(varargin,'FRS_Sign_Narrative'))>0

   new_weights=randsample(n_posterior_draws,n_posterior_draws,true,reweights);
   IRF_all = IRF_all(:,:,new_weights);
   shares_all = shares_all(:,new_weights);


end








IRF.posterior = IRF_all;
shares.posterior = shares_all;


end