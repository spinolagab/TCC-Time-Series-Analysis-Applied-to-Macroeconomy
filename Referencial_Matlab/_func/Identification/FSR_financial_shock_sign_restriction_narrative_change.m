function [A0_MT,A0_draws] = ...
    FSR_financial_shock_sign_restriction_narrative_change(SIGMA,Companion,RR,U)
%% BENJAMIN WONG
%% MONASH UNIVERSITY
%% MARCH 2019
% Identifies a financial shock as Furlanetto, Ravazzolo and Sarfeaz (EJ)
% and a demand shock

% Positive Financial shock in 2008Q3 and 2008Q4
% Financial shock accounts for at least 10% of the total fall in stock
% prices in 2008Q3

%JR: 'positive' refers to a widening of the GZ-spread
%JR: narrative on the change in the GZ-spread between 2008Q3 and 2008Q4
%    and on the change in level of the stock price
%JR: Lehman collapsed in 2008Q3

%% 2008Q3 is observation 143, 2008Q4 is observation 144

ndraws = 1000; %number of sign restricted draws
%nshocks = size(RR,2);
N = size(SIGMA,1);
cholSigma = chol(SIGMA,'lower');
p = size(Companion,1)/N;
bigeye = [eye(N) zeros(N,N*(p-1))];

% Sequence of companion matrices to calculate IRF and Historical
% decompositions

for jj = 1:144
    F(:,:,jj) = bigeye*(Companion^(jj-1))*bigeye';    
end

% Need to work out the total change in the historical decomposition to
% place the type B restriction

[HD_temp,~] = Historical_decomposition(cholSigma,Companion,U);
total_variation = squeeze(sum(HD_temp,1));
%total_change_in_spread = total_variation(143,16)-total_variation(142,16);
total_change_in_spread = total_variation(144,16)-total_variation(143,16);

A0_draws = zeros(N,N,ndraws); %start with 1000 draws

draws_found = 0;

trials = 0;

while draws_found < ndraws
    trials = trials + 1;
    Q = randn(N,N);
    Q = Q*Q';
    [Q, R] = qr(Q);
    
    A0_candidate = cholSigma*Q;
    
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
           
           %JR: we need the historical decomposition and the structural
           %shocks for each period to put the narrative restriction on the
           %change. The restriction is that the narrative has to
           %explain at least 50% of the widening of the change in the
           %EBP and in the change of the stock prices between 2008Q3 and 2008Q4 
           for kk = 1:144
               ss_shocks_temp(kk,:) = (A0_match_sign\U(kk,:)')';            %JR: calculate structural shocks until 2008Q4, where only the first is identified and the remaining 22 are not
               IRF_temp(:,kk) = F(:,:,kk)*A0_candidate(:,match_sign(1,ii)); %JR: calculate structural IRF for shock in EBP
           end
           
           financial_shocks_temp = ss_shocks_temp(:,1);
           share_price_IRF = IRF_temp(22,:); %JR: picks the on impact IRF of stock prices
           spread_IRF = IRF_temp(16,:);      %JR: picks the on impact IRF of EBP
                     
           
           %JR: dot(A,B) returns the scalar product of A and B
           %JR: returns the HD for a certain period; all past shocks (143,142,141,140,...,1) influence the HD of a variable
                %HD_check1 = dot(share_price_IRF(:,1:143),financial_shocks_temp(143:-1:1,:)); 
                %HD_check2 = dot(share_price_IRF,financial_shocks_temp(144:-1:1,:));
                %HD_spread08Q2 = dot(spread_IRF(:,1:142),financial_shocks_temp(142:-1:1,:));
           HD_spread08Q3 = dot(spread_IRF(:,1:143),financial_shocks_temp(143:-1:1,:));
           HD_spread08Q4 = dot(spread_IRF(:,1:144),financial_shocks_temp(144:-1:1,:));
                %HD_check3 = HD_spread08Q3 - HD_spread08Q2;
           HD_check3 = HD_spread08Q4 - HD_spread08Q3;
           

           %JR: positive financial shock in 2008Q3 & 2008Q4 is increase of the EBP
           %JR: this narrative checks whether in response to an increase in
           %the GZ-spread (a 'positive' financial shock)...
           %1) the GZ-spread (level) went up in 08Q3 and 08Q4
           %(financial_shocks_temp(143/144,1)>0) AND
           %2) the change of the stock market from 08Q2 to 08Q3 was at least
           %-4% (HD_check1) AND
           %3) the overall response of the stock market to a shock in 08Q4
           %was negative (HD_check2) AND
           %4) the financial shock in 08Q3 explains at least 50% of the change
           % in the GZ-spread between 08Q2 and 08Q3 (HD_check3) && HD_check1 < -2 && HD_check2 < 0 
           if financial_shocks_temp(143,1) >0 && financial_shocks_temp(144,1) > 0 && ...
                   HD_check3 > total_change_in_spread/2 
              draws_found = draws_found+1
              A0_draws(:,:,draws_found) = A0_match_sign;
              Narrative_SR_IRF(:,:,draws_found) = calculate_IRF(Companion,N,4,A0_candidate(:,match_sign(1,ii)),20);
           end
           
           
           end
           
        end
        
    
    
end
trials

%% Do Fry-Pagan Median Target
medians = quantile(squeeze(A0_draws(1,:,:)),0.5,2);
normalized_deviations = (squeeze(A0_draws(1,:,:))-repmat(medians,1,ndraws))./...
    repmat(std(squeeze(A0_draws(1,:,:)),0,2),1,ndraws);
squared_deviations = sum(normalized_deviations.^2);
MT = find(squared_deviations==min(squared_deviations));
A0_MT = A0_draws(:,:,MT);

%% Save structural shocks and historical decomposition
ss_sign_narrative = NaN(size(U,1),ndraws);
HD_sign_narrative_stocks = NaN(size(U,1),ndraws);
HD_sign_narrative_spread = NaN(size(U,1),ndraws);

for jj = 1:ndraws
    [HD_temp,ss_temp] = Historical_decomposition(A0_draws(:,:,jj),Companion,U);
    
    ss_sign_narrative(:,jj) = ss_temp(:,1);
    HD_sign_narrative_stocks(:,jj) = squeeze(HD_temp(1,:,22)); 
    HD_sign_narrative_spread(:,jj) = squeeze(HD_temp(1,:,16)); %JR: EBP 
    
end




end

