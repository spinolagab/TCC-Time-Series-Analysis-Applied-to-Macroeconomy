function [optimal_model,credible_Set] = absolute_loss(draws,alpha)
%Benjamin Wong
% Monash University
% Jan 2021
%
% Evaluates the optimal estimate using Inoue and Kilian (2020) under absolute loss
% INPUTS
% draws         The IRF or otherwise draws. If 3 dimensional, the function
%               will convert this to two dimensions. The final dimension is the posterior
%               draws
% alpha         The associate alpha with the credible set for alpha and 1-
%               alpha. 0.16 if 68% credible set. 0.05 if 90%. 0.025 if 95%
%
% OUTPUTS
% optimal_model     the index of the optimal mode
% credible_set      the indices of the models in the credible interval


%%
% dimension in case we only have one horizon
dim = size(size(draws),2);
% number of posterior draws
M = size(draws,dim);

%stack IRF if IRF are two dimensional, otherwise nothing really happens
draws = reshape(draws,[],M);

loss = zeros(M,1);
for ii=1:M 
    for jj=1:M 
        loss(ii,1) = loss(ii,1)+sum(abs(draws(:,jj)-draws(:,ii))); 
    end
end

optimal_model = find(loss == min(loss));

% bounds for the alphas of the loss
bounds = quantile(loss,[alpha 1-alpha]);

% an index to track if a model is in the credible set or not
in_set = zeros(M,1);

for jj = 1:M
    % track if this is large than the loss at lower bound and smaller than loss at upper bound
    if sum(loss(jj) >= bounds(1) && loss(jj) <= bounds(2)) > 0 
        in_set(jj) = 1;
    end
end

% the indices of the models in the credible set
credible_Set =find(in_set);



end

