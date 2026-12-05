function [HD,ss] = Historical_decomposition(A0,Companion,U)
%% BENJAMIN WONG
% MONASH UNIVERSITY
% March 2019
% Calculates Historical Decomposition

%% 
N = size(A0,1);
p = size(Companion,2)/N;
bigeye = [eye(N) zeros(N,N*(p-1))]; % J matrix in Kilian/Lütkepohl that picks the
T = size(U,1);

% Group by Variables
HD = NaN(N,T,N);  %JR: decompose N variable at T points in time into N shocks


ss = NaN(size(U));
% Get sequence of structural shocks
for jj = 1:T
    ss(jj,:) = (A0\U(jj,:)')';  %JR: eps_t = inv(A_0)*u_t  
end

% Historical Decomposition
IRF = NaN(N^2,T);
for jj = 1:T
    IRF(:,jj) = reshape(bigeye*(Companion^(jj-1))*bigeye'*A0,[],1); % JR: notation in Kilian/Lütkepohl J*A^i*J' is response to forecast errors
    
    for ii = 1:N    %shock
        for kk = 1:N    %variable
            HD(ii,jj,kk) = dot(IRF((ii-1)*N+kk,1:jj),ss(jj:-1:1,ii));            
        end
    end    
    
end






end

