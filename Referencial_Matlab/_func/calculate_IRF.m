function [IRF] = calculate_IRF(Companion,N,p,A0,hor)
%% BENJAMIN WONG
% MONASH UNIVERSITY
% March 2019

N_shocks = size(A0,2);

IRF = NaN(N_shocks*N,hor+1);

bigeye = [eye(N) zeros(N,N*(p-1))];

for jj = 0:hor
   IRF(:,jj+1) = reshape(bigeye*(Companion^jj)*bigeye'*A0,[],1);
end   
   
    



end

