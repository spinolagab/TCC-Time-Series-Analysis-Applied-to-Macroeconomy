function share = cycle_share(Y,X,A,A0)

U = Y-X*A;  
[T,N] = size(U);
p = size(A,1)/N;

%% BUNCH of MATRICES TO CALCULATE WEIGHTS

bigeye_sec = [eye(N) zeros(N,N*(p-1))];     %JR: this should be matrix H in the Morley/Wong manuscript
selector_vec = zeros(1,N);
selector_vec(1,1) = 1;
Companion = [A';
    eye(N*(p-1)) zeros(N*(p-1),N)];
bigeye = eye(N*p);
phi = -Companion*((bigeye-Companion)\eye(N*p)); %JR: Gamma = -F*(I - F)^{-1} in the Morley/Wong manuscript


%%



 eta = zeros(size(U));
        %A0 = chol(SIGMA,'lower');
        A0_inv = A0\eye(N);
        %JR: structural shocks are already calculated stored in the
        %historical decomposition
        for ii = 1:T
            eta(ii,:) = A0_inv*U(ii,:)';
            
        end


        share = zeros(size(X,1),N);
        %shock_decom.trend = zeros(size(X,1),N,size(target_variable,1));
        
        % see formulaes in the paper
        for jj = 1:size(X,1) %JR: index running over t
            count = 0; %JR: COUNT IS ALWAYS 0! 
            
            for ii = jj:-1:1 %JR: index running backwards over t
                %shock_vec = diag(U(ii,:)); %JR: pick
                s_shocks_vec = diag(eta(ii,:));
%                 if ii == jj
%                     share(jj,:,:) = (selector_vec*bigeye_sec*((bigeye-Companion)\eye(N*p))*bigeye_sec'*A0*s_shocks_vec)';
%                 end
                %JR: HOW DOES THIS MATCH WITH THE EQ(7) IN MANUSCRIPT?
                %JR: phi = -Companion*((bigeye-Companion)\eye(N*p)) 
                %JR: phi in manuscript: -F*(I-F)^-1 in eq. (6)
                %JR: if count = 0 at any time, Companion^count is always Identity matrix
                %Info_decom.cycle(jj,:,:)= squeeze(Info_decom.cycle(jj,:,:))+ ...
               %     (selector_vec*bigeye_sec*(phi*(Companion^count))*bigeye_sec'*shock_vec)';
                
                share(jj,:)= share(jj,:)+ ...
                    (selector_vec*bigeye_sec*(phi*(Companion^count))*bigeye_sec'*A0*s_shocks_vec);
                
                count = count + 1;
            end
        end




end

