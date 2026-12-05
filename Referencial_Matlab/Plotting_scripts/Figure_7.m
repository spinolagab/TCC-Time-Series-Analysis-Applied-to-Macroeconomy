%%

cluster = parcluster('local');
cluster.NumWorkers = 8;
saveProfile(cluster);

n_posterior_draws = 1000;
nhor = 40;

% ESTIMATE DISTRIBUTIONS
tic
[IRF_chol,shares_chol] = generate_posterior_IRF_shares(y,p,lambda,n_posterior_draws,nhor,'Choleski');
disp('Choleski Done')
toc
[IRF_PF,shares_PF] = generate_posterior_IRF_shares(y,p,lambda,n_posterior_draws,nhor,'Penalty_Function');
disp('Penalty Function Done')
toc
[IRF_sign,shares_sign] = generate_posterior_IRF_shares(y,p,lambda,n_posterior_draws,nhor,'FRS_Sign_Narrative');
disp('Sign Restrctions Done')
toc

%% Calculate Absolute Loss

alpha = 0.16;

[IRF_chol.optimal,IRF_chol.cred_set] = absolute_loss(IRF_chol.posterior,alpha);
[IRF_PF.optimal,IRF_PF.cred_set] = absolute_loss(IRF_PF.posterior,alpha);
[IRF_sign.optimal,IRF_sign.cred_set] = absolute_loss(IRF_sign.posterior,alpha);

alpha = 0.05;

[IRF_chol.optimal,IRF_chol.cred_set2] = absolute_loss(IRF_chol.posterior,alpha);
[IRF_PF.optimal,IRF_PF.cred_set2] = absolute_loss(IRF_PF.posterior,alpha);
[IRF_sign.optimal,IRF_sign.cred_set2] = absolute_loss(IRF_sign.posterior,alpha);

[shares_chol.optimal,shares_chol.cred_set] = absolute_loss(shares_chol.posterior,alpha);
[shares_PF.optimal,shares_PF.cred_set] = absolute_loss(shares_PF.posterior,alpha);
[shares_sign.optimal,shares_sign.cred_set] = absolute_loss(shares_sign.posterior,alpha);


%%

ind.start = 2002;
ind.end = 2005.75;

yearlab.start = find(dates == ind.start);
yearlab.end = find(dates == ind.end);

%Cholesky
pointwise_quantiles.chol = quantile(shares_chol.posterior(yearlab.end,:)-shares_chol.posterior(yearlab.start,:),...
    [0.16 0.84],2);
point_estimate.chol = shares_chol.mode(yearlab.end,:)-shares_chol.mode(yearlab.start,:);

IK_est.chol = shares_chol.posterior(yearlab.end,shares_chol.optimal)-shares_chol.posterior(yearlab.start,shares_chol.optimal);
IK_cred_set.chol = shares_chol.posterior(yearlab.end,shares_chol.cred_set)-shares_chol.posterior(yearlab.start,shares_chol.cred_set);

IK_est.chol = shares_chol.posterior(yearlab.end,IRF_chol.optimal)-shares_chol.posterior(yearlab.start,IRF_chol.optimal);
IK_cred_set.chol = shares_chol.posterior(yearlab.end,IRF_chol.cred_set)-shares_chol.posterior(yearlab.start,IRF_chol.cred_set);
IK_cred_set2.chol = shares_chol.posterior(yearlab.end,IRF_chol.cred_set2)-shares_chol.posterior(yearlab.start,IRF_chol.cred_set2);



%Penalty Function
pointwise_quantiles.PF = quantile(shares_PF.posterior(yearlab.end,:)-shares_PF.posterior(yearlab.start,:),...
    [0.16 0.84],2);
point_estimate.PF = shares_PF.mode(yearlab.end,:)-shares_PF.mode(yearlab.start,:);

IK_est.PF = shares_PF.posterior(yearlab.end,shares_PF.optimal)-shares_PF.posterior(yearlab.start,shares_PF.optimal);
IK_cred_set.PF = shares_PF.posterior(yearlab.end,shares_PF.cred_set)-shares_PF.posterior(yearlab.start,shares_PF.cred_set);

IK_est.PF = shares_PF.posterior(yearlab.end,IRF_PF.optimal)-shares_PF.posterior(yearlab.start,IRF_PF.optimal);
IK_cred_set.PF = shares_PF.posterior(yearlab.end,IRF_PF.cred_set)-shares_PF.posterior(yearlab.start,IRF_PF.cred_set);
IK_cred_set2.PF = shares_PF.posterior(yearlab.end,IRF_PF.cred_set2)-shares_PF.posterior(yearlab.start,IRF_PF.cred_set2);



%Sign
pointwise_quantiles.sign = quantile(shares_sign.posterior(yearlab.end,:)-shares_sign.posterior(yearlab.start,:),...
    [0.16 0.84],2);

IK_est.sign = shares_PF.posterior(yearlab.end,shares_sign.optimal(1))-shares_PF.posterior(yearlab.start,shares_sign.optimal(1));
IK_cred_set.sign = shares_PF.posterior(yearlab.end,shares_sign.cred_set)-shares_PF.posterior(yearlab.start,shares_sign.cred_set);

IK_est.sign = shares_PF.posterior(yearlab.end,IRF_sign.optimal(1))-shares_PF.posterior(yearlab.start,IRF_sign.optimal(1));
IK_cred_set.sign = shares_PF.posterior(yearlab.end,IRF_sign.cred_set)-shares_PF.posterior(yearlab.start,IRF_sign.cred_set);
IK_cred_set2.sign = shares_PF.posterior(yearlab.end,IRF_sign.cred_set2)-shares_PF.posterior(yearlab.start,IRF_sign.cred_set2);

%% Get point estimate
load sign_results shock_decom_sign_all dates

N_draws = size(shock_decom_sign_all.cycle,4);

point_estimate.sign = 0;

for jj = 1:N_draws
    point_estimate.sign = point_estimate.sign + shock_decom_sign_all.cycle(yearlab.end,1,1,jj) - shock_decom_sign_all.cycle(yearlab.start,1,1,jj);

end

point_estimate.sign = point_estimate.sign/N_draws;

%%
figure; fig = gcf; fig.PaperOrientation = 'landscape';
set(fig,'PaperUnits','normalized');
set(fig,'PaperPosition', [0 0 1 1]);

% This is just to define h1 for the plotting
h1=plot([-1 -1],zeros(2,1),'-.k');
hold on
% Cholesky
plot_bounds(pointwise_quantiles.chol,1);
hold on
h3=scatter(ones(size(IK_cred_set2.chol,2),1),IK_cred_set2.chol,100,'b','x');
hold on
h2=scatter(ones(size(IK_cred_set.chol,2),1),IK_cred_set.chol,100,'r','x');
hold on
h4=scatter(1,point_estimate.chol,200,'k','filled');
hold on
h5=scatter(1,IK_est.chol,200,'r','filled');

% Penalty Function
plot_bounds(pointwise_quantiles.PF,2);
hold on
scatter(2*ones(size(IK_cred_set2.PF,2),1),IK_cred_set2.PF,100,'b','x');
hold on
scatter(2*ones(size(IK_cred_set.PF,2),1),IK_cred_set.PF,100,'r','x');
hold on
scatter(2,point_estimate.PF,200,'k','filled');
hold on
scatter(2,IK_est.PF,200,'r','filled');

% Sign
plot_bounds(pointwise_quantiles.sign,3);
hold on
scatter(3*ones(size(IK_cred_set2.sign,2),1),IK_cred_set2.sign,100,'b','x');
hold on
scatter(3*ones(size(IK_cred_set.sign,2),1),IK_cred_set.sign,100,'r','x');
hold on
scatter(3,point_estimate.sign,200,'k','filled');
hold on
scatter(3,IK_est.sign,200,'r','filled');

hold on
plot([0 3.5],zeros(2,1),'-k')

xlim([0.5 3.5])
legend([h1 h2 h3 h4 h5],{'Bounds of Pointwise 68% Credible Interval','Within 68% Credible Set','Within 90% Credible Set','Point Estimate','Point Estimate Under Absolute Loss'},...
    'Location','southoutside')
xticks(1:3)
xticklabels({'Cholesky','Penalty Function','Sign Restriction'})
set(gca,'FontSize',14)
ylabel('Percent')


print( [ pwd '\Plots\Figure_7' ] , '-dpdf' );

