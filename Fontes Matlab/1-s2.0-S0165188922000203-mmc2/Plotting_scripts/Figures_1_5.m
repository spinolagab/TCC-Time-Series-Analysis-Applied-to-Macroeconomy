figure; fig = gcf; fig.PaperOrientation = 'landscape';
set(fig,'PaperUnits','normalized');
set(fig,'PaperPosition', [0 0 1 1]);

subplot(2,1,1)
NBERbc(dates,[BN_cycle(:,1)+1.96*Std_err(1) BN_cycle(:,1)-1.96*Std_err(1)],{'-.';'-.'},[1.5,1.5],{'k';'k'});
hold on
plot(dates,BN_cycle(:,1),'-r','LineWidth',3);
hold on
plot([dates(1) dates(end)],zeros(2,1),'-k','LineWidth',2)
title('Estimated Output Gap')
set(gca,'FontSize',14)

subplot(2,2,3)
NBERbc(dates,[BN_cycle(:,fin_target_variable_pos(1))+1.96*Std_err(fin_target_variable_pos(1)) BN_cycle(:,fin_target_variable_pos(1))-1.96*Std_err(fin_target_variable_pos(1))],{'-.';'-.'},[1.5,1.5],{'k';'k'});
hold on
plot(dates,BN_cycle(:,fin_target_variable_pos(1)),'-r','LineWidth',3);
hold on
plot([dates(1) dates(end)],zeros(2,1),'-k','LineWidth',2)
title('Estimated Housing Cycle')
set(gca,'FontSize',14)

subplot(2,2,4)
NBERbc(dates,[BN_cycle(:,fin_target_variable_pos(2))+1.96*Std_err(fin_target_variable_pos(2)) BN_cycle(:,fin_target_variable_pos(2))-1.96*Std_err(fin_target_variable_pos(2))],{'-.';'-.'},[1.5,1.5],{'k';'k'});
hold on
plot(dates,BN_cycle(:,fin_target_variable_pos(2)),'-r','LineWidth',3);
hold on
plot([dates(1) dates(end)],zeros(2,1),'-k','LineWidth',2)
title('Estimated Credit Cycle')
set(gca,'FontSize',14)

print( [ pwd '\Plots\Figure_1' ] , '-dpdf' );

%%
figure; fig = gcf; fig.PaperOrientation = 'landscape';
set(fig,'PaperUnits','normalized');
set(fig,'PaperPosition', [0 0 1 1]);
h1=NBERbc(dates,BN_cycle(:,1),{'-'},3,{'r'});
hold on
h2=plot(dates,BN_cycle_no_finance(:,1),'-.b','LineWidth',2);
hold on
plot([dates(1) dates(end)],zeros(2,1),'-k','LineWidth',1);
title('Estimated Output Gap')
legend([h1 h2],{'Benchmark 23 Variable BVAR','18 Variable BVAR excluding financial variables'})
set(gca,'FontSize',14)
print( [ pwd '\Plots\Figure_5' ] , '-dpdf' );

