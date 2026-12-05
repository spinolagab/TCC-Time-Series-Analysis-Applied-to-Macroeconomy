
figure; fig = gcf; fig.PaperOrientation = 'landscape';
set(fig,'PaperUnits','normalized');
set(fig,'PaperPosition', [0 0 1 1]);

h(1) = subplot(2,2,1);
h1=NBERbc(dates,BN_cycle(:,1),{'-'},3,{'k'});
hold on
h2=bar(dates,shock_decom_cholesky.cycle(:,16,1),'');
set( h2 , 'FaceColor' , [1, 0, 0] , 'EdgeColor' , [1, 0, 0] , 'FaceAlpha' , 1 )
plot(dates,BN_cycle(:,1),'-k','LineWidth',3)
hold on
plot([dates(1) dates(end)],zeros(2,1),'-k','LineWidth',2);
title('Cholesky')
set(gca,'FontSize',14)

h(2) = subplot(2,2,2);
h1=NBERbc(dates,BN_cycle(:,1),{'-'},3,{'k'});
hold on
h2=bar(dates,shock_decom_PF.cycle(:,1,1),'');
set( h2 , 'FaceColor' , [1, 0, 0] , 'EdgeColor' , [1, 0, 0] , 'FaceAlpha' , 1 )
plot(dates,BN_cycle(:,1),'-k','LineWidth',3);
hold on
plot([dates(1) dates(end)],zeros(2,1),'-k','LineWidth',2);
title('Penalty Function')
set(gca,'FontSize',14)

h(3) = subplot(2,2,3);
h1=NBERbc(dates,BN_cycle(:,1),{'-'},3,{'k'});
hold on
h2=bar(dates,shock_decom_sign.cycle(:,1,1),'');
set( h2 , 'FaceColor' , [1, 0, 0] , 'EdgeColor' , [1, 0, 0] , 'FaceAlpha' , 1 )
plot(dates,BN_cycle(:,1),'-k','LineWidth',3);
hold on
plot([dates(1) dates(end)],zeros(2,1),'-k','LineWidth',2);
title('Sign Restrictions')
set(gca,'FontSize',14)
pos = get( h , 'Position' );
new = mean( cellfun(@(v)v(1), pos(1:2) ) );
set( h(3) , 'Position' , [new, pos{end}(2:end)])


print( [ pwd '\Plots\Figure_6' ] , '-dpdf' );


%%
figure; fig = gcf; fig.PaperOrientation = 'landscape';
set(fig,'PaperUnits','normalized');
set(fig,'PaperPosition', [0 0 1 1]);

h(1) = subplot(2,3,1);
h1=NBERbc(dates,BN_cycle(:,fin_target_variable_pos(1)),{'-'},3,{'k'});
hold on
h2=bar(dates,shock_decom_cholesky.cycle(:,16,2),'');
set( h2 , 'FaceColor' , [1, 0, 0] , 'EdgeColor' , [1, 0, 0] , 'FaceAlpha' , 1 )
plot(dates,BN_cycle(:,fin_target_variable_pos(1)),'-k','LineWidth',3);
hold on
plot([dates(1) dates(end)],zeros(2,1),'-k','LineWidth',2);
title('Cholesky')
set(gca,'FontSize',13)

h(2) = subplot(2,3,2);
h1=NBERbc(dates,BN_cycle(:,fin_target_variable_pos(1)),{'-'},3,{'k'});
hold on
h2=bar(dates,shock_decom_PF.cycle(:,1,2),'');
set( h2 , 'FaceColor' , [1, 0, 0] , 'EdgeColor' , [1, 0, 0] , 'FaceAlpha' , 1 )
plot(dates,BN_cycle(:,fin_target_variable_pos(1)),'-k','LineWidth',3);
hold on
plot([dates(1) dates(end)],zeros(2,1),'-k','LineWidth',2);
title('Penalty Function')
set(gca,'FontSize',13)

h(3) = subplot(2,3,3);
h1=NBERbc(dates,BN_cycle(:,fin_target_variable_pos(1)),{'-'},3,{'k'});
hold on
h2=bar(dates,shock_decom_sign.cycle(:,1,2),'');
set( h2 , 'FaceColor' , [1, 0, 0] , 'EdgeColor' , [1, 0, 0] , 'FaceAlpha' , 1 )
plot(dates,BN_cycle(:,fin_target_variable_pos(1)),'-k','LineWidth',3);
hold on
plot([dates(1) dates(end)],zeros(2,1),'-k','LineWidth',2);
title('Sign Restrictions')
set(gca,'FontSize',13)


h(1) = subplot(2,3,4);
h1=NBERbc(dates,BN_cycle(:,fin_target_variable_pos(2)),{'-'},3,{'k'});
hold on
h2=bar(dates,shock_decom_cholesky.cycle(:,16,3),'');
set( h2 , 'FaceColor' , [1, 0, 0] , 'EdgeColor' , [1, 0, 0] , 'FaceAlpha' , 1 )
plot(dates,BN_cycle(:,fin_target_variable_pos(2)),'-k','LineWidth',3);
hold on
plot([dates(1) dates(end)],zeros(2,1),'-k','LineWidth',2);
set(gca,'FontSize',13)

h(2) = subplot(2,3,5);
h1=NBERbc(dates,BN_cycle(:,fin_target_variable_pos(2)),{'-'},3,{'k'});
hold on
h2=bar(dates,shock_decom_PF.cycle(:,1,3),'');
set( h2 , 'FaceColor' , [1, 0, 0] , 'EdgeColor' , [1, 0, 0] , 'FaceAlpha' , 1 )
plot(dates,BN_cycle(:,fin_target_variable_pos(2)),'-k','LineWidth',3);
hold on
plot([dates(1) dates(end)],zeros(2,1),'-k','LineWidth',2);
set(gca,'FontSize',13)

h(3) = subplot(2,3,6);
h1=NBERbc(dates,BN_cycle(:,fin_target_variable_pos(2)),{'-'},3,{'k'});
hold on
h2=bar(dates,shock_decom_sign.cycle(:,1,3),'');
set( h2 , 'FaceColor' , [1, 0, 0] , 'EdgeColor' , [1, 0, 0] , 'FaceAlpha' , 1 )
plot(dates,BN_cycle(:,fin_target_variable_pos(2)),'-k','LineWidth',3);
hold on
plot([dates(1) dates(end)],zeros(2,1),'-k','LineWidth',2);
set(gca,'FontSize',13)

annotation('textbox',...
    [0.01 0.6 0.09 0.24],...
    'String',{'Estimated','Housing Cycle'},...
    'LineStyle','none',...
    'FontWeight','bold',...
    'FontSize',14,...
    'FitBoxToText','off');

% Create textbox
annotation('textbox',...
    [0.01 0.2 0.09 0.24],...
    'String',{'Estimated','Credit','Cycle'},...
    'LineStyle','none',...
    'FontWeight','bold',...
    'FontSize',14,...
    'FitBoxToText','off');


print( [ pwd '\Plots\Figure_8' ] , '-dpdf' );
