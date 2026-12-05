%% ColorScheme - Colors well suited for greyscale
%
% [0.75, 0.75, 0] - lime green
% [1, 0, 0]       - red
% [0, 0.75, 0.75] - tourquise
% [0, 0, 1]       - blue
%
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

%% Plots
%JR: define positive and negative bars for stacked plpt
Jpos = Info_decom.cycle(:,ind.Fin_var,1);
Jpos(Jpos<0) = 0;
Jneg = Info_decom.cycle(:,ind.Fin_var,1);
Jneg(Jneg>0) = 0;
% plot_colors = hsv(2);

% Plot share of Financial Variables
figure; fig = gcf; fig.PaperOrientation = 'landscape';
set(fig,'PaperUnits','normalized');
set(fig,'PaperPosition', [0 0 1 1]);

subplot(2,1,1)
h1=NBERbc(dates,BN_cycle(:,1),{'-'},3,{'k'});
hold on
h2=bar(dates,Jpos,'stacked');
set( h2(1) , 'FaceColor' , [0.75, 0.75, 0] , 'EdgeColor' , [0.75, 0.75, 0] , 'FaceAlpha' , 1 )              %21 Credit
set( h2(2) , 'FaceColor' , [1, 0, 0] , 'EdgeColor' , [1, 0, 0] , 'FaceAlpha' , 1 )                          %16 EBP
set( h2(3) , 'FaceColor' , [0, 0.75, 0.75] , 'EdgeColor' , [0, 0.75, 0.75] , 'FaceAlpha' , 1 )              %22 Stock market
set( h2(4) , 'FaceColor' , [0, 0, 1] , 'EdgeColor' , [0, 0, 1] , 'FaceAlpha' , 1 )                          %23 VIX
set( h2(5) , 'FaceColor' , [0, 1, 0] , 'EdgeColor' , [0, 1, 0] , 'FaceAlpha' , 1 )                          %15 House Prices
hold on
h3=bar(dates,Jneg,'stacked');
set( h3(1) , 'FaceColor' , [0.75, 0.75, 0] , 'EdgeColor' , [0.75, 0.75, 0] , 'FaceAlpha' , 1 )
set( h3(2) , 'FaceColor' , [1, 0, 0] , 'EdgeColor' , [1, 0, 0] , 'FaceAlpha' , 1 )
set( h3(3) , 'FaceColor' , [0, 0.75, 0.75] , 'EdgeColor' , [0, 0.75, 0.75] , 'FaceAlpha' , 1 )
set( h3(4) , 'FaceColor' , [0, 0, 1] , 'EdgeColor' , [0, 0, 1] , 'FaceAlpha' , 1 )
set( h3(5) , 'FaceColor' , [0, 1, 0] , 'EdgeColor' , [0, 1, 0] , 'FaceAlpha' , 1 )
plot(dates,BN_cycle(:,1),'-k','LineWidth',3)
hold on
plot([dates(1) dates(end)],zeros(2,1),'-k','LineWidth',2)
title('Estimated Output Gap')
set(gca,'FontSize',14)
legend( h2 , Variables(ind.Fin_var) , 'Location' , 'southeast','Orientation','horizontal' )

for ii = 1:2%size(fin_target_variable_pos,1)


    Jpos = Info_decom.cycle(:,ind.Fin_var,ii+1);
    Jpos(Jpos<0) = 0;
    Jneg = Info_decom.cycle(:,ind.Fin_var,ii+1);
    Jneg(Jneg>0) = 0;
    %     plot_colors = jet;


    subplot(2,2,2+ii)

    h1=NBERbc(dates,BN_cycle(:,fin_target_variable_pos(ii)),{'-'},3,{'k'});
    hold on
    h2=bar(dates,Jpos,'stacked');
    set( h2(1) , 'FaceColor' , [0.75, 0.75, 0] , 'EdgeColor' , [0.75, 0.75, 0] , 'FaceAlpha' , 1 )              %21 Credit
    set( h2(2) , 'FaceColor' , [1, 0, 0] , 'EdgeColor' , [1, 0, 0] , 'FaceAlpha' , 1 )                          %16 EBP
    set( h2(3) , 'FaceColor' , [0, 0.75, 0.75] , 'EdgeColor' , [0, 0.75, 0.75] , 'FaceAlpha' , 1 )              %22 Stock market
    set( h2(4) , 'FaceColor' , [0, 0, 1] , 'EdgeColor' , [0, 0, 1] , 'FaceAlpha' , 1 )                          %23 VIX
    set( h2(5) , 'FaceColor' , [0, 1, 0] , 'EdgeColor' , [0, 1, 0] , 'FaceAlpha' , 1 )                          %15 House Prices
    hold on
    h3=bar(dates,Jneg,'stacked');
    set( h3(1) , 'FaceColor' , [0.75, 0.75, 0] , 'EdgeColor' , [0.75, 0.75, 0] , 'FaceAlpha' , 1 )
    set( h3(2) , 'FaceColor' , [1, 0, 0] , 'EdgeColor' , [1, 0, 0] , 'FaceAlpha' , 1 )
    set( h3(3) , 'FaceColor' , [0, 0.75, 0.75] , 'EdgeColor' , [0, 0.75, 0.75] , 'FaceAlpha' , 1 )
    set( h3(4) , 'FaceColor' , [0, 0, 1] , 'EdgeColor' , [0, 0, 1] , 'FaceAlpha' , 1 )
    set( h3(5) , 'FaceColor' , [0, 1, 0] , 'EdgeColor' , [0, 1, 0] , 'FaceAlpha' , 1 )
    plot(dates,BN_cycle(:,fin_target_variable_pos(ii)),'-k','LineWidth',3)
    hold on
    plot([dates(1) dates(end)],zeros(2,1),'-k','LineWidth',2)
    title(['Estimated ', Variables{fin_target_variable_pos(ii)},' Cycle'])
    set(gca,'FontSize',14)

end

print( [ pwd '\Plots\Figure_4' ] , '-dpdf' );


%%

% Plot share of Financial Variables
figure; fig = gcf; fig.PaperOrientation = 'landscape';
set(fig,'PaperUnits','normalized');
set(fig,'PaperPosition', [0 0 1 1]);

subplot(2,1,1)
h1=NBERbc(dates,BN_cycle(:,1),{'-'},3,{'k'});
hold on
h2=bar(dates,sum(Info_decom.cycle(:,ind.Fin_var,1),2),'');
set( h2 , 'FaceColor' , [1, 0, 0] , 'EdgeColor' , [1, 0, 0] , 'FaceAlpha' , 1 )
plot(dates,BN_cycle(:,1),'-k','LineWidth',3)
hold on
plot([dates(1) dates(end)],zeros(2,1),'-k','LineWidth',2)
title('Estimated Output Gap')
set(gca,'FontSize',14)
legend(h2,'Contribution of Forecast Errors from Financial Variables', 'Location' , 'southeast','orientation','horizontal' )

subplot(2,2,3)
h1=NBERbc(dates,BN_cycle(:,fin_target_variable_pos(1)),{'-'},3,{'k'});
hold on
h2=bar(dates,sum(Info_decom.cycle(:,ind.Fin_var,2),2),'');
set( h2 , 'FaceColor' , [1, 0, 0] , 'EdgeColor' , [1, 0, 0] , 'FaceAlpha' , 1 )
plot(dates,BN_cycle(:,fin_target_variable_pos(1)),'-k','LineWidth',3)
hold on
plot([dates(1) dates(end)],zeros(2,1),'-k','LineWidth',2)
title('Estimated Housing Cycle')
set(gca,'FontSize',14)

subplot(2,2,4)
h1=NBERbc(dates,BN_cycle(:,fin_target_variable_pos(2)),{'-'},3,{'k'});
hold on
h2=bar(dates,sum(Info_decom.cycle(:,ind.Fin_var,3),2),'');
set( h2 , 'FaceColor' , [1, 0, 0] , 'EdgeColor' , [1, 0, 0] , 'FaceAlpha' , 1 )
plot(dates,BN_cycle(:,fin_target_variable_pos(2)),'-k','LineWidth',3)
hold on
plot([dates(1) dates(end)],zeros(2,1),'-k','LineWidth',2)
title('Estimated Credit Cycle')
set(gca,'FontSize',14)

print( [ pwd '\Plots\Figure_3' ] , '-dpdf' );







