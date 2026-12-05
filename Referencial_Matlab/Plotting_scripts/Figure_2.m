%% Estimate Spectral Density

M1 = 12*sqrt(189)+1; %Parzen window

[norm_freq(1,:),spec_density(1,:),CI(:,:,1)]  = estimate_spectral_density(BN_cycle(:,1),M1);
[norm_freq(2,:),spec_density(2,:),CI(:,:,2)]  = estimate_spectral_density(BN_cycle(:,15),M1);
[norm_freq(3,:),spec_density(3,:),CI(:,:,3)]  = estimate_spectral_density(BN_cycle(:,21),M1);

gap_ref = {'Output Gap','Housing Cycle','Credit Cycle','Stock Market Cycles'};

figure
fig = gcf; fig.PaperOrientation = 'landscape';
set(fig,'PaperUnits','normalized');
set(fig,'PaperPosition', [0 0 1 1]);
for jj = 1:3
    subplot(3,1,jj)

    ylimit = 1.1*max(squeeze(CI(2,:,jj)));

    fill([0.0313 0.0313 0.1667 0.1667],[0 ylimit ylimit 0],[0.9 0.9 0.9], 'LineStyle', 'none')
    hold on
    fill([0.025 0.025 0.0313 0.0313],[0 ylimit ylimit 0],[0.6 0.6 0.6], 'LineStyle', 'none')
    hold on
    fill([0.0125 0.0125 0.025 0.025],[0 ylimit ylimit 0],[0.4 0.4 0.4], 'LineStyle', 'none')
    hold on
    plot(norm_freq(jj,:)/2,spec_density(jj,:),'-k','LineWidth',3);
    hold on
    plot(norm_freq(jj,:)/2,squeeze(CI(1,:,jj)),'-.k','LineWidth',1.5)
    hold on
    plot(norm_freq(jj,:)/2,squeeze(CI(2,:,jj)),'-.k','LineWidth',1.5)
    xlim([0 0.5])
    ylim([0 ylimit])
    set(gca,'FontSize',12)
    title(gap_ref{jj})
end
xlabel('Frequency')
legend('1.5-8 Years','8-10 Years','10-20 Years')
print( [ pwd '\Plots\Figure_2' ] , '-dpdf' );