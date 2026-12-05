function [norm_freq,spec_density,CI] = estimate_spectral_density(y,M,varagin)
% From Aikman et al.
% y         series to estimate spectral density
% M         Parzen window


n = length(y) ;
Xbar = mean(y);

% Sample autocovariances
gammahat = xcov(y,'unbiased');

% define frequency domain grid
omegamin = -pi;
omegamax = pi;
del = 1000;
omegagrid = (omegamin:1/del:omegamax);

% Estimate periodogram using sample autocovariances
for i = 1:length(omegagrid)
    for k=1:2*n-1
        In_1(k) = gammahat(k)*exp(-((-1)^.5)*k*omegagrid(i)) ;
    end
    In(i) = (1/(2*pi))*sum(In_1(1:2*n-1)) ;
end

% normalise the frequency domain by pi
omegagrid_n = omegagrid/(pi);

%M = 25;

% Parzen window
for i=1:2*n-1
    s = i - 1 - (n-1);
    if abs(s)<M/2,
        lambda(i) = 1 - 6*(s/M)^2 + 6*(abs(s)/M)^3;
    end
    if M/2 <= abs(s) <= M,
        lambda(i) = 2*(1-(abs(s)/M))^3;
    end
    if abs(s)> M,
        lambda(i) = 0;
    end
end

s = (-(n-1):1:n-1);



% Now estimate the spectral density by smoothing the periodogram with the
% Parzen window

for i = 1:length(omegagrid)
    for k=1:2*n-1
        j = k - 1 - (n-1);
        f_1(k) = lambda(k)*gammahat(k)*exp(-((-1)^.5)*j*omegagrid(i)) ;
    end
    f(i) = (1/(2*pi))*sum(f_1(1:2*n-1)) ;
end

% Generate confidence intervals

nu = 3.708614*(n/M);

alpha = 0.05;
Plow = alpha;
Phi = 1-alpha;
chilow = chi2inv(Plow,nu);
chihi = chi2inv(Phi,nu);

f_hi = nu*f/chihi;
f_low = nu*f/chilow;

norm_freq = omegagrid_n(length(omegagrid_n)/2:length(omegagrid_n));
spec_density = real(f(length(omegagrid_n)/2:length(omegagrid_n)));
CI = [real(f_hi(length(omegagrid_n)/2:length(omegagrid_n)));real(f_low(length(omegagrid_n)/2:length(omegagrid_n)))];

if nargin > 2
    
    if    strcmp(varagin,'plot') == 1
        
        % Plot the estimated density
        %figure('Name','Spectral density for UK real loan growth')
        hold all
        plot(omegagrid_n(length(omegagrid_n)/2:length(omegagrid_n)),real(f(length(omegagrid_n)/2:length(omegagrid_n))),'k','LineWidth',2)
        plot(omegagrid_n(length(omegagrid_n)/2:length(omegagrid_n)),real(f_hi(length(omegagrid_n)/2:length(omegagrid_n))),':','Color',[.5 .5 .5],'LineWidth',2),
        plot(omegagrid_n(length(omegagrid_n)/2:length(omegagrid_n)),real(f_low(length(omegagrid_n)/2:length(omegagrid_n))),':','Color',[.5 .5 .5],'LineWidth',2),
        title('Estimated spectral density (Parzen window)'),
        xlabel('Normalised frequency'),
        axis tight
        
    end
    
end
end

