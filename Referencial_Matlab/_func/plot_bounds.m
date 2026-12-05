function [] = plot_bounds(x,pos)
%UNTITLED2 Summary of this function goes here
%   Detailed explanation goes here

plot([pos-0.1 pos+0.1],[x(1) x(1)],'-k')
hold on
plot([pos-0.1 pos+0.1],[x(2) x(2)],'-k')
hold on
plot([pos,pos],[x(1) x(2)],'--k')
hold on



end

