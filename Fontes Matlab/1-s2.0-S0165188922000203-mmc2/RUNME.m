clear all
clc


disp('****INPUT REQUIRED (1 of 2)****');
disp('Enter 1 if you want to do structural identification i.e. Figures 6 and 8 and Table 1');
disp('warning: takes a long time i.e. hours')
prompt = '';
structural_decomposition = input(prompt,'s');

disp('****INPUT REQUIRED (2 of 2)****');
disp('Enter 1 if you want to calculate the contribution of financial shocks to the output gap in the 2000s i.e. Figure 7');
disp('warning: takes an extremely long time i.e. days')
prompt = '';
financial_shocks_share = input(prompt,'s');


%%

GenerateBasicResults

Figures_1_5
Figure_2
Figures_3_4

if strcmp(structural_decomposition,'1') == 1
    Figures_6_8
    Table_1
end

if strcmp(financial_shocks_share,'1') == 1
    Figure_7
end